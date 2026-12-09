//! The title's frame batch contexts (#2989), counted.
//!
//! Every parallel batch of the title's job graph takes a context from a
//! fixed pool (`larp_game::hooks::FrameBatches`; three on the Series S
//! profile) and the context goes back when the last job of the batch lets
//! it go. A batch that finds none free breaks the title (`int3`, exception
//! 0x80000003 at title+0x8F67E7). On the console the graph never has that
//! many batches open; here it can, and this says how close each stretch of
//! play came, and which batches held the contexts and for how long:
//!
//! - as each batch begins, how many contexts were in use, and whether it
//!   took the last free one or found none;
//! - each context's references still open and its batch's kind (the
//!   handle the batch was begun with: the job graph's node), seen as each
//!   batch begins. A context seen held is aged from the first batch that
//!   saw it held to the first that saw it given back (or that saw another
//!   kind of batch on it), so an age is short by up to the time between two
//!   batches (some 25 ms at 40 batches a second). A context that is never
//!   given back keeps ageing, which tells a lost reference from slow jobs.
//!
//! A batch that finds none free waits for one to come back ([`wait_for_free`],
//! up to [`WAIT_MOST`]) before the title's taking function runs: in play a
//! context comes back within some 50 to 250 ms, and the title, which on the
//! console never meets an empty pool, breaks instead of waiting. A take that
//! loses the last free one to another thread after that wait meets the
//! title's `int3`; `apps/larp` catches that one breakpoint, waits again and
//! sends the title back to its own test ([`retried`]), so the title's
//! `lock cmpxchg` decides which take gets a context.
//!
//! `apps/larp` calls [`began`] from its hook of the taking function, before
//! the function runs; the frame line's report calls [`line`]. The counts
//! are the title's own counters read once per batch, so two batches
//! beginning at the same moment may each see the other's context or not.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// The most contexts followed (a pool scaled past it is counted, its
/// contexts past this not aged).
pub const MOST: usize = 16;

/// One context as a batch began: references still open, and its batch's
/// kind (meaningful while references are open).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Look {
    pub refs: u32,
    pub kind: u32,
}

/// Where the title's pool keeps its contexts (`larp_game::hooks::FrameBatches`).
#[derive(Debug, Clone, Copy)]
pub struct Contexts {
    /// The first context and the size of each.
    pub storage: usize,
    pub stride: usize,
    /// The storage's page counts: a u16 for each 64 KiB page from +2, 0x100
    /// set while the page is committed; 0 when the storage stays committed.
    pub pages: usize,
    /// Offsets in a context of its open references (u32) and its batch's
    /// kind (u32, unaligned).
    pub refs_at: usize,
    pub kind_at: usize,
    /// Offset in the job graph of its node table (see [`node_record`]).
    pub nodes_at: usize,
}

/// The most node groups a kind is taken to name. The graph keeps no count
/// the layer reads; the kinds seen in play are in groups 0, 2 and 3, and a
/// context read between uses yields bytes such as 0x72 there (#2989).
const GROUPS_MOST: usize = 16;

/// A batch's kind as the title reads it: the node's group (the third
/// byte, i8) and index (the low half, i16); the top byte is not used.
/// None where either is negative, or the group past [`GROUPS_MOST`]:
/// no node.
fn node_of(kind: u32) -> Option<(usize, usize)> {
    let (group, index) = ((kind >> 16) as u8 as i8, kind as u16 as i16);
    // 0 is what an unwritten field reads: a context read before its batch wrote it.
    (kind != 0 && group >= 0 && index >= 0 && (group as usize) < GROUPS_MOST).then_some((group as usize, index as usize))
}

/// A group record's size, where its node records start, and a node record's size.
const GROUP: usize = 16;
const GROUP_NODES_AT: usize = 8;
const NODE: usize = 36;

/// The job graph's record of `kind`'s node, as `read` finds it: the node
/// table at `graph + nodes_at`, the group's record in it, the group's nodes
/// from the pointer at its +8 (title+0x8F6570 finds a batch's node so).
fn node_record(graph: usize, nodes_at: usize, kind: u32, read: Read) -> Option<[u8; NODE]> {
    let (group, index) = node_of(kind)?;
    let word = |at: usize| {
        let mut b = [0u8; 8];
        read(at, &mut b).then(|| usize::from_le_bytes(b)).filter(|&p| p != 0)
    };
    let table = word(graph.checked_add(nodes_at)?)?;
    let nodes = word(table + group * GROUP + GROUP_NODES_AT)?;
    let mut record = [0u8; NODE];
    read(nodes + index * NODE, &mut record).then_some(record)
}

/// `kind` named for a line: the raw handle, its group and node, and the
/// node's record in hex where it could be read.
fn kind_text(kind: u32, record: Option<[u8; NODE]>) -> String {
    let mut text = format!("{kind:#x}");
    if let Some((group, index)) = node_of(kind) {
        text.push_str(&format!(" [group {group} node {index:#x}"));
        if let Some(r) = record {
            text.push_str(", record ");
            text.extend(r.iter().map(|b| format!("{b:02x}")));
        }
        text.push(']');
    }
    text
}

/// The pool's pages: 64 KiB.
const PAGE_SHIFT: u32 = 16;
/// Set in a page's count while the page is committed.
const COMMITTED: u16 = 0x100;

/// Reads `len` bytes at `at` into `out`; false if they could not be read.
type Read<'a> = &'a dyn Fn(usize, &mut [u8]) -> bool;

/// The first `count` contexts (at most `out.len()`). A context whose fields
/// lie on a page the pool has decommitted (a free one) reads as no
/// references; `read` is asked for nothing there. Returns how many were looked at.
fn look_at(c: &Contexts, count: usize, out: &mut [Look], read: Read) -> usize {
    let n = count.min(out.len());
    let u32_at = |at: usize| {
        let mut b = [0u8; 4];
        read(at, &mut b).then(|| u32::from_le_bytes(b))
    };
    let committed = |from: usize, to: usize| {
        c.pages == 0
            || ((from - c.storage) >> PAGE_SHIFT..=(to - 1 - c.storage) >> PAGE_SHIFT).all(|page| {
                let mut b = [0u8; 2];
                read(c.pages + 2 + page * 2, &mut b) && u16::from_le_bytes(b) & COMMITTED != 0
            })
    };
    for (i, look) in out[..n].iter_mut().enumerate() {
        let context = c.storage + i * c.stride;
        let (from, to) = (context + c.refs_at.min(c.kind_at), context + c.refs_at.max(c.kind_at) + 4);
        *look = if committed(from, to)
            && let Some(refs) = u32_at(context + c.refs_at)
            && let Some(kind) = u32_at(context + c.kind_at)
        {
            Look { refs, kind }
        } else {
            Look::default()
        };
    }
    n
}

/// Context `i`'s bytes in 64-byte rows (offset, bytes), the rows that are
/// all zero or could not be read left out: its job records, to see which job
/// a batch held far past a frame waits on (#2989). Pages the pool has
/// decommitted are not read.
fn context_rows(c: &Contexts, i: usize, read: Read) -> Vec<(usize, Vec<u8>)> {
    const ROW: usize = 64;
    let base = c.storage + i * c.stride;
    let committed = |at: usize| {
        c.pages == 0 || {
            let mut b = [0u8; 2];
            read(c.pages + 2 + ((at - c.storage) >> PAGE_SHIFT) * 2, &mut b) && u16::from_le_bytes(b) & COMMITTED != 0
        }
    };
    let mut rows = Vec::new();
    for off in (0..c.stride).step_by(ROW) {
        let len = ROW.min(c.stride - off);
        let at = base + off;
        if !committed(at) || !committed(at + len - 1) {
            continue;
        }
        let mut row = vec![0u8; len];
        if read(at, &mut row) && row.iter().any(|&b| b != 0) {
            rows.push((off, row));
        }
    }
    rows
}

fn rows_text(rows: &[(usize, Vec<u8>)]) -> String {
    rows.iter()
        .map(|(off, row)| format!("+{off:#06x}: {}", row.iter().map(|b| format!("{b:02x}")).collect::<String>()))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Reads title memory that may be gone: a fault is a failed read, not a
/// crash (`crate::safecopy::copy_known`).
fn read_title(at: usize, out: &mut [u8]) -> bool {
    crate::safecopy::copy_known(at as *const u8, out.as_mut_ptr(), out.len())
}

/// What the batches begun since the last line saw.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Figures {
    /// Batches begun.
    begun: u64,
    /// The most contexts in use as one began, counting its own.
    most: u32,
    /// The pool's capacity, as the title's pool says.
    capacity: u32,
    /// Batches that took the last free context.
    last_free: u64,
    /// Batches that found none free (the title breaks on them).
    none_free: u64,
    /// The most in use since the start.
    most_ever: u32,
}

struct Tally {
    begun: AtomicU64,
    most: AtomicU32,
    capacity: AtomicU32,
    last_free: AtomicU64,
    none_free: AtomicU64,
    most_ever: AtomicU32,
}

impl Tally {
    const fn new() -> Self {
        Self {
            begun: AtomicU64::new(0),
            most: AtomicU32::new(0),
            capacity: AtomicU32::new(0),
            last_free: AtomicU64::new(0),
            none_free: AtomicU64::new(0),
            most_ever: AtomicU32::new(0),
        }
    }

    /// A batch begins with `in_use` of the pool's `capacity` contexts
    /// taken by others. True if none is left for it.
    fn began(&self, in_use: u32, capacity: u32) -> bool {
        let with_it = in_use.saturating_add(1);
        self.capacity.store(capacity, Relaxed);
        self.begun.fetch_add(1, Relaxed);
        self.most.fetch_max(with_it, Relaxed);
        self.most_ever.fetch_max(with_it, Relaxed);
        if in_use >= capacity {
            self.none_free.fetch_add(1, Relaxed);
            true
        } else {
            if with_it == capacity {
                self.last_free.fetch_add(1, Relaxed);
            }
            false
        }
    }

    /// The figures since the last call, which start again from zero; none
    /// where no batch began.
    fn take(&self) -> Option<Figures> {
        let begun = self.begun.swap(0, Relaxed);
        let figures = Figures {
            begun,
            most: self.most.swap(0, Relaxed),
            capacity: self.capacity.load(Relaxed),
            last_free: self.last_free.swap(0, Relaxed),
            none_free: self.none_free.swap(0, Relaxed),
            most_ever: self.most_ever.load(Relaxed),
        };
        (begun != 0).then_some(figures)
    }
}

/// The longest hold since the last line. A hold is bounded, not timed:
/// it began at `first` (the start of the batch seen taking the context,
/// else the first batch start that saw it held) and ended between the last
/// batch start that saw it held and the first that saw it given back. So
/// `at_least` runs to the last look that saw it held, which a pause in
/// batch starts cannot lengthen, and `within` (for one given back) to the
/// look that saw it given back, which a pause can (#2989: a menu read as
/// 2.4 s holds).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Longest {
    at_least: u64,
    /// None: still held at the last look.
    within: Option<u64>,
    kind: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Hold {
    first: u64,
    last: u64,
    kind: u32,
}

/// The contexts seen held, the longest hold since the last line, and the
/// holds of contexts whose kind names no node (a context read between two
/// uses: its kind is then a leftover, not its batch's).
struct Holds {
    since: [Option<Hold>; MOST],
    longest: Option<Longest>,
    no_node: u64,
    /// The longest `within` of the holds given back since the last line.
    within_most: u64,
}

impl Holds {
    const fn new() -> Self {
        Self { since: [None; MOST], longest: None, no_node: 0, within_most: 0 }
    }

    fn keep(&mut self, l: Longest) {
        if node_of(l.kind).is_none() {
            self.no_node += 1;
            return;
        }
        if let Some(within) = l.within {
            self.within_most = self.within_most.max(within);
        }
        if self.longest.is_none_or(|x| l.at_least > x.at_least) {
            self.longest = Some(l);
        }
    }

    /// The contexts as a batch began at `now` (ns).
    fn look(&mut self, now: u64, looks: &[Look]) {
        for (i, look) in looks.iter().enumerate().take(MOST) {
            let held = look.refs != 0;
            match self.since[i] {
                Some(h) if held && h.kind == look.kind => self.since[i] = Some(Hold { last: now, ..h }),
                Some(h) => {
                    self.since[i] = None;
                    self.keep(Longest {
                        at_least: h.last.saturating_sub(h.first),
                        within: Some(now.saturating_sub(h.first)),
                        kind: h.kind,
                    });
                    if held {
                        self.since[i] = Some(Hold { first: now, last: now, kind: look.kind });
                    }
                }
                None if held => self.since[i] = Some(Hold { first: now, last: now, kind: look.kind }),
                None => {}
            }
        }
    }

    /// A batch of `kind` that began at `began` has taken its context (the
    /// contexts as it returned, at `now`): a context first seen held now, by
    /// that kind, was taken at `began`.
    fn acquired(&mut self, began: u64, now: u64, kind: u32, looks: &[Look]) {
        self.look(now, looks);
        for h in self.since.iter_mut().flatten() {
            if h.kind == kind && h.first == now {
                h.first = began;
            }
        }
    }

    /// Each context held at the last look: its index, kind and how long it
    /// has been held at least (ns).
    fn held(&self) -> Vec<(usize, u32, u64)> {
        self.since
            .iter()
            .enumerate()
            .filter_map(|(i, h)| h.map(|h| (i, h.kind, h.last.saturating_sub(h.first))))
            .collect()
    }

    /// The longest hold since the last call, with those still held, and the
    /// holds whose kind named no node. Starts again from the ones still held.
    fn take_longest(&mut self) -> (Option<Longest>, u64, u64) {
        for (_, kind, at_least) in self.held() {
            self.keep(Longest { at_least, within: None, kind });
        }
        (self.longest.take(), std::mem::take(&mut self.no_node), std::mem::take(&mut self.within_most))
    }
}

static TALLY: Tally = Tally::new();
static HOLDS: Mutex<Holds> = Mutex::new(Holds::new());
/// The last batch start (ns) and the longest gap between two since the last line.
static LAST_START: AtomicU64 = AtomicU64::new(0);
static GAP_MOST: AtomicU64 = AtomicU64::new(0);

/// A hold this long is far past a frame (holds in play are some 50 to 150
/// ms; the one before the breakpoint in #2989 was at least 1111 ms): the
/// first in a run has every thread's stack printed, to show where its jobs
/// wait.
const LONG_HOLD_NS: u64 = 500_000_000;
static LONG_HOLD_SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The context of `held` (index, kind, held at least) held longest past
/// [`LONG_HOLD_NS`], of a kind that names a node.
fn long_hold(held: &[(usize, u32, u64)]) -> Option<(usize, u32, u64)> {
    held.iter()
        .copied()
        .filter(|&(_, kind, ns)| ns >= LONG_HOLD_NS && node_of(kind).is_some())
        .max_by_key(|&(.., ns)| ns)
}

fn now_ns() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    // From 1: 0 is "no batch began yet" for [`LAST_START`].
    START.get_or_init(Instant::now).elapsed().as_nanos() as u64 + 1
}

fn ms(ns: u64) -> u64 {
    ns / 1_000_000
}

/// A batch of the title's job graph, of `kind`, begins: `in_use` of the
/// pool's `capacity` contexts were taken as it did; `contexts` says where
/// they lie (the first [`MOST`] are looked at; none where it is not known).
/// Said at once when none is left: the title's breakpoint follows unless a
/// context comes back first. Returns when it began, for [`acquired`].
pub fn began(in_use: u32, capacity: u32, kind: u32, contexts: Option<&Contexts>, graph: usize) -> u64 {
    let mut looks = [Look::default(); MOST];
    let seen = contexts.map_or(0, |c| look_at(c, capacity as usize, &mut looks, &read_title));
    let looks = &looks[..seen];
    let now = now_ns();
    let previous = LAST_START.swap(now, Relaxed);
    if previous != 0 {
        GAP_MOST.fetch_max(now.saturating_sub(previous), Relaxed);
    }
    let mut holds = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
    holds.look(now, looks);
    let long = if LONG_HOLD_SAID.load(Relaxed) { None } else { long_hold(&holds.held()) };
    if let Some((i, held_kind, ns)) = long
        && !LONG_HOLD_SAID.swap(true, Relaxed)
    {
        // Not under the lock: the dump suspends every other thread in turn.
        drop(holds);
        let named = kind_text(held_kind, contexts.and_then(|c| node_record(graph, c.nodes_at, held_kind, &read_title)));
        crate::stall::stacks_now(&format!(
            "frame batches: context {i} (batch kind {named}) held at least {} ms, far past a frame (said once a run, #2989)",
            ms(ns)
        ));
        if let Some(c) = contexts {
            let rows = context_rows(c, i, &read_title);
            tracing::warn!(
                "frame batches: context {i}'s bytes at {:#x}, {} of its 64-byte rows not zero (said once a run, #2989):\n{}",
                c.storage + i * c.stride,
                rows.len(),
                rows_text(&rows)
            );
        }
        holds = HOLDS.lock().unwrap_or_else(|e| e.into_inner());
    }
    if TALLY.began(in_use, capacity) {
        let held: Vec<String> = holds
            .held()
            .iter()
            .map(|&(i, kind, ns)| {
                let refs = looks.get(i).map_or(0, |l| l.refs);
                let named = kind_text(kind, contexts.and_then(|c| node_record(graph, c.nodes_at, kind, &read_title)));
                format!("context {i}: batch kind {named}, {refs} references open, held at least {} ms", ms(ns))
            })
            .collect();
        drop(holds);
        tracing::warn!(
            in_use,
            capacity,
            "frame batches: a batch of kind {} begins with every context of the title's pool in use ({}); \
             it waits up to {} s for one to come back, where the title would break (0x80000003 at title+0x8F67E7, #2989)",
            kind_text(kind, contexts.and_then(|c| node_record(graph, c.nodes_at, kind, &read_title))),
            held.join("; "),
            WAIT_MOST.as_secs()
        );
    }
    now
}

/// The batch of `kind` that [`began`] at `began` has taken its context and
/// returned: the context it took is timed from its start.
pub fn acquired(began: u64, capacity: u32, kind: u32, contexts: Option<&Contexts>) {
    let mut looks = [Look::default(); MOST];
    let seen = contexts.map_or(0, |c| look_at(c, capacity as usize, &mut looks, &read_title));
    let now = now_ns();
    HOLDS.lock().unwrap_or_else(|e| e.into_inner()).acquired(began, now, kind, &looks[..seen]);
}

/// How long a batch that finds every context taken waits for one to come
/// back before the title's taking function runs anyway, and breaks as it did.
/// The contexts held when the pool ran out in #2989 were some 230 ms old.
pub const WAIT_MOST: Duration = Duration::from_secs(5);

/// Batches that waited for a context since the last line, the longest wait
/// (ns), and the waits no context came back in.
static WAITS: AtomicU64 = AtomicU64::new(0);
static WAIT_LONGEST: AtomicU64 = AtomicU64::new(0);
static WAITS_IN_VAIN: AtomicU64 = AtomicU64::new(0);
/// Takes that found the pool empty in the title's own test (a context
/// taken by another thread between [`wait_for_free`] and the take) and were
/// sent back to test again ([`retried`]).
static RETRIES: AtomicU64 = AtomicU64::new(0);

/// Waits while `free` says no context is free, a millisecond at a time, for
/// at most `most`. Returns how long it waited and whether one came back.
pub fn wait_for_free(free: impl Fn() -> bool, most: Duration) -> (Duration, bool) {
    let start = Instant::now();
    loop {
        if free() {
            return (start.elapsed(), true);
        }
        let waited = start.elapsed();
        if waited >= most {
            return (waited, false);
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// A batch of `kind` found no context free and waited `waited` for one;
/// `came_back` whether one did.
pub fn waited(waited: Duration, came_back: bool, kind: u32) {
    let ns = waited.as_nanos() as u64;
    WAITS.fetch_add(1, Relaxed);
    WAIT_LONGEST.fetch_max(ns, Relaxed);
    if came_back {
        tracing::info!("frame batches: the batch of kind {kind:#x} had a context come back after {} ms; it goes on (#2989)", ms(ns));
    } else {
        WAITS_IN_VAIN.fetch_add(1, Relaxed);
        tracing::error!(
            "frame batches: the batch of kind {kind:#x} waited {} ms and no context came back; the title's take runs and \
             breaks (0x80000003 at title+0x8F67E7, #2989)",
            ms(ns)
        );
    }
}

/// A take found the pool empty in the title's own test and, `came_back`
/// whether a context came back within [`WAIT_MOST`] after `waited`, is
/// sent back to test again; one that did not breaks as it did.
pub fn retried(waited: Duration, came_back: bool, kind: u32) {
    let n = RETRIES.fetch_add(1, Relaxed);
    if !came_back {
        tracing::error!(
            "frame batches: a take (kind {kind:#x}) found the pool empty in the title's own test and no context came back \
             in {} ms; it breaks (0x80000003 at title+0x8F67E7, #2989)",
            waited.as_millis()
        );
    } else if n < 8 {
        tracing::info!(
            "frame batches: a take (kind {kind:#x}) lost the last free context to another thread; a context came back \
             after {} ms and the title's test runs again (#2989)",
            waited.as_millis()
        );
    }
}

/// Where the title's taking function breaks on an empty pool, and how to
/// send it back to its own test (`larp_game::hooks::FrameBatches`).
#[derive(Debug, Clone, Copy)]
pub struct EmptyTake {
    /// The pointer to the pool, and in the pool its free list's head.
    pub pool: usize,
    pub free_at: usize,
    pub free_index: u64,
    pub free_none: u64,
    /// The `int3`, the instruction to resume at, and `rsi` on the empty path.
    pub breaks: usize,
    pub retry: usize,
    pub empty_rsi: u64,
}

impl EmptyTake {
    /// Whether the pool's free list holds a context.
    fn free(&self) -> bool {
        // SAFETY: the pool's pointer lies in the image and the pool object
        // stays committed; the head is an aligned u64 the title changes with
        // `lock cmpxchg`.
        unsafe {
            let pool = (self.pool as *const usize).read_volatile();
            pool != 0
                && (*((pool + self.free_at) as *const AtomicU64)).load(std::sync::atomic::Ordering::Acquire) & self.free_index
                    != self.free_none
        }
    }

    /// Whether a breakpoint at `at` with these registers is the empty
    /// pool's: the head's index in `eax`, `rsi` still the empty path's.
    fn is_empty_take(&self, at: usize, rax: u64, rsi: u64) -> bool {
        // Wine and Windows may report an int3 at itself or just past it.
        (at == self.breaks || at == self.breaks + 1) && rax & self.free_index == self.free_none && rsi == self.empty_rsi
    }
}

static EMPTY_TAKE: OnceLock<EmptyTake> = OnceLock::new();

/// Catches the title's breakpoint on an empty pool (a take that lost the
/// last free context to another thread): waits for one to come back and
/// resumes the title at its own test, so its `lock cmpxchg` decides which
/// take gets it. Any other breakpoint, and one where none came back within
/// [`WAIT_MOST`], goes on as it did. Once.
pub fn catch_empty_takes(take: EmptyTake) {
    use windows_sys::Win32::Foundation::{EXCEPTION_BREAKPOINT, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_break(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched and the
        // context of the thread that raised it.
        let (r, context) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
        let Some(take) = EMPTY_TAKE.get() else { return EXCEPTION_CONTINUE_SEARCH };
        if r.ExceptionCode != EXCEPTION_BREAKPOINT as NTSTATUS
            || !take.is_empty_take(r.ExceptionAddress as usize, context.Rax, context.Rsi)
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let (waited, came_back) = wait_for_free(|| take.free(), WAIT_MOST);
        // The batch's kind is still in r8.
        retried(waited, came_back, context.R8 as u32);
        if !came_back {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        context.Rip = take.retry as u64;
        EXCEPTION_CONTINUE_EXECUTION
    }
    if EMPTY_TAKE.set(take).is_ok() {
        // SAFETY: the handler reads the record and the pool, and changes
        // the context only of the one breakpoint it knows.
        unsafe { AddVectoredExceptionHandler(1, Some(on_break)) };
    }
}

/// What the line says besides the batch counts.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct Extra {
    longest: Option<Longest>,
    no_node: u64,
    within_most: u64,
    gap_most: u64,
    lock_wait_most: u64,
    lock_waits_long: u64,
    waits: u64,
    wait_longest: u64,
    waits_in_vain: u64,
    retries: u64,
}

fn text(f: &Figures, x: &Extra) -> String {
    let held = x.longest.map_or_else(String::new, |l| {
        format!(
            "; the longest a context was held {} ms (batch kind {:#x}, {})",
            ms(l.at_least),
            l.kind,
            l.within.map_or_else(|| "still held".to_owned(), |w| format!("given back within {} ms", ms(w)))
        )
    });
    let within = if x.within_most == 0 {
        String::new()
    } else {
        format!("; the longest a context given back can have been held {} ms", ms(x.within_most))
    };
    let no_node = if x.no_node == 0 { String::new() } else { format!("; {} holds of contexts whose kind names no node", x.no_node) };
    let waits = if x.waits == 0 && x.retries == 0 {
        String::new()
    } else {
        format!(
            " ({} waited for one to come back, the longest {} ms; {} in vain; {} lost one to another thread and tested again)",
            x.waits,
            ms(x.wait_longest),
            x.waits_in_vain,
            x.retries
        )
    };
    format!(
        "frame batches: {} begun since the last line, the most contexts in use at once {} of {} ({} since the start); \
         {} took the last free one, {} found none free{waits}{held}{within}{no_node}; the longest gap between batch starts {} ms; \
         the pager lock's longest wait {} ms ({} of 1 ms or more)",
        f.begun,
        f.most,
        f.capacity,
        f.most_ever,
        f.last_free,
        f.none_free,
        ms(x.gap_most),
        ms(x.lock_wait_most),
        x.lock_waits_long
    )
}

/// The report's line, where a batch began since the last.
pub(crate) fn line() {
    if let Some(figures) = TALLY.take() {
        let (longest, no_node, within_most) = HOLDS.lock().unwrap_or_else(|e| e.into_inner()).take_longest();
        let (lock_wait_most, lock_waits_long) = crate::pager::lock_waits();
        let x = Extra {
            longest,
            no_node,
            within_most,
            gap_most: GAP_MOST.swap(0, Relaxed),
            lock_wait_most,
            lock_waits_long,
            waits: WAITS.swap(0, Relaxed),
            wait_longest: WAIT_LONGEST.swap(0, Relaxed),
            waits_in_vain: WAITS_IN_VAIN.swap(0, Relaxed),
            retries: RETRIES.swap(0, Relaxed),
        };
        tracing::info!("{}", text(&figures, &x));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    fn looks(held: &[(u32, u32)]) -> Vec<Look> {
        held.iter().map(|&(refs, kind)| Look { refs, kind }).collect()
    }

    fn empty_take() -> EmptyTake {
        EmptyTake {
            pool: 0,
            free_at: 0x20,
            free_index: 0x1_FFFF,
            free_none: 0x1_FFFE,
            breaks: 0x1_408F_67E7,
            retry: 0x1_408F_6607,
            empty_rsi: 0xFFFF_FFFF_0000_0000,
        }
    }

    #[test]
    fn only_the_empty_pools_breakpoint_is_caught() {
        let t = empty_take();
        let (at, tag, empty) = (0x1_408F_67E7, 0x513b_0000_0000, 0xFFFF_FFFF_0000_0000);
        assert!(t.is_empty_take(at, tag | 0x1_FFFE, empty), "c1-1/f2-5's registers");
        assert!(t.is_empty_take(at + 1, tag | 0x1_FFFE, empty), "reported just past the int3");
        assert!(!t.is_empty_take(at, tag | 0x0_0002, empty), "a head with a free context");
        assert!(!t.is_empty_take(at, tag | 0x1_FFFE, 0), "the no-storage jump: rsi 0, a context already taken");
        assert!(!t.is_empty_take(at + 2, tag | 0x1_FFFE, empty), "another breakpoint");
    }

    #[test]
    fn a_free_context_is_taken_without_a_wait() {
        let (waited, came_back) = wait_for_free(|| true, WAIT_MOST);
        assert!(came_back);
        assert!(waited < Duration::from_millis(50), "no sleep when one is free: {waited:?}");
    }

    #[test]
    fn a_batch_waits_until_a_context_comes_back() {
        let looks = std::cell::Cell::new(0);
        // Given back at the fourth look.
        let (waited, came_back) = wait_for_free(
            || {
                looks.set(looks.get() + 1);
                looks.get() >= 4
            },
            WAIT_MOST,
        );
        assert!(came_back);
        assert_eq!(looks.get(), 4);
        assert!(waited >= Duration::from_millis(3), "a millisecond between looks: {waited:?}");
    }

    #[test]
    fn a_wait_no_context_ends_lets_the_take_run_after_the_most() {
        let most = Duration::from_millis(20);
        let (waited, came_back) = wait_for_free(|| false, most);
        assert!(!came_back);
        assert!(waited >= most && waited < most + Duration::from_secs(1), "{waited:?}");
    }

    #[test]
    fn counts_the_most_in_use_and_the_last_free_context() {
        let t = Tally::new();
        assert!(!t.began(0, 3));
        assert!(!t.began(1, 3));
        assert!(!t.began(2, 3));
        assert_eq!(
            t.take(),
            Some(Figures { begun: 3, most: 3, capacity: 3, last_free: 1, none_free: 0, most_ever: 3 })
        );
    }

    #[test]
    fn a_batch_with_every_context_taken_is_none_free_not_last_free() {
        let t = Tally::new();
        assert!(t.began(3, 3));
        // The title's counter can pass its capacity by a racing take.
        assert!(t.began(4, 3));
        let f = t.take().expect("two batches began");
        assert_eq!((f.none_free, f.last_free, f.most), (2, 0, 5));
    }

    #[test]
    fn each_line_starts_again_but_the_most_since_the_start_stays() {
        let t = Tally::new();
        t.began(2, 3);
        t.take();
        assert_eq!(t.take(), None, "no batch began since the last line");
        t.began(0, 3);
        let f = t.take().expect("one batch began");
        assert_eq!((f.begun, f.most, f.most_ever, f.last_free), (1, 1, 3, 0));
    }

    #[test]
    fn a_pool_of_one_takes_its_last_context_every_time() {
        let t = Tally::new();
        t.began(0, 1);
        assert_eq!(t.take().map(|f| f.last_free), Some(1));
    }

    #[test]
    fn a_hold_runs_from_first_seen_held_and_is_bounded_by_the_looks_around_its_end() {
        let mut h = Holds::new();
        h.look(0, &looks(&[(0, 0), (0, 0), (0, 0)]));
        h.look(10 * MS, &looks(&[(3, 0x3e), (0, 0), (0, 0)]));
        h.look(40 * MS, &looks(&[(1, 0x3e), (2, 0x33), (0, 0)]));
        h.look(90 * MS, &looks(&[(0, 0x3e), (2, 0x33), (0, 0)]));
        assert_eq!(h.held(), vec![(1, 0x33, 50 * MS)]);
        // 0x3e was seen held from 10 to 40 ms and given back by 90 ms: at
        // least 30 ms, within 80; 0x33 held at least 50 ms so far, the longest.
        // The given-back 0x3e can have been held up to 80 ms: the line's upper figure.
        assert_eq!(h.take_longest(), (Some(Longest { at_least: 50 * MS, within: None, kind: 0x33 }), 0, 80 * MS));
    }

    /// #2989 (hederbrian): batch starts paused 2.4 s (a menu) while a context
    /// was given back. The pause widens only `within`; the dump is not due.
    #[test]
    fn a_pause_in_batch_starts_does_not_lengthen_a_hold() {
        let mut h = Holds::new();
        h.look(0, &looks(&[(2, 0x2002c)]));
        h.look(40 * MS, &looks(&[(1, 0x2002c)]));
        // No batch for 2.4 s; the next sees it given back.
        h.look(2_440 * MS, &looks(&[(0, 0x2002c)]));
        assert_eq!(h.take_longest(), (Some(Longest { at_least: 40 * MS, within: Some(2_440 * MS), kind: 0x2002c }), 0, 2_440 * MS));
        assert_eq!(long_hold(&h.held()), None);
    }

    #[test]
    fn a_context_taken_by_the_batch_seen_taking_it_is_timed_from_that_batch() {
        let mut h = Holds::new();
        h.look(0, &looks(&[(0, 0), (0, 0)]));
        // A batch of 0x30006 began at 5 ms and returned at 9 ms with context 1 held.
        h.acquired(5 * MS, 9 * MS, 0x30006, &looks(&[(0, 0), (1, 0x30006)]));
        h.look(60 * MS, &looks(&[(0, 0), (1, 0x30006)]));
        assert_eq!(h.held(), vec![(1, 0x30006, 55 * MS)]);
        // One another kind holds is left as first seen.
        h.acquired(70 * MS, 71 * MS, 0x10, &looks(&[(1, 0x2002c), (1, 0x30006)]));
        assert_eq!(h.held(), vec![(0, 0x2002c, 0), (1, 0x30006, 66 * MS)]);
    }

    #[test]
    fn a_context_never_given_back_keeps_ageing_across_lines() {
        let mut h = Holds::new();
        h.look(0, &looks(&[(1, 0x10)]));
        h.look(5_000 * MS, &looks(&[(1, 0x10)]));
        assert_eq!(h.take_longest().0, Some(Longest { at_least: 5_000 * MS, within: None, kind: 0x10 }));
        h.look(10_000 * MS, &looks(&[(1, 0x10)]));
        assert_eq!(h.take_longest().0, Some(Longest { at_least: 10_000 * MS, within: None, kind: 0x10 }));
    }

    #[test]
    fn another_kind_on_a_context_is_a_new_hold() {
        let mut h = Holds::new();
        h.look(0, &looks(&[(2, 0x3e)]));
        h.look(10 * MS, &looks(&[(2, 0x3e)]));
        // Given back and taken by another batch between two looks.
        h.look(30 * MS, &looks(&[(1, 0x33)]));
        assert_eq!(h.held(), vec![(0, 0x33, 0)]);
        assert_eq!(h.take_longest().0, Some(Longest { at_least: 10 * MS, within: Some(30 * MS), kind: 0x3e }));
    }

    /// #2989: kinds with a negative group are leftovers of a context read
    /// between uses: counted apart, never the longest, never a dump.
    #[test]
    fn a_hold_whose_kind_names_no_node_is_counted_apart() {
        let mut h = Holds::new();
        h.look(0, &looks(&[(1, 0x6ffff251), (1, 0x3e)]));
        h.look(900 * MS, &looks(&[(1, 0x6ffff251), (1, 0x3e)]));
        assert_eq!(long_hold(&h.held()), Some((1, 0x3e, 900 * MS)));
        assert_eq!(h.take_longest(), (Some(Longest { at_least: 900 * MS, within: None, kind: 0x3e }), 1, 0));
    }

    #[test]
    fn a_line_with_no_hold_seen_has_no_longest() {
        let mut h = Holds::new();
        h.look(0, &looks(&[(0, 0), (0, 0), (0, 0)]));
        assert_eq!(h.take_longest(), (None, 0, 0));
    }

    #[test]
    fn contexts_past_the_followed_ones_are_left_alone() {
        let mut h = Holds::new();
        let many: Vec<Look> = (0..MOST as u32 + 4).map(|i| Look { refs: 1, kind: i }).collect();
        h.look(0, &many);
        assert_eq!(h.held().len(), MOST);
    }

    /// A pool in our own memory: `n` contexts of 0x9660 bytes with refs at
    /// +0x964C and kind at +0x961A, and the page counts `pages`.
    fn fake_pool(n: usize, held: &[(usize, u32, u32)]) -> Vec<u8> {
        let mut storage = vec![0u8; n * 0x9660];
        for &(i, refs, kind) in held {
            let c = i * 0x9660;
            storage[c + 0x964C..c + 0x9650].copy_from_slice(&refs.to_le_bytes());
            storage[c + 0x961A..c + 0x961E].copy_from_slice(&kind.to_le_bytes());
        }
        storage
    }

    fn read_ours(at: usize, out: &mut [u8]) -> bool {
        // SAFETY: the tests pass addresses inside their own live buffers.
        unsafe { std::ptr::copy_nonoverlapping(at as *const u8, out.as_mut_ptr(), out.len()) };
        true
    }

    #[test]
    fn contexts_on_committed_pages_are_read() {
        let storage = fake_pool(3, &[(0, 4, 0x3e), (2, 1, 0x0001_0033)]);
        let c = Contexts { storage: storage.as_ptr() as usize, stride: 0x9660, pages: 0, refs_at: 0x964C, kind_at: 0x961A, nodes_at: 0x1098 };
        let mut out = [Look::default(); MOST];
        assert_eq!(look_at(&c, 3, &mut out, &read_ours), 3);
        assert_eq!(&out[..3], &[Look { refs: 4, kind: 0x3e }, Look::default(), Look { refs: 1, kind: 0x0001_0033 }]);
    }

    #[test]
    fn a_context_on_a_decommitted_page_is_not_read() {
        let storage = fake_pool(3, &[(0, 4, 0x3e), (1, 2, 0x33), (2, 1, 0x10)]);
        // Context 0's fields (+0x961A..+0x9650) lie on page 0, contexts 1's and
        // 2's (0x12C7A.., 0x1C2DA..) on page 1. Page 0 is decommitted, page 1
        // committed with two users. Counts from +2: [lock, page 0, page 1, ...].
        let pages: Vec<u16> = vec![0, 0x000, 0x102, 0, 0];
        let c = Contexts {
            storage: storage.as_ptr() as usize,
            stride: 0x9660,
            pages: pages.as_ptr() as usize,
            refs_at: 0x964C,
            kind_at: 0x961A,
            nodes_at: 0x1098,
        };
        let asked = std::cell::RefCell::new(Vec::new());
        let read = |at: usize, out: &mut [u8]| {
            asked.borrow_mut().push(at);
            read_ours(at, out)
        };
        let mut out = [Look::default(); MOST];
        look_at(&c, 3, &mut out, &read);
        assert_eq!(&out[..3], &[Look::default(), Look { refs: 2, kind: 0x33 }, Look { refs: 1, kind: 0x10 }]);
        let context0 = storage.as_ptr() as usize;
        assert!(
            !asked.borrow().iter().any(|&at| (context0..context0 + 0x9660).contains(&at)),
            "nothing of a context on a decommitted page is read"
        );
    }

    /// The crash this guards against (#2989 test build, larp.exe+0x9b410):
    /// a free context's storage reserved, never committed. Its read fails.
    #[test]
    fn a_context_on_reserved_memory_reads_as_none_instead_of_faulting() {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree};
        // SAFETY: a reservation of our own, released below.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 0x20000, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(at, 0);
        let c = Contexts { storage: at, stride: 0x9660, pages: 0, refs_at: 0x964C, kind_at: 0x961A, nodes_at: 0x1098 };
        let mut out = [Look { refs: 9, kind: 9 }; MOST];
        assert_eq!(look_at(&c, 1, &mut out, &read_title), 1);
        assert_eq!(out[0], Look::default());
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn a_context_dump_leaves_out_zero_rows_and_decommitted_pages() {
        let mut storage = fake_pool(2, &[(1, 3, 0x2004b)]);
        storage[0x9660 + 0x40] = 0x7f;
        let pages: Vec<u16> = vec![0, 0x000, 0x101, 0, 0];
        let c = Contexts {
            storage: storage.as_ptr() as usize,
            stride: 0x9660,
            pages: pages.as_ptr() as usize,
            refs_at: 0x964C,
            kind_at: 0x961A,
            nodes_at: 0x1098,
        };
        // Context 1 starts on page 0 (decommitted here) and runs into page 1.
        let rows = context_rows(&c, 1, &read_ours);
        let offs: Vec<usize> = rows.iter().map(|r| r.0).collect();
        assert!(!offs.contains(&0x40), "a row on a decommitted page is not read");
        assert!(offs.contains(&0x9600) && offs.contains(&0x9640), "the kind's and the references' rows are");
        assert!(rows.iter().all(|(_, r)| r.iter().any(|&b| b != 0)), "no row of zeros");
        assert!(rows_text(&rows[..1]).starts_with("+0x9600: "));
        let c = Contexts { pages: 0, ..c };
        assert!(context_rows(&c, 1, &read_ours).iter().any(|r| r.0 == 0x40), "with no page counts every row is read");
    }

    #[test]
    fn a_failed_read_is_no_references() {
        let storage = fake_pool(1, &[(0, 4, 0x3e)]);
        let c = Contexts { storage: storage.as_ptr() as usize, stride: 0x9660, pages: 0, refs_at: 0x964C, kind_at: 0x961A, nodes_at: 0x1098 };
        let mut out = [Look { refs: 9, kind: 9 }; MOST];
        look_at(&c, 1, &mut out, &|_, _| false);
        assert_eq!(out[0], Look::default());
    }

    #[test]
    fn only_a_hold_far_past_a_frame_is_long_and_the_oldest_is_named() {
        assert_eq!(long_hold(&[(0, 0x3e, 92 * MS), (1, 0x33, 499 * MS)]), None);
        assert_eq!(
            long_hold(&[(0, 0x3e, 600 * MS), (1, 0x2002c, 1111 * MS), (2, 0x10, 40 * MS)]),
            Some((1, 0x2002c, 1111 * MS))
        );
    }

    #[test]
    fn a_kind_is_a_group_and_a_node_and_its_top_byte_is_not_read() {
        assert_eq!(node_of(0x0002_002c), Some((2, 0x2c)));
        assert_eq!(node_of(0x6f02_002c), Some((2, 0x2c)), "the top byte is not part of the handle");
        assert_eq!(node_of(0x0000_003e), Some((0, 0x3e)));
        assert_eq!(node_of(0x00ff_0001), None, "a negative group names no node");
        assert_eq!(node_of(0x0002_f0bf), None, "a negative index names no node");
        assert_eq!(node_of(0xff72_4214), None, "group 0x72: past the groups a kind names (#2989, round 5)");
        assert_eq!(node_of(0x000f_0001), Some((15, 1)), "the last group taken");
        assert_eq!(node_of(0), None, "an unwritten kind names no node");
    }

    #[test]
    fn a_node_record_is_found_through_its_group() {
        // A graph whose node table at +0x1098 has group 2's nodes at `nodes`.
        let mut nodes = vec![0u8; 0x2d * NODE];
        nodes[0x2c * NODE..0x2d * NODE].copy_from_slice(&[0xab; NODE]);
        let mut table = [0u8; 3 * GROUP];
        table[2 * GROUP + GROUP_NODES_AT..2 * GROUP + GROUP_NODES_AT + 8]
            .copy_from_slice(&(nodes.as_ptr() as usize).to_le_bytes());
        let mut graph = vec![0u8; 0x10a0];
        graph[0x1098..0x10a0].copy_from_slice(&(table.as_ptr() as usize).to_le_bytes());
        let g = graph.as_ptr() as usize;
        assert_eq!(node_record(g, 0x1098, 0x2002c, &read_ours), Some([0xab; NODE]));
        assert_eq!(node_record(g, 0x1098, 0x1002c, &read_ours), None, "group 1 has no nodes here");
        assert_eq!(node_record(g, 0x1098, 0x2002c, &|_, _| false), None, "a failed read names nothing");
        assert_eq!(
            kind_text(0x2002c, Some([0x01; NODE])),
            format!("0x2002c [group 2 node 0x2c, record {}]", "01".repeat(NODE))
        );
        assert_eq!(kind_text(0x6ffff0bf, None), "0x6ffff0bf");
    }

    #[test]
    fn the_line_says_the_waits_for_a_context() {
        let f = Figures { begun: 200, most: 4, capacity: 3, last_free: 3, none_free: 2, most_ever: 4 };
        let x = Extra { waits: 2, wait_longest: 37 * MS, waits_in_vain: 0, retries: 1, ..Extra::default() };
        assert_eq!(
            text(&f, &x),
            "frame batches: 200 begun since the last line, the most contexts in use at once 4 of 3 (4 since the start); \
             3 took the last free one, 2 found none free (2 waited for one to come back, the longest 37 ms; 0 in vain; \
             1 lost one to another thread and tested again); \
             the longest gap between batch starts 0 ms; the pager lock's longest wait 0 ms (0 of 1 ms or more)"
        );
    }

    #[test]
    fn the_line_names_every_figure() {
        let f = Figures { begun: 812, most: 3, capacity: 3, last_free: 41, none_free: 0, most_ever: 3 };
        let x = Extra {
            longest: Some(Longest { at_least: 412 * MS, within: None, kind: 0x3e }),
            no_node: 2,
            within_most: 96 * MS,
            gap_most: 31 * MS,
            lock_wait_most: 3 * MS,
            lock_waits_long: 5,
            ..Extra::default()
        };
        assert_eq!(
            text(&f, &x),
            "frame batches: 812 begun since the last line, the most contexts in use at once 3 of 3 (3 since the start); \
             41 took the last free one, 0 found none free; the longest a context was held 412 ms (batch kind 0x3e, still held); \
             the longest a context given back can have been held 96 ms; \
             2 holds of contexts whose kind names no node; the longest gap between batch starts 31 ms; \
             the pager lock's longest wait 3 ms (5 of 1 ms or more)"
        );
        let x = Extra { longest: Some(Longest { at_least: 40 * MS, within: Some(2_440 * MS), kind: 0x2002c }), ..Extra::default() };
        assert_eq!(
            text(&f, &x),
            "frame batches: 812 begun since the last line, the most contexts in use at once 3 of 3 (3 since the start); \
             41 took the last free one, 0 found none free; the longest a context was held 40 ms (batch kind 0x2002c, \
             given back within 2440 ms); the longest gap between batch starts 0 ms; the pager lock's longest wait 0 ms (0 of 1 ms or more)"
        );
    }
}
