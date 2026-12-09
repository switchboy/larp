//! The title's take of a frame batch context, kept from breaking on an empty
//! pool (issue #2989).
//!
//! Each parallel batch of the title's job graph takes a context from a fixed
//! pool (three on the Series S profile). The take pops the pool's lock-free
//! free list and, when the list reads empty, jumps to an `int3`
//! (`0x80000003`, fatal without a debugger): the console's timing never gets
//! there. Under Proton it does. The pool is at capacity most seconds of play,
//! and a batch begun in a hitch finds it empty while the contexts held come
//! back within a few milliseconds.
//!
//! The handler here catches that one breakpoint: the take's own test reached
//! it (its address, the free list's empty index in `eax`, and `rsi` as the
//! take sets it before that test), not the take's other jump to the same
//! `int3`. It waits for a context to come back, 1 ms at a time for at most
//! [`WAIT_MOST`], and resumes the take at its test, which reloads the pool and
//! its head. The title's `lock cmpxchg` then decides which take gets the
//! context, so two takes waiting at once cannot both have it. When no context
//! comes back within [`WAIT_MOST`], the breakpoint goes on as it did.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{EXCEPTION_BREAKPOINT, NTSTATUS};
use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
    EXCEPTION_POINTERS,
};

/// How long a take that found the pool empty waits for a context. In play
/// one comes back within a few milliseconds (#2989); a context not back by
/// then is not coming, and the breakpoint goes on.
pub const WAIT_MOST: Duration = Duration::from_secs(5);

/// Where the take breaks and how to send it back, as addresses in the
/// mapped image (`larp_game::hooks::FrameBatchTake`).
#[derive(Debug, Clone, Copy)]
pub struct EmptyTake {
    /// The pointer to the pool, and in the pool its free list's head.
    pub pool: usize,
    pub free_head: usize,
    pub free_index: u64,
    pub free_none: u64,
    /// The `int3`, the take's test to resume at, and `rsi` on the way from
    /// that test.
    pub breaks: usize,
    pub retest: usize,
    pub empty_rsi: u64,
}

impl EmptyTake {
    /// Whether a breakpoint at `at` with these registers is the empty
    /// pool's: the head's index in `eax`, `rsi` still the test's.
    fn is_empty_take(&self, at: usize, rax: u64, rsi: u64) -> bool {
        // Reported at the int3 or just past it.
        (at == self.breaks || at == self.breaks + 1)
            && rax & self.free_index == self.free_none
            && rsi == self.empty_rsi
    }

    /// Whether the pool's free list holds a context.
    ///
    /// # Safety
    /// `pool` is a readable pointer to the pool, or to 0, and a non-null
    /// pool is readable at `free_head` (an aligned u64).
    unsafe fn free(&self) -> bool {
        // SAFETY: as the contract; the title changes the head with `lock
        // cmpxchg`, so it is read as an atomic.
        unsafe {
            let pool = (self.pool as *const usize).read_volatile();
            pool != 0
                && (*((pool + self.free_head) as *const AtomicU64)).load(Ordering::Acquire)
                    & self.free_index
                    != self.free_none
        }
    }
}

/// Waits while `free` says no context is free, 1 ms at a time, for at most
/// `most`. Returns how long it waited and whether one came back.
fn wait_for_free(free: impl Fn() -> bool, most: Duration) -> (Duration, bool) {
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

static TAKE: OnceLock<EmptyTake> = OnceLock::new();
/// Takes sent back so far, and the longest wait (µs).
static CAUGHT: AtomicU64 = AtomicU64::new(0);
static LONGEST_US: AtomicU64 = AtomicU64::new(0);

/// Whether the `n`th take caught (from 1) is logged: the first few, then
/// one in a hundred.
fn said(n: u64) -> bool {
    n <= 8 || n.is_multiple_of(100)
}

unsafe extern "system" fn on_break(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: the system passes the exception being dispatched and the
    // context of the thread that raised it.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &mut *(*info).ContextRecord) };
    let Some(take) = TAKE.get() else {
        return EXCEPTION_CONTINUE_SEARCH;
    };
    if record.ExceptionCode != EXCEPTION_BREAKPOINT as NTSTATUS
        || !take.is_empty_take(record.ExceptionAddress as usize, context.Rax, context.Rsi)
    {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // TEST BUILD ONLY (#2989, the log-only arm): record the failed take and let
    // the title break as it does without the fix. No wait, no retry.
    {
        // SAFETY: as `free`: the pool's pointer is in the image, the pool stays committed.
        let (pool, head, in_use) = unsafe {
            let pool = (take.pool as *const usize).read_volatile();
            let head = if pool == 0 { 0 } else { (*((pool + take.free_head) as *const AtomicU64)).load(Ordering::Acquire) };
            let in_use = if pool == 0 { 0 } else { ((pool + 0x10) as *const u32).read_volatile() };
            (pool, head, in_use)
        };
        let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        tracing::error!(
            "frame batch pool (log-only test build): a take found it empty: thread {thread}, kind {:#x}, head {head:#018x} \
             (tag {:#x}), in use {in_use}, pool {pool:#x}; the title breaks (#2989)",
            context.R8 as u32,
            head >> 32
        );
        return EXCEPTION_CONTINUE_SEARCH;
    }
    #[allow(unreachable_code)]
    // SAFETY: the pool's pointer is in the image and the pool object stays
    // committed (`install`'s contract).
    let (waited, came_back) = wait_for_free(|| unsafe { take.free() }, WAIT_MOST);
    // The batch's kind is still in r8 (the take's third argument).
    let kind = context.R8 as u32;
    if !came_back {
        tracing::error!(
            "frame batch pool: a take (kind {kind:#x}) found it empty and no context came back in {} ms; \
             the title breaks (#2989)",
            waited.as_millis()
        );
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let us = waited.as_micros() as u64;
    let longest = LONGEST_US.fetch_max(us, Ordering::Relaxed).max(us);
    let n = CAUGHT.fetch_add(1, Ordering::Relaxed) + 1;
    if said(n) {
        tracing::info!(
            "frame batch pool: a take (kind {kind:#x}) found it empty; a context came back after {} ms and the take \
             goes on, where the title would break (#2989; {n} so far, the longest wait {} ms)",
            waited.as_millis(),
            longest / 1000
        );
    }
    context.Rip = take.retest as u64;
    EXCEPTION_CONTINUE_EXECUTION
}

/// Puts the handler in, once; false when it already was.
///
/// # Safety
/// `take` is for the mapped image: `pool` its pointer to the pool, which
/// once made stays committed, `breaks` the take's `int3` and `retest` its
/// test of the head, from which to the `int3` only `rcx` and `rax` change.
pub unsafe fn install(take: EmptyTake) -> bool {
    if TAKE.set(take).is_err() {
        return false;
    }
    // Ahead of the crash report's handler, which reports this breakpoint
    // as a first-chance exception.
    // SAFETY: the handler reads the record and the pool, and changes the
    // context only of the one breakpoint it knows.
    unsafe { AddVectoredExceptionHandler(1, Some(on_break)) };
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    const AT: usize = 0x1_408F_67E7;
    const EMPTY_RSI: u64 = 0xFFFF_FFFF_0000_0000;

    fn take(pool: usize) -> EmptyTake {
        EmptyTake {
            pool,
            free_head: 0x20,
            free_index: 0x1_FFFF,
            free_none: 0x1_FFFE,
            breaks: AT,
            retest: 0x1_408F_6607,
            empty_rsi: EMPTY_RSI,
        }
    }

    #[test]
    fn only_the_empty_pools_breakpoint_is_caught() {
        let t = take(0);
        // The registers of the breakpoint in #2989's runs: an ABA tag above
        // the empty index.
        let rax = 0x513B_0000_0000 | 0x1_FFFE;
        assert!(t.is_empty_take(AT, rax, EMPTY_RSI));
        assert!(
            t.is_empty_take(AT + 1, rax, EMPTY_RSI),
            "reported just past the int3"
        );
        assert!(
            !t.is_empty_take(AT, 0x513B_0000_0002, EMPTY_RSI),
            "a head with a free context"
        );
        assert!(
            !t.is_empty_take(AT, rax, 0),
            "the no-storage jump: a context was already taken"
        );
        assert!(!t.is_empty_take(AT + 2, rax, EMPTY_RSI), "another int3");
        assert!(
            !t.is_empty_take(0x1_4000_1000, rax, EMPTY_RSI),
            "a breakpoint elsewhere"
        );
    }

    #[test]
    fn the_free_list_is_read_as_the_title_keeps_it() {
        // A pool object with its head at +0x20, and the image's pointer to it.
        let mut pool = [0u64; 8];
        let pointer = pool.as_mut_ptr() as usize;
        let t = take(std::ptr::addr_of!(pointer) as usize);
        let head = |value: u64| unsafe { (pointer as *mut u64).add(4).write_volatile(value) };
        head(0x7_0000_0000 | 0x1_FFFE);
        assert!(!unsafe { t.free() }, "empty, whatever the tag");
        head(0x7_0000_0000 | 0x2);
        assert!(unsafe { t.free() }, "context 2 free");
        let none = 0usize;
        assert!(
            !unsafe { take(std::ptr::addr_of!(none) as usize).free() },
            "no pool made yet"
        );
    }

    #[test]
    fn a_free_context_is_taken_without_a_wait() {
        let (waited, came_back) = wait_for_free(|| true, WAIT_MOST);
        assert!(came_back);
        assert!(waited < Duration::from_millis(50), "{waited:?}");
    }

    #[test]
    fn a_take_waits_until_a_context_comes_back() {
        let looks = std::cell::Cell::new(0);
        let (waited, came_back) = wait_for_free(
            || {
                looks.set(looks.get() + 1);
                looks.get() >= 4
            },
            WAIT_MOST,
        );
        assert!(came_back);
        assert_eq!(looks.get(), 4, "back at the fourth look");
        assert!(
            waited >= Duration::from_millis(3),
            "a millisecond between looks: {waited:?}"
        );
    }

    #[test]
    fn a_take_no_context_comes_back_for_breaks_after_the_most() {
        let most = Duration::from_millis(20);
        let (waited, came_back) = wait_for_free(|| false, most);
        assert!(!came_back);
        assert!(
            waited >= most && waited < most + Duration::from_secs(1),
            "{waited:?}"
        );
    }

    #[test]
    fn the_first_takes_are_logged_then_one_in_a_hundred() {
        let logged: Vec<u64> = (1..=300).filter(|&n| said(n)).collect();
        assert_eq!(logged, [1, 2, 3, 4, 5, 6, 7, 8, 100, 200, 300]);
    }
}
