//! TEST BUILD ONLY (#2568): counts inserts into the title's 300-entry ring of an object that is still in it, and removes
//! of an object that has been removed already. `LARPTEST_RING=skip` also leaves such an insert out. Not for a PR.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

static INSERT: AtomicUsize = AtomicUsize::new(0);
static REMOVE: AtomicUsize = AtomicUsize::new(0);
static INSERTS: AtomicU64 = AtomicU64::new(0);
static AGAIN: AtomicU64 = AtomicU64::new(0);
static REMOVES: AtomicU64 = AtomicU64::new(0);
static GONE: AtomicU64 = AtomicU64::new(0);

fn skip() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("LARPTEST_RING").is_some_and(|v| v == "skip"))
}

fn said(n: u64) -> bool {
    n <= 20 || n.is_multiple_of(100)
}

/// The object's vtable (the image's address), id and state.
unsafe fn of(obj: *const u8) -> (usize, u32, u32) {
    // SAFETY: a ring object, as the title's own code reads it.
    unsafe {
        (
            obj.cast::<usize>().read_volatile(),
            obj.add(8).cast::<u32>().read_volatile(),
            obj.add(12).cast::<u32>().read_volatile(),
        )
    }
}

unsafe extern "system" fn insert(mgr: *mut u8, obj: *mut u8) -> u32 {
    let total = INSERTS.fetch_add(1, Relaxed) + 1;
    // SAFETY: the title's manager and object; the handle table has 300 entries at +0x730.
    unsafe {
        let (vtable, id, state) = of(obj);
        let low = (id & 0xffff) as usize;
        if low < 300 && mgr.add(0x730 + low * 8).cast::<usize>().read_volatile() == obj as usize {
            let n = AGAIN.fetch_add(1, Relaxed) + 1;
            if said(n) {
                tracing::warn!(
                    "ringtest: INSERT AGAIN of an object still in the ring: id {id:#x} state {state} vtable {vtable:#x} \
                     object {obj:p} ({n} of {total} inserts){}",
                    if skip() { ", left out" } else { "" }
                );
            }
            if skip() {
                return id;
            }
        }
        if total.is_multiple_of(1000) {
            tracing::info!(
                "ringtest: {total} inserts, {} again; {} removes, {} of one gone already",
                AGAIN.load(Relaxed),
                REMOVES.load(Relaxed),
                GONE.load(Relaxed)
            );
        }
        let original: unsafe extern "system" fn(*mut u8, *mut u8) -> u32 = std::mem::transmute(INSERT.load(Relaxed));
        original(mgr, obj)
    }
}

unsafe extern "system" fn remove(mgr: *mut u8, obj: *mut u8, index: u32) {
    let total = REMOVES.fetch_add(1, Relaxed) + 1;
    // SAFETY: as for `insert`.
    unsafe {
        let (vtable, id, state) = of(obj);
        if id == u32::MAX {
            let n = GONE.fetch_add(1, Relaxed) + 1;
            if said(n) {
                tracing::warn!(
                    "ringtest: REMOVE of an object removed already: state {state} vtable {vtable:#x} object {obj:p} \
                     index {index} ({n} of {total} removes)"
                );
            }
        }
        let original: unsafe extern "system" fn(*mut u8, *mut u8, u32) = std::mem::transmute(REMOVE.load(Relaxed));
        original(mgr, obj, index);
    }
}

pub fn install(blake3_hex: &str, base: usize) {
    if !blake3_hex.starts_with("b99f876b74d4a77f") {
        return;
    }
    // SAFETY: the starts of two functions of this exact build (the detour checks the bytes), before the title runs.
    let done = unsafe {
        [
            larp_loader::detour(
                base + 0x53346f0,
                &[0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20],
                &[],
                insert as *const () as usize,
                &INSERT,
            ),
            larp_loader::detour(
                base + 0x4f678f0,
                &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28],
                &[],
                remove as *const () as usize,
                &REMOVE,
            ),
        ]
    };
    tracing::info!("ringtest: insert {:?}, remove {:?}, skip {}", done[0], done[1], skip());
}
