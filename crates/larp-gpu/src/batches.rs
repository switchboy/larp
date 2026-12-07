//! The title's frame batch contexts (#2989), counted.
//!
//! Every parallel batch of the title's job graph takes a context from a
//! fixed pool (`larp_game::hooks::FrameBatches`; three on the Series S
//! profile) and the context goes back when the last job of the batch lets
//! it go. A batch that finds none free breaks the title (`int3`, exception
//! 0x80000003 at title+0x8F67E7). On the console the graph never has that
//! many batches open; here it can, and this says how close each stretch of
//! play came: how many contexts were in use as each batch began.
//!
//! `apps/larp` calls [`began`] from its hook of the taking function, before
//! the function runs; the frame line's report calls [`line`]. The counts
//! are the title's own `lock inc`/`lock dec` counter read once per batch, so
//! two batches beginning at the same moment may each see the other's
//! context or not: the most is a floor by one at worst.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};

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

static TALLY: Tally = Tally::new();

/// A batch of the title's job graph begins: `in_use` of the pool's
/// `capacity` contexts were taken as it did. Said at once when none is
/// left: the title's breakpoint follows unless a context comes back first.
pub fn began(in_use: u32, capacity: u32) {
    if TALLY.began(in_use, capacity) {
        tracing::warn!(
            in_use,
            capacity,
            "frame batches: a batch begins with every context of the title's pool in use; the title breaks \
             (0x80000003 at title+0x8F67E7) unless one comes back first (#2989)"
        );
    }
}

fn text(f: &Figures) -> String {
    format!(
        "frame batches: {} begun since the last line, the most contexts in use at once {} of {} ({} since the start); \
         {} took the last free one, {} found none free",
        f.begun, f.most, f.capacity, f.most_ever, f.last_free, f.none_free
    )
}

/// The report's line, where a batch began since the last.
pub(crate) fn line() {
    if let Some(figures) = TALLY.take() {
        tracing::info!("{}", text(&figures));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn the_line_names_every_figure() {
        let f = Figures { begun: 812, most: 3, capacity: 3, last_free: 41, none_free: 0, most_ever: 3 };
        assert_eq!(
            text(&f),
            "frame batches: 812 begun since the last line, the most contexts in use at once 3 of 3 (3 since the start); \
             41 took the last free one, 0 found none free"
        );
    }
}
