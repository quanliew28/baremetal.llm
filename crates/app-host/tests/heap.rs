//! A hundred replacements leave no more on the heap than a few did. Alone in
//! its file: the count is of the whole process.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use app_host::manager::Manager;
use app_host::model::Origin;
use common::*;
use persist::RamStore;

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);

// SAFETY: passes every request on to the system allocator unchanged and only
// counts the sizes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size(), Ordering::Relaxed);
        // SAFETY: the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: the pointer came from `System` with this layout.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn replacements_do_not_grow_the_heap() {
    let mut files = RamStore::new(32 << 20);
    let mut m = Manager::start(&mut files, config()).unwrap();
    let id = install(&mut m, &counter(1, ""));
    m.open(&id).unwrap();
    let mut clock = Clock::default();
    clock.settle(&mut m);
    let mut after_twenty = 0;
    for n in 0..100u32 {
        m.update(&id, &counter(1, ""), Origin::Model, "", ALL)
            .unwrap();
        clock.settle(&mut m);
        clock.tap(&mut m, "Add");
        if n == 19 {
            after_twenty = LIVE.load(Ordering::Relaxed);
        }
    }
    assert_eq!(count(&m, &id), 100);
    let now = LIVE.load(Ordering::Relaxed);
    // Version numbers and counts gain digits; nothing else may pile up.
    assert!(now <= after_twenty + 4096, "{after_twenty} -> {now}");
}
