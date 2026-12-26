//! Changing the link over and over leaves nothing behind. Alone in its file: it
//! counts every byte that is allocated.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use common::router::{Lan, ECHO, FAR, SILENT};
use web_chat::State;

static LIVE: AtomicUsize = AtomicUsize::new(0);

struct Counting;

// SAFETY: every call goes to the system's allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LIVE.fetch_add(layout.size(), Ordering::Relaxed);
        // SAFETY: the caller's promise.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: the caller's promise.
        unsafe { System.dealloc(at, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Up, with connections, lookups and names in use, and down again.
fn change(lan: &mut Lan) {
    lan.net().set_link(true);
    lan.until(|l| l.net().status() == State::Routed);
    let open = lan.connect(FAR, ECHO);
    let opening = lan.net().connect(FAR, SILENT).unwrap();
    lan.resolve("a.test").unwrap();
    let _ = lan.net().resolve("silent.test");
    lan.step();
    lan.net().set_link(false);
    lan.net().abort(open);
    lan.net().close(opening);
    lan.step();
    lan.asked.clear();
    lan.wire.input.borrow_mut().clear();
    lan.wire.output.borrow_mut().clear();
}

#[test]
fn a_thousand_link_changes_keep_no_memory() {
    let mut lan = Lan::routed();
    // Tables reach their size.
    for _ in 0..50 {
        change(&mut lan);
    }
    let before = LIVE.load(Ordering::Relaxed);
    for _ in 0..1000 {
        change(&mut lan);
    }
    let after = LIVE.load(Ordering::Relaxed);
    // The router's own queues may differ by a little.
    assert!(after < before + 16 * 1024, "{before} then {after}");
}
