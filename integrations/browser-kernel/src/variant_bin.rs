//! The kernel image with the browser linked in.
//!
//! Links the shared `bmllm_kernel` library, supplies the browser as its guest
//! and, like the default image, no accelerator.

#![no_std]
#![no_main]

extern crate alloc;
extern crate bmllm_kernel as _;

use alloc::boxed::Box;

use browser_kernel_adapter::{BrowserGuest, Options};
use tui::guest::Guest;

#[no_mangle]
pub extern "Rust" fn bmllm_guest_factory() -> Option<Box<dyn Guest>> {
    Some(Box::new(BrowserGuest::new(Options {
        show_stats: cfg!(feature = "browser-stats"),
        open_at_start: cfg!(feature = "browser-demo").then_some("app:demo"),
    })))
}

#[no_mangle]
pub extern "Rust" fn bmllm_accelerator_factory(
    _workers: &'static dyn platform_api::WorkerPool,
) -> bmllm_kernel::AcceleratorFactoryResult {
    None
}
