//! The apps' launcher in this image, opened by `/apps`.

use alloc::boxed::Box;

use tui::apps::desk::Desk;
use tui::apps::kept::Kept;
use tui::guest::Guest;
use tui::storage::StoreHost;

/// `disk`: where the apps are kept; if it cannot be mounted, in memory only.
/// Nothing is read before the launcher is first opened. Called once.
pub(crate) fn launcher(disk: Box<dyn StoreHost>) -> Box<dyn Guest> {
    let files: &'static mut Kept = Box::leak(Box::new(Kept::new(Some(disk))));
    Box::new(Desk::new(files))
}
