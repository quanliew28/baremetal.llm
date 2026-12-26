//! Opening, closing, drawing and typing.

mod common;

use browser_kernel_adapter::{BrowserGuest, Options};
use common::{app_without_model, Fb, Rig, H, W};
use platform_api::PixelFormat;
use tui::guest::{Guest, GuestContext};

#[test]
fn nothing_is_kept_before_opening_or_after_closing() {
    let mut rig = Rig::open(app_without_model(), "", PixelFormat::Xrgb8888);
    let browser = rig.guest.browser().expect("open");
    assert_eq!(browser.address(), "app:home");
    let budget = browser.budget().clone();
    assert!(budget.stats().used > 0);
    // The cross at the right end of the bar.
    assert!(!rig.tap(W - 68, 72));
    rig.guest.close();
    assert!(rig.guest.browser().is_none());
    assert_eq!(budget.stats().used, 0);
}

#[test]
fn too_little_memory_is_refused_before_any_is_taken() {
    let mut guest = BrowserGuest::new(Options::default());
    let context = GuestContext {
        heap_free: 20 << 20,
        ..GuestContext::default()
    };
    let why = guest
        .open("", &mut Fb::new(PixelFormat::Xrgb8888), &context)
        .unwrap_err();
    assert!(why.contains("MiB"), "{why}");
    assert!(guest.browser().is_none());
}

#[test]
fn an_idle_page_is_not_drawn_again() {
    for format in [
        PixelFormat::Xrgb8888,
        PixelFormat::Xbgr8888,
        PixelFormat::Rgb565,
    ] {
        let mut rig = Rig::open(app_without_model(), "app:demo", format);
        let presented = rig.fb.presented;
        assert!(presented > 0 && rig.fb.pixels.iter().any(|&b| b != 0));
        rig.settle();
        assert_eq!(rig.fb.presented, presented);
        assert!(!rig.guest.is_busy());
    }
}

#[test]
fn without_a_model_the_chat_says_so() {
    let rig = Rig::open(app_without_model(), "app:chat", PixelFormat::Xrgb8888);
    let layout = rig.layout();
    assert!(!rig.app.is_model_ready());
    assert!(layout.contains("No model is connected"), "{layout}");
}

#[test]
fn the_tuis_keyboard_types_into_a_field() {
    let mut rig = Rig::open(app_without_model(), "app:notes", PixelFormat::Xrgb8888);
    // The Title field, then `q`: the first key of the first row.
    let before = rig.fb.pixels.clone();
    assert!(rig.tap(500, 810));
    rig.settle();
    let keyboard_top = (H as f32 - 48.0 * 4.5 * (W as f32 / 393.0)) as u32;
    assert_ne!(
        before[(keyboard_top * W * 4 + 8 * W * 4) as usize..],
        rig.fb.pixels[(keyboard_top * W * 4 + 8 * W * 4) as usize..],
        "the keyboard is shown"
    );
    assert!(rig.tap(54, keyboard_top + 60));
    rig.settle();
    let browser = rig.guest.browser().expect("open");
    let mut typed =
        web_core::BudgetString::new(browser.budget(), web_core::MemoryCategory::Scratch);
    browser.text("title", &mut typed).expect("a field");
    assert_eq!(typed.as_str(), "q");
}
