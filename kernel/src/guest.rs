//! Runs the full-screen programs of this image: the apps' launcher (feature
//! `apps`) and one the final binary may supply (feature `guest`).
//!
//! Without these features there is none, and every call here returns at once:
//! the default image contains this file but no such program.

use alloc::boxed::Box;
use alloc::format;
use alloc::vec::Vec;

use platform_api::Framebuffer;
use tui::app::App;
use tui::guest::{Guest, GuestContext};
use tui::input::InputRouter;
use tui::midstep::MidStep;
use tui::power::{shade, ScreenLevel};

pub type GuestFactoryResult = Option<Box<dyn Guest>>;

#[cfg(feature = "guest")]
extern "Rust" {
    fn bmllm_guest_factory() -> GuestFactoryResult;
}

#[cfg(feature = "guest")]
fn factory() -> GuestFactoryResult {
    // SAFETY: a build with this feature links only if the final binary defines
    // the symbol. That it has the signature above is that binary's duty, as
    // for `bmllm_accelerator_factory`; the linker does not check it.
    unsafe { bmllm_guest_factory() }
}

#[cfg(not(feature = "guest"))]
fn factory() -> GuestFactoryResult {
    None
}

pub(crate) struct Host {
    guests: Vec<Box<dyn Guest>>,
    /// Which of them has the screen.
    open: Option<usize>,
    /// How dark the guest's picture was made.
    shown: ScreenLevel,
    /// The touch targets last written to the console.
    #[cfg(not(feature = "alioth"))]
    targets: Vec<(alloc::string::String, platform_api::Rect)>,
    /// Says on the console where the guest stands, for a tester.
    trace: bool,
    traced: alloc::string::String,
}

impl Host {
    /// `own`: a program of the kernel's.
    pub fn new(app: &mut App, own: GuestFactoryResult, trace: bool) -> Self {
        let guests: Vec<_> = own.into_iter().chain(factory()).collect();
        for guest in &guests {
            app.set_guest_command(guest.command());
            println!("BMLLM: GUEST command=/{}", guest.command());
            if let Some(argument) = guest.open_at_start() {
                app.ask_for_guest(guest.command(), argument);
            }
        }
        Self {
            guests,
            open: None,
            shown: ScreenLevel::Normal,
            #[cfg(not(feature = "alioth"))]
            targets: Vec::new(),
            trace,
            traced: alloc::string::String::new(),
        }
    }

    pub fn is_busy(&self) -> bool {
        self.open
            .and_then(|i| self.guests.get(i))
            .is_some_and(|g| g.is_busy())
    }

    /// Opens the guest when it was asked for, and gives an open one its turn.
    pub fn turn(
        &mut self,
        app: &mut App,
        router: &mut InputRouter,
        mid: &mut MidStep,
        fb: &mut dyn Framebuffer,
        now_ns: u64,
        temp_mc: Option<i32>,
    ) {
        let mut asked = None;
        if self.open.is_none() {
            if let Some((name, argument)) = app.take_guest_request() {
                let at = self.guests.iter().position(|g| g.command() == name);
                asked = at.map(|at| (at, argument));
            }
        }
        let at = match (self.open, &asked) {
            (Some(at), _) => at,
            (None, Some((at, _))) => *at,
            (None, None) => return,
        };
        let Some(guest) = self.guests.get_mut(at) else {
            return;
        };
        let heap = crate::board::heap::stats();
        let context = GuestContext {
            now_ns,
            temp_mc,
            heap_total: heap.total_bytes,
            heap_free: heap.free_bytes,
            heap_largest: heap.largest_free_block,
            #[cfg(feature = "alioth")]
            battery_percent: platform_alioth::spmi::level().map(|l| l.percent),
            #[cfg(feature = "ipad-mini4")]
            battery_percent: crate::board::gauge::level().map(|b| b.percent),
            #[cfg(not(feature = "panel"))]
            battery_percent: None,
        };
        if let Some((_, argument)) = asked {
            mid.cover(true, fb);
            match guest.open(&argument, fb, &context) {
                Ok(()) => {
                    router.divert(true);
                    self.open = Some(at);
                    println!("BMLLM: GUEST open heap_free={}", heap.free_bytes);
                }
                Err(why) => {
                    println!("BMLLM: GUEST refused: {why}");
                    app.warn(&format!("/{}: {why}", guest.command()));
                    uncover(app, mid, fb);
                    return;
                }
            }
        }
        // As in the app's own drawing: a dark screen is drawn once, and the
        // touch that wakes it reaches nothing.
        let level = app.screen_level();
        if level != self.shown {
            if level == ScreenLevel::Normal || self.shown != ScreenLevel::Normal {
                guest.redraw();
            }
            shade(fb, level);
            self.shown = level;
        }
        if level != ScreenLevel::Normal {
            return;
        }
        for event in router.take_diverted() {
            guest.input(event);
        }
        if !guest.turn(app, fb, &context) {
            if let Some(line) = guest.report() {
                println!("BMLLM: GUEST {line}");
            }
            guest.close();
            self.open = None;
            router.divert(false);
            uncover(app, mid, fb);
            #[cfg(not(feature = "alioth"))]
            self.targets.clear();
            println!(
                "BMLLM: GUEST closed heap_free={}",
                crate::board::heap::stats().free_bytes
            );
            return;
        }
        if self.trace {
            if let Some(line) = guest.trace().filter(|line| *line != self.traced) {
                println!("BMLLM: GUEST AT {line}");
                self.traced = line;
            }
        }
        // For the scripts that drive an emulated screen.
        #[cfg(not(feature = "alioth"))]
        if !guest.is_busy() {
            let targets = guest.targets();
            if targets != self.targets {
                for (label, r) in &targets {
                    println!("BMLLM: GUEST HIT {} {} {} {} {label}", r.x, r.y, r.w, r.h);
                }
                println!("BMLLM: GUEST HITS {}", targets.len());
                self.targets = targets;
            }
        }
    }
}

fn uncover(app: &mut App, mid: &mut MidStep, fb: &mut dyn Framebuffer) {
    mid.cover(false, fb);
    app.invalidate_all();
}
