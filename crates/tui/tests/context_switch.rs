//! Changing the context mode of a running chat: the chat is the same after,
//! and after a failure in any step the old mode still runs.

use backend_scalar::Scalar;
use context_memory::config::{ContextConfig, ContextPreset};
use context_memory::estimate::estimate;
use context_memory::panel::with_preset;
use context_memory::switch::SwitchStep;
use inference_core::{KvType, Model, SamplerConfig, SessionOptions};
use model_format::{Gguf, Limits};
use platform_api::{
    BootEnvironment, CpuFeatures, Framebuffer, FramebufferInfo, InlinePool, PixelFormat,
    PlatformInfo, Rect,
};
use platform_hosted::HostClock;
use std::sync::atomic::{AtomicU64, Ordering};
use tokenizer::Tokenizer;
use tui::app::{App, AppConfig, Screen};
use tui::context_memory;
use tui::engine::{
    ContextSwitchError, CoreEngine, Engine, EngineStep, NullBenchRunner, SwitchMethod,
};
use tui::input::{Gesture, UiAction};

mod common;

static SCALAR: Scalar = Scalar;
static INLINE: InlinePool = InlinePool;

const NATIVE: usize = 512;

fn engine(context_len: usize) -> CoreEngine<HostClock> {
    let bytes: &'static [u8] =
        Box::leak(common::tiny::tiny_gguf_varied(NATIVE as u32).into_boxed_slice());
    let gguf = Gguf::parse(bytes, &Limits::default()).unwrap();
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap();
    let model: &'static Model<'static> = Box::leak(Box::new(Model::load(&gguf).unwrap()));
    CoreEngine::new(
        model,
        tokenizer,
        &[&SCALAR, &SCALAR],
        0,
        &INLINE,
        SessionOptions {
            kv_type: KvType::F32,
            context_len,
            max_bytes: 64 << 20,
        },
        SamplerConfig::GREEDY,
        None,
        6,
        HostClock::new(),
    )
    .unwrap()
}

fn turn(engine: &mut CoreEngine<HostClock>, prompt: &str) -> String {
    engine.start(prompt, 0).unwrap();
    let mut said = String::new();
    for i in 1..2_000 {
        match engine.step(i) {
            EngineStep::Token(t) => said.push_str(&t),
            EngineStep::Done | EngineStep::Idle => return said,
            EngineStep::Error(e) => panic!("{e:?}"),
            EngineStep::Progress => {}
        }
    }
    panic!("the turn did not finish");
}

fn mode(engine: &CoreEngine<HostClock>, preset: ContextPreset) -> ContextConfig {
    let mut c = with_preset(&engine.context_panel().unwrap().config, preset);
    c.params.resident_budget = 64 << 20;
    c
}

/// What the chat says to a second prompt, in one mode from the start.
fn straight(preset: ContextPreset) -> (String, Vec<u32>) {
    let mut e = engine(256);
    if preset != ContextPreset::FullKv {
        let c = mode(&e, preset);
        e.set_context(&c, false).unwrap();
    }
    turn(&mut e, "hello hello");
    let said = turn(&mut e, "he");
    (said, e.history_tokens().to_vec())
}

#[test]
fn the_panel_shows_the_full_cache_as_it_is() {
    let mut e = engine(256);
    turn(&mut e, "hello");
    let p = e.context_panel().unwrap();
    assert_eq!(p.config.preset, ContextPreset::FullKv);
    assert_eq!(p.config.params.requested_tokens, 256);
    assert_eq!(p.geometry.native_context, NATIVE as u32);
    assert_eq!(p.history_tokens, e.history_tokens().len());
    assert_eq!(p.metrics.attention_slots as usize, p.history_tokens);
    assert!(p.fit.is_none() && !p.lost && !p.free_ram_measured);
}

#[test]
fn a_switch_keeps_the_chat_in_every_mode() {
    let want = straight(ContextPreset::FullKv);
    for preset in [ContextPreset::SlidingWindow, ContextPreset::HorizonKv] {
        let mut e = engine(256);
        turn(&mut e, "hello hello");
        let before = e.history_tokens().to_vec();
        let mut c = mode(&e, preset);
        // Pages need a history longer than the window.
        if preset == ContextPreset::HorizonKv {
            c.params.requested_tokens = 4096;
        }
        let preview = e.preview_context(&c, false).unwrap();
        assert_eq!(preview.method, SwitchMethod::Replay);
        let done = e.set_context(&c, false).unwrap();
        assert_eq!(done.replayed, before.len());
        assert_eq!(e.history_tokens(), before);
        let p = e.context_panel().unwrap();
        assert_eq!(p.config.preset, preset);
        assert!(p.fit.is_some());
        assert_eq!(p.metrics.logical_tokens, before.len() as u64);
        // Nothing has left the window, so the reply is the full cache's.
        assert_eq!((turn(&mut e, "he"), e.history_tokens().to_vec()), want);
        // And back.
        let mut full = mode(&e, ContextPreset::FullKv);
        full.params.requested_tokens = 256;
        e.set_context(&full, false).unwrap();
        assert_eq!(e.context_panel().unwrap().fit, None);
        assert_eq!(e.history_tokens(), want.1);
    }
}

#[test]
fn a_longer_history_than_the_model_was_trained_for() {
    let mut e = engine(256);
    let mut c = mode(&e, ContextPreset::SlidingWindow);
    c.params.requested_tokens = 4096;
    assert_eq!(
        e.set_context(&c, false).unwrap().method,
        SwitchMethod::Restart
    );
    let p = e.context_panel().unwrap();
    assert_eq!(p.context_limit, 4096);
    assert_eq!(e.stats().context_limit, 4096);
    // The settings keep their own length, and cannot change this one.
    let mut next = e.config().unwrap();
    assert_eq!(next.context_len, 256);
    next.context_len = 128;
    assert!(e.reconfigure(&next).is_err());
    turn(&mut e, "hello");
    // A full cache cannot take that length.
    let mut full = mode(&e, ContextPreset::FullKv);
    full.params.requested_tokens = 4096;
    assert!(matches!(
        e.set_context(&full, false),
        Err(ContextSwitchError::Refused(_))
    ));
}

#[test]
fn a_failure_in_any_step_leaves_the_old_mode_and_the_chat() {
    let want = straight(ContextPreset::FullKv);
    let steps = [
        SwitchStep::Pause,
        SwitchStep::Validate,
        SwitchStep::Estimate,
        SwitchStep::Preserve,
        SwitchStep::Initialise,
        SwitchStep::Convert,
        SwitchStep::Check,
        SwitchStep::Commit,
    ];
    for step in steps {
        let mut e = engine(256);
        turn(&mut e, "hello hello");
        let c = mode(&e, ContextPreset::SlidingWindow);
        e.fail_next_switch(Some(step), false);
        let failed = e.set_context(&c, false).unwrap_err();
        assert!(
            matches!(&failed, ContextSwitchError::Failed(f) if f.step == step && f.rollback.is_none()),
            "{step:?}: {failed:?}"
        );
        assert_eq!(
            e.context_panel().unwrap().config.preset,
            ContextPreset::FullKv
        );
        assert_eq!((turn(&mut e, "he"), e.history_tokens().to_vec()), want);
    }
}

static FREE: AtomicU64 = AtomicU64::new(0);

fn free_ram() -> u64 {
    FREE.load(Ordering::Relaxed)
}

/// Leaves one byte too few for `c` beside the running cache.
fn too_little_beside(e: &CoreEngine<HostClock>, c: &ContextConfig) {
    let p = e.context_panel().unwrap();
    let needed = estimate(c, &p.geometry, p.native).unwrap().resident;
    FREE.store(needed - 1, Ordering::Relaxed);
}

#[test]
fn the_old_session_goes_first_when_both_do_not_fit() {
    let want = straight(ContextPreset::FullKv);
    for (step, restore) in [
        (None, false),
        (Some(SwitchStep::Initialise), false),
        (Some(SwitchStep::Convert), false),
        (Some(SwitchStep::Commit), false),
        (Some(SwitchStep::Check), true),
    ] {
        let mut e = engine(256).with_free_ram_fn(free_ram);
        turn(&mut e, "hello hello");
        let held = e.history_tokens().to_vec();
        let c = mode(&e, ContextPreset::SlidingWindow);
        too_little_beside(&e, &c);
        e.fail_next_switch(step, restore);
        match e.set_context(&c, false) {
            Ok(done) => {
                assert!(done.released_first, "{step:?}");
                assert_eq!(step, None);
            }
            Err(ContextSwitchError::Failed(f)) => {
                assert_eq!(Some(f.step), step);
                assert_eq!(f.rollback.is_some(), restore);
            }
            Err(e) => panic!("{e:?}"),
        }
        assert_eq!(e.history_tokens(), held);
        if restore {
            // No session holds the chat now; it is kept, and said so.
            assert!(e.context_panel().unwrap().lost);
            assert!(e.start("he", 0).is_err());
            assert_eq!(e.chat_tokens().unwrap().generated, held);
            FREE.store(u64::MAX / 2, Ordering::Relaxed);
            e.set_context(&c, false).unwrap();
            assert!(!e.context_panel().unwrap().lost);
        }
        assert_eq!(
            (turn(&mut e, "he"), e.history_tokens().to_vec()),
            want,
            "{step:?}"
        );
    }
}

#[test]
fn a_new_chat_after_a_lost_state_starts_over() {
    let mut e = engine(256).with_free_ram_fn(free_ram);
    turn(&mut e, "hello");
    let c = mode(&e, ContextPreset::SlidingWindow);
    too_little_beside(&e, &c);
    e.fail_next_switch(Some(SwitchStep::Check), true);
    assert!(e.set_context(&c, false).is_err());
    e.reset();
    assert!(!e.context_panel().unwrap().lost);
    turn(&mut e, "hello");
}

#[test]
fn another_backend_keeps_the_mode_and_the_chat() {
    let mut e = engine(256);
    turn(&mut e, "hello");
    let c = mode(&e, ContextPreset::SlidingWindow);
    e.set_context(&c, false).unwrap();
    let held = e.history_tokens().to_vec();
    let mut next = e.config().unwrap();
    next.backend = 1;
    e.reconfigure(&next).unwrap();
    assert_eq!(
        e.context_panel().unwrap().config.preset,
        ContextPreset::SlidingWindow
    );
    assert_eq!(e.history_tokens(), held);
    turn(&mut e, "he");
}

#[test]
fn experimental_modes_need_the_switch() {
    let mut e = engine(256);
    let c = mode(&e, ContextPreset::Hybrid);
    assert!(matches!(
        e.set_context(&c, false),
        Err(ContextSwitchError::Refused(r)) if r.axis == "experimental"
    ));
    e.set_context(&c, true).unwrap();
    turn(&mut e, "hello");
}

#[test]
fn nothing_is_switched_during_a_turn() {
    let mut e = engine(256);
    e.start("hello", 0).unwrap();
    let c = mode(&e, ContextPreset::SlidingWindow);
    assert_eq!(e.set_context(&c, false), Err(ContextSwitchError::Busy));
}

struct Fb(FramebufferInfo, Vec<u8>);

impl Framebuffer for Fb {
    fn info(&self) -> FramebufferInfo {
        self.0
    }
    fn pixels_mut(&mut self) -> &mut [u8] {
        &mut self.1
    }
    fn present(&mut self, _dirty: Rect) {}
}

/// Draws, then taps the button `name`, scrolling to it first.
fn tap(app: &mut App, fb: &mut Fb, name: &str) {
    for _ in 0..80 {
        app.render(fb);
        let hit = app.debug_hit_lines().into_iter().find_map(|line| {
            let mut f = line.rsplitn(5, ' ');
            let (h, w, y, x) = (f.next()?, f.next()?, f.next()?, f.next()?);
            let n = |s: &str| s.parse::<u32>().ok();
            (f.next()? == format!("HIT {name}")).then_some((n(x)? + n(w)? / 2, n(y)? + n(h)? / 2))
        });
        if let Some((x, y)) = hit {
            app.on_gesture(Gesture::Tap { x, y });
            return;
        }
        app.on_action(UiAction::ScrollDown);
    }
    panic!("no button {name}");
}

#[test]
fn the_screen_shows_a_change_before_it_makes_it() {
    let platform = PlatformInfo {
        device: "test",
        boot_env: BootEnvironment::QemuVirt,
        cpu_features: CpuFeatures::default(),
        cpu_count: 1,
        ram_total_bytes: None,
    };
    for (w, h) in [(1080, 2400), (1024, 768)] {
        let cfg = AppConfig::new(platform, Box::new(engine(256)), Box::new(NullBenchRunner));
        let mut app = App::new(cfg);
        let info = FramebufferInfo {
            width: w,
            height: h,
            stride_bytes: w * 4,
            format: PixelFormat::Xrgb8888,
        };
        let mut fb = Fb(info, vec![0; (w * h * 4) as usize]);
        let preset = |app: &App| app.debug_context_preset().unwrap();

        app.navigate(Screen::System);
        tap(&mut app, &mut fb, "system_context");
        for section in ["Advanced", "Memory", "Live", "Sessions", "Compare"] {
            tap(&mut app, &mut fb, &format!("context_Section({section})"));
        }
        tap(&mut app, &mut fb, "context_Section(Technology)");
        tap(&mut app, &mut fb, "context_Preset(SlidingWindow)");
        assert_eq!(preset(&app), "full");
        app.system_scroll_top();
        tap(&mut app, &mut fb, "context_Apply");
        assert_eq!(preset(&app), "full");
        tap(&mut app, &mut fb, "context_Confirm");
        assert_eq!(preset(&app), "sliding");
    }
}

#[test]
fn auto_is_resolved_and_said() {
    let mut e = engine(256);
    turn(&mut e, "hello");
    let c = mode(&e, ContextPreset::Auto);
    let preview = e.preview_context(&c, false).unwrap();
    assert_ne!(preview.config.preset, ContextPreset::Auto);
    assert!(preview.auto_reason.is_some());
    e.set_context(&c, false).unwrap();
    turn(&mut e, "he");
}

fn app_on(engine: CoreEngine<HostClock>) -> App {
    let platform = PlatformInfo {
        device: "test",
        boot_env: BootEnvironment::QemuVirt,
        cpu_features: CpuFeatures::default(),
        cpu_count: 1,
        ram_total_bytes: None,
    };
    App::new(AppConfig::new(
        platform,
        Box::new(engine),
        Box::new(NullBenchRunner),
    ))
}

fn finish(app: &mut App) {
    for i in 1..2_000 {
        if !app.is_generating() {
            return;
        }
        app.tick(i);
    }
    panic!("the reply did not finish");
}

#[test]
fn the_web_page_reads_and_changes_the_same_context() {
    let mut app = app_on(engine(256));
    let shown = app.web_context().unwrap();
    assert!(shown.contains("\"technology\":\"full\""), "{shown}");
    assert!(shown.contains(&format!(
        "\"native_context\":{NATIVE},\"requested_tokens\":256"
    )));

    app.web_send("hello hello", None).unwrap();
    // Only between turns.
    let busy = app.web_context_change("preset=sliding");
    assert!(busy.unwrap_err().contains("reply"));
    finish(&mut app);
    let chat = app.web_version();

    app.web_context_change("preset=sliding").unwrap();
    assert_eq!(app.debug_context_preset().unwrap(), "sliding");
    assert!(app
        .web_context()
        .unwrap()
        .contains("\"technology\":\"sliding\""));
    // The phone's screen says what happened.
    assert!(app.web_version() >= chat);

    // Experimental modes wait for the switch on the phone's screen.
    let refused = app.web_context_change("preset=hybrid").unwrap_err();
    assert!(refused.contains("experimental"), "{refused}");
    assert!(app.web_context_change("preset=no").is_err());
    assert_eq!(app.debug_context_preset().unwrap(), "sliding");
    app.web_send("he", None).unwrap();
    finish(&mut app);
}
