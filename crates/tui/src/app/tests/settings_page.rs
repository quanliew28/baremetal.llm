//! The settings on the web page against the same ones on the screen.

use super::*;
use crate::app::settings::ITEMS;
use openai_api::json::{parse, Value};

fn page(app: &App) -> Value {
    parse(app.web_settings().as_bytes()).unwrap()
}

fn text<'v>(of: &'v Value, name: &str) -> Option<&'v str> {
    of.get(name).and_then(Value::text)
}

fn array(of: &Value) -> &[Value] {
    match of {
        Value::Array(all) => all,
        _ => panic!("not an array"),
    }
}

fn list(page: &Value) -> &[Value] {
    array(page.get("settings").unwrap())
}

/// The value of one setting on the page.
fn value(app: &App, id: &str) -> String {
    let page = page(app);
    let found = list(&page).iter().find(|s| text(s, "id") == Some(id));
    text(found.expect(id), "value").unwrap().into()
}

/// What the page is told of a change that is refused: why, and for each.
fn refusal(app: &mut App, sent: &str) -> (String, Vec<(String, String)>) {
    let before = app.settings.clone();
    let why = app.web_settings_change(sent).unwrap_err();
    assert_eq!(app.settings, before, "{sent}: something changed");
    let why = parse(why.as_bytes()).unwrap();
    let Some(Value::Object(each)) = why.get("errors") else {
        panic!("no errors");
    };
    let each = each
        .iter()
        .map(|(id, w)| (id.clone(), w.text().unwrap().into()));
    (text(&why, "error").unwrap().into(), each.collect())
}

#[test]
fn every_step_of_the_screen_is_a_value_the_page_can_send() {
    for item in &ITEMS {
        if matches!(item.setting, Setting::Thinking | Setting::ThinkingHistory) {
            continue;
        }
        let mut stepped = make_app(FakeEngine::new(&["ok"]));
        let mut set = make_app(FakeEngine::new(&["ok"]));
        stepped.offer_api(false);
        set.offer_api(false);
        // Up through all of them, then down.
        for delta in core::iter::repeat_n(1, 45).chain(core::iter::repeat_n(-1, 45)) {
            stepped.adjust_setting(item.setting, delta);
            let value = value(&stepped, item.id);
            if value == "custom" {
                continue;
            }
            set.web_settings_change(&format!("{}={value}", item.id))
                .unwrap_or_else(|e| panic!("{}={value}: {e}", item.id));
            assert_eq!(set.settings, stepped.settings, "{}={value}", item.id);
            assert_eq!(set.active_config, stepped.active_config, "{}", item.id);
        }
    }
}

#[test]
fn the_page_can_send_back_all_it_was_shown() {
    let mut app = make_app(FakeEngine::new(&["ok"]));
    // What a boot may set and no list has.
    app.settings.context_len = 3000;
    app.settings.temperature = 0.37;
    let before = app.settings.clone();
    let mut sent = String::new();
    for s in list(&page(&app)) {
        let (id, value) = (text(s, "id").unwrap(), text(s, "value").unwrap());
        if s.get("why").is_none() {
            sent += &format!("{id}={value}\n");
        }
        if text(s, "kind") == Some("choice") {
            let mut options = array(s.get("options").unwrap()).iter();
            assert!(options.any(|o| array(o)[0].text() == Some(value)), "{id}");
        }
    }
    app.web_settings_change(&sent).unwrap();
    assert_eq!(app.settings, before);
}

#[test]
fn bad_values_are_refused_one_by_one_and_nothing_changes() {
    let mut app = make_app(FakeEngine::new(&["ok"]));
    for (id, values) in [
        (
            "temperature",
            &["", "x", "NaN", "inf", "-0.05", "2.05", "0.52"][..],
        ),
        ("top_p", &["0", "0.00", "1.05"]),
        (
            "top_k",
            &["3", "-1", "+1", "1.0", "99999999999999999999999"],
        ),
        ("seed", &["-1", "", "18446744073709551616"]),
        ("context_len", &["0", "8193", "1000000"]),
        ("workers", &["0", "99"]),
        ("backend", &["9", "-1", "neon"]),
        ("theme", &["phosphor", ""]),
        ("split_pane", &["yes", "1", ""]),
        ("power_profile", &["custom", "Turbo"]),
        ("thinking", &["on"]),
        ("ui_enabled", &["off"]),
    ] {
        for value in values {
            let (_, each) = refusal(&mut app, &format!("max_new_tokens=128\n{id}={value}"));
            assert_eq!(each.len(), 1, "{id}={value}: {each:?}");
            assert!(each[0].0 == *id && !each[0].1.is_empty(), "{each:?}");
        }
    }
    let (_, each) = refusal(&mut app, "top_k=5\ntop_k=10\ntop_p=7");
    assert_eq!(each.len(), 2);
    // A name is shown again without becoming part of the page's JSON.
    refusal(&mut app, "\"},{\"=1");
}

#[test]
fn a_refusal_of_the_engine_takes_everything_back() {
    let mut engine = FakeEngine::new(&["ok"]);
    engine.fail_next = Some(ReconfigError::OutOfMemory);
    let mut app = make_app(engine);
    let (_, each) = refusal(&mut app, "context_len=4096\ntheme=Cyberpunk\nsplit_pane=on");
    assert_eq!(each[0].0, "context_len");
    assert!(each[0].1.contains("memory"), "{each:?}");

    // A chat that is too long leaves no change waiting either.
    let mut engine = FakeEngine::new(&["ok"]);
    engine.history_tokens = 300;
    let mut app = make_app(engine);
    let (_, each) = refusal(&mut app, "context_len=256\ntemperature=0.50");
    assert_eq!(each[0].0, "context_len");
    assert!(each[0].1.contains("new chat"), "{each:?}");
    app.web_settings_change("temperature=0.50").unwrap();
    assert_eq!(app.settings.temperature, 0.5);
}

#[test]
fn several_changes_make_one_new_session_and_are_kept() {
    let engine = FakeEngine::new(&["ok"]);
    let counts = engine.counts.clone();
    let mut app = make_app_with(engine, |cfg| {
        cfg.store_host = Some(Box::new(storage::RamHost::new()));
    });
    let before = counts.borrow().apply;
    let all = app
        .web_settings_change(
            "context_len=1024\r\ntop_k=40\nseed=18446744073709551615\ntheme=Monochrome\n",
        )
        .unwrap();
    assert_eq!(counts.borrow().apply, before + 1);
    assert!(all.contains("\"18446744073709551615\""));
    let mut host = app.cfg.store_host.take().unwrap();
    let mut kept = None;
    host.with_store(&mut |store| {
        kept = storage::restore_state(store, persist::Quotas::default()).settings
    });
    let kept = kept.unwrap();
    assert_eq!(
        (kept.context_len, kept.top_k, kept.seed),
        (1024, 40, u64::MAX)
    );
    assert_eq!(kept.theme, 2);
}

#[test]
fn a_profile_comes_before_what_was_chosen_beside_it() {
    let mut app = make_app(FakeEngine::new(&["ok"]));
    let saver = Profile::BatterySaver;
    app.web_settings_change(&format!(
        "screen_minutes=15\npower_profile={}",
        saver.name()
    ))
    .unwrap();
    assert_eq!(app.settings.screen_minutes, 15);
    assert_eq!(app.settings.telemetry_refresh_ms, 2000);
    assert_eq!(value(&app, "power_profile"), "custom");
}

#[test]
fn nothing_changes_while_a_reply_is_written() {
    let mut app = make_app(FakeEngine::new(&["a", "b", "c", "d"]));
    app.tick(1_000_000_000);
    app.web_send("hello", None).unwrap();
    assert!(app.is_generating());
    assert!(text(&page(&app), "locked").unwrap().contains("reply"));
    let (why, _) = refusal(&mut app, "theme=Cyberpunk");
    assert!(why.contains("reply"));
    assert!(app.is_generating(), "the reply goes on");
}

#[test]
fn steps_that_wait_on_the_screen_are_applied_first() {
    let mut app = make_app(FakeEngine::new(&["ok"]));
    app.tick(1_000_000_000);
    app.adjust_setting_later(Setting::ContextLen, 1);
    let stepped = app.settings.context_len;
    app.web_settings_change("top_k=20").unwrap();
    let active = app.active_config.unwrap();
    assert_eq!((active.context_len, active.sampler.top_k), (stepped, 20));
}

#[test]
fn a_restart_is_asked_for_only_where_there_is_one() {
    let mut app = make_app_with(FakeEngine::new(&["ok"]), |cfg| cfg.allow_reboot = false);
    assert_eq!(page(&app).get("reboot"), Some(&Value::Bool(false)));
    assert!(app.web_reboot().is_err());
    assert_eq!(app.take_system_request(), None);
    let mut app = make_app_with(FakeEngine::new(&["ok"]), |cfg| cfg.allow_reboot = true);
    assert_eq!(page(&app).get("reboot"), Some(&Value::Bool(true)));
    app.web_reboot().unwrap();
    let asked = app.take_system_request();
    assert_eq!(asked, Some(crate::input::SystemRequest::Reboot));
}
