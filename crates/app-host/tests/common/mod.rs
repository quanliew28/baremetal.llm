//! Apps, a host and helpers for the tests.
#![allow(dead_code)]

use app_host::manager::{Changed, Config, Manager, Notice};
use app_host::model::{AppId, Origin};
use applang::builtins::HostCall;
use applang::program::Use;
use applang::vm::Host;
use applang::Value;

pub const ALL: &[Use] = &[
    Use::Time,
    Use::Telemetry,
    Use::Storage,
    Use::Ai,
    Use::Network,
];

/// A counter whose step and label differ between versions.
pub fn counter(step: u32, extra: &str) -> String {
    format!(
        r#"app "Counter"
uses storage

state count = 0
{extra}
view:
    text(str(count))
    button("Add", add)

on add():
    count += {step}

test "adds":
    tap("Add")
    expect(count == {step})
"#
    )
}

pub const PLAIN: &str = r#"app "Plain"

state n = 0

view:
    text(str(n))
    button("Add", add)

on add():
    n += 1
"#;

/// Traps on a button, on the tick, or in init or the view when a state says.
pub const FRAGILE: &str = r#"app "Fragile"
uses storage

state n = 0
state bad = false

view:
    button("Add", add)
    button("Break", smash)
    button("Arm", arm)
    if bad:
        text(str(1 / 0))

on add():
    n += 1

on smash():
    n = 100
    n = 1 / 0

on arm():
    bad = true
"#;

#[derive(Default)]
pub struct Quiet;

impl Host for Quiet {
    fn call(&mut self, _: HostCall, _: &[Value]) -> Result<Value, String> {
        Ok(Value::Int(0))
    }
}

/// A virtual clock, so that turns are a tick apart.
#[derive(Default)]
pub struct Clock(pub u64);

impl Clock {
    pub fn turn(&mut self, m: &mut Manager<'_>) -> Changed {
        self.0 += 100_000_000;
        m.turn(self.0, 1 << 20, &mut Quiet)
    }

    /// Turns until nothing waits; the notices met.
    pub fn settle(&mut self, m: &mut Manager<'_>) -> Vec<Notice> {
        let mut notices = Vec::new();
        for _ in 0..4 {
            notices.extend(self.turn(m).notices);
        }
        notices
    }

    pub fn tap(&mut self, m: &mut Manager<'_>, label: &str) -> Vec<Notice> {
        assert!(m.tap(label), "no button {label}");
        self.settle(m)
    }
}

pub fn install(m: &mut Manager<'_>, source: &str) -> AppId {
    m.install(source, Origin::Fixture, "", ALL).unwrap().id
}

pub fn count(m: &Manager<'_>, id: &AppId) -> i64 {
    match m.state(id, "count") {
        Some(Value::Int(n)) => *n,
        other => panic!("count is {other:?}"),
    }
}

pub fn config() -> Config {
    Config::default()
}
