//! `bmllm.tune=idle`: tunes the writing workers of the loaded model while
//! nobody uses the device. It reads the temperature it is given and sets no
//! clock, power or thermal control.

use alloc::format;
use alloc::string::String;

use exec_planner::{Battery, Policy, Readings};
use platform_api::{Clock, PlatformInfo};
use tui::app::tune::{Names, Tuning};
use tui::app::App;

/// A longer turn of the main loop than this counts as a late watchdog.
const LATE_NS: u64 = 5_000_000_000;

/// USB events in a second that a computer's copying makes and the console's
/// own lines do not: a line is a few, a copy hundreds.
#[cfg(feature = "alioth")]
const FLOW_EVENTS: u64 = 60;

/// What the main loop knows at the end of a turn.
pub(crate) struct Turn {
    pub now_ns: u64,
    /// A touch, key, reply, request or other work this turn.
    pub busy: bool,
    pub downloading: bool,
    pub temp_mc: Option<i32>,
    pub stop_mc: i32,
}

pub(crate) struct Tune {
    info: PlatformInfo,
    policy: Policy,
    sustained: bool,
    tuning: Option<Tuning>,
    model_epoch: u64,
    off: bool,
    used_ns: u64,
    turned_ns: u64,
    generating: bool,
    /// Test knobs of the emulated board; see `tools/qemu-tune.sh`.
    sim_temp_mc: Option<i32>,
    echo: bool,
    /// Start of this second, the events then, and whether the last one flowed.
    #[cfg(feature = "alioth")]
    flow: (u64, u64, bool),
}

fn value<'a>(args: &'a str, key: &str) -> Option<&'a str> {
    args.split_whitespace().find_map(|a| a.strip_prefix(key))
}

impl Tune {
    /// `None` unless asked for on the command line.
    pub fn new(args: Option<&str>, info: PlatformInfo, app: &mut App, now_ns: u64) -> Option<Self> {
        let args = args?;
        let mode = value(args, "bmllm.tune=")?;
        let sustained = match mode {
            "idle" => false,
            "sustained" => true,
            _ => return None,
        };
        let mut policy = Policy::default();
        let (mut sim_temp_mc, mut echo) = (None, false);
        // The emulated board has no sensor; a phone takes no such values.
        if !cfg!(feature = "alioth") {
            sim_temp_mc = value(args, "bmllm.tune.sim_temp=").and_then(|v| v.parse().ok());
            if let Some(ms) = value(args, "bmllm.tune.quiet_ms=").and_then(|v| v.parse().ok()) {
                policy.quiet_ms = ms;
            }
            echo = value(args, "bmllm.tune.echo=") == Some("1");
        }
        app.set_guest_command("tune");
        println!(
            "BMLLM: TUNE mode={mode} quiet_ms={} temp={}",
            policy.quiet_ms,
            if sim_temp_mc.is_some() {
                "SIMULATED"
            } else {
                "sensor"
            }
        );
        Some(Self {
            info,
            sustained,
            policy,
            tuning: None,
            model_epoch: app.model_epoch(),
            off: false,
            used_ns: now_ns,
            turned_ns: now_ns,
            generating: false,
            sim_temp_mc,
            echo,
            #[cfg(feature = "alioth")]
            flow: (now_ns, 0, false),
        })
    }

    /// Whether much is moving over USB, from the driver's count of events.
    #[cfg(feature = "alioth")]
    pub fn flows(&mut self, now_ns: u64, events: u64) -> bool {
        let (from, before, _) = self.flow;
        let fast = events.saturating_sub(before) >= FLOW_EVENTS;
        if now_ns.saturating_sub(from) >= 1_000_000_000 {
            self.flow = (now_ns, events, fast);
        }
        fast || self.flow.2
    }

    /// Answers a `/tune` just typed.
    pub fn command(&mut self, app: &mut App) {
        let Some(argument) = app.take_tune_command() else {
            return;
        };
        println!("BMLLM: TUNE command=/tune off={}", argument == "off");
        if argument == "off" {
            self.off = true;
            if let (Some(tuning), Some(engine)) = (&mut self.tuning, app.tune_engine()) {
                tuning.stop(engine);
            }
        }
        let text = match &self.tuning {
            _ if self.off => String::from("tuning: off until the restart"),
            Some(tuning) => tuning.status(),
            None => String::from("tuning: not begun"),
        };
        app.tune_say(&text);
    }

    fn names(&self, app: &mut App) -> Option<Names> {
        let shape = app.tune_engine()?.tune_shape()?;
        Some(Names {
            device: self.info.device.into(),
            cpu: format!(
                "cores={} workers={} {:?}",
                self.info.cpu_count, shape.pool_workers, self.info.cpu_features
            ),
            model: format!(
                "{} layers={} hidden={} vocab={}",
                app.model_display_name(),
                shape.layers,
                shape.hidden,
                shape.vocab
            ),
            quantization: format!("weight_bytes={}", shape.weight_bytes),
            kernels: app.backend_name().into(),
            runtime: env!("CARGO_PKG_VERSION").into(),
        })
    }

    fn readings(&self, app: &App, turn: &Turn) -> Readings {
        let heap = crate::board::heap::stats();
        Readings {
            quiet_ms: Some(turn.now_ns.saturating_sub(self.used_ns) / 1_000_000),
            replying: Some(app.is_generating()),
            downloading: Some(turn.downloading),
            temp_mc: self.sim_temp_mc.or(turn.temp_mc),
            stop_mc: Some(turn.stop_mc),
            cooling: Some(
                app.thermal_cooldown_remaining_ns(turn.now_ns) > 0
                    || app.thermal_warning().is_some(),
            ),
            // Known only with `bmllm.battery=on`.
            #[cfg(feature = "alioth")]
            battery: platform_alioth::spmi::level().map_or(Battery::Unknown, |l| {
                Battery::Present {
                    percent: l.percent,
                    charging: l.charging,
                }
            }),
            #[cfg(feature = "ipad-mini4")]
            battery: crate::board::gauge::level().map_or(Battery::Unknown, |b| Battery::Present {
                percent: b.percent,
                charging: b.milliamps > 0,
            }),
            #[cfg(not(feature = "panel"))]
            battery: Battery::Absent,
            free_bytes: Some(heap.free_bytes),
            watchdog_late: Some(turn.now_ns.saturating_sub(self.turned_ns) > LATE_NS),
        }
    }

    /// After each turn of the main loop: at most one token of tuning.
    pub fn turn(&mut self, app: &mut App, turn: &Turn, clock: &dyn Clock) {
        if turn.busy {
            self.used_ns = turn.now_ns;
        }
        let generating = app.is_generating();
        if core::mem::replace(&mut self.generating, generating) && !generating && self.echo {
            println!("BMLLM: TUNE chat_reply={:?}", app.last_reply());
        }
        if app.model_epoch() != self.model_epoch {
            // The session went with the old model's engine.
            self.model_epoch = app.model_epoch();
            self.tuning = None;
        }
        let readings = self.readings(app, turn);
        self.turned_ns = turn.now_ns;
        if self.off {
            return;
        }
        if self.tuning.is_none() && !turn.busy {
            let Some(names) = self.names(app) else {
                return;
            };
            let stored = app.tune_load();
            let policy = self.policy;
            self.tuning = app.tune_engine().map(|engine| {
                Tuning::with_sustained(engine, names, policy, &stored, self.sustained)
            });
        }
        let (Some(tuning), Some(engine)) = (&mut self.tuning, app.tune_engine()) else {
            return;
        };
        let free = crate::board::heap::stats().free_bytes;
        let was_running = tuning.is_running();
        let uptime_ms = turn.now_ns / 1_000_000;
        for line in tuning.turn(engine, &readings, uptime_ms, &mut || clock.now_ns()) {
            println!("BMLLM: TUNE {line}");
        }
        match (was_running, tuning.is_running()) {
            (false, true) => println!("BMLLM: TUNE memory before free={free}"),
            (true, false) => println!(
                "BMLLM: TUNE memory after free={}",
                crate::board::heap::stats().free_bytes
            ),
            _ => {}
        }
        if let Some(stored) = tuning.take_save() {
            let kept = app.tune_save(&stored);
            println!(
                "BMLLM: TUNE kept={}",
                if kept { "storage" } else { "this-run" }
            );
        }
    }
}
