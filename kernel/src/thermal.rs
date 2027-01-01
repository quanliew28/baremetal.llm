//! Shared kernel glue for the fail-closed `benchmark::thermal_guard`.
//!
//! Every inference mode (`infer`, `chat`, `bench`, `soak`, and the TUI owned
//! by another workstream) builds its guard here so the policy, the refusal
//! line and the stop line are identical:
//!
//! * `BMLLM: THERMAL REFUSED mode=<m> reason=<r> ...`
//! * `BMLLM: THERMAL STOP mode=<m> reason=<r> temp=<mC|N/A>`
//!
//! TUI usage (Agent E): `let mut g = thermal::begin(platform, "tui", tokens,
//! 0)?;` then `g.check_now()` once per loop/token (or pass `&mut g` as the
//! `StepHook`) and call `g.note_token()` per generated token. Stop on `false`
//! and call `thermal::finish(&mut g, "tui")` to log the outcome. Keep a guard
//! from `new_guard` and use `admit` each turn to enforce cooldown across turns.

use crate::board::KernelPlatform;
use alloc::format;
use alloc::string::String;
#[cfg(feature = "alioth")]
pub use benchmark::governor::Phase;
use benchmark::thermal_guard::{
    policy_for_bootargs, ThermalGuard, ThermalPolicy, ThermalReason, ThermalState,
};
use core::fmt;
use platform_api::Clock;

/// Host stand-in so callers need no `cfg` of their own.
#[cfg(not(feature = "alioth"))]
#[derive(Clone, Copy)]
pub enum Phase {
    Idle,
    Prefill,
    Decode,
    Sustained,
    Loading,
}

/// Tells the CPU governor what the running mode is doing.
pub fn phase(phase: Phase) {
    #[cfg(feature = "alioth-gpu-infer")]
    if matches!(phase, Phase::Idle) {
        crate::gpu_mode::rest();
    }
    #[cfg(feature = "alioth")]
    record_model(match phase {
        Phase::Idle => flight_recorder::ModelState::Idle,
        Phase::Loading => flight_recorder::ModelState::Loading,
        _ => flight_recorder::ModelState::Generating,
    });
    #[cfg(feature = "alioth")]
    crate::board::cpufreq::set_phase(phase);
    #[cfg(feature = "ipad-mini4")]
    crate::board::heat::set_busy(!matches!(phase, Phase::Idle));
    #[cfg(not(any(feature = "alioth", feature = "ipad-mini4")))]
    let _ = phase;
}

#[cfg(feature = "alioth")]
fn record_model(state: flight_recorder::ModelState) {
    if flight_recorder::RECORDER.model(state) {
        platform_alioth::failsafe::note(flight_recorder::Kind::Model, state as u32);
    }
}

/// Marks model loading until dropped, so that every way out of a load,
/// errors included, returns the governor to idle.
#[must_use = "dropping the marker ends the loading phase"]
pub struct Loading {
    /// A load may keep the main loop from turning for a while.
    #[cfg(feature = "alioth")]
    _long: platform_alioth::failsafe::LongStep,
}

pub fn loading() -> Loading {
    phase(Phase::Loading);
    Loading {
        #[cfg(feature = "alioth")]
        _long: platform_alioth::failsafe::long_step(),
    }
}

impl Drop for Loading {
    fn drop(&mut self) {
        phase(Phase::Idle);
    }
}

/// Connects a guard to the platform clock guard. With `bmllm.brake=on` or
/// `bmllm.governor=on` it also opts in to braking on a rapid rise and traces
/// the run; otherwise a rapid rise stops.
#[cfg(feature = "alioth")]
pub fn connect_clocks(guard: &mut ThermalGuard<'_>) {
    use crate::board::cpufreq;
    guard.set_state_observer(cpufreq::set_guard_state);
    if cpufreq::brake_on() {
        guard.set_trace_hook(trace);
        guard.set_brake_hooks(benchmark::brake::BrakeHooks {
            readback: cpufreq::brake_readback,
            set_row_cap: cpufreq::set_brake_cap,
            event: brake_event,
            limits: benchmark::brake::BrakeLimits::FAST,
        });
    }
}

/// At most one line a second, printed by the running mode between steps.
#[cfg(feature = "alioth")]
fn trace(sample: benchmark::thermal_guard::TraceSample) {
    let [(r0, m0), (r1, m1), (r2, m2)] = crate::board::cpufreq::cluster_clocks();
    println!();
    println!(
        "BMLLM: THERMAL TRACE ms={} temp={} state={} tok={} row={}/{}/{} MHz={}/{}/{}",
        sample.elapsed_ns / 1_000_000,
        sample.temp_mc,
        sample.state.as_str(),
        sample.tokens,
        r0,
        r1,
        r2,
        m0,
        m1,
        m2
    );
}

/// At most four lines per brake and `BRAKE_MAX_PER_RUN` brakes per run.
#[cfg(feature = "alioth")]
fn brake_event(event: benchmark::brake::BrakeEvent) {
    use benchmark::brake::{BrakeEventKind, NO_CAP};
    let kind = match event.kind {
        BrakeEventKind::Engaged => "engaged",
        BrakeEventKind::Confirmed => "confirmed",
        BrakeEventKind::Recovering => "recovering",
        BrakeEventKind::Released => "released",
    };
    let [(r0, m0), (r1, m1), (r2, m2)] = crate::board::cpufreq::cluster_clocks();
    println!();
    println!(
        "BMLLM: THERMAL BRAKE event={} temp={} row_cap={} row={}/{}/{} MHz={}/{}/{}",
        kind,
        event.temp_mc,
        Temp((event.row_cap != NO_CAP).then_some(event.row_cap as i32)),
        r0,
        r1,
        r2,
        m0,
        m1,
        m2
    );
    if event.kind == BrakeEventKind::Engaged {
        println!("(slowing down to cool)");
    }
}

pub fn new_guard(platform: &KernelPlatform) -> ThermalGuard<'_> {
    guard_with(platform, policy(platform))
}

/// The limits of this board, with what the boot arguments say.
pub fn policy(platform: &KernelPlatform) -> ThermalPolicy {
    let policy = policy_for_bootargs(platform.bootargs());
    #[cfg(feature = "ipad-mini4")]
    let policy = {
        let limits = crate::board::heat::LIMITS;
        ThermalPolicy {
            warn_millicelsius: limits.warn,
            throttle_millicelsius: limits.throttle,
            max_millicelsius: limits.max,
            resume_below_millicelsius: limits.resume_below,
            // The sensors sit in the cores and follow the load at once; the
            // board's own clock control answers that, 20 times a second.
            max_rise_millicelsius: limits.max,
            ..policy
        }
    };
    policy
}

/// Below this a chat takes the next message without the pause after a reply
/// (the owner's decision, 2026-12-23). Measurements keep the full pause.
#[cfg(not(feature = "ipad-mini4"))]
pub const CHAT_RESUME_BELOW_MC: i32 = 50_000;
#[cfg(feature = "ipad-mini4")]
pub const CHAT_RESUME_BELOW_MC: i32 = crate::board::heat::LIMITS.resume_below;

/// What the lines on the screen call this device.
const DEVICE: &str = if cfg!(feature = "ipad-mini4") {
    "iPad"
} else {
    "phone"
};

/// The guard of a chat.
pub fn new_chat_guard(platform: &KernelPlatform) -> ThermalGuard<'_> {
    let mut policy = policy(platform);
    policy.resume_at_once_below_millicelsius = Some(CHAT_RESUME_BELOW_MC);
    guard_with(platform, policy)
}

/// What to tell someone whose message was refused.
pub fn refused_line(guard: &ThermalGuard<'_>, clock: &dyn Clock) -> String {
    if guard.state() != ThermalState::Cooldown {
        return String::from("(not sent: temperature safety check failed)");
    }
    let secs = guard
        .cooldown_remaining_ns(clock.now_ns())
        .div_ceil(1_000_000_000);
    format!(
        "(not sent: the {DEVICE} is cooling down; send it again below {} C, or in {} s)",
        CHAT_RESUME_BELOW_MC / 1000,
        secs
    )
}

fn guard_with(platform: &KernelPlatform, policy: ThermalPolicy) -> ThermalGuard<'_> {
    let guard = ThermalGuard::new(policy, platform.thermal, &platform.clock);
    #[cfg(feature = "alioth")]
    let guard = {
        let mut guard = guard;
        connect_clocks(&mut guard);
        guard
    };
    guard
}

/// Admits one run, preserving any prior cooldown or sensor fault.
pub fn admit(guard: &mut ThermalGuard<'_>, mode: &str, tokens: usize, max_ns: u64) -> bool {
    #[cfg(feature = "alioth")]
    crate::board::cpufreq::run_starting();
    let policy = guard.policy();
    match guard.begin_now(tokens, max_ns) {
        Ok(()) => {
            phase(Phase::Prefill);
            println!(
                "BMLLM: THERMAL ok mode={} state={} reason={} no_sensor_policy={} temp={}",
                mode,
                guard.state().as_str(),
                guard.reason(),
                policy.no_sensor.as_str(),
                Temp(guard.last_temperature_mc())
            );
            true
        }
        Err(refusal) => {
            println!(
                "BMLLM: THERMAL REFUSED mode={} reason={} state={} temp={} no_sensor_policy={}",
                mode,
                refusal.reason(),
                guard.state().as_str(),
                Temp(guard.last_temperature_mc()),
                policy.no_sensor.as_str()
            );
            if guard.state() == ThermalState::EmergencyStop {
                guard.finish_now();
            }
            false
        }
    }
}

pub fn begin<'a>(
    platform: &'a KernelPlatform,
    mode: &str,
    tokens: usize,
    max_ns: u64,
) -> Option<ThermalGuard<'a>> {
    let mut guard = new_guard(platform);
    admit(&mut guard, mode, tokens, max_ns).then_some(guard)
}

struct Temp(Option<i32>);

impl fmt::Display for Temp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            Some(value) => value.fmt(f),
            None => f.write_str("N/A"),
        }
    }
}

/// Prints the uniform stop line.
pub fn report_stop(guard: &ThermalGuard<'_>, mode: &str) {
    let (reason, temp) = guard.stop_fields();
    println!(
        "BMLLM: THERMAL STOP reason={} temp={} state={} mode={}",
        reason.map(|r| r.as_str()).unwrap_or("Unknown"),
        Temp(temp),
        guard.state().as_str(),
        mode
    );
}

/// The line a chat shows when the guard ended a reply. It names heat only
/// when heat was the cause.
pub fn stopped_line(reason: ThermalReason) -> String {
    let heat = matches!(
        reason,
        ThermalReason::OverTemperature
            | ThermalReason::RapidRise
            | ThermalReason::BrakeHot
            | ThermalReason::BrakeOvershoot
            | ThermalReason::BrakeStillRising
            | ThermalReason::BrakeUnconfirmed
            | ThermalReason::BrakeClockLost
    );
    let why = if heat {
        format!("the {DEVICE} got too hot")
    } else {
        String::from("safety check")
    };
    format!("(reply stopped: {why}, {})", reason.as_str())
}

/// Logs a thermal stop if present, ends the run, and records telemetry.
pub fn finish(guard: &mut ThermalGuard<'_>, mode: &str) {
    if guard.is_halted() {
        report_stop(guard, mode);
    }
    guard.finish_now();
    phase(Phase::Idle);
    let t = guard.telemetry();
    println!(
        "BMLLM: THERMAL summary mode={} last={} min={} max={} samples={} invalid={} throttle_events={} termination={}",
        mode,
        Temp(t.last_temp_mc),
        Temp(t.min_temp_mc),
        Temp(t.max_temp_mc),
        t.samples,
        t.invalid,
        t.throttle_events,
        t.termination.map(|r| r.as_str()).unwrap_or("none")
    );
    if t.brakes > 0 {
        println!("BMLLM: THERMAL brakes mode={} count={}", mode, t.brakes);
    }
}
