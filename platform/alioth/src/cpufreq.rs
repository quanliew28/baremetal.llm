//! Bare-metal CPU frequency control for alioth (SM8250 EPSS), opt-in.
//!
//! * `bmllm.cpufreq=probe` — read-only: per cluster, the frequency LUT,
//!   the requested index (PERF_STATE) and the frequency the hardware actually
//!   runs (DOMAIN_STATE, after LMh throttling), plus CPU temperatures.
//! * `bmllm.cpufreq=max` — probe, then request the top LUT entry on every
//!   cluster, with a thermal guard on the timer tick.
//! * `bmllm.cpufreq=<index>` — request that LUT index (clamped per cluster).
//!
//! Register facts (mainline `drivers/cpufreq/qcom-cpufreq-hw.c`, EPSS soc
//! data; facts only): domain bases `0x18591000/2000/3000` (CPUs 0-3, 4-6, 7),
//! `ENABLE +0x0`, `DOMAIN_STATE +0x20` (bits [7:0] = current L-value),
//! `FREQ_LUT +0x100` (40 x u32: src [31:30], lval [7:0]),
//! `PERF_STATE +0x320` (written with the desired LUT index; the EPSS
//! hardware sequences voltage (CPR) and applies LMh limits itself, so the
//! OS driver writes nothing else).
//!
//! * `bmllm.ramp=on` — with `max`/`<index>`: every run starts at the lowest row
//!   and speeds up only while the temperature rises slowly. It never allows a
//!   row the policy below would not.
//!
//! * `bmllm.brake=on` — with `max`/`<index>`: a rapid rise brakes to the
//!   lowest row before any emergency stop (`docs/phase25/THERMAL.md`). Off by
//!   default; combines with `bmllm.ramp=on`. The memory clock is not touched:
//!   the `bmllm.memclk` request can only be made at boot.
//! * `bmllm.governor=on` — the brake, plus the workload governor capping the
//!   row by phase, temperature and rise. Off by default.
//!
//! Thermal guard (`max`/index modes): every 0.5 s the timer tick reads the
//! hottest CPU TSENS sensor. At >= [`THROTTLE_C`] each cluster steps down
//! [`THROTTLE_STEP`] LUT entries; below [`RESTORE_C`] it steps back up
//! towards the target; at >= [`CRITICAL_C`] the failsafe resets the SoC.

// Domain index `d` addresses several parallel per-cluster tables.
#![allow(clippy::needless_range_loop)]

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};

use benchmark::brake::{ClockReadback, NO_CAP};
use benchmark::governor::{Governor, Phase, TickInput};
use platform_api::ThermalSensor;
use sm8250::epss::{EPSS_DOMAIN_BASES, XO_HZ};

/// CPU clusters plus the shared L3 cache, which on SM8250 is a fourth EPSS
/// domain (`qcom,devfreq-l3` in the alioth DT: en 0x18590000, ftbl +0x100,
/// perf +0x320 — the same layout as the CPU domains).
const BASES: [usize; DOMAINS] = [
    EPSS_DOMAIN_BASES[0],
    EPSS_DOMAIN_BASES[1],
    EPSS_DOMAIN_BASES[2],
    0x1859_0000,
];
const L3: usize = 3;
use sm8250::tsens::AliothCpuThermal;

use benchmark::thermal_guard::cpufreq_policy::{self as policy, FreqReason};
use benchmark::thermal_guard::{SensorError, ThermalState};

pub const THROTTLE_C: i32 = policy::THROTTLE_C;
pub const RESTORE_C: i32 = policy::RESTORE_C;
pub const CRITICAL_C: i32 = policy::CRITICAL_C;
pub const THROTTLE_STEP: u32 = policy::THROTTLE_STEP;
const DOMAINS: usize = 4;
const LUT_ROWS: usize = policy::LUT_ROWS;
const REG_ENABLE: usize = 0x000;
const REG_DOMAIN_STATE: usize = 0x020;
const REG_FREQ_LUT: usize = 0x100;
const REG_PERF_STATE: usize = 0x320;
const CLUSTER: [&str; DOMAINS] = ["silver cpu0-3", "gold cpu4-6", "prime cpu7", "L3 cache"];

static ACTIVE: AtomicBool = AtomicBool::new(false);
static TARGET: [AtomicU32; DOMAINS] = [const { AtomicU32::new(0) }; DOMAINS];
static CURRENT: [AtomicU32; DOMAINS] = [const { AtomicU32::new(0) }; DOMAINS];
static LAST_CHECK: AtomicU64 = AtomicU64::new(0);
static PEAK_C: AtomicU32 = AtomicU32::new(0);
static THROTTLES: AtomicU32 = AtomicU32::new(0);
static TICKS: AtomicU32 = AtomicU32::new(0);
static CHECKS: AtomicU32 = AtomicU32::new(0);
static NO_READING: AtomicU32 = AtomicU32::new(0);
/// Domains this boot actually wrote PERF_STATE for (only those are guarded).
static WRITTEN: [AtomicBool; DOMAINS] = [const { AtomicBool::new(false) }; DOMAINS];
/// LUT rows read from hardware at `configure` time; bounds every request.
static LUT_LEN: [AtomicU32; DOMAINS] = [const { AtomicU32::new(0) }; DOMAINS];
static MODE_STATE: AtomicU8 = AtomicU8::new(ThermalState::Ok as u8);
static TICK_STATE: AtomicU8 = AtomicU8::new(ThermalState::Ok as u8);
static mut THERMAL: Option<AliothCpuThermal> = None;
static RAMP_ON: AtomicBool = AtomicBool::new(false);
static RAMP_RESTART: AtomicBool = AtomicBool::new(false);
/// Only touched by the tick handler on the boot core.
static mut RAMP: policy::RiseRamp = policy::RiseRamp::new();
static GOVERNOR_ON: AtomicBool = AtomicBool::new(false);
static BRAKE_ON: AtomicBool = AtomicBool::new(false);
static GOVERNOR_RESTART: AtomicBool = AtomicBool::new(false);
/// Only touched by the tick handler on the boot core.
// SAFETY: the only reference is made in `on_tick`, which runs in the timer IRQ
// of the boot core; secondary cores never unmask IRQs and IRQs do not nest.
static mut GOVERNOR: Governor = Governor::tuned();
static PHASE: AtomicU8 = AtomicU8::new(Phase::Idle as u8);
static BRAKE_CAP: AtomicU32 = AtomicU32::new(NO_CAP);
/// A PERF_STATE write did not read back: the clocks are not under control.
static WRITE_FAILED: AtomicBool = AtomicBool::new(false);

fn read32(domain: usize, off: usize) -> u32 {
    // SAFETY: BASES[domain] + off (< 0x1000) is an EPSS domain
    // register block from the alioth DT / mainline sm8250.dtsi, inside the
    // default Device-nGnRE map; aligned 32-bit read.
    unsafe { crate::mmio::read32(BASES[domain] + off) }
}

fn write_perf_state(domain: usize, index: u32) {
    // SAFETY: as `read32`; PERF_STATE takes a LUT index (bounded by the
    // caller to a valid row of this domain's LUT). Only reached when the boot
    // asked for `bmllm.cpufreq=max|<index>`.
    unsafe {
        crate::mmio::write32(BASES[domain] + REG_PERF_STATE, index);
    }
    CURRENT[domain].store(index, Ordering::Release);
    if read32(domain, REG_PERF_STATE) != index {
        WRITE_FAILED.store(true, Ordering::Release);
    }
}

fn lut_khz(row: u32) -> Option<u32> {
    // The fixed-rate row is 300 MHz on SM8250.
    sm8250::epss::lut_row_khz(row, XO_HZ, 300_000)
}

/// Highest row `bmllm.l3=` may ask for: the row the boot loader hands over
/// with on this phone (1324 MHz), so the option never exceeds a rate the
/// hardware already runs at before the kernel starts.
const L3_ROW_MAX: u32 = 10;

/// L3 row to aim for: `bmllm.l3=<row>` when it is a valid row up to
/// [`L3_ROW_MAX`], else `default` (the row `bmllm.cpufreq` gives every
/// domain). The brake, the governor and the thermal policy lower it as before.
fn l3_target(bootargs: Option<&str>, default: u32, len: usize) -> u32 {
    bootargs
        .and_then(|a| {
            a.split_whitespace()
                .find_map(|t| t.strip_prefix("bmllm.l3="))
        })
        .and_then(|v| v.parse::<u32>().ok())
        .filter(|&row| row <= L3_ROW_MAX && (row as usize) < len)
        .unwrap_or(default)
}

/// Number of valid LUT rows (mainline stops at the first repeated frequency).
fn lut_len(domain: usize) -> usize {
    let mut prev = 0u32;
    for i in 0..LUT_ROWS {
        let khz = lut_khz(read32(domain, REG_FREQ_LUT + 4 * i)).unwrap_or(0);
        if khz == 0 || (i > 0 && khz == prev) {
            return i;
        }
        prev = khz;
    }
    LUT_ROWS
}

fn row_khz(domain: usize, index: u32, len: usize) -> u32 {
    if index as usize >= len {
        return 0;
    }
    lut_khz(read32(domain, REG_FREQ_LUT + 4 * index as usize)).unwrap_or(0)
}

fn running_khz(domain: usize) -> u32 {
    if domain == L3 {
        // No DOMAIN_STATE for the L3 domain: report the requested row.
        return row_khz(domain, read32(domain, REG_PERF_STATE), lut_len(domain));
    }
    let lval = (read32(domain, REG_DOMAIN_STATE) & 0xff) as u64;
    (XO_HZ * lval / 1000) as u32
}

fn load_state(source: &AtomicU8) -> ThermalState {
    match source.load(Ordering::Acquire) {
        state if state == ThermalState::Warning as u8 => ThermalState::Warning,
        state if state == ThermalState::Throttled as u8 => ThermalState::Throttled,
        state if state == ThermalState::EmergencyStop as u8 => ThermalState::EmergencyStop,
        state if state == ThermalState::Cooldown as u8 => ThermalState::Cooldown,
        state if state == ThermalState::SensorFault as u8 => ThermalState::SensorFault,
        state if state == ThermalState::Braking as u8 => ThermalState::Braking,
        _ => ThermalState::Ok,
    }
}

/// A guarded run is about to start: the ramp (if on) begins again at the next
/// tick check.
pub fn run_starting() {
    RAMP_RESTART.store(true, Ordering::Release);
    governor_run_starting();
}

/// The guard admitted or is about to admit a run: a governor fault latched by
/// an earlier run is cleared (the guard keeps its own latched faults).
pub fn governor_run_starting() {
    GOVERNOR_RESTART.store(true, Ordering::Release);
}

/// Tells the governor what the kernel is doing. A no-op unless it is on.
pub fn set_phase(phase: Phase) {
    PHASE.store(phase as u8, Ordering::Release);
}

fn load_phase() -> Phase {
    match PHASE.load(Ordering::Acquire) {
        p if p == Phase::Prefill as u8 => Phase::Prefill,
        p if p == Phase::Decode as u8 => Phase::Decode,
        p if p == Phase::Sustained as u8 => Phase::Sustained,
        p if p == Phase::Loading as u8 => Phase::Loading,
        _ => Phase::Idle,
    }
}

/// True when this boot opted in to the brake (`bmllm.brake=on` or
/// `bmllm.governor=on`).
pub fn brake_on() -> bool {
    BRAKE_ON.load(Ordering::Acquire)
}

/// Row cap held by the thermal brake; the tick applies it.
pub fn set_brake_cap(cap: u32) {
    BRAKE_CAP.store(cap, Ordering::Release);
}

/// Whether the clocks are under control and confirmed at the lowest row by
/// DOMAIN_STATE. The L3 domain has no DOMAIN_STATE and is not part of the
/// confirmation.
pub fn brake_readback() -> ClockReadback {
    if !brake_on() || !ACTIVE.load(Ordering::Acquire) || WRITE_FAILED.load(Ordering::Acquire) {
        return ClockReadback::Uncontrolled;
    }
    let mut low = true;
    let mut top_row = 0;
    for d in 0..L3 {
        if !WRITTEN[d].load(Ordering::Acquire) {
            return ClockReadback::Uncontrolled;
        }
        top_row = top_row.max(TARGET[d].load(Ordering::Acquire));
        let floor = row_khz(d, 0, LUT_LEN[d].load(Ordering::Acquire) as usize);
        let running = running_khz(d);
        low &= CURRENT[d].load(Ordering::Acquire) == 0 && running > 0 && running <= floor;
    }
    ClockReadback::Controlled { low, top_row }
}

/// Requested row and running MHz of the three CPU clusters.
pub fn cluster_clocks() -> [(u32, u32); L3] {
    core::array::from_fn(|d| (CURRENT[d].load(Ordering::Acquire), running_khz(d) / 1000))
}

/// Receives transitions from the active mode without performing MMIO.
pub fn set_guard_state(state: ThermalState) {
    // Hold the emergency cap throughout cooldown until the guard observes
    // a cool sample and transitions out of cooldown.
    if state != ThermalState::Cooldown || !policy::guard_stops_frequency(load_state(&MODE_STATE)) {
        MODE_STATE.store(state as u8, Ordering::Release);
    }
}

/// Current frequency-guard state, readable by kernel modes and diagnostics.
pub fn guard_state() -> ThermalState {
    let tick = load_state(&TICK_STATE);
    let mode = load_state(&MODE_STATE);
    if policy::guard_stops_frequency(tick) || mode == ThermalState::Ok {
        tick
    } else {
        mode
    }
}

/// Validated hottest-CPU reading in milli-Celsius for the tick guard.
fn hottest_mc() -> Result<i32, SensorError> {
    // SAFETY: as `hottest_c`.
    let thermal = unsafe { (*core::ptr::addr_of!(THERMAL)).as_ref() };
    thermal
        .and_then(|t| t.read_millicelsius())
        .ok_or(SensorError::Unavailable)
}

fn hottest_c() -> Option<i32> {
    // SAFETY: THERMAL is written once in `configure` before ACTIVE is set
    // (Release) and only read afterwards.
    let thermal = unsafe { (*core::ptr::addr_of!(THERMAL)).as_ref()? };
    thermal.read_millicelsius().map(|m| m / 1000)
}

fn report(tag: &str) {
    for d in 0..DOMAINS {
        let index = read32(d, REG_PERF_STATE);
        crate::uart::print(format_args!(
            "BMLLM: cpufreq {} {}: requested idx {} = {} MHz, running {} MHz\n",
            tag,
            CLUSTER[d],
            index,
            row_khz(d, index, lut_len(d)) / 1000,
            running_khz(d) / 1000
        ));
    }
    if let Some(t) = hottest_c() {
        crate::uart::print(format_args!(
            "BMLLM: cpufreq {} hottest CPU sensor {} C\n",
            tag, t
        ));
    }
}

/// Reads `bmllm.cpufreq=…`; call after the timer and failsafe are set up.
pub fn configure(bootargs: Option<&str>) {
    let Some(mode) = bootargs.and_then(|a| {
        a.split_whitespace()
            .find_map(|t| t.strip_prefix("bmllm.cpufreq="))
    }) else {
        return;
    };
    // SAFETY: the TSENS blocks are in the default Device map; single-threaded
    // boot, written before ACTIVE publishes it.
    unsafe {
        *core::ptr::addr_of_mut!(THERMAL) = AliothCpuThermal::new().ok();
    }
    let lengths: [usize; DOMAINS] = core::array::from_fn(lut_len);
    for d in 0..DOMAINS {
        let enabled = read32(d, REG_ENABLE) & 1;
        let len = lengths[d];
        crate::uart::print(format_args!(
            "BMLLM: cpufreq {} enable={} lut_rows={} MHz:",
            CLUSTER[d], enabled, len
        ));
        for i in 0..len {
            crate::uart::print(format_args!(" {}", row_khz(d, i as u32, len) / 1000));
        }
        crate::uart::print(format_args!("\n"));
    }
    report("handoff");
    if lengths
        .iter()
        .all(|&len| policy::target_index(mode, len).is_none())
    {
        return;
    }
    let sample = hottest_mc();
    if !policy::can_request_frequency(sample) {
        TICK_STATE.store(sample_state(sample) as u8, Ordering::Release);
        crate::uart::print(format_args!(
            "BMLLM: cpufreq refused: no plausible cool sensor reading ({:?}); keeping firmware frequency\n",
            sample
        ));
        return;
    }
    let ramp = bootargs.is_some_and(|a| a.split_whitespace().any(|t| t == "bmllm.ramp=on"));
    RAMP_ON.store(ramp, Ordering::Release);
    let has = |token| bootargs.is_some_and(|a| a.split_whitespace().any(|t| t == token));
    let governor = has("bmllm.governor=on");
    GOVERNOR_ON.store(governor, Ordering::Release);
    BRAKE_ON.store(governor || has("bmllm.brake=on"), Ordering::Release);
    let mut any = false;
    for d in 0..DOMAINS {
        if read32(d, REG_ENABLE) & 1 == 0 {
            continue;
        }
        if let Some(index) = policy::target_index(mode, lengths[d]) {
            let index = if d == L3 {
                l3_target(bootargs, index, lengths[d])
            } else {
                index
            };
            TARGET[d].store(index, Ordering::Release);
            let index = if ramp || governor { 0 } else { index };
            LUT_LEN[d].store(lengths[d] as u32, Ordering::Release);
            WRITTEN[d].store(true, Ordering::Release);
            write_perf_state(d, index);
            any = true;
        }
    }
    if !any {
        return;
    }
    ACTIVE.store(true, Ordering::Release);
    // Let the EPSS sequencer settle (voltage first, then PLL), then report.
    let hz = crate::timer::read_frequency();
    let start = crate::timer::counter_value();
    while crate::timer::counter_value().wrapping_sub(start) < hz / 20 {
        core::hint::spin_loop();
    }
    report("set");
}

/// True when the tick guard is armed and the hottest CPU sensor is cool enough
/// for a frequency request.
pub fn guard_running_cool() -> bool {
    ACTIVE.load(Ordering::Acquire) && policy::can_request_frequency(hottest_mc())
}

fn sample_state(sample: Result<i32, SensorError>) -> ThermalState {
    match policy::decide(sample, 0, 0, 1).reason {
        FreqReason::SensorFault | FreqReason::ImplausibleTemp => ThermalState::SensorFault,
        FreqReason::Critical => ThermalState::EmergencyStop,
        FreqReason::Throttle => ThermalState::Throttled,
        _ if !policy::can_request_frequency(sample) => ThermalState::Warning,
        _ => ThermalState::Ok,
    }
}

/// Timer-tick thermal guard (every 0.5 s while a target is set).
pub fn on_tick() {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
    TICKS.fetch_add(1, Ordering::Relaxed);
    let now = crate::timer::counter_value();
    let hz = crate::timer::read_frequency();
    let last = LAST_CHECK.load(Ordering::Relaxed);
    if now.wrapping_sub(last) < hz / 2 {
        return;
    }
    LAST_CHECK.store(now, Ordering::Relaxed);
    CHECKS.fetch_add(1, Ordering::Relaxed);
    let sample = hottest_mc();
    TICK_STATE.store(sample_state(sample) as u8, Ordering::Release);
    match sample {
        Ok(mc) => {
            if mc > 0 {
                PEAK_C.fetch_max((mc / 1000) as u32, Ordering::Relaxed);
            }
        }
        Err(_) => {
            NO_READING.fetch_add(1, Ordering::Relaxed);
        }
    }
    let mode_state = load_state(&MODE_STATE);
    let cap = if RAMP_ON.load(Ordering::Acquire) {
        // SAFETY: only the timer tick on the boot core reaches this, and the
        // tick does not nest.
        let ramp = unsafe { &mut *core::ptr::addr_of_mut!(RAMP) };
        if RAMP_RESTART.swap(false, Ordering::AcqRel) {
            ramp.restart();
        }
        ramp.update(sample)
    } else {
        u32::MAX
    };
    let cap = cap.min(BRAKE_CAP.load(Ordering::Acquire));
    let cap = if GOVERNOR_ON.load(Ordering::Acquire) {
        // SAFETY: as `RAMP`: boot core tick only, no nesting.
        let governor = unsafe { &mut *core::ptr::addr_of_mut!(GOVERNOR) };
        if GOVERNOR_RESTART.swap(false, Ordering::AcqRel) {
            governor.clear_fault();
        }
        let now_ns = (u128::from(now) * 1_000_000_000 / u128::from(hz.max(1))) as u64;
        // Measured memory demand is not available, and the memory clock
        // cannot be changed at run time, so `fast_memory` is not used.
        let proposal = governor.tick(TickInput {
            now_ns,
            sample,
            guard_state: mode_state,
            phase: load_phase(),
            bandwidth_demand_mb_s: None,
            utilization_permille: None,
        });
        cap.min(proposal.row_cap)
    } else {
        cap
    };
    let mut reset = false;
    for d in 0..DOMAINS {
        if !WRITTEN[d].load(Ordering::Acquire) {
            continue;
        }
        let cur = CURRENT[d].load(Ordering::Acquire);
        let target = TARGET[d].load(Ordering::Acquire);
        let len = LUT_LEN[d].load(Ordering::Acquire) as usize;
        let decision = policy::decide_with_guard_state(mode_state, sample, cur, target, len);
        reset |= decision.reset;
        let wanted = decision.index.unwrap_or(cur).min(cap);
        if decision.index.is_some() || wanted != cur {
            let index = wanted;
            if index != cur {
                write_perf_state(d, index);
                if matches!(decision.reason, FreqReason::Throttle) {
                    THROTTLES.fetch_add(1, Ordering::Relaxed);
                }
            }
            if matches!(
                decision.reason,
                FreqReason::SensorFault | FreqReason::ImplausibleTemp | FreqReason::GuardStop
            ) && !FAULT_LOGGED.swap(true, Ordering::Relaxed)
            {
                crate::uart::try_print(format_args!(
                    "BMLLM: cpufreq dropped to lowest LUT row reason={:?}\n",
                    decision.reason
                ));
            }
        }
    }
    if reset {
        crate::uart::try_print(format_args!(
            "BMLLM: cpufreq CRITICAL >= {} C; failsafe reset\n",
            CRITICAL_C
        ));
        crate::failsafe::system_reset_now();
    }
}

static FAULT_LOGGED: AtomicBool = AtomicBool::new(false);

/// One-line summary for the end of a run.
pub fn summary() {
    if !ACTIVE.load(Ordering::Acquire) {
        return;
    }
    crate::uart::print(format_args!(
        "BMLLM: cpufreq summary peak={} C throttle_steps={} ticks={} checks={} no_reading={}\n",
        PEAK_C.load(Ordering::Relaxed),
        THROTTLES.load(Ordering::Relaxed),
        TICKS.load(Ordering::Relaxed),
        CHECKS.load(Ordering::Relaxed),
        NO_READING.load(Ordering::Relaxed)
    ));
    report("end");
}

/// Appends ` temp=..C MHz=silver/gold/prime` (running clocks) to the current
/// console line; used by the kernel soak mode.
pub fn print_status_suffix() {
    let t = hottest_c().unwrap_or(-1);
    crate::uart::print(format_args!(
        " temp={}C MHz={}/{}/{} L3={} throttle_steps={}",
        t,
        running_khz(0) / 1000,
        running_khz(1) / 1000,
        running_khz(2) / 1000,
        running_khz(L3) / 1000,
        THROTTLES.load(Ordering::Relaxed)
    ));
}

#[cfg(test)]
mod tests {
    use super::l3_target;

    #[test]
    fn l3_row_follows_the_cpu_row_unless_a_valid_row_is_given() {
        assert_eq!(l3_target(None, 3, 14), 3);
        assert_eq!(l3_target(Some("bmllm.cpufreq=3"), 3, 14), 3);
        assert_eq!(l3_target(Some("bmllm.cpufreq=3 bmllm.l3=10"), 3, 14), 10);
        assert_eq!(l3_target(Some("bmllm.l3=0"), 3, 14), 0);
        for bad in ["bmllm.l3=11", "bmllm.l3=max", "bmllm.l3=-1", "bmllm.l3="] {
            assert_eq!(l3_target(Some(bad), 3, 14), 3, "{bad}");
        }
        assert_eq!(l3_target(Some("bmllm.l3=10"), 3, 8), 3);
    }
}
