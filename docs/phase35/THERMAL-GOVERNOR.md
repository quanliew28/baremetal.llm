# Thermal governor (brief 35.3 to 35.6)

Audit of 2026-12-25, from the source. No stop or threshold is proposed to be weakened.

## Layers today

| Layer | Rate | Limits | Source |
|---|---|---|---|
| Run guard | 1 s | warn 60, throttle 65, stop 70 C; stop on +8 C in 10 s; 60 s cool-down, resume below 55 C (chat: at once below 50 C) | `crates/benchmark/src/thermal_guard.rs:42` |
| Brake (`bmllm.brake=on`) | 250 ms | rapid rise drops to row 0 first; stops at 65 C while braking, +3 C overshoot, 3 brakes per run | `crates/benchmark/src/brake.rs:13`, `docs/phase25/THERMAL.md` |
| Workload governor (`bmllm.governor=on`) | 0.5 s | row cap by phase, temperature and rise | `crates/benchmark/src/governor.rs:31`, `docs/phase22/governor.md` |
| Clock tick (`bmllm.cpufreq=`) | 0.5 s | step down at 85 C, restore below 75 C, reset at 100 C | `thermal_guard.rs:1137`, `cpufreq.rs:287` |
| GPU pacing | per 256 submissions | slower at 62 C, faster at 58 C, half at 63.5 C | `platform/alioth/src/gpu/compute.rs:22` |
| GPU run limits | | start below 60, stop at 65 C | `crates/gpu-runner/src/heat.rs:5` |
| Hung GPU | tick | reset when 65 C or unreadable | `platform/alioth/src/failsafe.rs:192` |

States (`thermal_guard.rs:63`): `Ok`, `Warning`, `Throttled`, `Braking`, `EmergencyStop`, `Cooldown`, `SensorFault`.
No sensor: refused, unless `bmllm.thermal=allow-nosensor` (256 tokens, 30 s).

## Limits of the present design

- **Die sensors only** (hottest of TSENS0 1 to 14 for the CPU; two GPU sensors). No battery, skin or PMIC temperature.
- **Slowing needs clock control.** With `bmllm.cpufreq`, a `Throttled` run guard (65 C) makes the tick step each
  domain down 3 rows (`thermal_guard.rs:1365`, `cpufreq.rs:473`). The run still stops
  at 70 C.
- Without `bmllm.cpufreq`, clocks are whatever the boot loader left, and the only actions are stop and refuse.
- Trend is one rise over 10 s; there is no slow-heating (body) estimate.
- The run guard is read between layers. A hung main loop leaves only the tick guard, which exists only with
  `bmllm.cpufreq`, and the watchdog, only with `bmllm.wdt=on`.
- Idle heat: core 0 spins while waiting.
- No sustained bare-metal test on the current kernel (the recorded 30 min soak is stories15M, 2026-12-17).

## Mapping to the states of 35.4

| 35.4 | Today | To add |
|---|---|---|
| NORMAL | `Ok` | nothing |
| WARM | `Warning` (60 C) | 2 C hysteresis on leaving |
| THROTTLED | `Throttled` (65 C) | already steps the row down with clock control; add hysteresis |
| COOLDOWN | `Cooldown` | nothing |
| CRITICAL | `EmergencyStop` | nothing |
| SENSOR_UNAVAILABLE | `SensorFault` / no-sensor refusal | one name on screen and in logs |
| (kept) | `Braking` | |

Inputs of 35.4: absolute temperature, trend and sensor freshness (implausible and lost readings) exist. Sustained load
exists only as the governor's phase. Accelerator activity is separate GPU pacing. Battery temperature and external
power are unavailable. Memory pressure and profile are not inputs.

## Proposed order

1. Hysteresis, in `benchmark`, with host tests from recorded traces.
2. Show state, temperature and clocks on the System page.
3. Profiles as fixed ceilings handed to the governor.
4. Battery temperature, only after a read-only SPMI driver exists.

Every change keeps: 70 C stop, rapid-rise stop, sensor-loss stop, 100 C reset, watchdog and deadline. Phone checks must
use the existing arguments (`bmllm.cpufreq=max bmllm.governor=on bmllm.wdt=on bmllm.failsafe=reset
bmllm.deadline=900`) and compare the trace lines before and after.
