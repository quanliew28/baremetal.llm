# Thermal safety for the bare-metal edition (Agent C, Phase 12; updated Phase 16)

> For Android battery stops and worker policies see [sustained operation](PERFORMANCE.md#sustained-operation) and [adaptive scheduling](phase42/README.md). The kernel guard below uses separate sensor inputs.

Status note: this is the Phase 12 design document, retained with Phase 16
corrections. The current policy is the fail-closed `thermal_guard`
(`crates/benchmark/src/thermal_guard.rs`, `kernel/src/thermal.rs`, see
`docs/phase16/thermal-safety.md`) wired into infer, chat, bench, soak and
TUI; `bmllm.thermal=allow-nosensor` is the only logged bounded no-sensor
opt-in. EPSS is no longer observation-only: `bmllm.cpufreq=max|<index>` is an
opt-in, fail-closed frequency controller (`platform/alioth/src/cpufreq.rs`),
and `bmllm.cpufreq=probe` remains read-only. TSENS and EPSS were read and
requested in committed 2026-12-16 physical logs
(`benchmarks/results/alioth-baremetal/2026-12-16-cpufreq/`), but the Phase 16
thermal-limit acceptance and touchscreen remain open.

Verification levels at Phase 16:

| Area | Level actually verified |
|---|---|
| TSENS status decoding (`decode_status`, sign extension, VALID) | HOST TESTED unit tests (`cargo test -p sm8250 tsens`) |
| `ThermalGuard` admission, stops, cooldown, hook, frequency policy | HOST TESTED mocked tests (`cargo test -p benchmark thermal_guard`) |
| TSENS MMIO reads on alioth | PHYSICAL (committed 2026-12-16 logs); Phase 16 guard fault paths still BLOCKED on a device window |
| EPSS read/probe and opt-in `max` requests | PHYSICAL (committed `2026-12-16-cpufreq` results); fail-closed transition validation BLOCKED |
| Bare-metal thermal-limit stop, sensor-loss and cool-down response | BLOCKED (device test window) |

## 1. Qualcomm TSENS v2 (read-only)

Sources (pinned): Linux v6.12 commit
`adc218676eef25575469234709c2d87185ca223a`,
`drivers/thermal/qcom/tsens-v2.c`, `drivers/thermal/qcom/tsens.c`,
`drivers/thermal/qcom/tsens.h`,
`Documentation/devicetree/bindings/thermal/qcom-tsens.yaml`, and
`arch/arm64/boot/dts/qcom/sm8250.dtsi`. Alioth addresses are also listed in
`docs/hardware/raw/proc-iomem.txt` lines 42-46 and the vendor DTB capture
(`compatible = "qcom,tsens24xx"`, same physical windows).

### Register layout used (TSENS v2)

| Region | Offset | Register | Use |
|---|---|---|---|
| SROT | `+0x00` | `HW_VER` | major [31:28] (must be 2), minor [27:16], step [15:0] |
| SROT | `+0x04` | `CTRL` | `TSENS_EN` bit 0; read only |
| TM | `+0x00a0 + 4*n` | `Sn_STATUS` | sensor `n` (0..15) |
| TM | `+0x00e4` | `TRDY` | bit 0 = temperature data ready; read only |

`Sn_STATUS` fields:

* `LAST_TEMP` bits [11:0] - 12-bit two's-complement deci-Celsius
  (`sign_extend_12(raw) * 100` gives milliCelsius),
* `VALID` bit 21,
* status bits 16..20 (`MIN/LOWER/UPPER/CRITICAL/MAX`), not used.

No configuration register (enable, reset, interrupt, threshold, calibration)
is ever written. If the SROT `TSENS_EN` bit is clear at handoff, the driver
returns `None`, which surfaces as `N/A`; it does not try to enable TSENS. A
sensor with `VALID == 0` or `TRDY == 0` also returns `None`.

### Alioth controllers

| Controller | TM base | SROT base | Sensors (`#qcom,sensors`) | Notes |
|---|---|---|---|---|
| TSENS0 | `0x0c263000` | `0x0c222000` | 16 | CPU clusters, cluster0/1, AOSS0, GPU-top |
| TSENS1 | `0x0c265000` | `0x0c223000` | 9 | AOSS1, WLAN, video, mem, q6-hvx, camera, compute, NPU, GPU-bottom |

Mainline `sm8250.dtsi` gives the windows as `reg = <TM 0x1ff>, <SROT 0x1ff>`
and the bindings `"qcom,sm8250-tsens", "qcom,tsens-v2"`. The vendor DTB uses
`"qcom,tsens24xx"` with a 4-byte SROT window and the same bases.

### Sensor-id -> thermal-zone mapping (mainline `sm8250.dtsi`)

| Controller/id | Thermal zone | Class |
|---|---|---|
| TSENS0 0 | `aoss0-thermal` | Always-on subsystem |
| TSENS0 1..=4 | `cpu0-thermal` .. `cpu3-thermal` | Little cores (A55) |
| TSENS0 5 | `cluster0-thermal` | Little cluster |
| TSENS0 6 | `cluster1-thermal` | Big cluster |
| TSENS0 7..=10 | `cpu4-top-thermal` .. `cpu7-top-thermal` | Big/prime cores (top) |
| TSENS0 11..=14 | `cpu4-bottom-thermal` .. `cpu7-bottom-thermal` | Big/prime cores (bottom) |
| TSENS0 15 | `gpu-top-thermal` | GPU |
| TSENS1 0 | `aoss1-thermal` | Always-on subsystem |
| TSENS1 1 | `wlan-thermal` | WLAN |
| TSENS1 2 | `video-thermal` | Video |
| TSENS1 3 | `mem-thermal` | DDR/memory |
| TSENS1 4 | `q6-hvx-thermal` | DSP |
| TSENS1 5 | `camera-thermal` | Camera |
| TSENS1 6 | `compute-thermal` | Compute DSP |
| TSENS1 7 | `npu-thermal` | NPU |
| TSENS1 8 | `gpu-bottom-thermal` | GPU |

This mapping comes from the pinned mainline DTS; the vendor Android zone list
uses different zone names/counts (93 zones, including PMIC ADC zones). The
ID-to-CPU-cluster mapping on the physical unit is therefore **unverified**
until read on hardware.

`AliothCpuThermal` implements `platform_api::ThermalSensor` and returns the
hottest valid reading among TSENS0 ids `1..=14` (`CPU_SENSORS`). It does not
read PMIC/battery sensors (those would be separate drivers) and does not read
TSENS1.

### Trip points and the 70 °C default

* Mainline `sm8250.dtsi` CPU zones: passive trips at **90 °C** and **95 °C**,
  critical at **110 °C** (many non-CPU zones have a `hot` trip at 90 °C and
  critical at 110 °C).
* Vendor alioth DTB thermal-zone trips: passive cpufreq trip at **75 °C**
  (`0x124f8` = 75000, hysteresis `0x1388` = 5000) and passive/critical at
  **110 °C** (`0x1adb0` = 110000).
* Phase 0 live samples: CPU ~34.5 °C, battery 32.2 °C, GPU ~31.8 °C.

`ThermalGate` defaults to **70 °C** (`70_000` milliCelsius), 5 °C below the
earliest vendor 75 °C passive trip and far below the 110 °C critical trip. The
policy does not know the skin temperature and is deliberately conservative;
the actual safety margin on hardware is unverified.

## 2. Legacy ThermalGate policy (`crates/benchmark/src/thermal_gate.rs`)

**Phase 16 supersedes this for run admission/stopping.** Kernel modes and the
TUI use `crates/benchmark/src/thermal_guard.rs` through `kernel/src/thermal.rs`
(fail-closed admission, implausibility checks, rolling rise, cooldown and
uniform `BMLLM: THERMAL ...` diagnostics); the legacy `ThermalGate` remains in
the crate and is still exercised by Phase 16 C reliability tests. The summary
below describes the legacy gate only.

`no_std`, no allocation. Pure logic over `platform_api::{Clock, ThermalSensor}`
so the bare-metal board and the TUI/benchmark runner can share it.

Defaults (`ThermalLimits::default()`):

| Field | Default |
|---|---|
| `max_millicelsius` | 70_000 (70 °C) |
| `max_rise_millicelsius` | 8_000 (8 °C) |
| `rise_window_ns` | 10 s |
| `poll_interval_ns` | 1 s |
| `cool_down_ns` | 60 s |
| `resume_below_millicelsius` | 55_000 (55 °C) |
| `no_sensor_max_tokens` / `no_sensor_max_ns` | 256 / 30 s |

### Admission

`begin_run(now_ns, requested_tokens, requested_ns)` (or `begin_run_now`) reads
the sensor once and:

* **No validated sensor** (`None` sensor, disabled TSENS, or `None` reading):
  allows only `requested_tokens <= 256` **and** `requested_ns <= 30 s`;
  otherwise returns `Admission::Refused(ThermalRefusal::NoValidatedSensor)`.
  Admitted runs are marked `bounded = true` and capped at those limits.
* **Sensor present and `>= max_millicelsius`**: refuses with
  `ThermalRefusal::OverTemperature`.
* **Sensor present and below limit**: allows and arms the gate with the
  requested token/time budget.

`note_token()` counts generated tokens; exceeding the budget latches
`ThermalStop::TokenBudget` and returns `false`.

### Runtime cancellation / `StepHook`

`ThermalGate` implements `inference_core::StepHook`; `between_layers(layer)`
reads the clock and calls `check(now_ns)`. It returns `false` to cancel
inference between layers when any of these latch:

| `ThermalStop` | Condition |
|---|---|
| `TimeBudget` | `now >= start + admitted duration` (checked every layer) |
| `TokenBudget` | generated tokens > admitted token budget |
| `OverTemperature` | polled temperature `>= max_millicelsius` |
| `RapidRise` | temperature rose `>= max_rise_millicelsius` over `rise_window_ns` |
| `SensorLost` | sensor read `None` mid-run after a valid start reading |

Sensor reads are throttled to one per `poll_interval_ns` (the clock check and
token check still run every layer). The rise baseline resets after each
completed window if the rise was below threshold. `stop_reason()` exposes the
latched reason.

### Cool-down between repetitions

`end_run(now_ns)` records the repetition end. `cooldown_remaining_ns(now_ns,
temp_mc)` returns the remaining portion of `cool_down_ns`; if the time has
elapsed but the temperature is still above `resume_below_millicelsius`, it
returns one `poll_interval_ns` so the caller re-polls before starting.
`ready_for_next_rep(now_ns)` checks both. The bare-metal runner/TUI should
call `begin_run`/`note_token`/`between_layers`/`end_run` and sleep for the
reported cool-down.

### Tests

Nine host tests cover: no-sensor bounded admission and time stop; hot-sensor
refusal; over-temperature cancellation through `StepHook::between_layers`;
rapid rise including baseline reset; sensor loss mid-run; poll-interval
throttling (sensor read count); token budget; cool-down with resume
temperature; and state reset.

## 3. CPU frequency observation and opt-in control (Phase 12 observer; Phase 16 control)

`CNTFRQ_EL0`/`CNTPCT_EL0` are the generic timer only and say nothing about
the CPU clock. Bare metal has no OS cpufreq policy, no schedutil, no thermal
cooling maps and no clock framework.

What *is* readable is the Qualcomm EPSS hardware block (mainline
`drivers/cpufreq/qcom-cpufreq-hw.c`, `epss_soc_data`; `sm8250.dtsi`
`cpufreq@18591000`):

* domains: `0x18591000` (CPUs 0-3), `0x18592000` (CPUs 4-6), `0x18593000`
  (CPU 7), each 0x1000 bytes;
* `+0x000` ENABLE bit 0 (checked; never written);
* `+0x100` FREQ_LUT, 40 rows x 4 bytes: `src` [31:30], `lval` [7:0];
  `src != 0` -> `xo_hz * lval / 1000` kHz, `src == 0` ->
  `(alternate_clock / 2) / 1000` kHz;
* `+0x320` PERF_STATE: current LUT index (read-only).

`drivers/sm8250/src/epss.rs` implements the read-only `CpuFrequency`
observer (`EpssFreq`, `current_khz(cpu)`), reporting a requested LUT rate;
production alioth records currently leave the benchmark frequency source
unset (`None`, recorded as `null`) rather than reporting that as measured
clock. It needs the XO rate (19.2 MHz on SM8250, `XO_HZ`) and the
alternate/GPLL0 rate from the caller because bare metal has no clock
framework; if a rate is unknown the call returns `None` (`N/A`). If the
domain's ENABLE bit is clear it returns `None`.

Phase 16's opt-in controller in `platform/alioth/src/cpufreq.rs` (bootarg
`bmllm.cpufreq=max|<index>`, default leaves firmware state untouched) uses
`benchmark::thermal_guard::cpufreq_policy`, refuses to raise clocks without a
plausible TSENS reading below 75 °C, clamps requests to hardware-read LUTs,
steps down on sensor fault / 85 °C / mode throttle, and requests row 0 on
critical or mode emergency stop. It is documented with tests in
`docs/phase16/thermal-safety.md`; hardware transition timing is still
BLOCKED on a device window.

The shared L3 cache gets the same LUT row as the CPU clusters, so a low CPU row
also gives a slow cache (row 3: 614 MHz). `bmllm.l3=<0..10>` (diagnostic, only
with `bmllm.cpufreq`) aims for another L3 row; row 10, 1324 MHz, is what the
boot loader hands over with. The brake, governor and policy still lower it. The
phone's own device tree pairs Gold 1056 / Prime 1190 MHz with up to 1017 MHz of
L3 (row 7), and Gold 1766 / Prime 1977 MHz with 1324 MHz (row 10).

Recommendation for measurements at a low CPU row: `bmllm.cpufreq=3
bmllm.l3=7 bmllm.memclk=2092`. Both stay off by default. Heat risk: at CPU
row 3, Qwen3.5-0.8B Q4_K_M read its hottest sensor at 54.6 C (L3 row 3),
55.8 C (row 7) and 57.0 C (row 10) on 2048 tokens, short runs with different
start temperatures, so long-run heat is unmeasured
(`benchmarks/results/alioth-baremetal/phase25-hardware/2026-12-23-l3-clock`).
`bmllm.memclk` has no run-time brake: the request is made once, at boot, and
only a reset drops it. Temperature limits are the same with either argument.

### Prompt chunk and response time

CPU sessions read a prompt in chunks of 16 to 64 tokens
(`inference_core::prefill_batch_for`; `bmllm.batch=<16..128>` overrides it).
Stop and the mode thermal check run before each layer of a chunk, so the gap
between two checks grows with the chunk: at 60 tokens/s on 24 layers, about
11 ms at 16 and 44 ms at 64. These are calculations, not measurements. The
timer-tick guard (every 0.5 s) does not depend on the chunk. Accelerator and
paged sessions keep 16.

Confounder for Android-vs-bare-metal comparisons: with no OS governor, the
EPSS perf state is whatever firmware/ABL selected or the hardware autonomous
DVFS last chose, and there is no thermal throttling by Linux. A bare-metal
run may therefore observe a different (possibly fixed or unmanaged) frequency
than Android schedutil on the same workload. Record `cpu_khz_start/end` as
observed hardware state, not as a controlled frequency.

## Opt-in brake before the rapid-rise stop (Phase 25B)

`bmllm.brake=on` (with `bmllm.cpufreq=max|<index>`, default off) makes
`RapidRise` two steps: first the recoverable `Braking` state at the lowest row,
then the usual `EmergencyStop` if the clock is not confirmed low, the
temperature keeps rising, or 65 C is reached. `bmllm.governor=on` adds the
brake and caps the CPU row with the workload governor. All other limits are
unchanged, and without either argument or without clock control `RapidRise`
stops at once. States, constants, what has run on a phone and test commands:
`docs/phase25/THERMAL.md`.

### Model loading under the governor

Reading, verifying, repacking and parsing a model is its own governor phase
(`Loading`): the policy row, under the same temperature and rise caps as any
load, for infer, soak, chat, bench and the touch UI's model load, switch and
verify. It returns to `Idle` on every way out. The rise during loading does not
count against the first prompt. Before this, loading ran as `Idle`, which caps
the row at 2 from 45 C and at 0 from 52 C; a Loyal load on the phone took 98.9 s
against about 80 s with `bmllm.ramp=on`. The phone log has no rows for the load
itself, and the change has not run on a phone.

## 4. Quality gate

Commands run on the host (Apple M5, macOS Darwin 25.6.0 arm64, rustc 1.94.1):

```
cargo test -p sm8250                       # 12 passed
cargo test -p benchmark                   # 19 lib + 2 integration passed
cargo test --workspace                     # all pass
cargo clippy --workspace --all-targets -- -D warnings
cargo build --release --target aarch64-unknown-none -p sm8250 -p benchmark
```

The TSENS/EPSS host tests above are HOST TESTED. The December 16 physical
logs contain TSENS readings and opt-in EPSS requests; the Phase 16 guard's
real stop/fault timing on hardware remains BLOCKED on an approved device
window (see `docs/phase16/thermal-safety.md`).

## 5. References

* Linux v6.12 commit `adc218676eef25575469234709c2d87185ca223a`:
  `drivers/thermal/qcom/tsens-v2.c`, `drivers/thermal/qcom/tsens.c`,
  `drivers/thermal/qcom/tsens.h`,
  `Documentation/devicetree/bindings/thermal/qcom-tsens.yaml`,
  `arch/arm64/boot/dts/qcom/sm8250.dtsi`,
  `drivers/cpufreq/qcom-cpufreq-hw.c` (GPL-2.0, read as documentation; no
  code copied).
* Vendor alioth DTB captured read-only from the device (same TSENS windows;
  vendor trips at 75 °C/110 °C), summarized in `docs/hardware/raw/`.
* `docs/hardware/alioth-capability-matrix.md` §7, `docs/hardware/
  device-inventory.md` §8, `docs/hardware/raw/sysfs-battery-thermal.txt`,
  `docs/hardware/raw/proc-iomem.txt`.
