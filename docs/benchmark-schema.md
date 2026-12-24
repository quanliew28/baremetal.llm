# Benchmark result schema v2

Status: implemented by Agent F (`crates/benchmark`); v2 provenance added in Phase 16 B. `SCHEMA_VERSION = 2`. Schema v1 records still load (see "Schema v2 provenance").
Serialization: `benchmark::json::to_json(&BenchRecord) -> String`.
The output is deterministic: one JSON object, fixed field order, no
insignificant whitespace, strings escaped per RFC 8259, `null` for every
`Option::None`, and non-finite floats are also written as `null`. `-0.0`
floats are normalized to `0`. The authority for the field list is
`crates/benchmark/src/lib.rs`; this document defines types, units and
semantics.

Units: all times are nanoseconds unless the field name ends in `_ms` (none in
the JSON; `_ns` fields are integer nanoseconds). All `*_bytes` fields are
bytes. Temperature is millicelsius (`°C * 1000`). CPU frequency is kHz.
`energy_joules` is joules. Throughput/latency derived values are computed by
`tools/benchcmp`, not stored in the record.

## Top-level object

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | integer | `2` for records produced by this schema. `tools/benchcmp` also loads schema-v1 records (without a `provenance` block); other versions are rejected. |
| `device` | string | Platform device identifier (`hosted-macos`, `hosted-linux`, `hosted-android`, `xiaomi-alioth`, `qemu-virt`, ...). |
| `hardware_variant` | string \| null | Optional device/build variant, e.g. a board revision. `null` if unknown or not applicable (hosted records use `null`). |
| `boot_env` | string enum | Where the engine executed: `macos-hosted`, `linux-hosted`, `android-hosted`, `qemu-virt`, `uefi-application`, `uefi-exited-boot-services`, `physical-bare-metal`. Copied verbatim from `platform_api::BootEnvironment`. |
| `firmware` | string \| null | Firmware/bootloader description when known; `null` otherwise (`N/A`). |
| `git_commit` | string | Git commit captured at build time by `crates/benchmark/build.rs` (`"unknown"` if `git` was unavailable). |
| `build_id` | string | Build identifier captured at build time, `<pkg-version>+g<12-hex-commit>-<profile>`. |
| `compiler` | string | `rustc -V` output captured at build time by `crates/benchmark/build.rs`. |
| `target_features` | string | Compile-time target features enabled via `cfg!(target_feature=...)` among `neon,fp16,dotprod,i8mm,sve`, comma-separated, or `"none"`. |
| `cpu_features` | object | Runtime-detected CPU features (never assumed from target triple): `{ "neon": bool, "fp16": bool, "dotprod": bool, "i8mm": bool, "sve": bool }`. |
| `backend` | string | `Backend::name()`, e.g. `"scalar"` or `"aarch64-neon-dotprod"`. Callers must set `record.backend = env.backend.name()` after `runner::build_record` (the frozen `RecordMeta` has no backend field; `build_record` initializes it to `"unknown"`). |
| `model_sha256` | string | Lowercase hex SHA-256 (64 chars) of the complete GGUF file. Hosted streams the file through `benchmark::sha256::Sha256`; bare metal hashes the embedded bytes with the same function. |
| `model_arch` | string | GGUF `general.architecture` (validated as `"llama"` by the loader). |
| `quantization` | string | Tensor element types present in the GGUF (`GgmlType::name()` lowercased, sorted, comma-joined; e.g. `"f32"`, `"q8_0"`, or `"f16,q4_0"` for mixed files). |
| `prompt_sha256` | string | Lowercase hex SHA-256 (64 chars) of `config.prompt_tokens` encoded as little-endian `u32` values (`benchmark::prompt_sha256`). |
| `config` | object | Exact benchmark configuration (below). |
| `model_load_ns` | integer \| null | Time to read/hash/parse/load the model, ns; `null` if not measured. Hosted includes streaming file hash + GGUF parse + `Model::load`. |
| `engine_init_ns` | integer \| null | `Session::new` time of the first run, ns; `null` when no session was created (pre-step/early failure) rather than a fabricated `0`. |
| `weight_bytes` | integer | Bytes of model weight data referenced by the loaded model. |
| `kv_cache_bytes` | integer | Session KV-cache bytes (`Session::memory().kv_cache_bytes`). |
| `scratch_bytes` | integer | Session scratch bytes (`Session::memory().scratch_bytes`). |
| `peak_engine_alloc_bytes` | integer \| null | Peak bytes reported by `benchmark::alloc_counter::CountingAlloc` during measured runs (via `RunEnv::alloc_peak` / `alloc_reset_peak`). Hosted reports peak live bytes above the baseline immediately after `reset_peak` (model/tokenizer resident memory excluded). `null` when no allocator hook is provided / no measurement exists (`N/A`). |
| `system_available_bytes` | integer \| null | System free/available memory when known; `null` (`N/A`) otherwise. Hosted leaves it `null` (no dependency-free portable query). |
| `runs` | array | Measured repetitions only (warm-ups discarded). Each element is a `RunMeasurement` below. May be empty only on failure/cancellation before the first measured completion. |
| `energy_method` | string enum | `not-measured`, `android-battery-telemetry` (supplementary only), `external-meter`. |
| `energy_boundary` | string \| null | Description of the measured energy boundary when `energy_method` is not `not-measured`; otherwise `null`. |
| `energy_joules` | number \| null | Energy in joules when measured; `null` otherwise (`N/A`). Never estimated. |
| `evidence` | string enum | `host-development`, `emulated` (QEMU), `physical-device`. Never upgrade a record's evidence level. Host/QEMU are never hardware claims. |
| `failure` | string \| null | `null` on success; short failure description otherwise. Android runner unavailable records use `"unavailable: <reason>"` with `runs: []`. Runner cancellation sets `"cancelled"` in `build_record`; when a thermal guard terminated the run, the kernel records `"thermal stop: <ThermalReason>"` (for example `OverTemperature`, `RapidRise`, `SensorLost`, `TimeBudget`) via `runner::note_thermal_stop`. |
| `workload` | object \| null | Additive Phase 18 workload descriptor (optional; `null` in legacy records): `{ "name", "runner", "variant", "affinity", "load_mode", "thermal_precondition", "battery_precondition" }`, each string or `null`. `load_mode` is `"cold"` or `"warm"`. Comparable work identity stays in `model_sha256`, `quantization`, `config.prompt_tokens`, `config.context_len` and `config.output_tokens`. |
| `kv_type` | string \| null | K/V cache type: `f32`, `f16` or `q8_0`. This and the next three fields are additive (schema version unchanged): older records omit them, older readers ignore them. |
| `prefill_batch` | integer \| null | Prompt tokens the session computes at once. |
| `prefill_workers` | integer \| null | Threads reading the prompt, the caller included. |
| `decode_workers` | integer \| null | Threads writing the reply. |

## `config` object

| Field | Type | Meaning |
|---|---|---|
| `prompt_tokens` | array of u32 | Complete pre-tokenized prompt token ids, identical on every platform. Hosted builds it from `benchmarks/prompts/benchmark_corpus.txt` using the model tokenizer: tokenize the corpus without BOS, then repeat/truncate to the requested count, placing BOS first when the tokenizer adds BOS (`benchmark::prompt::build_prompt`). |
| `output_tokens` | integer | Requested generation length (`--gen`, matrix gen). Fixed-work mode emits exactly this many tokens unless `stop_at_eos` is true. |
| `context_len` | integer | KV-cache length passed to `SessionOptions::context_len`. Must be `>= prompt_tokens.len() + output_tokens`. |
| `workers` | integer | `WorkerPool::workers()` (includes calling thread), >= 1. |
| `warmup_runs` | integer | Warm-up repetitions discarded before measured runs. |
| `measured_runs` | integer | Number of measured repetitions requested; `runs.len()` can be smaller on cancellation. |
| `sampler` | object | `{ "temperature": number, "top_k": integer, "top_p": number, "seed": integer }`. Greedy is `temperature=0, top_k=0, top_p=1, seed=0`, which gives token-for-token parity. Non-finite temperature/top_p serialize as `null` (invalid config, never fabricated). |
| `stop_at_eos` | boolean | `false` = fixed work (EOS ignored, always emit `output_tokens`). `true` = stop at the session/tokenizer EOS id (see runner note below). |
| `ui_enabled` | boolean | `true` when the UI is rendering during the run; `false` for headless benchmark matrix runs. |

## `runs[i]` object (`RunMeasurement`)

| Field | Type | Meaning |
|---|---|---|
| `prefill_ns` | integer | Time for `Session::prefill(&config.prompt_tokens, ...)`, ns. |
| `ttft_ns` | integer | Time to first token from before prefill through the first `sampler.sample` (prefill + first sample), ns. When `output_tokens == 0`, equals `prefill_ns`. |
| `token_latencies_ns` | array of integer | Per-token decode latency samples, ns. Each entry times `Session::decode(prev_token)` + the subsequent `sampler.sample` for the next token. Fixed-work runs: length `generated.len() - 1` (the first token's cost is in `ttft_ns`). With `stop_at_eos`, the decode step that samples EOS is timed and recorded (it is real decode work) but EOS is not appended to `generated`, so such a run has `len == generated.len()`; if EOS is the very first sampled token after prefill, `generated` is `[]` and there are no latencies. `[]` for single-token generations. |
| `generated` | array of u32 | Token ids emitted in this repetition (greedy by default). Compared by benchcmp for parity. |
| `temperature_start_mc` | integer \| null | Thermal sensor reading before the run, millicelsius; `null` when no sensor. |
| `temperature_end_mc` | integer \| null | Thermal sensor reading after the run, millicelsius; `null` when no sensor. |
| `temperature_min_mc` | integer \| null | Minimum of all valid thermal samples taken during the run (start, each bounded step boundary, end), millicelsius; `null` when no sample was available. Added additively in Phase 16 G2; older readers may ignore it. |
| `temperature_max_mc` | integer \| null | Maximum of all valid thermal samples taken during the run; `null` when unavailable. Added additively in Phase 16 G2. |
| `temperature_samples` | integer | Number of valid thermal samples folded into `temperature_min_mc`/`temperature_max_mc` (`0` when no sample was available). Added additively in Phase 16 G2. |
| `cpu_khz_start` | integer \| null | Frequency before the run (kHz) of the CPU core executing the benchmark driver, sampled via `CpuFrequency::current_khz_this_core`; `null` when unavailable, including sources that cannot identify the current core (CPU 0 is never assumed). |
| `cpu_khz_end` | integer \| null | Frequency after the run (kHz) of the CPU core executing the benchmark driver; `null` when unavailable. |
| `cpu_khz_min` | integer \| null | Minimum of all valid frequency samples taken during the run, kHz; `null` when no sample was available. Added additively in Phase 16 G2. |
| `cpu_khz_max` | integer \| null | Maximum of all valid frequency samples taken during the run, kHz; `null` when unavailable. Added additively in Phase 16 G2. |
| `cpu_khz_samples` | integer | Number of valid frequency samples folded into `cpu_khz_min`/`cpu_khz_max` (`0` when no sample was available). Added additively in Phase 16 G2. |
| `cancelled` | boolean | `true` only for a run that was cancelled; the frozen runner discards an incomplete rep and reports cancellation at `RunOutput.cancelled`, so completed runs carry `false`. |

## Runner API notes

Frozen API (`crates/benchmark/src/runner.rs`):

```rust
pub fn run(model: &Model<'_>, cfg: &BenchConfig, env: &RunEnv<'_>,
           hook: &mut dyn StepHook) -> Result<RunOutput, InferenceError>;
pub fn run_with_eos(model: &Model<'_>, cfg: &BenchConfig, env: &RunEnv<'_>,
                    hook: &mut dyn StepHook, eos_token: Option<u32>)
                    -> Result<RunOutput, InferenceError>;
pub fn build_record(meta: RecordMeta, cfg: &BenchConfig, out: RunOutput) -> BenchRecord;
```

`run_with_eos` is an additive helper; `run` delegates with `eos_token = None`,
so `stop_at_eos = true` requires `run_with_eos` (the frozen `BenchConfig` and
`RunEnv` do not carry a tokenizer EOS id). Fixed-work runs (`stop_at_eos =
false`) ignore EOS and emit exactly `output_tokens` tokens.

Each repetition constructs a fresh `Session`. Warm-up runs precede measured
runs; only measured runs enter `RunOutput.runs`. Cancellation (the step hook
returns `false`, producing `InferenceError::Cancelled`) stops the loop,
discards the incomplete repetition and returns `Ok` with `cancelled = true`
and the completed measured runs; `build_record` records `failure =
"cancelled"`. Other inference errors are returned as `Err`.

`sha256::{Sha256, sha256, hex}` is `no_std` SHA-256 (FIPS 180-4 test vectors
in unit tests); `Sha256::update` supports streaming model files.

## Schema v2 provenance

Every v2 record carries a top-level `provenance` object. Each field is
`{"status":"measured","value":...}` or `{"status":"unavailable","reason":"..."}`
(Rust: `ProvenanceField::{Measured, Unavailable}`); a missing fact is never
defaulted to a plausible value. Fields:

- `git_revision`, `source_tree_hash` (`sha256:<hex>` of the commit tree plus
  the binary diff of dirty tracked files), `source_tree_dirty` (bool; the
  field is always present in every v2 record, measured when build-time git
  status succeeded or explicitly unavailable with a reason otherwise)
- `build_profile` (`debug`/`release`), `build_features` (list of enabled crate
  / kernel features), `build_target` (Rust target triple), `rustc_version`
- `model_sha256`, `prompt_sha256`, `binary_sha256`, `boot_image_sha256`
  (64-character lowercase hex SHA-256 of the complete model / prompt token
  stream / executable or APK / boot image)
- `campaign_id` (string grouping records from one measurement campaign)
- `cpu_topology` (per-core `cpu`, `mpidr`, `cluster`, `part`, `max_khz`)
- `worker_affinity` (`main_core`, hex `pool_mask`, `workers`)
- `frequency_observations` and `thermal_observations` (start/end samples per
  measured run, kHz / millicelsius, with min/max over every in-run sample
  recorded by the run's `*_min`/`*_max` fields as well as start/end)
- `evidence_classification` (`host-development`, `emulated`, `physical-device`;
  legacy field retained for schema-v2 compatibility)

### Phase 20 H3 environment and run provenance (additive to schema v2)

Schema v2 is extended additively: an existing schema-v2 record that omits
these fields still validates, and a reader treats a missing field as
unavailable. The writer emits every field below as
`{"status":"measured","value":...}` or
`{"status":"unavailable","reason":"..."}` (`ProvenanceField`); nothing is
invented when the producer does not know a fact.

- `environment_class` — exactly five values: `host_development`,
  `android_emulator`, `android_physical_userspace`, `qemu_bare_metal`,
  `physical_bare_metal`. This refines `evidence_classification` so an Android
  app running in userspace on a physical device is
  `android_physical_userspace`, never `physical_bare_metal`. The legacy
  `evidence_classification` field stays readable with its old three values;
  records written before this extension have no `environment_class` and remain
  valid. An `environment_class` with any other value is rejected by
  `validate_json`, and `Provenance::set_environment_class` takes the typed
  `EnvironmentClass` enum.
- `model_fingerprint` — Phase 20 model identity string: either the 64-hex
  SHA-256 of a single-file model, or the split-GGUF form
  `bmllm-fp-v1:<64-hex>` (frozen Phase 20 contract 1).
- `prompt_token_ids` — **the SHA-256 hex of the prompt token ids** (encoded as
  little-endian `u32`, the same digest as top-level `prompt_sha256` and
  `benchmark::prompt_sha256`), not the raw id array; the raw ids remain in
  `config.prompt_tokens` and their length is bounded by the context size.
  `Provenance::set_prompt_token_ids(&tokens)` computes it.
- `context_len` — integer (`>= 1`) context length used for the run.
- `workers` — integer (`>= 1`) worker count.
- `backend` — backend name string used for the run.
- `backend_fallback` — boolean; `true` when the engine fell back from the
  requested/preferred backend, `false` when it did not, unavailable when not
  reported.
- `weight_layout` — `"q4_0"`, `"q4_0x4"`, or another non-empty layout
  name (for example `"q4_0x4_repacked"` for a future repack); never inferred
  from `quantization`.
- `cpu_affinity` — non-empty string describing the CPU affinity/cpuset used
  for the run (for example `"0,1,2,3"` or `"4-7"`); unavailable when the OS
  schedules threads without a caller-set affinity.
- `thermal_sensor` — non-empty string identifying the thermal sensor used
  (for example `"thermal_zone0:soc-thermal"`).
- `thermal_boundary` — non-empty string describing the thermal measurement
  boundary (where/when the sensor was sampled).

No energy provenance fields are added; energy stays on the existing
`energy_method` / `energy_boundary` / `energy_joules` top-level fields, and
`energy_boundary` is not reused for thermal provenance.

`tools/benchcmp` parses all of these fields (missing fields load as
unavailable). Comparisons are refused when records differ in
`model_fingerprint`, `prompt_token_ids`, provenance `context_len`, `workers`,
`backend` or `weight_layout`, when a measured provenance value is inconsistent
with the top-level `config`/`backend`/`model_sha256`/`prompt_sha256`, when a
measured `environment_class` does not match `boot_env` plus `evidence`
(`android_emulator` vs `android_physical_userspace` in particular), or when
records on the same platform side mix different `environment_class` values.
The deliberate cross-platform pairing of `android_physical_userspace` against
`physical_bare_metal` remains allowed, is labelled as a cross-platform
comparison, and is flagged in the analysis notes as pairing different
environment classes (not identical execution environments).

Build-time capture in `crates/benchmark/build.rs` embeds `git_revision`,
`source_tree_hash`/`source_tree_dirty`, `build_profile`, `build_features`,
`build_target` and `rustc_version` for hosted, Android and kernel builds; if
git or rustc is unavailable the fields are `unavailable`, never `"unknown"`.
`BMLLM_BINARY_SHA256` and `BMLLM_BOOT_IMAGE_SHA256` may also be supplied at
build time. Hosted records additionally hash the running executable and fill
`campaign_id`, CPU topology and features. Hosted records also fill
`environment_class = host_development`, the model fingerprint (file SHA-256),
the prompt token digest (`set_prompt_token_ids`), `context_len`, `workers`,
the effective `backend` and `backend_fallback` (`true` when a requested
`aarch64` backend ran as `aarch64-scalar`), the real `weight_layout` (`q4_0`
for un-repacked Q4_0 matrices), and unavailable `cpu_affinity`,
`thermal_sensor` and `thermal_boundary` with explicit reasons because the
hosted bench path sets no CPU affinity and has no thermal sensor. The Android
bench producer (`platform/android`) fills `android_emulator` when the app's
existing emulator detection says so and `android_physical_userspace`
otherwise, the same model/prompt/context/workers/backend/fallback fields, the
loaded `weight_layout` (`q4_0x4` when the load-time DotProd repack
ran over Q4_0 weights, else `q4_0` or the quantization name), unavailable
`cpu_affinity` (OS-scheduled threads, no pinning), and the
`android:battery-temp` sensor identity plus its JNI sampling boundary.

`tools/bench-android.sh` requires a schema-v2 record and fills `campaign_id`
(default: fresh UUID per invocation), the APK `binary_sha256`,
`boot_image_sha256` as explicitly unavailable (the Android app is hosted, not
booted), CPU topology from `/sys` cpufreq policies, explicit unavailable
worker affinity (OS-scheduled threads), the evidence classification, and
`environment_class` from the device snapshot emulator heuristic together with
the model fingerprint, prompt digest, context/workers/backend/fallback and
the producer's `weight_layout`/thermal fields (or explicit unavailable when a
field was not reported). The kernel bench mode fills `campaign_id` from
`bmllm.campaign=`, `boot_image_sha256` from `bmllm.boot_image_sha256=`,
features from compile-time kernel features, CPU topology from the board
topology source and worker affinity (caller core plus participant mask). It
also fills `environment_class` as `qemu_bare_metal` for `QemuVirt` and
`physical_bare_metal` for `PhysicalBareMetal` (never for Android or hosted
boot environments), the model fingerprint (SHA-256 of the loaded GGUF bytes),
the prompt token digest, `context_len`, `workers`, effective `backend` and
`backend_fallback`, the real loaded `weight_layout` (`q4_0x4` when the
load-time kernel repack proof is present, else the file's plain layout such as
`q4_0`), `cpu_affinity` as the sorted core
list from the active worker mask (caller core plus participants), and
`thermal_sensor`/`thermal_boundary` for the platform thermal source
(`tsens0:cpu-hottest` on alioth) or explicit unavailable reasons when
`platform.thermal` is `None` (QEMU virt). `tools/qemu-bench.sh` passes the
image hash in the boot args, and
`tools/qemu-extract-results.py --boot-image FILE` records it when extracting
framed results. `tools/bench-harness.sh`
fills its external-Android base provenance with `environment_class`
(`android_emulator`/`android_physical_userspace` from the device snapshot),
the workload model fingerprint and prompt token digest, context length,
workers, the adapter-reported backend, `backend_fallback`, `weight_layout`,
`cpu_affinity`, `thermal_sensor` and `thermal_boundary` (each explicitly
unavailable when the adapter INFO line does not report it; weight layout is
never inferred from quantization).

Backward compatibility: a v1 record (no `provenance`) loads in benchcmp with
every provenance field `unavailable("not recorded in schema-v1 record")`.
All records under `benchmarks/results/**` are loaded by
`tools/benchcmp/tests/provenance.rs`.

## benchcmp compatibility rules

`tools/benchcmp` groups records by `(model_sha256, quantization, prompt_sha256,
output_tokens, workers, context_len)`.

Strict mode (default): records in a group that could be compared are refused,
with the reasons printed on stdout and written to the reports, if any side:

- lacks measured/internally consistent provenance for git revision, model or
  prompt hash, evidence classification, campaign ID, source-tree hash,
  clean source tree, build profile, build features, build target, rustc
  version, or a binary/boot-image hash
- differs in revision, device (the Android model/variant pair
  `Xiaomi M2012K11AG` + `alioth/qcom/kona` is normalised to the bare-metal
  `xiaomi-alioth`), hardware variant, backend, runtime CPU features, model
  architecture, quantization, prompt token IDs/length, generation length,
  context length, workers, warmup runs, sampler settings, `stop_at_eos`,
  `ui_enabled`, campaign ID, firmware, source-tree hash, build profile,
  build target, build features, rustc version or target features
- has no `physical-device` evidence (host and QEMU records are never hardware
  claims)
- pools multiple records for the same platform with different artifact
  hashes, worker affinity, firmware, build features or build target

Records that land in different work-key groups are segregated rather than
mixed; near-miss Android/bare-metal pairs with exactly one differing work key
also get an explicit refusal reason.

`--historical` explicitly permits cross-revision optimization comparisons
and labels every affected result as `HISTORICAL (cross-revision optimization
comparison)` in CSV, Markdown, parity reports and chart subtitles. It relaxes
the revision, source-tree hash/dirty, build profile/target/features, rustc,
target-feature and cross-platform artifact identity checks; device, model and
prompt hashes, architecture, quantization, backend, worker count, context,
prompt/generation length, sampler, `stop_at_eos`, `ui_enabled` and campaign
mismatches are refused in both modes. Cross-revision comparisons in
historical mode still require measured identity fields and intact generated
token sequences.

Token divergence: if the generated-token hashes across all measured runs of
the Android and bare-metal sides differ (including inconsistency between
repetitions), a `GENERATED-TOKEN DIVERGENCE - NOT EQUIVALENT INFERENCE` banner
is placed at the top of the report and on stdout, and speedup / latency
reduction ratios are withheld (`refused: generated-token divergence`).

Metrics: median, IQR (nearest-rank Q25/Q75 difference), population standard
deviation, coefficient of variation, nearest-rank p90/p95/p99 per-token
latency, TTFT (median / p90 / p95 / p99 / IQR / stdev / CV), sustained decode
throughput (total decode steps / total decode time) and sustained generated
throughput (generated tokens / sum of TTFT plus measured decode time).
Cancelled runs and zero-latency timing samples are excluded. Any metric
absent from the record renders as `n/a (not measured)`. Speedup and latency
reduction are emitted only for `physical-device` pairs (`android-hosted` vs
`physical-bare-metal`); incomplete measured runs also withhold ratios. Host
and QEMU records are flagged `NOT hardware`.

Tests: `tools/benchcmp/tests/{benchcmp,provenance,integrity}.rs` cover the
serialize/parse round trip, every existing record under `benchmarks/results`,
old-record loading with unavailable fields, mismatched revisions, devices,
model hashes, model settings and build provenance, campaign mismatch, token
divergence (including later-run divergence), completed/cancelled run rules,
historical mode boundaries and the expanded metrics.

## Phase 18 workload block and validation

Schema v2 is extended **additively** with an optional top-level `workload`
object (see the top-level table). Old records that omit it parse with
`workload = null`. Producers for the Phase 18 harness
(`tools/bench-harness.sh` and its runner wrappers) fill it from
`benchmarks/workloads/*.toml`; the kernel/hosted/Android producers leave it
`null` and the harness enriches the record after checking that model sha256,
quantization, prompt token ids/hash, context length, generated-token count,
workers, repetitions, sampler and flags match the workload config.

`crates/benchmark/src/validate.rs` provides `benchmark::validate::validate_json`
(no_std JSON parse + schema validation) used by the schema tests in
`crates/benchmark/tests/schema_validation.rs`; `tools/benchcmp --validate
FILE...` validates records with the compare parser. `tools/benchcmp` refuses
strict and historical comparisons for differing model sha256, quantization,
prompt token ids/count/hash, context length, generation length, and (when both
records carry the block) workload name, affinity, cold/warm load mode and
thermal/battery preconditions (`tools/benchcmp/tests/workload.rs`).
