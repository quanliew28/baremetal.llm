# Android edition — Agent E

For Alpha 2 measurements see the [Android CLI protocol](PERFORMANCE.md). The separate native CLI exposes benchmark flags that the APK does not require.

Status: release ARM64 APK builds and is functionally verified on an **Android
Emulator** (`android-36`, `google_apis/arm64-v8a`, AVD `bmllm-test`) at level
`Emulated`. The earlier note that no physical-device run existed is
historical: physical Android instrumentation and benchmark records are now
committed under `benchmarks/results/android/` (including
`2026-12-15-phase15/` and `2026-12-16-fair2/`, summarised in
`docs/STATUS.md` and `benchmarks/results/compare-2026-12-16-fair2/`).
Phase 16–17 changes (schema-v2 provenance in `tools/bench-android.sh`, TUI-only
work) have not themselves been re-measured on the phone in an owner-approved
window, and nothing in Phase 16–17 claims PHYSICAL VERIFIED.

## 1. Layout

| Path | Contents |
|---|---|
| `platform/android/` | Rust cdylib crate `bmllm-android` (excluded from the root workspace), JNI exports, model/session handles, generation, benchmark adapter |
| `apps/android/` | Gradle 8.14.3 wrapper + AGP 8.13.2 project, single-activity Jetpack Compose app, applicationId `org.baremetal.llm` |
| `apps/android/build-release.sh` | Builds the JNI library with `cargo-ndk`, copies it into `jniLibs/arm64-v8a`, runs `./gradlew assembleRelease assembleReleaseAndroidTest` |
| `apps/android/app/build/outputs/apk/release/app-release.apk` | Signed release APK (git-ignored build output) |
| `apps/android/app/build/outputs/apk/androidTest/release/app-release-androidTest.apk` | Signed release-mode instrumentation APK for headless benchmarks (git-ignored build output) |
| `tools/bench-android.sh` | One-command adb benchmark driver (install, model copy/SHA, device props, matrix cells, cooldown, pull JSON) |

The app links the same shared crates as bare metal and the hosted CLI:
`crates/inference-core`, `crates/model-format`, `crates/tokenizer`,
`crates/compute`, `crates/benchmark`, `backends/scalar`, `backends/aarch64`,
and `platform/hosted` (monotonic clock `HostClock`, `ThreadPool`, runtime CPU
feature detection `detect_cpu_features`). There is no other inference engine.

## 2. Build

Environment used: Android SDK at `~/Library/Android/sdk` (platform
`android-36`, build-tools 35/36, NDK `28.2.13676358`), JDK 17 at `/usr/bin/java`,
Rust 1.94.1 with target `aarch64-linux-android`, `cargo-ndk` on `PATH`.

```sh
# From the repository root. Builds native + copies .so + runs assembleRelease
# and assembleReleaseAndroidTest (release-mode instrumentation APK).
# --dev signs with a local developer key and names the APK
# baremetal.llm-<VERSION>-android-arm64-dev-signed.apk (VERSION from the
# repository VERSION file). Without --dev the production path refuses to
# build unless production signing credentials are configured (see Signing).
apps/android/build-release.sh --dev

# Equivalent manual steps:
(cd platform/android && cargo ndk -t arm64-v8a build --release)
mkdir -p apps/android/app/src/main/jniLibs/arm64-v8a
cp platform/android/target/aarch64-linux-android/release/libbmllm_android.so \
   apps/android/app/src/main/jniLibs/arm64-v8a/libbmllm_android.so
(cd apps/android && ./gradlew assembleRelease assembleReleaseAndroidTest -Pbmllm.signing.mode=dev)
# Without -Pbmllm.signing.mode=dev, Gradle uses the production signing path and
# refuses release builds unless production credentials are configured.
```

#### 32-bit devices (`armeabi-v7a`, optional)

The app packages `arm64-v8a` only by default. Phones whose Android userspace
is 32-bit (`ro.product.cpu.abilist64` empty) cannot install that APK. For
them, build the JNI library for `armeabi-v7a` and select it with the
`bmllm.abis` Gradle property (a comma-separated list; `arm64-v8a,armeabi-v7a`
packages both). The engine needs no source changes and runs on the portable
scalar backend there. `build-release.sh` is unchanged and still builds
`arm64-v8a` only.

```sh
(cd platform/android && cargo ndk -t armeabi-v7a build --release)
mkdir -p apps/android/app/src/main/jniLibs/armeabi-v7a
cp platform/android/target/armv7-linux-androideabi/release/libbmllm_android.so \
   apps/android/app/src/main/jniLibs/armeabi-v7a/libbmllm_android.so
(cd apps/android && ./gradlew assembleDebug -Pbmllm.abis=armeabi-v7a)
```

On Windows, Gradle cannot run `tools/release/notices.sh` directly; set
`BMLLM_BASH` to a bash executable (for example Git Bash's `bash.exe`) and the
`generateThirdPartyNotices` task runs the script through it.

The instrumentation APK (`applicationId org.baremetal.llm.test`,
`testBuildType = "release"`) is signed with the same signing key as the release
APK (developer key for `--dev`, production key for production), is R8-minified
in release mode, and adds **no** exported activity, service,
provider or receiver to the release app; its only extra component is the
test-APK `<instrumentation>` entry. It is written in Java to avoid adding a
Kotlin runtime to the test APK; it calls the R8-kept `engine` classes in the
target app process.

`apps/android/local.properties` (git-ignored, `sdk.dir=...`) is created by
`build-release.sh` from `ANDROID_HOME`/`ANDROID_SDK_ROOT` or the default path.
After each build, `build-release.sh` writes `<apk>.sha256` next to the produced
APKs (`<sha256>  <basename>`) and runs `apksigner verify --print-certs` from the
latest `$ANDROID_HOME/build-tools/<version>/`; only the signer certificate
SHA-256 digest line is printed (never passwords). The same checksum and
signature verification apply to the `--ounpu` path, whose experimental OUNPU
APK keeps its distinct `-ounpu` file name (`app-release-ounpu.apk` or
`baremetal.llm-<VERSION>-android-arm64-ounpu-dev-signed.apk`). `--ounpu` was not built in this pass
because `integrations/ounpu-android` depends on the private OpenUnifiedNPU
repository.
The release build enables R8 (`isMinifyEnabled = true`,
`isShrinkResources = true`), sets `isDebuggable = false`, and packages only
`arm64-v8a` unless `-Pbmllm.abis` selects otherwise. `proguard-rules.pro` keeps the JNI bridge class/interfaces and
native method names.

### Signing

There is no fixed default password and no silent production fallback. The
`debug` build type keeps Gradle's default Android debug key for development.

* **Local developer build (`build-release.sh --dev`)**: on first use, generates
  a local RSA-2048 developer key at `~/.bmllm-android/bmllm-dev.keystore` with a
  random password stored only in the git-ignored `apps/android/keystore.properties`
  (mode 0600; marked `bmllm.release.mode=dev`, `bmllm.release.production=false`).
  The output is `baremetal.llm-<VERSION>-android-arm64-dev-signed.apk` (or
  `baremetal.llm-<VERSION>-android-arm64-ounpu-dev-signed.apk` with `--ounpu`).
  This key is for local development only and is not suitable for distribution.
* **Production build (`build-release.sh` without `--dev`)**: refuses to build
  unless signing values come either from the environment variables
  `BMLLM_RELEASE_STORE_FILE`, `BMLLM_RELEASE_STORE_PASSWORD` and
  `BMLLM_RELEASE_KEY_ALIAS` (optional `BMLLM_RELEASE_KEY_PASSWORD`, defaulting
  to the store password), or from `apps/android/keystore.properties` explicitly
  marked `bmllm.release.production=true` with `bmllm.release.storeFile`,
  `bmllm.release.storePassword` and `bmllm.release.keyAlias` (optional
  `bmllm.release.keyPassword`). It never auto-generates a key.
* **Repository guard**: `.gitignore` covers `keystore.properties`, `*.jks`,
  `*.keystore` and `*.p12`. The Gradle task
  `:app:verifyNoTrackedSigningFiles` (wired into `preBuild`) and
  `build-release.sh` fail if any such file is tracked by git.

### Versioning and build provenance

`VERSION` at the repository root is the single source for `versionName`
(currently `0.1.0-alpha.2`). `versionCode` is derived deterministically from it
at Gradle configuration time:

`MAJOR * 10_000_000 + MINOR * 100_000 + PATCH * 1_000 + preRelease`

where `preRelease` is `999` for a stable release, `N` for `alpha.N`
(1..299), `300 + N` for `beta.N`, and `600 + N` for `rc.N`; MINOR and PATCH
must be 0..99 (so `0.1.0-alpha.2` maps to versionCode `100002` and a later
stable `0.1.0` maps to `100999`). The Gradle build also embeds git provenance
in `BuildConfig`: `GIT_COMMIT_SHORT`, `GIT_COMMIT_FULL` and boolean `GIT_DIRTY`.
The System screen shows version, short/full commit and clean/dirty state, and
the About summary includes the short commit and dirty flag.

## 3. `platform/android` (Rust JNI cdylib)

* **Profile**: standalone crate (`[workspace]`) with `opt-level = 3`,
  `codegen-units = 1`, `lto = "fat"`, `debug = 1` — the same optimisation
  flags as the root workspace release profile. `panic = "unwind"` is the one
  intentional difference: the root bare-metal profile uses `panic = "abort"`,
  but `catch_unwind` at the JNI boundary requires unwinding so panics become
  Java exceptions instead of aborting the app process. No shared crate is
  forked; they are compiled with this profile for the Android target.
* **Target-CPU policy**: no `target-cpu=native` or extra `target-feature`
  flags are passed. `cargo-ndk` builds the baseline `aarch64-linux-android`
  target (the Rust target enables NEON; `target_features` in benchmark
  records is compile-time `neon`). `backends/aarch64` selects optimized
  kernels at runtime from `platform_hosted::detect_cpu_features()`
  (`CpuFeatures`), which on the emulator recorded
  `aarch64-neon-dotprod-fp16`. Runtime `cpu_features` are written into every
  benchmark record; nothing is assumed from the device name.
* **Global allocator**:
  `benchmark::alloc_counter::CountingAlloc<std::alloc::System>` is installed
  as `#[global_allocator]`, so peak engine allocation is measured the same
  way as bare metal/hosted. Benchmark `RunEnv` passes `alloc_peak` /
  `alloc_reset_peak` hooks; `peak_engine_alloc_bytes` is peak minus the live
  baseline captured right after `reset_peak` (model/tokenizer resident bytes
  excluded, matching `platform/hosted/src/bench.rs`).
* **Opaque handles**: model handle = `Box::into_raw(Box::new(Arc<ModelHandle>))`;
  session handle = `Box::into_raw(Box::new(SessionHandle))`. Both are
  explicitly released by `nativeFreeModel` / `nativeFreeSession`, with
  `0` accepted as a no-op. A session holds an `Arc` clone of the model, so
  freeing the model handle early cannot invalidate a live session. Error paths
  in Kotlin free partially-created handles; Rust error paths drop locals.
* **Model load**: reads the file from app-private storage into a
  `Box<[u8]>`, parses GGUF, builds the tokenizer and `Model`, and computes
  SHA-256 over the bytes (used by the benchmark record). `ModelHandle`
  declares the borrowed `Model<'static>` before the byte buffer field so it is
  dropped first; the `Box` buffer never moves on handle moves.
* **Session**: `Session::new` with `context_len`, max bytes `u64::MAX`,
  `ThreadPool::new(workers)`, backend `scalar` or `aarch64`, plus
  `HostClock` and per-generation stats.
* **Cancellation**: `SessionHandle::cancel` is an `AtomicBool`; `nativeCancel`
  stores `true` without locking the session mutex, so Kotlin can stop a
  running generation from another thread. Prefill/decode use
  `inference_core::CancelFlag` (checked between layers). Cancelled prefill or
  decode returns stats JSON with `"cancelled": true` and the partially
  generated text; cancellation does not throw.
* **Panics / errors**: every exported JNI function runs inside
  `std::panic::catch_unwind(AssertUnwindSafe(..))`. `Err(String)` and panic
  payloads become a Java `RuntimeException` (`java/lang/RuntimeException`);
  an already-pending Java exception (e.g. from a callback) is preserved.
  Poisoned mutexes return an error instead of panicking.

### JNI exports and Kotlin interfaces

Kotlin class `org.baremetal.llm.engine.NativeBridge` (`object`,
`@JvmStatic external fun`, library `bmllm_android`):

| Export | Purpose |
|---|---|
| `nativeOpenModel(path): Long` | read model file into memory; returns model handle (CPU default; DotProd hosts repack Q4_0/Q8_0 in place) |
| `nativeOpenModelWithBackend(path, backend): Long` | open a model for an explicit backend; `ounpu` keeps Q8_0 weights plain |
| `nativeFreeModel(handle)` | release model handle |
| `nativeModelInfo(handle): String` | JSON metadata (config, vocab, BOS/EOS, quantization, weights, file bytes, load ns) |
| `nativeTokenize(handle, text, addBos): IntArray` | token ids |
| `nativeCreateSession(model, contextLen, workers, backend): Long` | create session/KV cache/worker pool |
| `nativeFreeSession(handle)` | release session handle (joins worker pool) |
| `nativeGenerate(session, tokens, maxTokens, temperature, topK, topP, seed, stopAtEos, callback): String` | prefill + streaming decode; callback per token piece; returns stats JSON |
| `nativeCancel(session)` | set cancellation `AtomicBool` |
| `nativeReset(session)` | clear KV position and generation stats |
| `nativeStats(session): String` | stats JSON (position, ctx, tokens, ns, tok/s, TTFT, generated, memory, backend, workers, cancelled, context_exhausted) |
| `nativeRunBenchmark(model, contextLen, workers, backend, promptTokens, outputTokens, warmupRuns, measuredRuns, temperature, topK, topP, seed, stopAtEos, thermal, deviceLabel, hardwareVariant, firmware, isEmulator, systemAvailableBytes): String` | headless benchmark returning schema-v1 JSON |
| `nativeCancelBenchmark()` | sets the benchmark `CancelFlag` |

`NativeBridge.TokenCallback.onToken(tokenId, piece, ttftNs, prefillTokens,
prefillNs, decodeTokens, decodeNs, position)` is invoked synchronously on the
inference thread for each generated token (UTF-8 complete pieces via
`tokenizer::Utf8Stream`). `NativeBridge.ThermalProvider.batteryTempMillicelsius()`
is called from Rust at run start/end; exceptions/negative values become
`None` (`null`).

Generation appends from the current KV position (`reset` clears it). Kotlin
passes `addBos = (position == 0 && model.add_bos)`. `EOS` stops before
emitting when `stopAtEos` is set. `ContextExhausted` during decode ends the
stream gracefully with `"context_exhausted": true`; prefill errors surface as
Java exceptions shown in the UI. The generate loop holds the session mutex;
`nativeCancel` only touches the atomic and `nativeStats`/`nativeReset` are
called when idle (the Kotlin callback carries live stats so it never
re-enters native code).

### Benchmark adapter

`platform/android/src/bench.rs` calls the frozen `crates/benchmark` API:
`benchmark::prompt::build_prompt`, `benchmark::runner::run_with_eos` (EOS id
from the model tokenizer), `benchmark::runner::build_record`,
`benchmark::json::to_json`, and `benchmark::sha256` (via the model handle's
precomputed hash). After `build_record` it overwrites
`record.backend = backend.name()`, matching the hosted CLI. Prompt tokens use
the shared corpus `benchmarks/prompts/benchmark_corpus.txt` tokenized without
BOS and repeated/truncated to the requested count with BOS first when the
tokenizer adds BOS — identical to `bmllm bench`, so `prompt_sha256` and
generated token ids are comparable across editions.

Metadata supplied: `device` is `"android-emulator"` when the emulator is
detected (never `alioth` while unplugged), otherwise `${Build.MANUFACTURER}
${Build.MODEL}`; `hardware_variant` `${Build.DEVICE}/${Build.HARDWARE}/${Build.BOARD}`;
`firmware` `Build.FINGERPRINT`; `boot_env` `AndroidHosted`;
`evidence` `Emulated` for emulator, `PhysicalDevice` only on non-emulator
hardware; `git_commit` / `compiler` / `build_id` from `benchmark` build
metadata; `quantization` lowercased sorted comma-joined tensor types from the
GGUF; `model_load_ns` includes read+parse+SHA-256; `system_available_bytes`
from `ActivityManager.MemoryInfo.availMem`; `energy_method` `not-measured`;
`ui_enabled = false` (headless). Thermal/frequency: `ThermalSensor` calls
Android's `BatteryManager` sticky intent `EXTRA_TEMPERATURE` (tenths °C →
millicelsius) through `JniThermal`; `CpuFrequency` reads
`/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq` when readable; both
are recorded in `RunMeasurement.temperature_*_mc` / `cpu_khz_*` and are
supplementary. If `crates/benchmark/src/runner.rs` is absent at build time,
`build.rs` omits `cfg(has_agent_f_runner)` and the adapter returns a clear
"unavailable" error without fabricating results; with Agent F merged it
compiles the real adapter.

## 4. App (`org.baremetal.llm`)

Single `ComponentActivity` (`MainActivity`) hosts Compose Material3 with a
bottom navigation bar and three destinations:

* **Chat**: model picker, streaming assistant output, composer, Send/Stop,
  Reset, context progress/indicator, live prefill/decode tok/s, TTFT,
  generated-count and KV/scratch/weights memory, error banner. No model and
  load errors are shown in the UI. A background coroutine (`Dispatchers.Default`)
  runs tokenize+generate; `Stop` calls `nativeCancel` on IO; `Reset` runs on IO.
* **Benchmark**: same configuration fields as bare metal (prompt tokens,
  output tokens, context length, workers, measured repetitions, warm-up,
  stop-at-EOS, sampling summary; full sampling in Settings), Run/Cancel,
  headless (no UI state updates during the native run; `ui_enabled=false`),
  last result summary, results history read from app-private
  `filesDir/results/benchmark-*.json`, and Export JSON / Export CSV through
  `CreateDocument` SAF (no storage permission). Results are written as raw
  schema-v1 JSON plus a `<name>.meta.json` sidecar for supplementary thermal
  status (`PowerManager.getCurrentThermalStatus()` start/end) and emulator
  flag. CSV has one row per measured run plus clearly labelled supplementary
  thermal columns.
* **Settings**: model directory path (`filesDir/models`) and imported model
  list (size, selected), Import model button, sampling (temperature, top-k,
  top-p, seed, chat max new tokens), session (context length clamped to model
  `max_seq_len`, threads/workers, backend `aarch64`/`scalar`), benchmark
  controls (prompt tokens, output tokens, warm-up, measured reps, stop at
  EOS). Settings persist in app-private SharedPreferences; session changes
  apply when the next session is created (next prompt/model load).
* **Model import**: `ActivityResultContracts.OpenDocument` (`*/*`) with
  `OpenableColumns.DISPLAY_NAME`, sanitized filename (`.gguf` enforced,
  unique suffix on collision), streamed copy into `filesDir/models`,
  temporary file removed on failure. Manifest declares no storage permission
  and **no `android.permission.INTERNET`** (the only merged permission is the
  androidx-generated signature-level
  `org.baremetal.llm.DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION`).
* **Lifecycle**: inference/benchmark/model load/free use background
  coroutines/threads; `onCleared` cancels jobs and a dedicated cleanup thread
  waits for them, signals cancellation, then frees the session and model
  handles off the main thread. Model switches free the previous session and
  model under a coroutine `Mutex` after cancelling stale loads.

### Manifest audit (Phase 23E, release APK)

Checked `apps/android/app/src/main/AndroidManifest.xml` and the merged release
manifest / built APK with `aapt2 dump permissions` and `aapt2 dump xmltree`:

* **Permissions**: the source manifest declares no `<uses-permission>` entries.
  The merged release manifest contains only the androidx-generated
  signature-level `org.baremetal.llm.DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION`
  (plus its `<permission>` declaration). There is no `INTERNET`, storage,
  location or other dangerous permission. This is unchanged by the audit.
* **`android:allowBackup`**: `false` on `<application>`, so app-private models,
  results, settings and the telemetry state are not copied to Android backup or
  device-transfer targets. Kept as is.
* **`exported` flags**: `MainActivity` is `exported="true"` because it is the
  launcher activity with the `MAIN`/`LAUNCHER` intent filter required on
  API 31+; it exposes no other entry point. The merged androidx provider
  `androidx.startup.InitializationProvider` is `exported="false"`. The merged
  androidx `androidx.profileinstaller.ProfileInstallReceiver` is
  `exported="true"` but is guarded by `android:permission="android.permission.DUMP"`
  (system-only caller permission). No app-code component is exported, and no
  manifest change was needed.

## 5. Verification performed (Emulated, 2026-12-15)

Commands and results (emulator AVD `bmllm-test`, image
`system-images;android-36;google_apis;arm64-v8a`, Android 16 API 36; all adb
commands targeted `-s emulator-5554`; the physical device was not used):

* `apps/android/build-release.sh` → **PASS**; `app-release.apk` contains
  `lib/arm64-v8a/libbmllm_android.so` and `classes.dex`; `aapt2` / `apkanalyzer`:
  package `org.baremetal.llm`, minSdk 26, target/compileSdk 36, no
  `INTERNET` or storage permission, no `debuggable=true`; `apksigner verify`
  **Verifies** v2 signature (CN=baremetal.llm Local Release); R8 minify +
  resource shrink enabled.
* `adb -s emulator-5554 install -r app-release.apk` → Success; launched
  `org.baremetal.llm/.MainActivity`; native library loaded ok.
* Model import path: pushed `stories260K-f32.gguf` / `stories15M-q4_0.gguf`
  into emulator app-private `files/models` (root on emulator only for test
  setup) to exercise loading; also selected an invalid 8-byte `bad.gguf` via
  the actual SAF `OpenDocument` picker → copied into `filesDir/models` and the
  UI showed `Model load failed: gguf parse error: BadMagic` (graceful, no
  crash); model picker switched models without crash.
* Chat (emulated timings, **not** device results): stories260K f32 generated
  until context exhaustion (`Context 128/128 tokens`, 123 generated tokens,
  prefill 639.08 tok/s, decode 20.83 tok/s, TTFT 9.39 ms observed on the
  emulator) with the context-full message shown; stories15M q4_0 cancelled
  mid-stream (`Context 35/128`, generated 34, "Generation stopped by user
  (cancelled)."); Reset returned to `Context 0/128` with cleared stats and
  messages. Stop/cancel and reset verified.
* Benchmark (emulated): stories260K f32, 32 prompt tokens / 64 output tokens
  / ctx 128 / 4 workers / 1 warm-up / 3 measured / greedy / stop-at-EOS
  produced schema-v1 JSON saved in app-private `files/results` (device
  `android-emulator`, boot_env `android-hosted`, backend
  `aarch64-neon-dotprod-fp16`, quantization `f32`, evidence `emulated`,
  `failure: null`, 3 runs, 64 generated ids, 63 token latencies,
  `peak_engine_alloc_bytes` non-null). Cross-edition check: hosted
  `cargo run --release -q -p platform-hosted -- bench ...` with the same
  config produced identical `prompt_sha256`
  (`8e3347a7dd919429cda3888d1b97bce919261b3e0a36009bd0243b5e0b2b9562`) and
  identical 64/64 generated token ids.
* Export: via the UI `Export JSON` and `Export CSV` opened the SAF
  create-document picker and saved `benchmark-*.json` (4257 B) and
  `benchmark-*.csv` (3164 B) to Downloads; CSV has one row per measured run.
* Thermal supplementary (emulator): PowerManager status `NONE` start/end,
  BatteryManager sticky-intent battery temp `25.0 °C` start/end, shown with
  the "supplementary Android APIs, not calibrated" label and stored in the
  `.meta.json` sidecar; record `temperature_*_mc` = 25000.
* History persisted across app restart; Export JSON/CSV buttons remained
  available for the stored record.
* Benchmark cancellation: pressed Cancel during a stories15M q4_0 benchmark;
  the run stopped and the UI showed `Benchmark cancelled.` without saving a
  partial result.
* Rust quality: `cd platform/android && cargo fmt --check` and
  `cargo clippy --target aarch64-linux-android -- -D warnings` clean;
  `cargo ndk -t arm64-v8a build --release` succeeds.

## 6. Scripted headless benchmarks (instrumentation + `tools/bench-android.sh`)

### 6.1 Headless entry point (no UI interaction, no exported app surface)

The release-mode instrumentation APK contains a custom
`android.app.Instrumentation` class
`org.baremetal.llm.bench.BenchInstrumentation`. The component is
`org.baremetal.llm.test/org.baremetal.llm.bench.BenchInstrumentation`;
it runs in the target app process with the target app's UID, so it can read
and write app-private storage (`filesDir/models`, `filesDir/results`) without
root and without `run-as` on the non-debuggable release app. The app UI is
never launched and no activity is rendered; `BenchConfig.ui_enabled` is false.

Invocation from adb (config JSON passed inline, base64 or as a readable path):

```sh
adb -s <serial> shell am instrument -w \
  -e config '{"op":"bench","model":"/data/user/0/org.baremetal.llm/files/models/stories260K-f32.gguf","model_sha256":"<sha256>","prompt_tokens":32,"output_tokens":32,"context_len":128,"workers":1,"warmup_runs":1,"measured_runs":2,"backend":"aarch64","temperature":0.0,"top_k":0,"top_p":1.0,"seed":0,"stop_at_eos":false,"output_file":"bench-android-test.json"}' \
  org.baremetal.llm.test/org.baremetal.llm.bench.BenchInstrumentation
```

`-e config_b64 <base64(JSON)>` and `-e config_path <path>` are also accepted.
Three ops:

* `prepare`: `{"op":"prepare","model_name":"<name>.gguf","model_source":"/data/local/tmp/...","model_sha256":"<hex>"}`
  copies the source into app-private `filesDir/models/<name>.gguf` (skipping
  the copy only when the destination already hashes to the expected value),
  computes SHA-256 on device with `MessageDigest`, verifies it against
  `model_sha256`, opens the model via JNI for `nativeModelInfo`, and returns
  `model_path` (app-private absolute path), `model_sha256`, `model_bytes` and
  `model_info` (includes `config.max_seq_len`).
* `bench`: requires the model path in app-private storage (absolute, or
  relative to `filesDir`), verifies SHA-256 again, validates the request
  fields, opens the model via `NativeBridge.nativeOpenModelWithBackend` for the requested backend, and calls
  `BenchRunner.run` -> `NativeBridge.nativeRunBenchmark` (the same JNI path
  as the UI; `platform/android/src/bench.rs` -> `crates/benchmark` runner:
  shared corpus prompt via `benchmark::prompt::build_prompt`, fixed-work
  `stop_at_eos=false`, `run_with_eos`, `build_record`, `json::to_json`).
  Prompt tokens are built inside native from the compiled-in shared corpus
  `benchmarks/prompts/benchmark_corpus.txt` (tokenized without BOS, repeated/
  truncated to `prompt_tokens`, BOS first when the tokenizer adds BOS); the
  complete id list and `prompt_sha256` are recorded in the JSON. The op writes
  the schema-v1 JSON to app-private `filesDir/results/<output_file>` and
  returns in the instrumentation result bundle: `ok`, `result_path`,
  `record_json`, `model_sha256`, `filename` (or `ok=false`, `error`,
  `error_class`).
* `stress` (JNI regression path, H-A7): loops `nativeReset` + `nativeGenerate`
  until at least `total_tokens` (default 2048) token callbacks have been
  delivered through the Kotlin `TokenCallback`; fields `model`, optional
  `model_sha256`, `context_len`, `workers`, `backend`, `prompt_text`,
  `max_new_tokens` (default 32), `total_tokens` (default 2048), sampler.
  Returns `ok`, `total_generated`, `total_callbacks`, `iterations`,
  `elapsed_ms`, `model_sha256`. With a model whose context allows it (or a
  temporary test copy with a larger `llama.context_length`), setting
  `max_new_tokens = total_tokens` exercises >512 callbacks inside one native
  `nativeGenerate` frame.

`am instrument -w` prints each result bundle entry as
`INSTRUMENTATION_RESULT: key=value`; the script extracts `record_json` from
that output because the non-debuggable release app's private directory is not
pulled with `adb shell`/`run-as` (the file is still written app-privately on
device as required, and its path is printed in `result_path`).

### 6.2 One-command phone-day procedure (`tools/bench-android.sh`)

**Device write scope (not read-only).** Running `tools/bench-android.sh`
without `--dry-run` **writes to the device**: it installs/replaces the release
app APK and the release instrumentation APK (`adb install -r`), pushes the
model file to `/data/local/tmp/bmllm-bench-<name>` and sets that temporary
file's mode to `644` (`chmod`), and the instrumentation `prepare` op copies
the model into app-private storage (`filesDir/models/<name>.gguf`, replacing
it only when the existing copy does not match), then each `bench` cell writes
a schema-v1 JSON file under app-private `filesDir/results/`. It **never**
changes device settings (`settings put`, governors, brightness, stay-awake,
etc.), never runs `adb root`/`su`/root writes, never touches partitions or
fastboot/reboot, and its property/sysfs/battery/power reads are read-only.
`--dry-run` performs no adb command at all and is safe. Only run the driver
on a device on which installing the APKs and writing the model/results files
is acceptable (owner approval required for a new device).

Prerequisites (host/phone setup; the script never modifies device settings):

* Phone unlocked once with **USB debugging authorized** for this computer;
  `adb devices` shows the phone as `device` (the script requires
  `--serial <serial>` or `ANDROID_SERIAL`, so it never picks another device).
* Battery **> 50 %** (plugged in or not is recorded via `dumpsys battery`;
  the user may prefer unplugged/airplane mode to reduce thermal/radio load).
* **Screen on**; "Stay awake while charging"/screen stay-awake enabled **by
  the user** in Developer options if desired (the script never changes it).
* **Airplane mode recommended** by the user to reduce modem/network noise.
* Close other foreground workloads; host has `adb`, `python3`, JDK 17, Android
  SDK/NDK (`ANDROID_HOME` or `~/Library/Android/sdk`) and Cargo/cargo-ndk if
  rebuilding. No root is needed on the phone.

The whole standard Android matrix with ONE command:

```sh
tools/bench-android.sh \
  --serial <PHONE_SERIAL> \
  --model models/stories15M-q4_0.gguf \
  --matrix benchmarks/matrix.toml \
  --cooldown-seconds 10
```

What the command does:

1. Parses `--matrix` (same TOML schema as `benchmarks/matrix.toml`:
   `workers`, `prompt_tokens`, `output_tokens`, `measured_runs_min`,
   `warmup_runs_min`, `stop_at_eos`, sampler values; requires
   `ui_enabled=false`). If either release APK is missing (or `--rebuild`),
   runs `apps/android/build-release.sh`. `--dry-run` prints the plan and exits
   without any adb/install/push/device access.
2. Verifies `adb -s <serial> get-state` is `device`, installs the release app
   APK and the release instrumentation APK with `adb install -r`, and checks
   the instrumentation component is registered.
3. Pushes the model to `/data/local/tmp/bmllm-bench-<name>` (mode `644`),
   verifies SHA-256 on device with `sha256sum`, then runs the `prepare`
   instrumentation op which copies it into app-private `filesDir/models/`
   and verifies SHA-256/byte size again on device. The app-private model path
   is used for every cell.
4. Reads device properties/sysfs/battery/power **without modifying them**
   (read-only) **before** the first cell and **after** the last cell into
   `benchmarks/results/android/<date>/meta/device-info-<model>-<backend>.json`
   (see confounders below).
5. Schedules every matrix cell `(prompt_tokens, output_tokens, workers)` with
   `context_len` defaulting to the model's `max_seq_len` (or `--context-len`),
   `warmup_runs`/`measured_runs` from the matrix minimums, greedy sampler,
   `stop_at_eos=false`, `backend=aarch64` (or `--backend scalar`) and
   `ui_enabled=false`. Cells with `prompt_tokens + output_tokens > context_len`
   are **skipped with an explicit reason** (for the 128-token TinyStories
   models in `models/`, this means only `prompt=32, output=32` cells fit; the
   full `benchmarks/matrix.toml` needs a model with a larger context). Each
   successful cell is validated (schema v1, model SHA, config fields, run
   count, `ui_enabled=false`, and emulator/physical evidence consistency) and
   written to
   `benchmarks/results/android/<date>/android-<model>-p<p>-g<g>-w<w>-c<ctx>-<backend>.json`.
   Between cells the script sleeps `--cooldown-seconds` (default 10 s) to let
   the device cool/return to baseline.
6. On any instrumentation/validation failure it records the cell error,
   continues the remaining cells, and exits non-zero (or if zero cells
   succeeded); it also writes
   `benchmarks/results/android/<date>/meta/manifest-<model>-<backend>.json`
   with per-cell status, wall seconds, device path, record file, counts,
   APK SHA-256s, model hash and cooldown.
7. Prints the results directory and a ready-to-run `benchcmp` suggestion:

```sh
cargo run --release -p benchcmp -- \
  --out benchmarks/results/compare-android-<date> \
  --title "Android <date>" \
  benchmarks/results/android/<date>
```

`benchcmp` ingests the record JSON files; `/meta` is not read because
`benchcmp` reads only top-level `*.json` in a directory. Emulator records are
`boot_env=android-hosted`, `evidence=emulated`, `device=android-emulator`:
`benchcmp` ingests and groups them but refuses hardware comparison and labels
them `NOT hardware` (verified). On physical hardware the records are
`evidence=physical-device` and `device=${Build.MANUFACTURER} ${Build.MODEL}`;
the script fails if the record's evidence/device labels conflict with its
read-only emulator heuristic (`sdk_gphone`/`goldfish`/`ranchu`/`generic`/
`emulator` in props).

Useful options: `--dry-run`, `--rebuild`, `--skip-build`, `--apk`, `--test-apk`,
`--date YYYY-MM-DD`, `--results-dir DIR`, `--backend scalar|aarch64`,
`--context-len N`, `--cooldown-seconds S`, `--model`, `--matrix`, `--serial`.
Requires `python3` (used for TOML/JSON handling and adb orchestration) and
`adb`.

### 6.3 Confounders recorded (read-only reads) and not recorded

Recorded per run in the schema-v1 JSON: `device`, `hardware_variant`,
`firmware` (build fingerprint), `boot_env`, `evidence`, `backend`,
`cpu_features` (runtime), `model_sha256`, `quantization`,
`prompt_sha256`/token list, full sampler/config, per-run `temperature_start_mc`
/`temperature_end_mc` from Android `BatteryManager` sticky intent
(`EXTRA_TEMPERATURE`, tenths °C -> mC), `cpu_khz_start`/`cpu_khz_end` from
`/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq`, and per-token decode
latencies/prefill/TTFT; energy is `not-measured`/`null` (never estimated).

Recorded in `meta/device-info-<model>-<backend>.json` at start and end:
`ro.product.device`, manufacturer/model/board/name, `ro.hardware`,
`ro.boot.hardware`, `ro.board.platform`, `ro.build.fingerprint`,
`ro.build.display.id`/`id`/`type`/`tags`, Android release/SDK, kernel
`uname -r` + `/proc/version`, cpufreq per-policy `<policy>` governor plus
current/max/min frequency (kHz; `scaling_cur_freq` fallback
`cpuinfo_cur_freq`, `null` if unreadable) and `related_cpus`, thermal zones
`/sys/class/thermal/thermal_zone*` `type` and raw `temp_mc`, `dumpsys battery`
level/status/temperature, `/proc/loadavg`, power `mWakefulness`,
`stay_on_while_plugged_in` and `screen_brightness` (read-only `settings get`),
plus APK SHA-256s, model hash, matrix path and host UTC timestamps.

Not recorded/controlled (unknown -> `N/A` or honest omission): ambient
temperature/humidity, panel luminance/bloom (only the settings brightness
value), charger type/power delivery, background app CPU/GPU/NPU activity
beyond `loadavg`, radio/Wi-Fi state beyond the user's airplane-mode choice,
and thermal/aging history before the run. These are documented confounders;
the matrix cooldown and start/end snapshots let readers see drift but do not
eliminate it.

### 6.4 Follow-up verification performed (Emulated, 2026-12-15)

All on the same Android 16 API 36 `arm64-v8a` AVD `bmllm-test`, with adbd
unrooted (`adb unroot`; shell UID 2000, SELinux `Enforcing`) to match a
non-debuggable physical-device workflow:

* `./gradlew assembleRelease assembleReleaseAndroidTest` / updated
  `apps/android/build-release.sh` **PASS**; app APK 5,422,937 B and test APK
  10,692 B both verify v2 with the same release certificate (sizes for the
  build used in this verification); test APK
  manifest has only the `<instrumentation>` component targeting
  `org.baremetal.llm`; release app manifest unchanged (no new exported
  component, no INTERNET/storage permission).
* Direct `am instrument -w -e config_b64 ...` `prepare` and `bench` ops ran
  against `/data/local/tmp`-pushed models, copied them into app-private
  storage with matching SHA-256, wrote schema-v1 JSON into app-private
  `filesDir/results/`, and printed `result_path`/`record_json`.
* `tools/bench-android.sh --serial emulator-5554 --model
  models/stories260K-f32.gguf --matrix /tmp/bmllm-small-matrix.toml
  --cooldown-seconds 1` and the same for `models/stories15M-q4_0.gguf`
  (small matrix: workers `{1,2}`, prompt `{32}`, gen `{32}`, reps 2,
  warm-up 1): **4/4 cells ok**, 0 skipped, 0 failed; records written to
  `benchmarks/results/android/2026-12-15/` with `android-emulator`,
  `evidence=emulated`, backend `aarch64-neon-dotprod-fp16`, 32 prompt
  tokens, 32 generated tokens, 2 runs each; meta files written for both
  models (emulator cpufreq policies `schedutil`, thermal_zone0 battery
  25000 mC, battery 100 %/250 tenths °C, loadavg and wakefulness recorded).
  `--dry-run` verified for the 48-cell standard matrix.
* 5-repetition cell test (workers 1, prompt 32, gen 64, reps 5, warm-up 1)
  returned 5 runs / 64 generated tokens / 63 latencies per run and parsed
  correctly; output JSON is ~6 KB per cell.
* `cargo run --release -q -p benchcmp -- --out /tmp/bmllm-benchcmp --title
  "Android emulator smoke (emulated)" benchmarks/results/android/2026-12-15`
  ingested all 4 records (4 groups), issued the expected "not a hardware
  comparison ... evidence=emulated" refusals, and wrote `results.csv`,
  `report.md`, `parity.md` and the SVG charts.
* Post-refactor UI smoke: release app launched, loaded a model, and the UI
  Benchmark button (now calling the shared `BenchRunner`) completed a 3-run
  stories15M q4_0 run and displayed the emulated result.

### 6.5 Second-pass audit fixes (H-A7, H-H6, H-L4)

* **H-A7 (fixed)** — `platform/android/src/lib.rs` `nativeGenerate` now wraps
  each per-token callback (`new_string` + `call_method`) in
  `env.with_local_frame(4, ...)`, releasing the `jstring` and any temporary
  local references after every token instead of leaking one `jstring` per
  generated token. Regression path: the instrumentation `stress` op above.
  Verified on the emulator (new native library in the release APK):
  stories260K f32 with `context_len=128`, `max_new_tokens=32`,
  `total_tokens=2048` → `total_callbacks=2048`, `iterations=64`; and a
  temporary `/tmp` test copy of stories260K with `llama.context_length`
  patched to 2048 (not committed) with `max_new_tokens=1024`,
  `total_tokens=1024` → `iterations=1`, `total_callbacks=1024` (1024
  callbacks in one native frame, well over the ~512 local-ref table bound).
  Logcat after both runs had no `local reference`, `JNI ERROR`, `JNI
  DETECTED`, `FATAL EXCEPTION`, `SIGABRT`/Fatal signal entries.
* **H-H6 (fixed in docs/notes)** — Section 6.2 now starts with the explicit
  **Device write scope (not read-only)** statement: installs/replaces both
  APKs, pushes the model to `/data/local/tmp` + `chmod 644`, copies into
  app-private `filesDir/models`, writes per-cell JSON under app-private
  `filesDir/results`; `--dry-run` performs no adb command and is safe; the
  script never changes settings/governors, runs root/su, or touches
  partitions. `tools/bench-android.sh`'s device-info notes were updated to
  match.
* **Regression gate** — `tools/verify.sh` rerun after these fixes: **12/12
  PASS** (fmt, clippy, host tests, no_std core, kernel/qemu-virt/alioth
  clippy+build, safety guard, kernel build, qemu smoke, qemu inference
  parity, android lib); `platform/android` fmt + clippy
  (`aarch64-linux-android`) clean; `apps/android/build-release.sh` rebuilds
  the release app APK + instrumentation APK with the fixed native library.
* **H-L4 (fixed)** — the release APK now bundles `assets/LICENSE` (project
  Apache-2.0), `assets/NOTICE`, `assets/THIRD_PARTY_NOTICES.txt` (Rust jni
  MIT notice, AndroidX/Kotlin/coroutines Apache-2.0 note, Spleen BSD-2 notice
  note, model licence note), `assets/SPLEEN-LICENSE.txt` (the Android Compose
  UI uses the system font, not Spleen; the notice is included because the
  project NOTICE references it) and `assets/model-licenses.json`. Settings
  has an "About & licences" card with buttons that open each bundled asset in
  a scrollable dialog (selectable text). `nativeModelInfo` now exposes GGUF
  `sha256`, `license_name` (`general.license.name` / `general.license`) and
  `license_link` (`general.license.link`). Importing a model shows a "Model
  licence" dialog with file name, SHA-256, licence, source and notice:
  embedded GGUF metadata if present, otherwise the bundled known-model match
  by SHA-256 (the eight TinyStories test GGUFs → MIT, upstream
  ggml-org/tiny-llamas/karpathy/tinyllamas), otherwise an honest
  `N/A (not declared)` fallback. Model weights are not bundled in the APK.
  Verified `unzip -l app-release.apk` lists all five assets; release
  build/lint passes and the Settings/model-licence dialog code is present in
  the release dex (`strings classes.dex`); full manual UI click-through of
  every licence dialog was not completed (emulator availability was
  intermittent in this pass).

### Unverified / pending

* Physical POCO F3 installation, launch, timings and
  `tools/bench-android.sh` runs were later completed in owner-approved windows
  and are recorded under `benchmarks/results/android/` (numbers above remain
  emulator numbers and must not be reported as Alioth hardware results;
  emulator records are marked `evidence: emulated` and
  `device: android-emulator`). Phase 16–17 schema-v2 collection and the
  Phase 16 thermal/provenance acceptance window are still pending a device
  window; physical Android measurements still lack validated board
  temperature/CPU-frequency fields.
* Panic fault-injection at the JNI boundary (guard is implemented; no panic
  was induced in the release app).
* Models other than stories260K f32 and stories15M q4_0 were not exercised
  on Android, and non-Downloads SAF destinations were not exercised. Full
  standard matrix cells requiring more than the model's `max_seq_len` are
  skipped by design and were not exercised on a larger-context model.
* Android unit/instrumentation assertions beyond the headless benchmark
  entry point and JNI stress path were not added; verification was manual
  UI/adb, scripted emulator runs and the shared workspace tests.
* The H-L4 About/licences and model-licence dialogs were verified by release
  build/lint and APK asset listing; a full manual UI click-through of every
  licence dialog on the emulator was not completed in this pass (emulator
  availability was intermittent).
