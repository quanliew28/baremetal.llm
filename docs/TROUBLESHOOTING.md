# Troubleshooting

Common errors from the scripts in this repository, with their cause and fix.
The messages are quoted from the scripts or documented runs; nothing here asks
you to weaken a thermal limit, watchdog or deployment check. For a phone that
is stuck or unresponsive, read [`RECOVERY.md`](RECOVERY.md) first.

## Missing model

Typical messages:

```text
alioth-bootimg: model not found: models/stories15M-q4_0.gguf (set BMLLM_MODEL_PATH or run tools/models/fetch.sh)
qemu-ounpu: model not found: ... (run tools/models/fetch.sh)
```

`tools/verify-public.sh` also reports `BLOCKED` with
`missing model(s): ...` for stages that need a model, and strict
`tools/verify.sh --strict` prints `missing models/<name>.gguf`.

**Cause.** Models are not committed. `models/` is git-ignored and is filled by
[`tools/models/fetch.sh`](../tools/models/fetch.sh); only a fresh fetch (or a
previously fetched worktree) has the files.

**Fix.** Run the fetch script and retry:

```sh
tools/models/fetch.sh
```

`tools/qemu-infer.sh` runs the fetch itself if its default model is missing.
For a non-default model, pass or export `BMLLM_MODEL_PATH` (and
`BMLLM_DISK_IMAGE` where a QEMU script uses a disk image). `BLOCKED` in
`verify-public` means a prerequisite is missing, not that a test failed.

## Model download checksum or size mismatch

Typical messages from `tools/models/fetch.sh`:

```text
SHA-256 mismatch for <url>
  expected <sha256>
  got      <sha256>
SHA-256 mismatch for <file> (expected <sha256>, got <sha256>)
size mismatch for <file> (expected <bytes> bytes, got <bytes> bytes)
```

**Cause.** A partial or corrupted download, a moved/corrupted cache file, or a
different local artifact under the same name. The pins are hard gates: the
script exits instead of updating hashes.

**Fix.** Re-run with `--force` to re-download/re-convert/re-quantize, and check
free disk space. Do not edit the expected hashes or byte size to make a
mismatch pass.

```sh
tools/models/fetch.sh --force
```

## Android NDK not found

Typical messages:

```text
Android NDK not found
cargo-ndk not found
rust target aarch64-linux-android not installed
error: ANDROID_NDK_HOME is not set to an existing directory
error: llvm-nm not found under $ANDROID_NDK_HOME/toolchains/llvm/prebuilt
```

The first three are `BLOCKED` reasons from `tools/verify-public.sh`; the last
two come from `tools/android-jni-symbols.sh`.

**Cause.** The Android SDK/NDK is not installed at a location the scripts know,
`ANDROID_NDK_HOME` points to a missing directory, `cargo-ndk` is not on `PATH`,
or the Rust Android target is absent.

**Fix.** Install Android NDK `28.2.13676358`, JDK 17 and the Android SDK with
`compileSdk` 36, then expose the SDK and NDK:

```sh
export ANDROID_HOME="$HOME/Library/Android/sdk"          # your SDK path
export ANDROID_NDK_HOME="$ANDROID_HOME/ndk/28.2.13676358"
cargo install cargo-ndk                                  # if not already on PATH
rustup target add aarch64-linux-android
```

`apps/android/build-release.sh` also selects `$ANDROID_HOME/ndk/28.2.13676358`
when present. `docs/phase23/android-release.md` covers signing and release
builds.

## QEMU missing

Typical messages:

```text
qemu-infer: qemu-system-aarch64 not found
qemu-bench: qemu-system-aarch64 not found
qemu-ounpu: qemu-system-aarch64 not found
```

Other `tools/qemu-*.sh` scripts print the same message (or `SKIP:
qemu-system-aarch64 not found`), and `tools/verify-public.sh` records the
affected stages as `BLOCKED` with `qemu-system-aarch64 not found`.

**Cause.** QEMU for AArch64 is not installed, or its binary is not on `PATH`.

**Fix.** Install QEMU (the `qemu-system-aarch64` binary) and put it on `PATH`,
then rerun the script. QEMU is optional for host-only work; `EMULATED` QEMU
evidence never counts as a phone measurement and never completes a physical
milestone.

## Thermal stop on the phone or in a test

Typical log lines:

```text
BMLLM: THERMAL STOP reason=RapidRise temp=50400 state=EmergencyStop mode=bench
BMLLM: THERMAL REFUSED mode=... reason=... state=... temp=... no_sensor_policy=...
BMLLM: THERMAL STOP reason=OverTemperature ...
```

**Cause.** The fail-closed thermal guard stopped or refused the run. The
benchmark gate samples once per second and stops when the rise since the
baseline over a 10-second window is 8 °C or more (`RapidRise`) or when the hard
70 °C limit is reached (`OverTemperature`); sensor faults also stop the run.
The Phase 22 `RapidRise` stop happened at the first 10-second window after
model load, rising 42.2 °C to 50.4 °C (first-window timing: internal record). It was the guard working as designed,
not a fault (`benchmarks/results/phase22-device/2026-12-20-qwen-decode/README.md`). `THERMAL REFUSED` at
admission can also mean a sensor fault or no sensor with a disallowing
policy.

**Fix.** Treat the run as failed, keep its log, let the phone cool and retry
from a cool start; do not change the limits, clock policy or guard. `bmllm.thermal=allow-nosensor` is only a
logged bounded no-sensor mode for environments such as QEMU, not a phone
bypass.

## Phone did not reach fastboot or did not come back

Typical messages from `tools/alioth-run.sh`:

```text
FAIL: phone did not reach fastboot
FAIL: device <serial> is only visible on the serial port, so alioth identity cannot be confirmed; ...
FAIL: phone did not come back within 150 s; needs a Power hold
alioth-run: refusing device '<serial>': fastboot getvar product reported ... expected 'alioth'.
```

**Cause.** The USB cable or port is not visible to `adb`/`fastboot`, the phone
is not in Android or bootloader state, the serial is wrong or missing, the
device is not alioth (or is only visible as a bare-metal serial port before
identity was confirmed), or the kernel is still holding after a run.

**Fix.**

- Check the cable and `adb devices` / `fastboot devices`; pass an explicit
  `--serial` or `ANDROID_SERIAL` (the tools never auto-pick a device).
- From Android, the script requests `adb reboot bootloader`; if the phone sits
  in fastboot already, `fastboot reboot` returns it to Android.
- If the phone is stuck or the kernel holds, hold **Power for about 10–15
  seconds** and let it boot Android normally. See
  [`RECOVERY.md`](RECOVERY.md).
- Do **not** recover with `fastboot flash`, `fastboot erase`, `fastboot
  format` or `fastboot --set-active`; this project uses RAM-only `fastboot
  boot` and never writes the phone's storage.

## mkimage lock or missing objcopy

Typical messages from `kernel/mkimage.sh`:

```text
mkimage: lock left by dead process <pid>; remove <repo>/kernel/target/mkimage.lock
mkimage: timed out waiting for <repo>/kernel/target/mkimage.lock
mkimage: llvm-objcopy/rust-objcopy not found (install rustup component llvm-tools)
```

**Cause.** Only one kernel image build may hold `kernel/target/mkimage.lock` at
a time; it protects a single output path and its manifest so a QEMU image and
an alioth image cannot overwrite each other. A lock left by a killed process
is not cleaned up automatically, and waiting for a live build times out after
900 seconds. The objcopy message means the Rust `llvm-tools` component is
missing.

**Fix.** If no kernel build is running, remove the reported lock directory
(`kernel/target/mkimage.lock`) and retry. If another build is running, wait
for it; never delete the lock or build a phone image while another kernel
build or `tools/verify.sh` is running. For the objcopy error:

```sh
rustup component add llvm-tools
```

## Android signing refusals

Typical messages from `apps/android/build-release.sh`:

```text
build-release.sh: refusing production release: no production signing credentials. ...
build-release.sh: refusing production release: incomplete production signing environment variables; missing: ...
build-release.sh: refusing build: signing material is tracked by git: ...
build-release.sh: refusing --dev: apps/android/keystore.properties exists but is not a dev signing file; ...
build-release.sh: apksigner not found: no build-tools under ANDROID_HOME.
```

**Cause.** Production mode is the default and never generates a key or uses a
default password. It refuses without explicit `BMLLM_RELEASE_*` credentials or
a production `apps/android/keystore.properties`. It also refuses if a keystore
or properties file is tracked by git, or if `--dev` finds a non-dev properties
file. `apksigner` is looked up in `$ANDROID_HOME/build-tools`.

**Fix.** For local development use `--dev` and keep the generated
`apps/android/keystore.properties` untracked (it is git-ignored and mode
0600). If a production or non-dev file is in the way of `--dev`, move it
aside. Install Android build-tools under `$ANDROID_HOME` so `apksigner` exists.
Never commit keys, keystores or passwords; see
`docs/phase23/android-release.md`.

## Boot image and deployment refusals

Typical messages from `tools/alioth-bootimg.sh` and `tools/alioth-run.sh`:

```text
alioth-bootimg: --dtb is required; do not invent an alioth DTB.
alioth-bootimg: DTB not found: <path>
alioth-bootimg: <dtb> does not start with FDT magic d00dfeed
alioth-bootimg: DTB IDs mismatch: ...
alioth-bootimg: refusing a stage-2 image without failsafes; missing: ...
alioth-bootimg: <image> manifest platform is ..., not 'alioth'; refusing to package a non-alioth kernel
alioth-bootimg: kernel manifest sha256 mismatch for <image>: ...; refusing ...
alioth-run: refusing image <path>: manifest sha256 mismatch ...
alioth-run: refusing image <path>: manifest platform is ... expected 'alioth'.
alioth-run: refusing image <path>: embedded QEMU variant marker ...
alioth-run: refusing image <path>: missing Android boot magic 'ANDROID!' ...
```

**Cause.** You passed a wrong/other-device DTB, did not extract your own
phone's DTB, built a kernel image for another platform (for example QEMU) or
edited/kept an old image whose manifest hash no longer matches. These checks
exist to prevent booting the wrong image on the phone.

A stage-2 image without the three
failsafe bootargs is refused because a crash would leave the phone hanging.

**Fix.** For missing failsafes, add `bmllm.failsafe=reset bmllm.wdt=on
bmllm.deadline=<seconds>` to `--cmdline`. Otherwise, extract your own alioth DTB (read-only from Android as described in
`docs/deployment.md`), rebuild with `tools/alioth-bootimg.sh` and let the
script write its matching manifest; do not edit manifests or force a
mismatched image. Use the documented RAM-only `fastboot boot` path. If a boot
hangs, hold Power for 10–15 seconds and see [`RECOVERY.md`](RECOVERY.md).

## Alpha 2 diagnostics

| Symptom | First check | Next step |
|---|---|---|
| ADB lists the phone twice | Compare the USB and wireless entries in `adb devices -l` | Select one serial explicitly. Two transports cannot act as two handsets |
| Fastboot disagrees with Android properties | Verify the selected product and bootloader lock state in fastboot | Stop on ambiguity and consult [recovery](RECOVERY.md) |
| GPU mode loses throughput | Check actual GPU calls and compare generated IDs | Repeat the [CPU baseline](PERFORMANCE.md) with identical inputs |
| No eligible peer | Check the model ID, authentication, busy state and heat readings | Confirm a trusted endpoint is ready. Efficiency requires normal heat |
| Pipeline times out | Check the staged binary, USB connection and time to transfer weights | Inspect stderr for replay. Adjust `--timeout` only for known slow operations |
| Cache acknowledgement fails | Check worker versions and cursor order | End the session and restart both workers from the original prompt |
| A device trial stops early | Identify the sensor and stop reason from the log | Let the device cool and retain the partial result. Keep protections enabled |
