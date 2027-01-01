# Contributing to baremetal.llm

Thanks for your interest. baremetal.llm is a research project and a developer
preview; small, well-evidenced changes are easier to review than broad ones.
By contributing you agree that your contribution is licensed under
Apache-2.0 (see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE)). Third-party
material must be recorded in [`docs/provenance.md`](docs/provenance.md).

## Development setup

### Rust and host tools

Install Rust with [rustup](https://rustup.rs). The toolchain and targets are
pinned in [`rust-toolchain.toml`](rust-toolchain.toml): the `stable` channel
with `rustfmt`, `clippy` and `llvm-tools`, plus the
`aarch64-unknown-none` and `aarch64-linux-android` targets. rustup installs
the components and targets automatically when you enter the repository.

For scripts and tests you also need Python 3 and a POSIX shell.

### QEMU

Install `qemu-system-aarch64` and put it on `PATH` to run the emulated kernel
(`tools/qemu-*.sh`). QEMU is optional for host-only work; the verification
script reports missing tools as `SKIP` in developer mode.

### Android

The Android build needs:

- JDK 17;
- an Android SDK with `compileSdk` 36 (the app sets `minSdk` 26 and
  `targetSdk` 36 in `apps/android/app/build.gradle.kts`);
- Android NDK `28.2.13676358`, selected with `ANDROID_NDK_HOME` as described
  in [`docs/android.md`](docs/android.md) and
  [`docs/phase23/android-release.md`](docs/phase23/android-release.md);
- `cargo-ndk` and the `aarch64-linux-android` Rust target;
- the signing separation described in
  [`docs/phase23/android-release.md`](docs/phase23/android-release.md).

Local Android builds are developer-signed (use `apps/android/build-release.sh --dev`) unless maintainer credentials are configured. Dev-signed APKs
are not for public distribution.

### Optional accelerator workspaces

`integrations/ounpu-kernel` and `integrations/ounpu-android` pull the private
OpenUnifiedNPU repository. They are not part of the root workspace or the
public build and are not needed for normal contributions.

## Before opening a pull request

1. Run the public verification gate:

   ```sh
   tools/verify-public.sh
   ```

   It is the public entry point for a PR and does not require the private
   OpenUnifiedNPU repositories. For the workspace-level checks locally, use
   `tools/verify.sh` (developer mode) or `tools/verify.sh --strict` (turns
   missing-dependency skips into failures and adds the real-model parity
   stage). The full internal release gate (`tools/release-gate.sh`) also
   expects the private OUNPU workspaces and is not required for public PRs.

2. Keep formatting and lints clean for anything you change in Rust:

   ```sh
   cargo fmt --all --check
   cargo clippy --workspace --all-targets -- -D warnings
   ```

3. Follow the safety and correctness rules below.

## Rules

### Kernel bit-identity

The portable scalar backend is the reference. Optimized kernels, including
the AArch64 NEON / dot-product / FP16 paths and quantized matvec/matmul
kernels, must stay **bit-identical** to the scalar reference and the
committed oracle vectors, as described in [`docs/kernels.md`](docs/kernels.md)
and the existing tests. Do not loosen numerical parity tolerances, thermal
limits, watchdogs or other safety checks to make a change pass.

### No phone flashing

Do not add or run code that flashes, erases, changes slots or otherwise
writes to a phone's storage. The supported physical deployment is RAM-only
`fastboot boot` with an explicit serial and an alioth manifest-backed image;
see [`docs/deployment.md`](docs/deployment.md) and
[`docs/phase23/deployment-safety.md`](docs/phase23/deployment-safety.md).
Tests must not require a phone or call a real `adb` or `fastboot`: use fake
executables and mocks on `PATH` (for example `tests/deploy/run.sh`). Never
instruct a user to run `fastboot flash` or any destructive command.

### No weights, firmware or secrets in pull requests

Do not commit model weights (`*.gguf`, `*.bin`), datasets, firmware, vendor
blobs, keystores, signing properties or private keys. Models are downloaded
by `tools/models/fetch.sh` and are git-ignored; see
[`models/README.md`](models/README.md). Signing files (`keystore.properties`,
`*.jks`, `*.keystore`, `*.p12`) are git-ignored and must stay untracked.

### Sanitize evidence and keep personal data out

Do not put secret values, real phone serial numbers, user names or personal
paths into files, logs, issues, pull requests or commit messages. Refer to
findings by file, line and category.

Images and other identifiers can leak through logs or attachments. Before
committing logs, benchmark records or documentation that quote a device or
path, run the evidence sanitizer:

```sh
python3 tools/security/sanitize-evidence.py --check benchmarks docs
python3 tools/security/sanitize-evidence.py benchmarks docs
python3 -m unittest discover tools/security/tests
tools/security/scan-repo.sh
```

The sanitizer rewrites serials to a stable alias (`device-A`, ...) and
personal paths to `$REPO/...`, `$HOME/...` or `$TMP/...`; it leaves numbers,
hashes, token ids and timings unchanged, keeps JSON valid and is idempotent.
`--check` does not write and exits non-zero if anything would change.
`tools/security/scan-repo.sh` exits non-zero on a finding not covered by
`tools/security/allowlist.txt`; allowlist entries give a category, path and
reason, never a value.

## Commit style

- Make small, focused commits; one logical change per commit.
- Use an imperative subject line in the style already used in the repository,
  for example `docs(phase23): ...`, `security: ...`, `crates: ...` or
  `benchmarks: ...`.
- Put the reason, the commands run and their real results in the commit body
  or the pull request when they are not obvious. Do not claim a result that
  was not run.
- Do not include secrets, serials, personal paths or e-mail addresses in
  commit messages.

## Reporting bugs and security issues

Use the issue templates under [`.github/ISSUE_TEMPLATE/`](.github/ISSUE_TEMPLATE/)
for bugs and feature requests. Do not report security vulnerabilities in a
public issue; follow [`SECURITY.md`](SECURITY.md) instead. Never attach
unsanitized logs or device identifiers to an issue.

## Documentation and public checks

Start with the [documentation index](docs/README.md). Update the guide that owns a changed command or behavior, link its evidence and keep dated measurements tied to their original build. Test Markdown links with `python3 tools/ci/check-doc-links.py`. Check diagrams in a Mermaid preview and verify examples in a fresh checkout.

Open a PR against public `main`. Include the test command, target, model and relevant limitations. Keep firmware, model weights, private paths and device identifiers out of commits. The [public workflow](.github/workflows/ci.yml) covers host tests, ARM, QEMU, Android and security checks. Resolve failures before merging. See the [release process](docs/RELEASE.md) for source exports.

### Preview the documentation site

With Node.js 22 or later, run the following from the repository root.

```sh
(cd tools/wiki && npm ci --ignore-scripts && npm run build)
python3 -m http.server 8000 --bind 127.0.0.1 --directory target/wiki
```

Open [the preview](http://localhost:8000). Edit the source guides in `docs/`. To add a page to search and navigation, list it in `tools/wiki/build.mjs`. Only selected pages and named assets ship. Links to other documents open the public repository. The [Pages workflow](.github/workflows/pages.yml) checks the build on documentation PRs and publishes only from public main.
