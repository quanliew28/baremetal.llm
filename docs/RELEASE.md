# Release guide

This document describes how a maintainer prepares a release candidate of
baremetal.llm, runs the artifact workflow, verifies what it produced, and what
still requires the owner's explicit approval.

## Ground rules

- **Nothing is published automatically.** [`.github/workflows/release.yml`](../.github/workflows/release.yml)
  only builds artifacts and uploads them as GitHub Actions workflow artifacts.
  It has `permissions: contents: read` and contains no release creation, no
  `gh release`, no store upload and no push step. Creating a GitHub Release,
  pushing tags, distributing binaries or uploading to a store requires the
  owner's separate approval.
- **Signing never fails open.** The workflow builds a developer-signed APK
  (`apps/android/build-release.sh --dev`) unless a complete production signing
  credential set is configured as repository secrets. If any production secret
  is present but the required set is incomplete, the job fails instead of
  falling back to production or producing an unlabelled artifact.
- **No phone or block-device access** is needed for any release step.

## 1. Version bump and changelog

### Version policy

`VERSION` is the single user-visible release version (currently
`0.1.0-alpha.2`). Everything a user sees reports it: `bmllm --version` and
`bmllm -V` print `bmllm <VERSION> (<git short sha or unknown>)`, the Android
app uses it as `versionName`, release file names and manifests include it,
and the top `CHANGELOG.md` entry is for it.

Cargo package versions stay at `0.1.0` internally. The workspace crates are
not published to crates.io and are internal build units; changing them on
every pre-release would churn `Cargo.lock` for no user-visible benefit. This
is intentional, not an oversight: `VERSION` is the release identity and the
Cargo metadata is only an internal package version.

Android `versionCode` is derived deterministically from `VERSION` (the
profile of `MAJOR.MINOR.PATCH` with an optional `-alpha.N`, `-beta.N` or
`-rc.N` suffix):

```
MAJOR * 10_000_000 + MINOR * 100_000 + PATCH * 1_000 + preRelease
```

with `preRelease = 999` for a stable release, `N` for `alpha.N` (1..299),
`300 + N` for `beta.N`, and `600 + N` for `rc.N`. MINOR and PATCH must be
0..99 and the result must fit Android's `2147483647` limit. For
`0.1.0-alpha.2` the versionCode is `100002`. The Gradle build reads `VERSION`
for `versionName` and computes the same value; `tools/release/check-version.sh`
checks the VERSION/CHANGELOG/Android/`bmllm --version` agreement and the
policy in this document.

The kernel image does not print a release version banner; kernel benchmark
records keep the internal Cargo workspace version (`0.1.0`) in their
`build_id`.

### Steps

1. Update [`VERSION`](../VERSION) to the release version (for example
   `0.1.0-alpha.2`). The release workflow, `bmllm --version` and the Android
   build read this file.
2. Add or update the matching section in [`CHANGELOG.md`](../CHANGELOG.md):
   the heading must be `## [<VERSION>] - ...` (for example
   `## [0.1.0-alpha.2] - unreleased`). The workflow extracts this section as
   the draft release notes and fails if it is missing.
3. Leave the workspace package versions in `Cargo.toml` at `0.1.0` (see the
   version policy above); do not bump them with `VERSION`.
4. Run `tools/release/check-version.sh` and the local checks in section 5 (or
   at minimum `tools/verify-public.sh` plus the jobs for the files you
   changed) and commit. The release workflow's `preflight` job fails a tag
   push when the tag is not `v` followed by the exact contents of `VERSION`.

## 2. Tag and run the release workflow

The workflow triggers on:

- `workflow_dispatch` (any branch or tag, for a dry run), and
- push of any tag matching `v*`.

Create the tag locally on the reviewed commit:

```sh
version="$(tr -d '[:space:]' < VERSION)"
git tag -a "v${version}" -m "baremetal.llm v${version}"
```

Do not push the tag until the owner has approved publishing the tag itself.
When hosted Actions are available, either push the tag (`git push origin
"v${version}"`) or start a manual run:

```sh
gh workflow run release.yml --ref "v${version}"
```

`gh workflow run` only starts the workflow; it does not create a release.

## 3. Workflow jobs and artifacts

| Job | Runner | Artifact set | Contents |
|---|---|---|---|
| `preflight` | `ubuntu-latest` | none | checks `VERSION` is non-empty and a tag push equals `v<VERSION>` |
| `stage` | `ubuntu-latest` | `release-stage` | output of `tools/release/stage.sh` verified by `tools/release/verify-stage.sh`: source tarball, host CLI tarball, QEMU kernel image tarball, `THIRD-PARTY-NOTICES.txt`, `sbom/`, `RELEASE-NOTES.md`, `BUILD-PROVENANCE.json`, `SHA256SUMS` |
| `android-apk` | `ubuntu-latest` | `android-apk-dev-or-production` | release APK (`baremetal.llm-<version>-android-arm64-dev-signed.apk` for `--dev`, or `app-release.apk` for production), its `.sha256`, `PROVENANCE.json`, `SHA256SUMS` |

The `stage` job uses the default `ubuntu-latest` target
(`x86_64-unknown-linux-gnu`) and has not been verified locally on that macOS
host; treat the Linux host binary as unverified until the hosted job or a
Linux machine builds it. On an Apple-silicon macOS host, the same
`tools/release/stage.sh` builds and packages `aarch64-apple-darwin`; that path
was run and verified locally (internal record). The
Android APK job remains separate because it needs the NDK and signing
environment; `tools/release/stage.sh --apk <path>` can add a dev-signed APK to
a local staging directory. `tools/release/stage.sh` refuses a dirty tree and
never creates phone boot images.

Workflow actions are pinned by full commit SHA: `actions/checkout` reuses the
SHA pinned in [`ci.yml`](../.github/workflows/ci.yml); `actions/upload-artifact`
is pinned to
`ea165f8d65b6e75b540449e92b4886f43607fa02` (v4.6.2), resolved from
`git ls-remote https://github.com/actions/upload-artifact refs/tags/v4.6.2`.

### Production signing secrets

Production APK signing is used only when these repository secrets are set:

| Secret | Required for production | Purpose |
|---|---|---|
| `BMLLM_RELEASE_KEYSTORE_BASE64` | yes | base64 of the production `*.jks`/keystore file |
| `BMLLM_RELEASE_STORE_PASSWORD` | yes | keystore password |
| `BMLLM_RELEASE_KEY_ALIAS` | yes | key alias |
| `BMLLM_RELEASE_KEY_PASSWORD` | no | key password if it differs from the store password |

The workflow decodes the keystore to a mode-600 file under `$RUNNER_TEMP`
and passes `BMLLM_RELEASE_*` environment variables to
`apps/android/build-release.sh`. With none of the secrets set it runs
`apps/android/build-release.sh --dev`. Partial configuration fails the job.
Never commit keystores, passwords or `apps/android/keystore.properties`.

## 4. Verify artifacts before asking for publication approval

Download the workflow artifacts for the run. For every artifact set:

```sh
sha256sum -c SHA256SUMS        # Linux
shasum -a 256 -c SHA256SUMS    # macOS
```

Then check:

1. `BUILD-PROVENANCE.json` records the expected version, commit,
   `rustc`/`cargo` versions, host triple, build flags and the SHA-256 and size
   of every staged artifact. For staged directories, run
   `tools/release/verify-stage.sh <dir>`; it verifies `SHA256SUMS`, extracts
   every tarball, checks LICENSE/notices in each archive, runs the host
   binary `--version` against `VERSION`, validates the QEMU manifest and
   checks provenance (and SBOMs) for parsing, artifact hashes and private
   paths.
2. The host tarball contains `bmllm`, `LICENSE`, `NOTICE`,
   `THIRD-PARTY-NOTICES.txt`, `VERSION` and `README.md`; unpack it into a
   temporary directory and run `bmllm --version` and `bmllm info`.
3. The QEMU tarball contains the image, its `.manifest.json` and
   `RUN-INSTRUCTIONS.md`; the manifest `image_sha256` matches the image and
   `platform` is `qemu-virt`. No phone boot image is produced.
4. The APK's `.sha256` matches the APK, and the signing mode is what was
   intended:
   ```sh
   apksigner verify --print-certs baremetal.llm-<version>-android-arm64-dev-signed.apk   # or app-release.apk
   ```
   The certificate SHA-256 digest is printed by `apps/android/build-release.sh`
   and must match the expected dev or production key. A dev-signed APK is for
   testing only and must not be advertised as a production artifact.
5. `sbom/` contains the CycloneDX JSON SBOMs and Gradle
   `releaseRuntimeClasspath` report; `RELEASE-NOTES.md` is copied from
   `docs/release-notes-draft.md` when present (otherwise a DRAFT
   stub). Review the draft notes for accuracy.
6. **Signatures:** the workflow currently produces SHA-256 checksums,
   provenance JSON and the APK's `apksigner` certificate digest, but it does
   not create detached GPG/cosign signatures because no release signing key is
   configured in CI. If detached signatures are required, the owner or a
   maintainer signs `SHA256SUMS` offline with the release key and publishes
   the key fingerprint and signature alongside the artifact. Do not treat
   SHA-256 alone as a signature.

Only after these checks, and only with the owner's explicit approval, may
someone create a GitHub Release, upload the artifacts to a distribution
location, or publish a production-signed APK. That publication is a manual,
separate step outside this workflow.

## 5. Reproducing CI locally when hosted Actions are blocked

Hosted GitHub Actions may be unavailable. The commands below mirror
[`ci.yml`](../.github/workflows/ci.yml) and [`release.yml`](../.github/workflows/release.yml).
Differences on macOS: install `qemu-system-aarch64` and GNU coreutils if you
want `sha256sum`/`timeout`, use `shasum -a 256` instead of `sha256sum`, and
provide `ANDROID_HOME`/`ANDROID_NDK_HOME` from your Android SDK. Run from the
repository root.

### Fast checks

```sh
tools/release/check-version.sh
rustup component add rustfmt
cargo fmt --all -- --check

rustup component add clippy
cargo clippy --workspace --all-targets -- -D warnings

cargo test --workspace
(cd platform/qemu-virt && cargo test --quiet)
(cd platform/alioth && cargo test --quiet)

python3 tools/ci/check-doc-links.py
```

### Pinned models

Model jobs fail rather than skip when a download fails. Fetch once (network
required) and keep the git-ignored `models/` directory:

```sh
tools/models/fetch.sh
tools/models/fetch.sh --with-f16 --with-lfm3   # for the parity job
```

### no_std, kernel and QEMU

```sh
rustup target add aarch64-unknown-none
# Needs python3, cmake, curl, git, libcurl headers (brew install cmake on macOS)
tools/ci/nostd.sh all

# qemu-system-aarch64 must be on PATH (brew install qemu on macOS)
tools/qemu-smoke.sh
tools/qemu-infer.sh
tools/qemu-disk.sh
```

### Reference parity

```sh
export BMLLM_REQUIRE_MODELS=1
cargo test --release -p inference-core --test qwen35_parity
cargo test --release -p tui --test thinking_history
cargo test --release -p platform-hosted --test parity
cargo test --release -p tokenizer --test parity
tools/check-sampled-hash.sh
```

### Storage, reliability, security and supply chain

```sh
cargo test -p storage-api -p model-store -p block-device -p gpt \
  -p fs-fat32 -p fs-exfat -p fs-mount -p persist -p paged-weights
BMLLM_TEST_MODELS="$PWD/models" BMLLM_REQUIRE_MODELS=1 \
  cargo test --release -p platform-hosted --test model_storage
RELIABILITY_MODEL_DIR="$PWD/models" tools/validate.sh

# gitleaks 8.30.1 must be on PATH (pinned release tarball) for the full scan
tools/security/scan-repo.sh

cargo deny check
cargo deny --manifest-path platform/android/Cargo.toml check
cargo audit
cargo audit --file platform/android/Cargo.lock
```

The public umbrella gate `tools/verify-public.sh` runs the no-private-credential
checks and reports `BLOCKED` (not `PASS`) when a prerequisite such as QEMU,
the Android NDK or models is missing; see
[`TROUBLESHOOTING.md`](TROUBLESHOOTING.md).

### Candidate audit

Run `tools/verify-public.sh --candidate` in a clean, full-history public clone. Use a single branch and no tags when checking only the history of a particular candidate. The history scan covers all locally reachable refs. Supply the model fixtures, QEMU, Android NDK, Gitleaks, Rust targets and Cargo tools described above. Leave `BMLLM_GATE_ONLY` unset.

This mode checks the commit and working tree before and after the run. It extends the public checks with the long reliability suite, repeated synthetic loads and storage operations, release workflow policy, scanner regression tests, history scanning and Android dependency checks. Inspect `target/verify-public` for individual logs. Exit 1 indicates failure and 2 indicates incomplete verification. An unmatched filter also returns 2 in ordinary mode.

The command runs on the host. Record [hardware evidence and remaining manual checks](phase59/README.md) separately before making a release decision.

### Android JNI and dev-signed APK

Prerequisites are in [`QUICKSTART.md`](QUICKSTART.md) and
[`phase23/android-release.md`](phase23/android-release.md).

```sh
rustup target add aarch64-linux-android
cargo install cargo-ndk --version 4.1.2
(cd platform/android && cargo ndk -t arm64-v8a build --release)
tools/android-jni-symbols.sh platform/android/target/aarch64-linux-android/release/libbmllm_android.so

apps/android/build-release.sh --dev
test -s "apps/android/app/build/outputs/apk/release/baremetal.llm-$(cat VERSION)-android-arm64-dev-signed.apk"
```

### Release artifacts locally (macOS verified target)

`tools/release/stage.sh` builds and stages every non-APK artifact from a
clean tree outside the repository; `tools/release/verify-stage.sh` checks the
result. SBOM generation needs `cargo-cyclonedx` 0.5.10 and a JDK for Gradle:

```sh
# from a clean commit
out="$(mktemp -d "${TMPDIR:-/tmp}/bmllm-stage.XXXXXX")"
tools/release/stage.sh --out "$out"
tools/release/verify-stage.sh "$out"
rm -rf "$out"
```

On this Apple-silicon host this produces
`baremetal.llm-0.1.0-alpha.2-host-aarch64-apple-darwin.tar.gz`; the workflow's
`stage` job runs the same commands on `ubuntu-latest` for
`x86_64-unknown-linux-gnu`. The Android APK job, hosted-runner Gradle SBOM
path and Linux host target have not been run locally.

## Source updates between releases

```mermaid
flowchart LR
  Change[Reviewed source changes] --> Export[Sanitized export]
  Export --> Verify[Manifest and privacy checks]
  Verify --> PR[Public pull request]
  PR --> CI[Public CI]
  CI -->|Pass| Merge[Merge reviewed revision]
  Merge --> Confirm[Verify main and shared files]
```

Reconcile the export with changes already on public main. Check documentation in both trees because the export excludes some evidence. Use the [export policy](../tools/release/public-manifest.toml) and run the public checks on the exact candidate. Keep distribution of binaries, signing and release tags separate from source synchronization.
