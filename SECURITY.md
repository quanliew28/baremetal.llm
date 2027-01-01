# Security policy

baremetal.llm is a research project (see [`docs/STATUS.md`](docs/STATUS.md)).
It is a developer preview and has **no security certification**. Its correctness,
safety and licensing reviews were internal and AI-assisted, not an external audit
or a certification, and the reports are not published.

## Supported versions

Only the latest pre-release alpha is supported. The current version is
`0.1.0-alpha.2` (see [`VERSION`](VERSION)). Older alpha snapshots and
unreleased development commits are not supported.

## In scope

Security issues are in scope when they affect:

- **Model file parsing**: the GGUF reader, tensor metadata handling and model
  loading (`crates/model-format`, `crates/model-store`, `crates/tokenizer`),
  including malformed or hostile model files.
- **File systems**: the in-tree FAT32 and GPT readers, persistence records and
  other disk-image or image-building code fed by untrusted files
  (`crates/fs-fat32`, `crates/gpt`, `crates/persist`, and related crates).
- **Android JNI and app**: the JNI boundary between the Android app and the
  Rust engine (`platform/android`, `apps/android`), including input handling
  and local-reference or memory-safety issues.
- **Boot images**: the bare-metal kernel and boot-image checks, including
  images that a deployment script might accept (`kernel/`,
  `tools/alioth-bootimg.sh`, `tools/alioth-run.sh`, `tools/device_guard.py`).
- **Deployment scripts**: host scripts that build, select, verify or load
  artifacts (`tools/`, especially the alioth deployment and model-fetching
  paths). The deployment safeguards are described in
  [`docs/phase23/deployment-safety.md`](docs/phase23/deployment-safety.md);
  they are not a signature scheme and do not protect against a user who
  manually runs destructive `fastboot` commands.

Issues in third-party dependencies (for example pinned model conversion tools
or llama.cpp) should be reported to those projects; if the issue affects how
this repository uses them, report it here as well. Model weights are not
distributed with this repository.

Out of scope: physical attacks that require an unlocked bootloader and manual
destructive commands, unsupported phones, and issues that only reproduce with
an unsupported version or a modified build.

## How to report

Use GitHub private vulnerability reporting: open the repository's **Security**
tab and choose **Report a vulnerability**. Only the maintainer can see the
report. Do not open a public issue, discussion or pull request for a suspected
vulnerability. There is no security e-mail address.

When reporting, include:

- the affected component and version or commit;
- a description of the problem and the expected impact;
- steps or a minimal input that reproduces it, using fake data where possible;
- whether the issue was observed on the host, under QEMU, in the Android
  emulator, on a physical phone, or only from reading the code.

Never include secrets, real phone serial numbers, personal file paths,
keystore passwords or private data in a report, log or attachment. Sanitize
evidence first with `tools/security/sanitize-evidence.py`.

No response time or disclosure deadline is promised.

## Safe deployment reminder

For the phone path, only RAM-only `fastboot boot` with an explicit serial and
an alioth manifest-backed image is supported. Never run `fastboot flash`,
`fastboot erase` or `fastboot --set-active`; see
[`docs/deployment.md`](docs/deployment.md) and
[`docs/RECOVERY.md`](docs/RECOVERY.md).
