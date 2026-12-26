# Proposals for the system itself

The system may read its own measurements and write a page for an engineer. It never changes native code and never applies
anything, and nothing on the device can. Code: `crates/app-host/src/propose.rs`, `platform/hosted/src/propose_cli.rs`,
`tools/self-evolution/evaluate-proposal.sh`.

## The report

```
bmllm-report 1
commit 852d5e10
device macos aarch64
model LFM3-Omni-2B-Q4_0
evidence VERIFIED_HOST
note development computer, not a phone
measure decode_rate mtok/s 9120 800 5
measure decode_rate@workers4 mtok/s 11200 900 5
```

A `measure` line is name, unit, median, spread (longest minus shortest), repeats. `name@variant` is another setting tried
beside the usual one; `name.subject` says of which app. Values are whole numbers; `mtok/s` is thousandths of a token a
second. At most 16 KiB and 64 measurements; an unknown, second or ill-formed line is refused.

A report is evidence only with commit, device, model, one of the labels `VERIFIED_HOST`, `VERIFIED_QEMU`,
`VERIFIED_ANDROID`, `VERIFIED_ALIOTH`, and every figure repeated at least 3 times. The label is what the writer of the
file claims: a report is not signed.

It is made by `bmllm propose measure`, or in the library from the tuner's results (`Report::from_tuning`) and from
evolution records (`Report::from_experiments`, where the experiments of one parent are the repeats). Neither of the two
is called by a screen or a command yet.

## Areas

| Area | Supported by | Benchmark |
|---|---|---|
| `prompt-batch` | a `@batch…` or `@plan` prompt figure better than the usual one | engine |
| `threads` | a `@workers…` or `@plan` figure better | engine |
| `kv-type` | writing better with a `@kv…` format | engine |
| `repack` | a `@repack` figure better | engine |
| `app-rules` | an app's event over 1000 instructions, or a `@candidate` with fewer | apps |
| `app-layout` | a screen over 16 widgets, or views over 2000 instructions | apps |

Better means more than 3 % and more than both spreads. The limits of the app areas are lines chosen by hand, not
measurements. Each area lists its files, its tests and its command (`AREAS`).

## What may not be proposed for

Boot, kernel core, memory protection, heat protection, clocks, firmware, recovery, the VM's verifier, the capability
checks, and what judges a proposal (`propose.rs`, `propose_cli.rs`, `bench.rs`, `tools/`). A text that names a file of
theirs is refused, whoever wrote it, and so is a patch that touches one. The list is by path (`denied`): **a new file of
the trusted system has to be added to it**, and an engineer reviews every patch anyway. `platform/hosted/src/main.rs`
and `crates/inference-core/src/lib.rs` may be proposed for, though they are large.

## Who writes what

The program reads the report and finds the areas. With a model, it is asked one question at a time, each answer held by
a grammar: which area (only if there is more than one), one sentence of hypothesis, one of an alternative. A sentence
cannot hold a `/`, so no path, and one that names a refused file is dropped. The page says which words are the model's.
Without a model, or when it fails, the program's own sentences are used and the page says so. The model's sentences are
guesses: the program does not check that they are true, or even that they fit the area.

## Use

```sh
cargo build --release -p platform-hosted --features apps
bmllm propose measure threads MODEL.gguf --out threads.report
bmllm propose MODEL.gguf threads.report --out proposals    # or: none
MODEL=MODEL.gguf tools/self-evolution/evaluate-proposal.sh proposals/proposal-1.md change.patch
```

The page is kept in the store (`proposals/p<id>`, the newest 16) and as `proposal-<id>.md`. `titles` gives lines for a
dashboard page, without buttons; no screen shows them yet.

## Evaluating

`evaluate-proposal.sh` runs on the development computer, in a temporary worktree of `HEAD` (uncommitted changes are not
in it). It takes from the page only the area; the commands come from the program built before the patch. It runs the
area's tests, refuses a patch that touches a refused path or adds a link, applies it, runs the tests again, and
measures with the two builds taking turns. It prints SUPPORTED, REJECTED or NOT SHOWN, and never merges, commits or
pushes. Exit 0: supported (or a baseline without a patch), 1: not, 2: refused.

**The patch's code runs with your rights** when it is built and tested: read it first. A patch that changes an existing
file under `tests/` is never SUPPORTED; a change to tests inside a source file is not noticed.

The app areas count instructions and widgets on the ten apps that come along, so their repeats have no spread. The
engine areas time `bmllm bench` with 128 prompt tokens and 16 written; on a busy computer expect wide spreads, and
nothing measured here says anything about the phone.

Every figure is compared, variants too. The `kv-type` and `repack` benchmarks choose the setting by flag, so they show a
change to how a setting performs, not a change of which setting is used by default.

## A real one

In [`proposals/`](proposals), measured with LFM3-Omni-2B Q4_0 on a busy 10-core Mac (load 16 to 40), not on a phone:

- `threads.report`: no number of workers beat the usual one by more than the spread, so nothing was proposed.
- `repack.report` and `repack.md`: rearranged weights read the prompt 29 % faster (127 against 98 tok/s, spreads 10 and
  23). The page was made from that report with the same model; its alternative only repeated its hypothesis and was
  dropped. The phone's kernel and the app rearrange
  weights already; the hosted program does so only with `--repack`.
- **The 29 % did not reproduce.** A later run of the same benchmark by `evaluate-proposal.sh` (3 repeats, load 31 to 69)
  read at 86 against 88 tok/s, no difference. Take the example as a page to check, not as a finding.
