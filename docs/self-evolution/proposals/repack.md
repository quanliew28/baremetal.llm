# Proposal: repack: rearranging the weights when a model is loaded

Status: NOT REVIEWED - not applied

Area: repack

The program chose this area from the figures.

## Hypothesis

Written by the model LFM3-Omni-2B-Q4_0:

> Repacking improves performance because it reduces the number of weight updates during loading, leading to faster and more efficient loading.

## Alternative

Written by the program (the model gave no usable words):

> The difference comes from other work on the computer, not from the layout.

The model's alternative was not used: it only repeats the hypothesis.

## Evidence

VERIFIED_HOST. Commit 852d5e1046f62d397aa21b5d92eb2594666a709f, device hosted-macos, model LFM3-Omni-2B-Q4_0.
Conditions: development computer, not a phone; 10 cores, load 16.44 27.52 38.05; then 26.08 28.50 37.76.

- prefill_rate@repack is 29% better than prefill_rate: 127050 against 97740 mtok/s

| measurement | unit | median | spread | repeats |
|---|---|---|---|---|
| prefill_rate | mtok/s | 97740 | 23240 | 5 |
| decode_rate | mtok/s | 21200 | 10280 | 5 |
| prefill_rate@repack | mtok/s | 127050 | 10460 | 5 |
| decode_rate@repack | mtok/s | 25070 | 11010 | 5 |

## What would prove it wrong

With the change applied, no figure of prefill_rate and decode_rate is better by more than 3% and than the spread of the repeats, or one is worse by as much, or a listed test fails. A second run on an idle computer that shows no difference also disproves it.

## Benchmark plan

Run before and after the change, on the same computer:

```sh
cargo run --release -p platform-hosted --features apps --bin bmllm -- propose measure repack "$MODEL" --repeats 5 --out repack.report
```

`evaluate-proposal.sh` does both in a temporary worktree and compares them.

## Regression tests

Run these, and add one that fails without the change:

```sh
cargo test --release -p inference-core --test q4_0x4_repack
```

## Files to look at

- `crates/inference-core/src/repack.rs`
- `backends/aarch64/src/x4_il.rs`
- `platform/hosted/src/main.rs`

## Risk

Loading takes longer and rearranged weights cannot be shared with the file.

## How to undo

Nothing is applied. An engineer's change for this is one commit; `git revert` of it restores what was there.
