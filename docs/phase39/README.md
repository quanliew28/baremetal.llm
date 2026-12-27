# Phase 39 · Original Tap programs and repair

## Try it

With apps enabled and a local chat model loaded, type this in chat or enter the text after `make` in the new-app screen.

```text
/apps make original: Make a crate tally. Start at zero. A button Pack adds 6 to the tally. A button Empty resets it to zero.
```

The [result from LFM3](tally.tap) passed two presses of Pack followed by Empty. The launcher shows the proposed check and source. Choose **Add it** to install, or **Throw away** to discard. Requests without the prefix still use the catalogue.

To give the check yourself, append exactly three steps separated by ` | `. The state must have the same name and different values. Use JSON literals for the values and a plain label for the tap.

```text
/apps make original: Show a lift floor starting at 3. Press Up to rise one floor or Down to go down one floor. | check: expect state floor 3 | tap Up | expect state floor 4
```

After a camera or voice conversation, `/apps original-from-reply` uses the last completed assistant text as a new app request. It only passes the text, so first ask for a concise app description. An answer that includes a check supplies that check too. Review both in the preview.

## Explicit numeric controls

[Phase 54](../phase54/README.md) adds a constrained path for counters with two to six explicitly labelled numeric changes. The model predicts signed changes and the builder compiles and checks each control. An explicit owner check always selects general source generation.

## General source generation

1. Without an explicit check, the model proposes an initial state, a button press and an expected changed state. This check stays fixed during repairs.
2. The model writes complete Tap source from scratch. There is no fallback to a catalogue app. The compiler and VM check the source in an isolated trial. Only local state storage is permitted. Declared tests, startup, rendering, ticks and the planned transition must pass.
3. A failed candidate goes back to the model with the diagnostic. Each stage allows an initial reply and up to three repairs. The total budget is 2,048 tokens. The model gets up to 96 tokens for a plan and 448 for source, capped according to available context. The byte ceilings are 240 for a generated plan and 3,072 for source, including framing.
4. After a repaired program is accepted and installed, the existing experience store can retain a category for the last repair. Later jobs select a predefined reminder about syntax, behaviour or permissions. The experience entry includes no raw request or source. Normal application version records still include the request and source. An unavailable experience store does not undo installation.

## Evidence and limits

LFM3-Omni-2B Q4_0, greedy, four workers on the ARM64 host. Only the request was given to the builder. The extra tap sequences used to score each program were separate.

- [Smoke trial](smoke.tsv) passed the tally and fuel tasks. The lift reversed Up and Down. Its own plan was wrong, and the source faithfully implemented that mistake.
- [Explicit lift check](explicit.tsv) passed in one model reply. The [generated program](lift.tap) raised the floor by one on Up. The hidden test pressed Down, Up, Up and verified the display. This was a separate follow-up to the failed smoke case.
- [First development round](round-0.tsv) passed 8 of 10. The arcade app subtracted tickets on Win, and the hotel app lacked the Book button. Both passed the model's own check.
- The initial smoke trial used the revised prompt before adding repair memory and explicit checks. The CLI starts with no prior repairs. Results describe a small development sample. The generator covers 200 parameter combinations in ten domains. It does not constitute 200 independently authored requests.
- Open work includes multiple dependent operations, automatic model and hardware selection, live speech and vision validation, independent 90% evaluation, and a one-hour phone endurance test. The phone's internal storage remains untouched.

The Alioth ARM64 image built with apps and tuning enabled, embedding Stories15M as a build fixture. The targeted tests passed (350 Rust, two Python), including a simulated touch flow that verified approval, restored chat context, and the repair hint after installation. Clippy passed with warnings denied.

## Repeat on the host

```sh
cargo test --locked -p app-host --test builder -p tui --features tui/apps,tui/tune --test making --lib
cargo build --locked --release -p platform-hosted --features apps --bin bmllm
model=models/lfm3/LFM3-Omni-2B-Q4_0.gguf
target/release/bmllm app-trial "$model" tools/phase39/smoke.txt --workers 4
target/release/bmllm app-trial "$model" tools/phase39/explicit.txt --workers 4
python3 -B tools/phase39/test_evaluate.py
python3 tools/phase39/evaluate.py "$model" --rounds 1
python3 tools/phase39/evaluate.py "$model" --gate
```

The evaluator saves completed rounds and generated files under `target/phase39`. The full gate requires 180 strict passes in 20 rounds. Resume with the same binary, model and case generator. Use a new output directory after changing any of them.

## Alpha 2 follow-up

Before Phase 54, the [complete development matrix](../phase50/README.md#endurance-and-application-quality) reached 65.5%. Robot and hotel tasks accounted for 25 failures. Before accepting a program, test the intended state changes, including reversed inputs and boundary values, independently of the model’s own checks.

```mermaid
flowchart LR
  Request[User request] --> Plan[Proposed behavior]
  Plan --> Code[Tap source]
  Code --> Compile[Compile and test]
  Compile -->|Diagnostics| Code
  Compile -->|Candidate| Review[Review source and behavior]
  Review -->|Approve| Install[Install]
  Review -->|Reject| Discard[Discard]
```
