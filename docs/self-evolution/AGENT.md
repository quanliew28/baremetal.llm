# The agent's loop

`crates/agent`: a local model writes, its calls are checked and run, the results go back, until there is an answer or a
limit is reached. The platform hands in a `Model` and a `Registry` of toolboxes and calls `Agent::turn` from its main
loop. A turn does one bounded piece of work and never waits.

## A run

`start(task, caps, budget, only)`, then `turn` until it returns `Turn::Ended`; `outcome()` says how it ended.

| State | What the turn does |
|---|---|
| Planning | takes the tools that `caps` allows (and `only` names), opens a conversation |
| Generating | sends the next message, then takes one step of the model |
| Validating | reads the reply: an answer, calls, or neither |
| Executing | begins one call, or polls it |
| Observing | turns its result into text for the model |
| Repairing | gives back what was wrong |
| Evaluating | compares the answer's numbers with the tools' results |
| Completed, Failed, Cancelled | the end |

## A call

The registry checks, in this order: the name, the arguments against the schema, the capability; only then the tool
begins. Nothing in a reply grants anything. A tool that was not offered cannot be run. A tool past its `budget_ns` is
cancelled (a tool that finishes inside `begin` cannot be stopped there). A result that does not match the
declared output is an error. Two toolboxes with one tool name are refused.

Results reach the model as compact JSON of at most `Budget::result_bytes` bytes, marked `…[cut]` if cut, with every `<`
written `\u003c`. Only the model's own reply is read for calls.

## Limits and ends

| What | End |
|---|---|
| `steps` replies | Failed, "step limit" |
| `tokens` written | Failed, "token limit" |
| `wall_ns`, pauses (`pause`/`unpause`) not counted | Failed, "time limit" |
| more than `repairs` faulty replies or bad calls in a row | Failed |
| the same call three times in a row (the second time the model is told) | Failed, "the model repeats itself" |
| no room even in a new conversation | Failed |
| `cancel` | Cancelled; model and tool are cancelled |

When the conversation is nearly full, a new one is opened with a summary made by code: the task, the calls with short
results, what failed, and the last results. A reply holds at most 4 calls and 32 KiB. A bad call stops the calls after
it. A tool cannot start an agent: a toolbox is given neither a model nor an agent.

## Context memory

A run uses the context mode that is chosen for the chat ([Context memory](../CONTEXT-MEMORY.md)); a new conversation keeps
it. The room that decides when a new conversation is opened is that of the mode, so with `horizon` or `sliding` a run can go on
past the length the engine was opened with. On this computer:

    bmllm agent MODEL.gguf "TASK" --context 4096 --context-mode horizon

`--context` is then how long the conversation may get, not what is allocated. Page files and factual memory are refused.

Four calculator tasks with Qwen3.5-0.8B Q4_0, one greedy run each, conversations of 610 to 1170 tokens, `--context 4096`:

| Mode | Runs that ended with an answer | Tool calls, task 1 to 4 | Held at the end |
|---|---|---|---|
| `full` | 4 of 4 | 6, 4, 8, 4 | 67 MiB |
| `horizon` | 4 of 4 | 14, 4, 8, 4 | 29 to 36 MiB |
| `quantized` | 3 of 4, one repeated itself | 6, 6, 8, 4 | 45 MiB |

This is too few to rank the modes. The extra calls of `horizon` are not from forgotten text: `sliding` and `horizon` with a
window of 4096, where nothing is left out, make the same ones. On Q4_0 weights the modes round differently (largest logit
difference 0.42 at 512 tokens, 0.0023 with f16 weights), which is enough to change a greedy reply.

## The answer's check

`Verified`: every number in the answer is in a result of a tool in this run, or repeats one of the task beside one that
is ("17 times 4 is 68"). `Unverified`: some number is not, or only numbers of the task are given; the answer is still
given. `NoTools`: no tool gave a result. Numbers are compared as written, apart from thousands separators, trailing zeros
and other forms of digits and minus: a rounded value is `Unverified`. The check finds invented numbers, not wrong
sentences and not a wrong question put to a tool. With `Budget::recheck` an unverified answer is handed back once, with the
numbers no tool gave.

## Reasoning

What follows an opening `<think>` up to `</think>` is reasoning: a call written there is not run, and it is not part of the
answer. If the model's template opens the reasoning itself, the platform puts `<think>` before the reply.

## History and going on

`records()` lists each call and each reply without one (at most 32). `history()` is the run as of the last step boundary;
`to_bytes`/`from_bytes` keep it (length, version, CRC-32; the CRC finds damage, not forgery, and the bytes hold no
capability or budget). The platform saves it after each turn and goes on with `Agent::resume(history, caps, budget)`; the
reply that was under way is asked for again, so a tool that only reads or drafts may run twice. A run that may have been
within a tool with `Effect::Activates` is not resumed: the error names the tool. The mark is set in the turn before the
tool begins.

## Calculator

`tools::basic::Calculator`, `calculator.evaluate`: whole numbers are exact (i128, overflow is an error), else f64.
`+ - * / % ^`, brackets, unary minus, `sqrt()`. A power must be a whole number (or 0.5). At most 256 bytes and 32
brackets deep.
