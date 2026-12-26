# Saved workflows

A workflow is a named list of tool calls that runs again without a model. Code: `crates/app-host/src/workflow.rs`. It
needs no network unless a tool in it does.

## The text form

```
workflow 1
name check
version 2
may read-system read-apps activate-apps
limit 60
input sum
step calculator.evaluate
arg expression input sum
step system.memory
stop-if free_mb below 100
step calculator.evaluate
arg expression from 2 free_mb
when 1 value above 10
retry 2
step apps.open
arg app fixed "notes"
confirm
end
```

| Line | Meaning |
|---|---|
| `workflow 1` | first line |
| `name`, `may` | needed. The name is 1 to 24 of `a-z 0-9 -`. `may` lists all a run of it may ever do |
| `version`, `limit` | the version is set when saved; the limit is in seconds, 300 if left out, at most 600 |
| `input NAME` | a value the user gives at the start |
| `step TOOL` | begins a step; what follows until the next `step` or `end` is its own |
| `arg NAME fixed JSON` | the value as written |
| `arg NAME input NAME` | the value the user gave |
| `arg NAME from N PATH` | a field of step N's result, N from 1; `PATH` is names and list places joined by `.` |
| `when N PATH TEST JSON` | do the step only if this holds of an earlier step N |
| `stop-if PATH TEST JSON` | end the run after this step if this holds of its result |
| `stop` | end the run after this step |
| `retry N` | up to 3 more tries after a failure; a refusal or a bad argument is not tried again |
| `confirm` | ask the user before every try |
| `end` | last line |

`TEST` is `is`, `is-not`, `below` or `above`; the last two are for numbers. Lines starting with `#` are comments and are
not kept. Anything else is refused with its line number.

Bounds: 16 steps, 8 inputs, 16 arguments a step, 16 KiB of text, 4 KiB a value, 8 KiB a result that later steps read.

## Running

`Runner::start` checks the inputs, the tools, their argument names and the capabilities before anything runs. What a run
may do is what was granted at that start and is also on the `may` line. `Runner::step` does one piece of work;
`Runner::cancel` ends it at any point. A step with `confirm`, and every step whose tool changes what the user runs, waits
for `confirm` or `refuse`, on each try; waiting does not count against the time limit. A number read from a result is
turned into text where the tool takes a text.

A field that is not there, a result that is too large and was needed, or a step that was passed over and is read later
ends the run as failed. The record of a run has, for each step reached, its arguments, tries, what became of it and the
result or error (cut), and why the run ended.

The registry given to a run must not be used by anything else until it ends: a new call cancels the running one.

## Making one from a run

`from_history` takes the record of an ended agent run. An argument whose value an earlier result holds is linked to that
field; every other stays fixed. True, false, null and empty texts are never linked, and a value inside a longer text is
not found. A value can be found by chance, for a small number most of all. The notes say for each argument which it was,
so read them before saving. `Workflow::ask` turns an argument into an input.

The agent's record keeps only 160 bytes of a call and of a result and 32 records. So: cut arguments refuse the whole
(`MakeError::Cut`), a cut result is noted and nothing is linked to it, and a record that has lost its first calls is
refused. A caller that keeps calls whole can use `from_calls`. Failed calls are left out and noted.

## Keeping

`save`, `load`, `list` and `remove` keep one record a workflow under `workflow/`, with a format number and a CRC-32, at
most 32 of them. Each save is the next version; only the latest is kept. A damaged record, or one written by a newer
build, is reported and not written over. The checksum finds damage, not forgery: nothing in a record grants a
capability.
