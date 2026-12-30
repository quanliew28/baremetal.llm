# Context Manager: Android app and web chat

## One panel model

`context_memory::panel_json` writes the panel and reads a choice. A choice is
lines of `id=value`: `preset` first, then the settings of the panel. The app
and the web chat use the same text, so they cannot disagree on what a card or a
refusal says.

## Android native calls

| Call | Does |
| --- | --- |
| `nativeContextPanel` | Cards, relevant settings, refusals with remedy, estimate, active choice, metrics, profiles. |
| `nativeOpenContextSession` | Opens a session through `Session::open_context`. An empty choice is `nativeCreateSession`. |
| `nativeApplyContext` | Builds the new session, replays the history, then swaps. A failure keeps the old one. |
| `nativeForgetContext` | Clears the session, the factual records and the page files. |

File pages go to `context-pages/` under the app's private files directory, one
directory for each session. A directory is removed with its session, and ones
left by a dead process are removed when a new one is made. The pages are not
encrypted.

Experimental modes and keeping sessions are separate switches, both off at
first.

## App screen

The Context tab shows the four lengths apart: native limit, requested length,
logical history and attention slots. A change is looked at first and applied
with a dialog that says the history is replayed. The choice is stored only when
the switch worked. "Use no context choice" goes back to the path without this
feature, and is also the way out if a stored choice does not fit a new model.

Profiles are the built-in ones and names the user gives a choice. A saved one
records the model it was made with.

## Saved sessions

A session on managed context memory can be saved, restored into new handles and
continued with the same tokens. A full-cache session cannot: the app says to
choose a context mode.

| Call | Does |
| --- | --- |
| `nativeSaveSession` | Saves between turns, or only a due automatic checkpoint. |
| `nativeRestoreSession` | Builds the session from the saved one and swaps. A failure keeps the old one. |
| `nativeListSessions` | Date, size, tokens and model. Needs no consent. |
| `nativeDeleteSession` | One, or all. |

Saving and restoring open the vault only with the switch in the Context tab, off
at first. **Nothing is encrypted.** The files under `saved-sessions/` in the
app's private directory hold the conversation. The app does not let them into
Android backup (`allowBackup="false"`). Turning the switch off offers to delete
what is stored, and sets "Saving the session" in the choice to off.

Saved beside the engine's state: the token history, the rendered template
history and its policy, the thinking switch, factual records, the messages on
screen and the ids of the conversation's earlier saves. The container carries
SHA-256 of the model file and of its `tokenizer.*` metadata, so another model
is refused by name. Hashing the file is one pass over it at each load, which the
app already made for its provenance record. No time was measured.

Each conversation has its own id and page directory. A new chat or a switch of
technology gets a new one, so it does not write over a save. A session restored
and saved again replaces its own save. "Forget conversation" deletes all saves
of the conversation on screen.

Page files of a session opened with consent lie in its saved directory. They are
removed with the session if it was never saved. The sweep removes only
directories without a commit record that no live session holds. A session opened
without consent has its pages elsewhere and answers `ReopenNeeded`; the app
applies the choice again when the switch is turned on.

Errors begin with a name: `ConsentNeeded`, `FullCache`, `ReopenNeeded`, `Busy`,
`NotFound`, `Damaged`, `OtherModel`, `OtherTokenizer`, `Mismatch`, `Refused`,
`Unsupported`, `Storage`, `Memory`, `Invalid`.

An automatic save happens after a reply when the choice says `automatic` and
the history grew by its interval.

## Factual memory

`context_memory::recall` is shared, `no_std`. A user statement is observed with
its source. For a new question the matching records are put as quoted data in
the user turn, within a token budget. Model statements are kept only if the
choice asks for them. A record never reaches the system prompt or the tool
permissions; `crates/context-memory/tests/recall.rs` checks this.

## Web chat

`GET /api/health` has a `context` member once the host calls
`Server::serve_context`. `POST /api/context` takes a choice. A host that does
not override `Context::change` answers 409, and one that serves no context
answers 501. The code and origin checks are the ones of every other change.

## What is left out

- The kernel's web server and the hosted `api_server` example serve the context panel. The kernel's was not run on a phone.
- Accelerator sessions take no choice.
- Records are made only from statements sent after factual memory is on.
- Run on a POCO F3: chat, `full` to `quantized` to `horizon`, save, force-stop and restore, with nothing written before the switch for keeping sessions was on. The other controls were not run on a phone.

## Checks

The native switch, forget and save tests need models and a release build:

```sh
cd platform/android
BMLLM_TEST_MODELS=<models directory> cargo test --release
```
