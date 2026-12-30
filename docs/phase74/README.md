# Phases 74 and 75: Context Manager on the bare-metal and terminal UI

## What there is

- **System → Context**, shown only when the engine can change its context mode. Sections: Overview, Technology, Advanced, Memory, Live, Sessions, Compare.
- Overview gives four numbers separately: the model's native context limit, the requested history length, the logical history, and the attention slots of the last step.
- Choosing a mode or stepping a setting changes a draft only. **Apply** shows what will happen; **Confirm** does it.
- Experimental modes are refused until their switch is on.
- One chosen configuration can be saved through the settings store and loaded again. Where that store is in memory, it lasts until restart.
- Session saving is off and shown as unavailable: there is no verified volume and no session store.

## Switching

`CoreEngine::set_context` runs between turns, through `switch::run_switch`.

| Method | When | What happens |
|---|---|---|
| Live | the built state would be the same | only the recorded choice changes |
| Restart | no history | a new session |
| Replay | otherwise | a new session reads the history again |

Converting a cache in place is not implemented. A planned `CacheConversion` is carried out as a replay, and the screen says that the history runs again.

When the new session does not fit beside the old one, the old one is released first. A later failure rebuilds it by replay. If that fails too, the chat's tokens stay in the engine, turns are refused, and a mode can be chosen again.

A chat with a picture or sound is not replayed; the switch is refused. A history longer than the requested length is refused too.

While a mode is chosen, `EngineConfig::context_len` keeps the value from Config and cannot be changed there. The limit in force is the requested length.

## Boot argument

`bmllm.ctxmem=<preset>` (`auto`, `full`, `sliding`, `quantized`, `paged`, `horizon`, `hybrid`), default `full`. It applies to `bmllm.mode=chat` and to every engine of `bmllm.mode=tui`. Naming an experimental preset turns it on. It is ignored with a GPU backend. Cold pages stay in memory.

## Checks

- `cargo test -p tui --test context_switch`: replies equal to the full cache after switches, a failure injected in each step, release-first with a failed restore, the screen's two-tap apply.
- `cargo run -p tui --example screens`: `context-*` pictures (synthetic fixture).
- QEMU, emulated: `bmllm.mode=chat` with SmolLM2 135M Instruct Q4_0 answered one turn in `full`, `horizon` and `sliding`. A second turn was refused by the thermal policy of a machine without a sensor. The chat stayed far below the window, so this shows that the managed path runs, not how it behaves past the window.

- POCO F3, bare metal by RAM-only boot: `bmllm.mode=chat` answered two turns in `full` and in `quantized` ([figures](../phase72/README.md#12-storage-and-heat)).

- POCO F3, bare metal: `bmllm.mode=tui` with `bmllm.ctxmem=horizon`, the Context screen and the web panel ([what was done](../phase72/README.md#12-storage-and-heat)).

## Web page

`App::web_context` gives the panel as `panel_json`, and `App::web_context_change` takes the page's choice. The kernel's web server and `examples/api_server.rs` publish it once a second, so a change is answered up to a second after it is asked for. A change is refused while a reply is being written. Experimental modes follow the switch on the device's Context screen; the page has none of its own.

## Settings on the web page

**Settings** on the page shows and changes 18 settings of the phone's CONFIG screen. Both read one list (`crates/tui/src/app/settings.rs`), and the page follows a change made on the screen within about two seconds.

- `GET /api/settings` gives each setting's `id`, `group`, `name`, `kind`, `value` and what it can be. All values are text. `POST` takes lines of `id=value`. Both need the access code.
- A change is all or nothing. A bad value, or a refusal by the engine, leaves everything as it was; `errors` names the settings and the reasons.
- Changes are refused while a reply is being written. The page asks first before context length, workers, backend or power profile, which can pause the phone.
- Steps made on the screen a moment before are applied first.
- **Restart the phone** (`POST /api/reboot`) asks for confirmation. A phone started from memory comes back in Android.
- Not on the page: power off, Wi-Fi passwords, clearing history or logs, benchmark settings. The heat limits cannot be changed from it.
- Settings last through a restart only with storage on. Thinking and thinking history never do.

Over Wi-Fi the same page can be served with the settings alone: see [`docs/wifi/USE.md`](../wifi/USE.md#settings-page-over-wi-fi).

## Saved sessions on the command line

```
bmllm generate --model M --context-mode horizon -p P --session-dir DIR --session NAME --save-session
bmllm generate --model M --context-mode horizon --session-dir DIR --session NAME --resume
bmllm chat --model M --context-mode horizon --session-dir DIR --session NAME --save-session [--resume]
bmllm session list|delete --session-dir DIR [--session NAME]
```

- `--save-session` is the consent; without it nothing is written. A resume without it changes page files in memory only. The files are not encrypted (`docs/SESSION-PERSISTENCE.md`).
- `--resume` needs the same context flags as the save. A full-cache session is refused.
- `--save-session` without `--resume` refuses a name that is already saved.
- With `--context-dir`, page files are kept in the session's own directory below `--session-dir`, not below the `--context-dir` path, so that deleting the session takes them.
- Page files count against `--cold-budget-mib` together with the pages that saved generations keep.
- With `--temp` above 0 the random state is not saved: a resumed run starts again from `--seed`.
- `bmllm chat` is new and plain: one message per line, no system prompt.
- `cargo test --release -p platform-hosted --test session_cli` runs it on SmolLM2 135M (`BMLLM_MODELS_DIR` names the model directory). It is skipped in debug builds.

## Known problems

- A switch blocks the UI and the web page, shows no progress, and has no thermal check, like `reconfigure`.
- The terminal screen opens chats with the model's usual length (512 tokens for SmolLM2-135M). A bounded mode does nothing useful until the history length is raised.
