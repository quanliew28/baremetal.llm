# The OpenAI-compatible API on the phone

How to use it: [`../API.md`](../API.md). First written 2026-12-25, brought up to date 2026-12-30. PHYSICAL VERIFIED on POCO F3
over USB and Wi-Fi ("Tried with real clients").

## What the crate does, and does not

It reads the two requests, makes the answers, orders the jobs and checks keys. It has no socket and no model: the caller
moves the bytes and steps the engine.

| URL | Method | Key | Function |
| --- | --- | --- | --- |
| `/health` | GET | no | `reply::health` |
| `/v1/models`, `/v1/models/{id}` | GET | inference | `reply::models`, `reply::model` |
| `/v1/chat/completions` | POST | inference | `request::chat`, `reply::Reply` |
| `/v1/completions` | POST | inference | `request::completion`, `reply::Reply` |

There are no embeddings, so none are advertised. `models` should list the loaded model only: loading another on request
would take it from the user.

### Fields

- Used: `model`, `messages` or `prompt`, `temperature`, `top_p`, `max_tokens`, `max_completion_tokens`, `stream`,
  `stream_options.include_usage`, `stop`, `seed`, and `top_k` (not OpenAI's; 0 or -1: no limit). A field that is left out means the phone's own setting, not OpenAI's.
- Ignored: `user`, `metadata`, `store`, `service_tier`, `safety_identifier`, `prompt_cache_key`, `prompt_cache_options`,
  `prompt_cache_retention`, `moderation`, `prediction`, `reasoning`, `reasoning_effort`, `verbosity`, `parallel_tool_calls`
  (without tools), `name` in a message. 
- Refused by name, because the answer would be another: `min_p`, `repeat_penalty`, `repetition_penalty`,
  `web_search_options`.
- Messages of one role in a row are joined into one, unless tools are used.
- Taken only at the value that changes nothing: `n` and `best_of` 1, penalties 0, `logprobs` and `echo` false,
  `top_logprobs` 0, empty `functions` and `logit_bias`, `function_call` "none", `response_format` text,
  `modalities` `["text"]`. `null` is always taken.
- `tools`, `tool_choice`, `tool_calls` and role `tool` in `/v1/chat/completions` are read and checked by the crate; see
  "Over HTTP" in `docs/self-evolution/TOOLS.md`. A server built with the `apps` feature uses them; one built without it
  answers a request that needs tools with 400 `unsupported_parameter` (`tools`). `/v1/completions` takes empty `tools` only.
- Anything else is a 400 with `param`. An unknown name is not given back (`param` null).
- Text parts of one message are joined with nothing between them.

### Limits

| Constant | Value |
| --- | --- |
| `request::MAX_BODY` | 256 KiB |
| `request::MAX_MESSAGES`, `MAX_PARTS` | 128, 64 |
| `request::MAX_STOPS`, `MAX_STOP` | 4, 64 bytes |
| `request::MAX_MODEL` | 256 bytes |
| `json::MAX_DEPTH`, `MAX_VALUES`, `MAX_MEMBERS` | 16, 4096, 64 |
| `reply::MAX_ANSWER` | 256 KiB, then `length` |
| `schedule::QUEUE`, `QUEUE_MS`, `LOCAL_GRACE_MS` | 2, 60 s, 15 s |
| `error::RETRY_AFTER_S` | 10 s |
| `key::KEY_BYTES`, `MAX_KEYS` | 24, 4 |

### Statuses

400 (also `context_length_exceeded`), 401, 403 (key without the scope), 404 (URL, model), 405, 409 (the user has the
model; `Retry-After`), 413, 429 (queue full, or over Wi-Fi too many wrong keys; `Retry-After`), 500, 503 (no model, waited too
long, or `cooling_down`: the heat guard ended it; `Retry-After`).

## The user at the touchscreen comes first

`schedule::Scheduler` holds this rule; the App reports to it what the user does (`crates/tui/src/app/api.rs`).

- The user sends, speaks, or loads a model: `local_begins()`. It returns the running API job, which must be cancelled
  **before** the user's turn starts. That client gets `ApiError::IN_USE`: `Reply::fail` for a stream (an error event, no
  `[DONE]`), a 409 for a whole answer. It is not queued again.
- While the user's reply is being made, new requests get 409.
- When it is over: `local_ends(now)`. Typing alone does not count; sending does. For 15 s no job starts, so a follow-up message does not wait. Requests that arrive
  or waited queue, at most 60 s.
- Also count as the user: opening, deleting or starting a chat, changing engine settings, a benchmark.

## Wiring

### Turning it on

1. Start the phone with `bmllm.net=usb` and switch the API on, on the CONFIG screen or on the page under Settings.
   `bmllm.api=on` has it on from the start. While it is off, `/health` and `/v1/*` do not exist (404). Switching it off
   ends what programs are doing; the key stays.
2. On the phone's web page (with the access code) press **API key**, then **Make a new key**. It is shown once. A new key
   replaces the old one; **Revoke** removes it. Both cut off whatever the old key let in. The phone has no storage that
   outlives a restart, so the key is kept by a start option with its SHA-256: `bmllm.api_key=<64 hex digits>`, which also
   switches the API on.
3. Give a program the base address `http://192.168.77.1/v1` and the key.

The connection is plain HTTP: the key and the conversation are not encrypted on the way. On the cable that is one computer;
on a network that is not the phone's own only its gateway is answered, unless the phone was started with
`bmllm.net_page=all`, and then anyone on that network can read both.

### The server

`crates/web-chat` (`v1.rs`, `server.rs`) serves the routes and reaches the model through the four methods of
`web_chat::v1::Model`; `kernel/src/web.rs` and the host server give them to the App.

- **Over Wi-Fi** (`turn_air_api`) there is another switch, on the phone's Wi-Fi page alone, and another key, made over the
  cable (`POST /api/key` with `new wifi`; `bmllm.api_wifi_key=`). Neither key works on the other network. Only `/v1/*` is
  served there. Five wrong keys, and for a minute wrong ones get 429; the right key is never refused.
- `Host` must be the phone's address. A web page from elsewhere may call `/v1/*` (CORS, `Access-Control-Allow-Origin: *`):
  a browser adds no key by itself. Everything else with a foreign `Origin` gets 403. `/health` needs no key.
- A wrong key gets 401 and does not count toward the page's pause for wrong codes. The access code is no API key, and the
  key opens no page, file or chat.
- Bodies of the two POSTs up to 256 KiB (`request::MAX_BODY`), everything else 64 KiB. The key is checked before a byte of
  the body is kept.
- A whole answer has a `Content-Length`; a stream ends with its connection. The server holds one part of an answer at a
  time. A client that leaves, or takes nothing for 10 s, ends its job.
- Ten connections are shared with the page and its file transfers.
- Random numbers for a key come from the phone's generator (`kernel/src/random.rs`). If it fails there is no key.

### One session: keeping the API away from the chat

An API job never becomes a chat: no line on the screen, no record in storage. `App` does all of it
(`crates/tui/src/app/api.rs`), and the server only moves bytes:

| Call | For |
| --- | --- |
| `api_get(&Route) -> Result<String, ApiError>` | `/health`, `/v1/models`, `/v1/models/{id}` |
| `api_post(&Route, body) -> Result<JobId, ApiError>` | the two POSTs, after the key was checked |
| `api_take(JobId) -> Option<ApiPart>` | the status and headers once, then the body as it is made, until `end` |
| `api_cancel(JobId)` | the client is gone |

A job is stepped by `App::tick`, one engine step per tick like a reply, so `is_generating`, `stats` and
`UiAction::Cancel` are the job's while it runs, and the kernel's thermal guard works on it unchanged. A job does:

1. Start only when the scheduler says so: a model is loaded, the user is not using it and the phone is not cooling.
   409 `model_in_use` if the open chat could not be taken back (its picture or sound was not kept).
2. Keep `chat_tokens()`, `park_chat()`, `reset()`.
3. `reconfigure` changing only `max_new_tokens` and the sampler; thinking off.
4. `start_messages` or `start_raw`, then one `step` per tick.
5. On every way out: `cancel`, `reset` (never `park_chat`), the old configuration, `restore_chat`. If that fails, the chat
   is read again with the user's next message.

While a job holds the engine `sync_chat_tokens` does nothing, so its text cannot be saved into the user's chat. Sending,
speaking, opening, clearing or deleting a chat, changing a setting, a benchmark and shutting down all end the job first.

- **Settings:** what the request leaves out is the phone's, not OpenAI's default. `max_tokens` can only lower the phone's
  reply limit. The rest stays the phone's.
- **Costs:** parking takes one of the two places for left chats and may push the older one out; if no copy can be made,
  the user's chat is read again with their next message. While a job runs, the screen's speed and context figures are the
  job's. A thermal stop during a job may add the kernel's warning line to the chat on the screen.
- **Kept answers:** 8; the oldest finished one is dropped for a new request. `created` is always 0 (no clock is used).

### Turns and templates

`start_messages(system, history, last)` renders a whole conversation as the model's own template does, for ChatML
(SmolLM2), LFM3, Zephyr (TinyLlama) and Qwen3.5. The rendered text was compared with the `tokenizer.chat_template` of the
GGUF files; the token ids were not compared with another tokenizer.

- **SmolLM2** adds its own system text when a request has none. The API does the same, so an answer is what this model
  gives elsewhere. A client that sends a system message replaces it. The chat on the phone is as before.
- A model without a template takes a single user message. A system message or earlier turns get 400 (`messages`); so does
  a system message for a Zephyr-like template without a system turn.
- `/v1/completions` uses `start_raw`: no turns, no reasoning. Markers such as `<|im_end|>` typed into a prompt are read as
  plain text (llama.cpp would take them as special tokens).
- `usage` counts the engine's own prompt tokens; `length` means the reply limit or the context was reached.

### Tried with real clients

On the phone over USB, 2026-12-30, SmolLM2-135M-Instruct Q4_0 (PHYSICAL VERIFIED):

| What | Result |
| --- | --- |
| `openai` 2.48.0 for Python, `tools/phase36/openai_client.py` | 25 checks, none failed |
| `openai` for JavaScript: list, whole, stream, wrong key, wrong model | 5 checks, none failed |
| 25 requests in a row | all answered, 0.7 to 4 s each, about 44 °C |
| The switch, both keys, the same key after a restart with `bmllm.api_key=` | work |
| Tool calls, Qwen3.5-0.8B Q4_0 sent over the cable, `apps` build, `bmllm.governor=on` | 4 of 4: call, result, answer; whole and streamed; `auto` and `required` |

Over Wi-Fi, the same day and model, the Mac on the same network: 12 of 12 chats (half streamed) with `openai` for Python,
0.46 s in the middle, 1.6 s at most; the list of models 40 times without a fault, 12 ms in the middle, 89 ms at most.
Neither key worked on the other network. The page, settings, chats, keys, files, `/health` and the restart were 404. After
five wrong keys more of them got 429, and the right key went on working.

The same tool test without the governor: 2 of 4. The heat guard stopped the others (`RapidRise`) and the client was told
`cooling_down`. In the good run the first call took 16.5 s and the others 2 to 4 s; the clock was braked at 53.9 °C.

Again: `python3 tools/phase36/openai_client.py http://192.168.77.1 --code <code on the screen>`. It leaves a new chat with
two messages of the user among the saved chats, and revokes its key at the end. On a computer:

```
cargo run --release -p platform-hosted --example api_server -- models/smollm2-135m-instruct-q4_0.gguf 8077
python3 tools/phase36/openai_client.py http://127.0.0.1:8077 --code 314159
```

### Not done

Pictures and sound, embeddings, the Responses API, JSON mode, `n` above 1, `logprobs`, penalties, loading another model on
request, HTTPS, keys with other scopes than inference.
