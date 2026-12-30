# Tools

## Format of a call

A reply is an answer, calls, or a faulty attempt at a call (`agent::call::Reply`).

**XML form**, as the LFM3 and Qwen3.5 templates write it:

```
<tool_call>
<function=system.stats>
<parameter=name>
value, which may span lines
</parameter>
</function>
</tool_call>
```

- Text before the first `<tool_call>` is reasoning. Further calls may follow one another; anything else after the last
  call is ignored.
- A value is raw text, without escaping. It ends before the first line that is exactly `</parameter>`.
- Any `<tool_call>` outside `<think>` reasoning starts a call. If it cannot be read, the whole reply is faulty, even if an earlier call was whole.

**JSON form**, for other models: `{"tool": "NAME", "arguments": {...}}`, or OpenAI's `{"name": "NAME", "arguments": ...}`
with the arguments as an object or as a text holding one. It must be the whole reply, or all that follows `</think>`, and
may stand in a ```` ```json ```` fence. Any other JSON object is an answer.

**Limits:** 4 calls, 16 parameters each, names of 64 bytes of `A-Z a-z 0-9 _ . -`, a reply of 64 KiB.

**Arguments** are checked against the tool's fields (`agent::schema::check`): unknown, missing, too long and out of range
are refused. A text such as `12` or `true` is taken for a number or a bool.

**Results** go back as `<tool_response>`, the result, `</tool_response>` on their own lines. A closing tag inside a result
is broken up.

**While the model writes,** `agent::stream` holds back what may become a call and says when generation may stop.
`agent::grammar` can hold the model to a form: the calls of a given tool list, one JSON object, a choice of texts, or
rules of one's own. Such a grammar has a length limit, and every text it allows can be brought to a valid end within it.
It is stricter than the reader: one line break between tags, parameters in the tool's order, and no `\u` escapes in JSON.

## Over HTTP

`crates/openai-api` reads and writes tool calls in OpenAI's form (`/v1/chat/completions` only). **The server never runs a
tool.** It tells the model what there is and hands the model's calls to the client; the client runs them, or does not,
and sends the results with its next request.

**State:** VERIFIED_HOST. `tui::apps::api_tools` connects it to the engine in builds with the `apps` feature
(`crates/tui/tests/api_tools.rs`, a scripted model); without the feature a request that needs tools is answered 400
`unsupported_parameter` (`tools`). On the phone, 2026-12-30, with OpenAI's Python library and Qwen3.5-0.8B: 4 of 4
(`docs/phase36/OPENAI-API.md`).

On a Mac, `api_server` over HTTP from Python's standard library, one weather tool with a fixed result, five cities, the
call and then the answer from its result, `tool_choice` `"auto"` and `"required"` for the first request, whole and
streamed: LFM3-Omni-2B Q4_0 and Qwen3.5-0.8B Q4_0 each did 5 of 5 in all four.

**Request.**

- `tools`: `{"type":"function","function":{name, description, parameters}}`. Names are 1 to 64 of `A-Z a-z 0-9 _ . -`,
  each once. `parameters` is a JSON schema of an object; only its shape is checked, not full JSON Schema.
  `strict: true` and other tool types are refused.
- `tool_choice`: `"none"` (the model is not told of the tools), `"auto"` (the default), `"required"` or
  `{"type":"function","function":{"name":...}}`. The last two are refused with 400 unless the platform can make the model
  call. `allowed_tools` is refused.
- `parallel_tool_calls: false`: only the first call of a reply is given.
- Assistant messages with `tool_calls` (content may be `null`) and messages of role `tool` with `tool_call_id`. Every
  call needs exactly one result right after its message. `arguments` must be a text holding a JSON object.
- The old `functions` and `function_call` stay refused.

**Limits:** 32 tools; a description of 4 KiB; a schema of 8 KiB and 8 deep; 32 KiB of names, descriptions and schemas
together; 16 calls in a message; ids of 128 bytes; arguments of 64 KiB; and the body limits of
`docs/phase36/OPENAI-API.md`. The model's context is usually the first limit reached: then 400
`context_length_exceeded`.

**Response.** `message.tool_calls[]` with `id` (`call_<request>_<index>`), `type: "function"`, `function.name` and
`function.arguments` (a JSON text), and `finish_reason: "tool_calls"`. Text before the calls is `content`, else `null`.
In a stream each call comes as two deltas with its `index`: id, type and name, then all of the arguments. Calls are sent
when the reply is over, so arguments are never cut. `usage` is as before.

A text value is turned into a number, bool, object, array or `null` if the tool's schema asks for that at this property,
does not also allow a string, and the text spells it. Nothing else is checked against the schema: **check the arguments
before running anything.**

**Faulty calls.** A call that cannot be read, names no offered tool, is not the named function, has arguments that are no
object, or comes with more than 16 others is not a call: the client gets the model's text, tags and all, as `content`
with `finish_reason: "stop"`, or `"length"` if the limit cut it. Then no call of that reply is given. A stop sequence is
matched against all the model writes, calls included; one inside a call makes it faulty. With `"required"` or a named
function, a reply cut by the token limit can likewise come as text.

**What the model is given.** For the LFM3 and ChatML templates the tools are listed in the short XML form and calls
are read in the XML form; for other templates, JSON. A raw model has no system turn and refuses. An earlier call is
written as the model writes one, and a result is a `<tool_response>` block in the user's turn. In a request that offers
tools or holds calls or results, every text of the client has a backslash put after the `<` of anything that spells a
special token (`<|im_end|>` becomes `<\|im_end|>`), so it is read as text. A request without them is given to the model
as it is, **special tokens in its texts included**.

**`required` and a named function** (LFM3 and ChatML only): the reply is held to one call of an offered tool, or of the
named one, its parameters in the schema's order with the required ones present. Values are not held to their types. So
`parallel_tool_calls` gives one call here. A set of tools too large to hold the reply to is refused with 400.

**Connecting a platform.**

1. Implement `tools::Tooling`: how the model is told of tools, how it writes an earlier call and how it is given a
   result.
2. Implement `tools::ReplyReader` for one reply: it holds back what may be a call and says at the end what the reply is.
3. Use `ChatRequest::turns_with` in the place of `turns` (a result is part of the user's turn, a call of the
   assistant's), or walk `messages` and `tool_use` for a template with a tool role.
4. Call `Reply::read_calls` after `Reply::new`. `push` and `finish` are used as before.

## The tools on apps

`app_host::tools`. The platform registers `Desk::toolbox()` with the agent's `Registry`.

### How a call reaches the manager

The `Manager` borrows the platform's `FileStore` and has one owner, the platform's main loop. A toolbox in the registry
must not borrow it, so the tools never hold it. A call is only put on the `Desk` (the one thing shared, a
`Rc<RefCell<..>>` inside) and answers `Work::Running`. Once a turn the platform calls
`desk.serve(&mut manager, &mut texts)`, which runs the waiting call to its end, and the agent's next turn takes the
result. No borrow is held between turns. A call cancelled or timed out before it is served does nothing; a served one is
whole. Without `serve` every call times out.

```
loop {
    desk.serve(&mut manager, &mut texts);
    agent.turn(now, &mut model, &mut registry);
    while let Some(job) = desk.take_job() { /* builder or evolution */ }
}
```

### The list

| Tool | Arguments | Needs | Effect |
|---|---|---|---|
| `apps.list` | `from?` | read-apps | reads |
| `apps.inspect` | `app` | read-apps | reads: outline, versions, permissions, last failure |
| `apps.versions` | `app` | read-apps | reads |
| `apps.test_results` | `app` | read-apps | reads |
| `experiments.history` | `app?` | read-apps | reads |
| `experience.search` | `query`, `app?` | read-memory | reads |
| `benchmark.last` | `app?` | read-apps | reads: instructions and bytes of the newest experiment, not time |
| `files.list` | `from?` | read-memory | reads |
| `files.search` | `query` | read-memory | reads: ASCII case is ignored |
| `files.read` | `name`, `offset?` | read-memory | reads |
| `apps.create` | `request` | draft-apps | drafts: queued |
| `apps.edit` | `app`, `request` | draft-apps | drafts: queued |
| `apps.evolve` | `app`, `objective` | draft-apps | drafts: queued |
| `apps.test` | `app` | draft-apps | drafts: the result is kept for `apps.test_results` |
| `apps.open` | `app` | activate-apps | activates |
| `apps.close` | `app` | activate-apps | activates |
| `apps.update` | `app`, `source`, `note?` | activate-apps | activates: compiled, tried, then on probation |
| `apps.rollback` | `app` | activate-apps | activates |

**Not there, on purpose:** approving or declining a proposal, editing trusted tests, granting a permission, deleting an
app, writing any file. A test holds the list to exactly the table above.

An `app` is an id or, if only one app has it, a name. An unknown one is answered with the nearest id. A source that does
not compile is answered with its first diagnostic.

**Queued work.** `apps.create`, `apps.edit` and `apps.evolve` change nothing: they put a `Job` on the desk (at most
`MAX_JOBS`, 4) and say it was handed over, not done. The platform takes it with `Desk::take_job`. `Job::evolution()`
gives a session with `Policy::Suggest`, which stops at a proposal for the user. The platform should use that, never
`AutoPromote`, for a job of the model's.

**Permissions.** `apps.update` keeps what the app is granted and names in `wants` what the new source asks for beyond
it. No tool grants anything. A grant for a use that a new version no longer asks for is dropped by the manager and stays
dropped after `apps.rollback`.

**Trusted tests** are never shown: a failure of one reads `a trusted test failed`, also in records and experience.

### Bounds

Every result is at most `MAX_RESULT`, 1024 bytes as the agent writes it (with `<` and control characters escaped), the
default of `Budget::result_bytes`; a smaller budget cuts further. What does not fit is left out and `cut` is `true`.
Texts that come from apps, records and files are data: they are only ever values of the declared fields, and the agent
tells the model so.

| Tool | Also bounded by |
|---|---|
| `apps.list` | names of 32 bytes; go on with `from` |
| `apps.inspect` | failure 200 bytes; the longest of outline and lists is shortened first |
| `apps.versions` | notes of 48 bytes; newest first |
| `experiments.history` | 8 records, reasons of 80 bytes; `count` is all of them |
| `experience.search` | 6 entries |
| `files.list` | the first 256 files, names of 96 bytes; go on with `from` |
| `files.search` | 8 lines of 80 bytes; the first 32 KiB of a file, 256 KiB in all |
| `files.read` | parts of at most 768 bytes; go on with `next` |
| `apps.update` | a source of 8 KiB, a note of 200 bytes |
| `apps.create`, `apps.edit` | a request of 1024 bytes |

**Files** are what the platform lends through `TextFiles` (`NoFiles` if nothing). A name is read only if the listing
gives it and it is a relative path of `[A-Za-z0-9._-]` parts without `.` or `..`.

**State:** VERIFIED_HOST (`crates/app-host/tests/tools.rs`, with a scripted model and a store in memory). No platform
calls `serve` yet, and no real model was run with these tools. The specs of all 18 tools take a large part of a 4,096
token context: give a run only the tools it needs (`Agent::start`'s `only`).
