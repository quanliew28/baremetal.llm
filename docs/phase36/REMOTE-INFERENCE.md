# Asking a server elsewhere

Date: 2026-12-25. `openai_api::client`: VERIFIED ON HOST against bytes written by this crate and by hand. It has not been
run against llama.cpp, OmniRoute or any other server. No screen, setting or connection exists yet.

## Rules

- **Off.** `RemotePolicy::new()` is off and has no server. A request can only be built by `RemotePolicy::chat`, which
  gives `ClientError::Off` until the user set a server and turned it on. Changing the server turns it off again.
- One server: `Endpoint::parse("https://host[:port]/v1")`. No user name, query or fragment in it.
- Plain `http` only to a literal private, loopback or link-local IPv4 address. A name is refused: it could resolve to
  anywhere. `label()` says `REMOTE` or `REMOTE, NOT ENCRYPTED`; it must be on screen while the mode is on.
- Only what is passed to `chat` is sent. The wiring must pass the messages of a chat the user started as remote, never a
  local chat's history, a file, a picture or microphone input on its own.
- Redirects are not followed.
- Errors are fixed sentences. Of a server's error body only `code` is looked at.
- `RemoteRequest` holds the key and the text: its `Debug` shows neither, and it must not be logged.

## Wiring

1. `policy.chat(model, messages, params, key)` gives host, port, TLS, path, headers and body.
2. Open an outbound connection; with `tls`, through `net-tls` with the certificate checked. No clock, no HTTPS
   (see [CONTRACTS.md](CONTRACTS.md)).
3. Send `POST path` with `Host`, `Content-Length` and the headers, through `net-http`.
4. `ResponseReader::new(status, params.stream)`; give every piece of the body to `push`, call `end` after the last, and
   show `Received::Text` as it comes. `Done` is the last one.
5. Time-outs and cancel are the caller's: close the connection. A reader has no clock.
6. On failure the local model is still there. Never send a local chat elsewhere by itself, and never fall back from
   local to remote.

### Left out of phase 36, on purpose

The API server was connected; this client was not. It sends a person's words off the phone, so it must be off by default
and turned on by a deliberate act on the phone, and that needs what does not exist yet:

- a screen on the phone to type the server, its key and the model, to turn the mode on, and to show `REMOTE` while it is;
- a chat that is marked remote from its first message, so that no local chat's history can be sent;
- the App's send path (`crates/tui`) choosing the client for such a chat, with the connection and TLS driven by the kernel.

Until then nothing on the phone can build a `RemoteRequest`.

Not built: a list of the server's models (the user types the name), `/v1/completions` as a client, storage of the
endpoint and key. This crate does not encrypt a key that is kept.

## Limits

| Constant | Value |
| --- | --- |
| `MAX_URL` | 512 bytes |
| `MAX_REMOTE_KEY` | 512 bytes |
| request body, and the messages' text | `request::MAX_BODY`, 256 KiB |
| `MAX_RESPONSE` (not streamed, and error bodies) | 1 MiB |
| `MAX_EVENT` | 64 KiB |
| `MAX_TEXT` | 256 KiB |
