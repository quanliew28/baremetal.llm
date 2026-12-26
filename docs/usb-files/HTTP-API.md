# The phone's HTTP interface

`crates/web-chat` serves it at `http://192.168.77.1` over the USB network card
(`bmllm.net=usb`). Tested on a Mac against a small test volume; **not run on a
phone**.

## Safety

**HTTP here is not encrypted.** Anyone who can read the cable's traffic sees the
code and the files. The six-digit code on the phone's screen is a guard against
mistakes on a cable, not a key.

- Everything but the page (`/`) needs the code, in `X-Code`. WebDAV takes it as
  the password of the user `usb` too.
- Five wrong codes in a row pause everything that needs it for 60 s (429).
- `Host` must be `192.168.77.1` (or with `:80`), else 421.
- A request that changes something and has an `Origin` must have the page's own,
  `http://192.168.77.1`, else 403. A client that is no browser sends none.

## Requests

One request per connection; every answer ends it (`Connection: close`).

| | |
|---|---|
| Head | at most 4096 bytes and 48 headers, whole within 10 s (431, 400) |
| Body taken whole | at most 65536 bytes (413): every `POST` |
| Body streamed | `PUT` of an upload piece or of a WebDAV file, any length, 64-bit |
| Length | `Content-Length`, or `Transfer-Encoding: chunked` for `PUT` only (411) |
| `Expect: 100-continue` | answered once the head was accepted; other values 417 |
| Time | a connection is cut after 10 s **without progress**; there is no limit on the whole |
| Refused | two of the same `Host`, `Content-Length`, `X-Code`, `Range` and the like; a length together with chunked; a space before a header's colon; folded lines; bare line ends (400) |

`HEAD` is answered like `GET`, without a body, except on the chat's routes (405).

Query parameters are percent-encoded UTF-8, decoded once; `+` is a plus. A bad
`%`, a parameter given twice, or bytes outside printable ASCII are refused (400).

Paths are `a/b`; the empty path is the top folder. Parts may not be empty, `.`
or `..`, and hold no control character, `\` or `:`. A part has at most 255
bytes, a path 1024 bytes and 16 parts.

## Errors of the file routes

```json
{"error":"A sentence for a person.","code":"full"}
```

| code | status | meaning |
|---|---|---|
| `bad_path`, `bad_request` | 400 | the path or the request is not as it should be |
| `read_only` | 403 | the storage is read-only |
| `not_found`, `unknown` | 404 | no such file, transfer or route |
| `no_storage` | 409 | there is no volume |
| `exists`, `no_parent`, `wrong_kind`, `not_empty`, `bad_offset` | 409 | |
| `too_large` | 413 | the USB disk is FAT32, which cannot hold a file of 4 GiB or more; refused before the body |
| `digest` | 422 | the SHA-256 differs |
| `away` | 423 | the computer has the USB disk, or it is being handed over or checked |
| `busy` | 423 | the file is in use (a loaded model, another transfer) |
| `corrupt`, `io` | 500 | the storage failed |
| `too_many` | 503 | four files are moving already |
| `full` | 507 | no room; nothing was changed |

Refusals before these (401, 403, 421, 429, 431 and so on) have the body `{}` or
`refused`.

## Files

Sizes are numbers of bytes. A `version` is a string: it may be larger than a
browser counts exactly. An entry is:

```json
{"name":"a.gguf","directory":false,"size":123,"version":"7","busy":false}
```

| Route | Parameters | Answer | Errors, besides the common ones |
|---|---|---|---|
| `GET /api/storage` | `path` | `{"label","total","free","state"}` of the storage that the folder is on, the memory without `path`; `state` is `read_write`, `read_only`, `recovery`, or `away` while the computer has the USB disk | `bad_path` |
| `GET /api/files` | `path`, `after` | `{"path","entries":[…],"next"}`: 200 entries by name; if `next` is not `null`, ask again with `after=next` | `not_found`, `wrong_kind` |
| `GET /api/files/stat` | `path` | an entry | `not_found` |
| `DELETE /api/files` | `path`, `recursive=1` for a folder with files | `{}`; the top folder cannot be removed | `not_found`, `not_empty`, `busy`, `read_only` |
| `POST /api/files/mkdir` | `{"path"}` | `{}` | `exists`, `no_parent`, `full` |
| `POST /api/files/rename` | `{"path","name","replace"?}`: a new name in the same folder | `{}` | `not_found`, `exists`, `busy` |
| `POST /api/files/move` | `{"path","to","replace"?}`: `to` is the whole new path | `{}` | `not_found`, `exists`, `no_parent`, `wrong_kind`, `not_empty`, `busy`, `read_only`, `full` |

The bodies of `POST` are one flat JSON object.

### Moving between the memory and the USB disk

`move` also goes from the memory to `USB disk/` and back. The phone then copies,
piece by piece, and removes the source only when the target is complete. The
answer comes at the end, which for large files takes a while. Such a move counts
among the four files that may move (`too_many`).

- A failure, or a client that closes the connection, leaves the source whole and
  nothing of the copy. A source that changed meanwhile is kept (`busy`).
- `rename` and a `move` within one storage copy nothing. On the disk, where case
  is ignored, they may give a name another spelling.
- The folder `USB disk` itself cannot be moved, removed or replaced
  (`read_only`).

### Download

`GET /api/files/download?path=` gives the bytes, with `Content-Length`, `ETag`,
`Accept-Ranges: bytes` and `Content-Disposition: attachment` with `filename*`.

- One `Range: bytes=a-b`, `a-` or `-n` gives 206 with `Content-Range`. A range
  that starts past the end gives 416 with `Content-Range: bytes */size`.
  Several ranges, or one that makes no sense, give the whole file.
- `If-Range` with another `ETag` gives the whole file.
- If the file changes, or the volume goes, while it is sent, the connection is
  cut short of `Content-Length`: two contents are never sent as one.

A browser's own download cannot send `X-Code`, so there is a second way in, for
this route only:

`POST /api/files/ticket?path=` → `{"ticket":"…16 hex digits"}`, then
`GET /api/files/download?path=…&ticket=…` without a code. A ticket opens that one
path, lasts an hour from its last use, and 16 are kept. It is hard to hit by
chance; it is no more a secret than the code.

### Upload

1. `POST /api/files/upload/init` `{"path","size","replace"?}` →
   `{"id":1,"written":0}`. The room is reserved now (`full`, `exists`,
   `no_parent`, `busy`).
2. `PUT /api/files/upload/chunk?id=1&at=0` with any number of bytes →
   `{"written":n}`. `at` must be what was written so far (`bad_offset`), and the
   piece must fit in `size`; both are checked before any byte is taken.
3. `POST /api/files/upload/commit` `{"id":1,"sha256":"64 hex digits"?}` → the
   entry. `bad_offset` if not all of it has come (the transfer stays); `digest`
   if the hash differs. Only now is the file visible.
- `POST /api/files/upload/cancel` `{"id":1}` → `{}`, also if the id is gone.
- `GET /api/transfers` →
  `{"transfers":[{"id","path","written","size"}]}`; `size` may be `null`.

**Resume:** what arrived before a connection broke is kept. Ask
`/api/transfers` for `written` and send the rest from there. An unfinished
upload keeps its room until it is committed or cancelled, or the volume is gone.

## Chat

| Route | Body and parameters | Answer |
|---|---|---|
| `GET /api/chat` | `v`, `n`, `h`: the version, lines and hash the page has | waits up to 20 s for news |
| `POST /api/send` | the message; `with=1` to attach what was sent before | `{}` |
| `POST /api/stop`, `/api/new`, `/api/speak` | empty | `{}` |
| `GET /api/models`, `/api/chats`, `/api/said` | | a list; `said` is a WAV file |
| `POST /api/model`, `/api/open` | an id | `{}` |
| `POST /api/rename` | `id`; the new name as the body, one line of at most 120 bytes; empty: the chat's own title again | `{}` |
| `GET /api/export` | `id` | the chat as `text/plain`, `Content-Disposition: attachment`: its title, the model and each turn |
| `POST /api/picture` | pixels; `w`, `h`, `at` | `{}`, in pieces, at most 2 Mi pixels |
| `POST /api/sound` | 16-bit mono 16 kHz; `n`, `at` | `{}`, in pieces, at most a minute |

409 with `{"error"}` says why the chat would not. 400: no `id`, or not a
number. Renaming is refused while the model is answering. Export needs the code
in `X-Code` like every other route: the page fetches the file and saves it, and
no ticket opens it. The exported text is not encrypted.

## WebDAV (`/dav/`)

The same files for Finder, Windows, davfs2 and curl: see [WEBDAV.md](WEBDAV.md).

## Limits of the server

10 connections, 4 of them at most moving files, 32 KiB each way per connection
and poll. A whole file is never held. A commit is one call of the volume: if the
volume hashes the file then, nothing else runs until it is done.

## For the program that runs the server

- `Server::poll(now_ms)`: the network and the chat. Requests about files wait.
- `Server::poll_files(now_ms, Some(&mut volume))`: the same, and files move.
  `None`: there is no storage, and they are answered 409. The volume is borrowed
  for the call only.
- `Server::transferring()`: a file is on its way; poll often.

## The USB disk

`GET /api/disk` answers `{"state":"computer","why":null}`. The states: `none` (this boot has no USB disk),
`computer`, `phone`, `read_only`, `recovery` (it did not pass its check; `why` says what was found), `busy`.

`POST /api/disk` with one word as its body changes that and answers with the new state, or with 409 and a sentence:

| word | |
|---|---|
| `give` | to the computer; refused while files are being written to it. If the disk was last taken without an eject, the phone leaves the USB bus for a second first (see USB-DEVICE.md), which cuts running transfers and the console |
| `take` | back to the phone; refused in the middle of a command |
| `force` | back at once; what the computer was writing may be damaged, so it is `recovery` after it |
| `accept` | read a disk in `recovery` as it is |
| `repair` | a disk in `recovery` or `read_only` to the computer, to be repaired there; it is checked again when it comes back |
| `reformat` | delete everything on it |
