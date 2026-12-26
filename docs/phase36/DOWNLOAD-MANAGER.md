# Phase 36.7: the download manager (`crates/net-download`)

Status: VERIFIED ON HOST against a simulated server and volume and `RamVolume`. Not run on the phone, with a real
server, with TLS, or on `DiskVolume`.

## Driving it

`start(job, volume, now)`, then in a loop:

- `wants()` names the connection (id, scheme, host, port). A new id means: drop the old connection. `None`: none.
- On that connection: `connected(id)`, `to_send(id)` / `sent(id, n)`, `feed(volume, id, bytes)`, `closed(volume, id)`,
  and `lost(volume, id, error)` for name, refusal, no network or TLS. Calls with an old id do nothing.
- `tick(volume, now)` often, also while paused: timeouts, the pause before a retry, 64 KiB of checking, and the renewal
  of the partial file.

States: Idle, Asking, Ready (`go` starts), Loading, Paused, Checking, Done, Failed. `pause`, `resume`, `cancel`, `retry`.

## Rules

- The question is a GET with `Range: bytes=0-0`; redirects are followed from the job's address every time, so an
  expired signed link is replaced.
- The partial file is the volume's open write. Beside it `<name>.download` holds: address without query, identity
  (strong `ETag`, else `Last-Modified`), size, committed bytes and their SHA-256, wanted SHA-256, name. It is renewed
  every 32 MiB, at a pause and at a failure.
- Going on needs `206` with a `Content-Range` that starts there with the same total, asked with `If-Range`. A `200`
  starts from zero. Another identity or size starts over, and `notice()` says so. After 3 starts over it gives up.
- A write that this `Download` did not hash itself is read back, compared with the record and hashed again. A volume
  that cannot read it back has it thrown away.
- At the end: size, wanted SHA-256, GGUF magic and version 2 or 3 for `*.gguf`, then `commit`. The report says where the
  wanted SHA-256 came from; `SameServer` is not proof.

## Outcomes

| What happens | Result |
| --- | --- |
| 401, 403 from the job's own address | Failed: a token or licence is needed |
| 403 from where it redirected | tried again with a fresh link; then Failed 403 |
| 404 | Failed; the partial file is kept (below) |
| 416 to a range | from zero |
| 408, 429, 500, 502, 503, 504, cut or silent link | retried with growing pauses (`Retry-After` in seconds obeyed), then Failed; the partial file stays |
| No room, before | Failed, nothing made |
| No room, underway | Failed; the partial file stays |
| Wrong SHA-256, not GGUF | Failed; everything removed |
| Restart of the device | from zero, and said so (see below) |

## Hugging Face

`resolve_url(repo, revision, file)` makes `https://huggingface.co/{repo}/resolve/{revision}/{file}`. The redirect of
that address carries `X-Linked-Size` and `X-Linked-Etag`; the latter is the SHA-256 of an LFS file. Source: the
`huggingface_hub` library (`constants.py`, `file_download.py`) and its documentation, read on 2026-12-25. Not tried
against the live service. No licence is accepted for the user.

## A file the phone cannot run

While a file loads, `net_fetch::Fetcher` looks at its GGUF header (`model_store::early::judge`): the inspection and
refusal rule of the phone's model list. If the file cannot run, it pauses the download. The page gets
`"cannot_run"` with the reason; `resume` then means "load it anyway" and `cancel` throws it away. After "anyway" it
is not asked again until the next `start`, also across a failure or a server that makes it start over. net-download
knows nothing about models: it only lets the caller read its partial file (`part`, `read_part`).

- Looks come at 64 KiB and then each time half as much again is there, so up to about half a header more than needed
  is fetched. The real `SmolLM2-135M-Instruct-Q4_0.gguf` of bartowski is stopped after 2,239,488 of 91,893,088 bytes
  (VERIFIED ON HOST, the file read in memory).
- A header that cannot be judged stops nothing: damaged, over the inspector's limits (64 MiB, or more than 4096
  tensors here), or no memory.
- A file in several parts is judged only by what one part shows: a tensor type, and in part 1 the architecture.
- A file that is whole before the next look is not paused; the model list says why it cannot run.
- Picture and sound encoders (`mmproj`, architecture `clip`) are not models the list can run, so they are paused
  too. "Load it anyway" takes them.
- Cost of one look, VERIFIED ON HOST (Apple silicon Mac, release): 4.6 ms for a 5.9 MB header with 150,000 words,
  150,000 merges and 2000 tensors, read from memory. Assuming a Cortex-A77 prime core is 3 times slower, about
  15 ms; assuming a Cortex-A55 is 10 times slower, about 46 ms. The factors are guesses, not measurements. The kernel
  runs the main loop on the A77 unless `bmllm.main=0`.

**Parts.** `name-00001-of-00003.gguf` has to be downloaded one part at a time, under the names the server has. The
model list joins the parts that are on the phone. The page gets this as `"note"` from the first answer on, before
"Download" is pressed. Nothing fetches the other parts by itself.

## What is kept, and for how long

Kept: the open write (the bytes so far) and `<name>.download`.

| While | How long |
| --- | --- |
| Asking, Ready, Loading, Paused, Checking | as long as `tick` is called |
| Failed for something `retry` can help with: network, server status, login or licence, room, volume, a file in the way, protocol | the same: until `cancel`, with no time limit |
| Failed `NotGguf` or wrong SHA-256 after loading | nothing is kept |
| Failed `Conflict`, `Busy`, a bad address or token | not renewed: a part from before ends after the idle time |
| Done | nothing |

`cancel` removes both at once. A new job for the same target takes the part over, and starts over if the address
differs. A new job for another target stops renewing the old part, which then ends after the idle time. A restart loses
every open write (see below). "Idle time" is what the caller gives `expire` (10 minutes in the kernel today).

`Volume::hold(id, holder)` is the owner's sign of life: `expire` drops a write that for the idle time neither grew nor
was held. The holder number comes from the target path, so a new `Download` finds its part with `Volume::holds`; web
uploads hold nothing. A write is taken only if the volume says this holder had it, or this `Download` made it. The
record alone never claims one: it can outlive a boot, and write numbers start again. Holders are in memory, so they
cannot; a volume that ever keeps writes over a restart must keep holders with them. During export preparation a disk
refuses to renew.

`Volume::read_staged(id, holder, offset, buf)` gives a holder its bytes back, on `RamVolume` and on
`DiskVolume` (by `fs-fat32`'s `write_read_at`). So a new `Download` in the same boot checks and goes on with the
partial file of an earlier one.

## What is left

1. An open write does not survive a restart, so after a reboot a download starts from zero. FAT32 would need two things
   it has not got: publishing the entry of a partial file while it is written, and opening it again to append (cluster
   chain walked, last sector read back), with the cases of a cut in between. exFAT is only read. Left out.
2. The record costs one of the volume's few open writes while it is renewed.
