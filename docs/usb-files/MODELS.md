# Models from the shared files

A GGUF that was copied to the phone over USB is listed beside the built-in model and loaded without a restart or a
new image. The catalogue, checks and memory choice are tested on a Mac (`crates/model-store/tests/shared.rs`); the
kernel's part builds but has **not run on a phone**.

## How a person does it

1. Boot with `bmllm.files=on` (with `bmllm.net=usb`), `bmllm.msc=ram`, or both.
2. Copy `name.gguf` to the phone: the web page's Files view, WebDAV (`http://192.168.77.1/dav/`), or the USB drive.
   From the drive, eject it on the computer first: the phone cannot read it while the computer has it.
3. Open the models list on the screen or the web page and pick it. Its source is "memory" or "usb disk".

Optionally add `name.gguf.sha256` (64 hex digits, as `shasum -a 256` prints). A file that differs from it is refused.
Without one the file loads and is shown as unverified. (The phone's own disk requires the sidecar by default.)

Files are gone at power-off.

## What is supported

- `*.gguf` at any depth up to 8 folders, at most 64 models, at most 2048 files and folders looked at. Split models
  (`name-00001-of-00003.gguf`) are one model; a missing part is said. `._*` files of macOS are ignored.
- The architectures the engine has: `llama`, `qwen35`, `lfm3`; tokenizers `llama` and `gpt2`.
- Anything else, and a damaged or cut-off header, is said in the list before memory is taken. Every tensor's offset
  and size is checked against the file's size.
- Shared files run on the CPU, also in a boot that has the GPU. The model of `bmllm.model=` stays the GPU's; if a
  shared model does not fit beside it, the GPU's is unloaded. So no device memory is counted for a shared file.
- LFM3's picture encoder still comes from the phone's own disk, not from the shared files.

## Memory rules

The estimate is the one used for the phone's disk: weights (file and norm copies), KV cache for the context that
will be used (512, 2048 for LFM3), scratch, tokenizer, load-time buffers and a 64 MiB reserve. It is compared with
the heap's free bytes and largest block at that moment, after the old model is unloaded.

1. **copy**: a second copy of the file, its Q4_0 and Q8_0 weights repacked for the faster kernels. Taken when the
   weights can be repacked and the whole estimate is free, with one block as large as the largest file.
2. **in-place**: the file is used where it lies, so only the estimate less the file's size is new. Its weights are
   not rewritten. Taken when a copy does not fit or would not be faster. Only for files in memory.
3. A file on the USB drive is not in one piece: it is always read into a copy.
4. Else the load is refused, with the numbers.

If the chosen way runs out of memory after all, the other is tried once. The log and the models screen say which was
taken and why.

### Example: SmolLM2 135M Instruct Q4_0, context 512

| Part | Bytes |
|---|---|
| weights | 77,721,759 |
| KV cache | 23,592,960 |
| scratch | 847,920 |
| tokenizer | 8,614,889 |
| load-time | 355,904 |
| reserve | 67,108,864 |
| total | 178,242,296 |

The file is 77,571,104 bytes. With 180 MB free and a large enough block it is copied. With 150 MB free it is used in
place, which needs 178,242,296 − 77,571,104 = 100,671,192. With less than that it is refused. (The file itself
already counts against the heap, having been uploaded.)

## Switching

The old model is unloaded before the new one is loaded. If the new one fails, the old one is loaded again if it is
still there, and the person is told. A file used in place cannot be changed, moved or deleted (`busy`) until another
model is loaded. A copied model holds no file: it may be deleted.

While a file is being loaded from the USB drive nothing else runs, so the drive cannot go to the computer.

## Limits

- The files in memory may use the free heap less 512 MiB, or half of it where it is less than 1 GiB; that is measured
  again as models come and go (`bmllm.storage.size` lowers it). With the 27B model about 60 MB are left; the drive is 64 MiB
  unless `bmllm.msc.size` says otherwise, which SmolLM2 135M Q4_0 does not fit.
- A file uploaded without its size is kept in pieces and joined before it is used in place, which briefly needs room
  for a second copy within the files' budget; if there is none, it is copied to the heap instead, if that fits.
- A very large `.sha256`-checked file takes a while: it is hashed at each load.
- If the phone's own disk is there but cannot be mounted, the list shows that error and no shared files.

## Log lines

```text
BMLLM: MODEL_SOURCE shared source=memory bytes=N mode=copy heap_before=A heap_after=B ms=T path="x.gguf" why="..."
BMLLM: MODEL_SOURCE refused source=memory bytes=N path="x.gguf" reason="..."
```

`source` is `memory` or `usb-disk`, `mode` is `copy` or `in-place`. `heap_after` includes the session.

## What only the phone can show

QEMU has no USB, so nothing of the kernel's part has run. Build with an embedded model
(`BMLLM_MODEL_PATH=$PWD/models/smollm2-135m-instruct-q4_0.gguf`), feature `alioth`, and boot with:

```text
bmllm.stage=2 bmllm.mode=tui bmllm.usb=acm bmllm.smmu=usb-bypass bmllm.failsafe=reset bmllm.wdt=on
bmllm.net=usb bmllm.files=on bmllm.msc=ram bmllm.msc.size=128M
```

With `M=models/smollm2-135m-instruct-q4_0.gguf` and `C` the code on the phone's screen:

```sh
curl -u usb:$C -T $M http://192.168.77.1/dav/a.gguf
curl -H "X-Code: $C" http://192.168.77.1/api/models          # has "id":"files:a.gguf"
curl -H "X-Code: $C" -d files:a.gguf http://192.168.77.1/api/model
```

1. Expect `BMLLM: REPACK q4_0x4 ...`, then `MODEL_SOURCE shared source=memory bytes=77571104 mode=copy ...
   why="a repacked copy is faster and fits"`, and a reply to a chat message.
2. Reboot with `bmllm.repack=off` added and repeat: `mode=in-place`, `why="a copy would not be faster"`,
   `heap_before - heap_after` about 77 MB less than in 1. The same message gives the same greedy reply.
   `curl -u usb:$C -X DELETE http://192.168.77.1/dav/a.gguf` must answer 423.
3. Pick the built-in model, then delete `a.gguf`: it works, and it is gone from `/api/models`.
4. Switch back after a failure: upload `b.gguf` (the same file) and a `b.gguf.sha256` with 64 zeros, pick
   `files:b.gguf`. The screen says the checksum differs and that the model before is loaded again.
5. USB drive: copy the GGUF to the drive, eject, list. Pick `files:USB disk/<name>`: `source=usb-disk mode=copy`.
   The drive comes back to the computer only as before (not by loading a model).
6. An unsupported file (say a text file renamed `.gguf`) is listed with its reason and cannot be picked.
7. A boot without `bmllm.files` and `bmllm.msc` shows the same list and log lines as before.

Also unproven: how long hashing and reading a large file takes on the phone, and whether the largest heap block is
enough for a copy after many uploads.
