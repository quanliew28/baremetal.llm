# The Files page on the touch screen

System → Files. The tab is there only when the boot has shared files or a USB disk
(`bmllm.files=on`, `bmllm.msc=ram`); without them every screen, button and log line is as before.
The layout and the taps are tested on a Mac (`crates/tui/src/app/tests/files.rs`, a 984×2200 screen,
a fake host); on the phone by taps over the serial line (PHONE.md), not yet by finger.

## What it shows and does

From the top: the open folder; the last result or error; the memory used and free; the USB disk's
space, who has it and what to do; the web page's address and code and the WebDAV address; the
disk's buttons; up to two running uploads with their progress (the others are counted); one page of
the folder; the bar `Up  Prev  Next  Load  Delete`.

- Tap a folder to open it, a file to choose it.
- `Delete` removes the chosen file or folder (a folder with all in it). In a folder with nothing
  chosen it is `Delete folder` and removes the open one. A file in use and the folder `USB disk`
  cannot be removed.
- `Load` is there for a chosen `*.gguf`: the model switch of the Models page, with its messages. The
  chat starts anew. A split model loads from its first part.
- `Cancel` on an upload ends it.
- Disk, by who has it: computer `Take back`, `Force take`; phone `Give to computer`, `Empty it`;
  read-only `Repair on computer`, `Empty it`; failed check `Read only`, `Repair`, `Empty it`.
- `Delete`, `Load`, `Cancel`, `Take back`, `Force take` and `Empty it` need a second tap on the same
  button (it reads `OK?`) before the confirmation runs out.

The page looks at the files every 0.4 s while it is up. When only numbers changed, only the part
above the rows is redrawn.

## On the phone

Boot arguments:

```text
bmllm.stage=2 bmllm.mode=tui bmllm.usb=acm bmllm.smmu=usb-bypass bmllm.failsafe=reset bmllm.wdt=on
bmllm.net=usb bmllm.files=on bmllm.msc=ram bmllm.msc.size=128M
```

Expected at boot: `BMLLM: FILES budget=.. heap_free=.. disk=Some(HostOwned)`, `BMLLM: WEB url=..`,
then the `BMLLM: MEMORY` lines (`MEMORY.md`).

Taps go over the USB serial console as `tap X Y`. After each full redraw the console prints the
buttons as `BMLLM: TUI HIT <name> x y w h`; tap the middle of one. `status` prints them again,
with the memory lines.

| Step | Tap (`HIT` names) | Expected |
|---|---|---|
| open the page | `nav_system`, `system_files` | `HIT files_disk_take`, `files_disk_force`; the screen says the computer has the disk |
| eject on the computer | none | `BMLLM: FILES disk state=LocalReadWrite why=None`; within a second `files_disk_give`, `files_disk_reformat` |
| give it back | `files_disk_give` | `BMLLM: FILES disk state=HostOwned`, `FILES screen disk wish=give result=Ok(()) state=Some(HostOwned)` |
| take it (ejected or not) | `files_disk_take` twice | `FILES screen disk wish=take result=Ok(()) state=..`; `RecoveryRequired` if the computer had written and not flushed |
| upload with `curl -T` over WebDAV, slowly (`--limit-rate 1M`) | none | an upload row whose per cent moves; `files_cancel_<id>` |
| cancel it | `files_cancel_<id>` twice | `BMLLM: FILES screen cancel upload=<id>`; `curl` fails |
| folders | `files_row_<n>`, `files_up`, `files_next`, `files_prev` | the folder's rows |
| delete a file | `files_row_<n>`, `files_delete` twice | `BMLLM: FILES screen delete path=".." result=Ok(())` |
| load a model | upload a GGUF as `a.gguf`; `files_row_<n>`, `files_load` twice | `BMLLM: MODEL_SOURCE shared source=memory bytes=.. mode=..`, the screen says `selected a.gguf`, a chat reply works |
| delete the loaded file | `files_row_<n>` | with `mode=in-place`: `in use` and no delete |
| no files | boot without `bmllm.files` and `bmllm.msc` | four System tabs, no `system_files`, no `FILES` or `MEMORY` lines |

Also to see on the phone: that chat and touch stay as quick while a large upload runs with the page open.
