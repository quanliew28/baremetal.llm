# browser-kernel

Links baremetal.web into a
kernel image as the TUI's *guest*: `/browser [address]` in the chat opens it,
the cross in its bar goes back. The default kernel names neither this crate nor
baremetal.web; without the kernel feature `guest` there is no such command.

```sh
BAREMETAL_WEB=/path/to/baremetal.web \
  integrations/browser-kernel/mkimage-variant.sh --features embed-model
tools/qemu-browser.sh                       # opens, chats, closes, checks the heap
(cd integrations/browser-kernel && cargo test --release)   # the adapter, its stack use included
```

| Feature | |
|---|---|
| `browser` | the image with the browser |
| `browser-demo` | opens the showcase page at start |
| `browser-stats` | memory overlay on; a line of figures at each closing |
| `embed-model` | model inside the image (QEMU) |
| `alioth`, `alioth-smp` | the phone's board. **Compiles; never run on a phone** |

How it behaves:

- **Memory.** Nothing is allocated until the browser is opened. It then may use
  16 MiB in all, and is refused if that would leave less than 16 MiB of heap.
  Closing frees everything, notes and expenses included.
- **Screen and input** are the TUI's own framebuffer (on the phone its safe
  area) and input backends; the on-screen keyboard is `tui`'s `VirtualKeyboard`.
- **The model goes on.** Generation, thermal guard, USB, Wi-Fi and the web chat
  run as before. The browser gets one turn per loop, so while a reply is
  written a tap waits for the current engine step, up to a second or so on a
  slow one.
- **The chat page** asks the loaded model in the TUI's current conversation;
  *New chat* starts a new one there too.
- **No isolation.** Pages are trusted: they come from the image, not from a
  network. A bug in the browser is a bug in the kernel.
