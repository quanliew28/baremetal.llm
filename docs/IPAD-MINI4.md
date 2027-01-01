# iPad mini 4

baremetal.llm runs on an iPad mini 4 (Apple A8, 2 GB of RAM) without iPadOS: the
screen, the touch screen, the battery gauge, both cores and, if you like, the GPU.
It is started from memory only. The iPad's storage is never written, no
jailbreak is installed, and a restart brings iPadOS back as it was.

Tested on one iPad5,2 (the model with a SIM tray). The iPad5,1 is not tested.

## Start it

You need a Mac, a USB-A to Lightning cable (a USB-C one did not work in DFU mode
here), a checkm8 tool that starts [PongoOS](https://github.com/checkra1n/PongoOS),
and [m1n1](https://github.com/AsahiLinux/m1n1) built for this chip.

1. Build the kernel: `kernel/mkimage.sh --features ipad-mini4`.
2. Join m1n1, the device tree of the iPad and the kernel into one payload.
3. Put the iPad in DFU mode and let PongoOS load the payload.
4. Send a model: `tools/ipad-mini4.py model qwen3.5-0.8b-q4_0.gguf`.

From then on a new kernel goes over the same cable, without DFU mode:

```sh
tools/ipad-mini4.py kernel IMAGE 'bmllm.mode=tui'
```

`tools/ipad-mini4.py` without arguments lists its commands: chat, log, model,
kernel, touch, gpu, screen (a picture of the screen), restart.

## Touch and GPU

Both have a processor of their own that wants Apple's firmware. It is not in
this repository. It is in the restore image (IPSW) that Apple offers for this
iPad, and it goes to the iPad's memory at each start:

| for | file in the restore image | command |
|---|---|---|
| touch | `J97.mtprops` | `tools/ipad-mini4.py touch J97.mtprops` |
| GPU | the `g4p_b0` firmware and the border table, from the kernelcache | `tools/ipad-mini4.py gpu FIRMWARE BORDER` |

Without them everything else works, over USB.

The GPU multiplies correctly (its sums differ from the CPU's by at most one part
in eight million) but does not make this iPad faster: each job costs about a
millisecond, and both share the memory and the heat. In two pairs of warm
runs the words were the same, at 15.3 to 15.4 tokens per second with the GPU and
15.1 to 15.3 without. It stays off unless you load its firmware.

## Charging

iPadOS charges the iPad; this kernel leaves the power chip's input limit at the
loader's 100 mA, less than the iPad uses. So this kernel raises it to 500 mA while
a computer has agreed to that and the battery is between 3.0 and 4.35 V and 5 and
40 °C; `bmllm.charge=off` puts the 100 mA back. Checked on the device on 2026-12-31:
with 500 mA the battery went from 97 to 99% in seven minutes of light work, and
from 98 to 95% in seven minutes of replies without a pause: at full load the iPad
still uses a little more than it gets. An almost empty iPad charges faster in iPadOS. `tools/ipad-mini4.py` prints the battery at the start.

## Together with a phone

`bmllm.mode=work` makes the iPad one of several devices that share questions or
one model: [how to](../tools/devices/README.md).

## Heat

The iPad has no fan. The kernel reads the chip's own sensor ten times a second
and picks the clock: as fast as keeps it below about 80 °C. At 85 °C it stops the
calculation. It only uses Apple's own clock steps and voltages.

Measured on one iPad mini 4 on 2026-12-31 with Qwen3.5 0.8B Q4_0: 100 seconds of
replies at each clock limit, one after the other, lying on a desk. Speed is that
of the last reply, in tokens per second; the temperature is the highest of the
last 20 seconds.

| limit | 2 cores: reply | prompt | °C | 1 core: reply | prompt | °C |
|---|---|---|---|---|---|---|
| 1512 MHz | 15.2 | 29.1 | 76 | 10.9 | 17.1 | 75 |
| 1392 MHz | 15.0 | 28.4 | 76 | 10.7 | 16.6 | 74 |
| 1128 MHz | 14.8 | 27.9 | 77 | 10.7 | 16.2 | 74 |
| 840 MHz | 14.5 | 23.5 | 70 | 8.5 | 12.2 | 60 |
| 600 MHz | 10.9 | 16.9 | 60 | 6.1 | 8.8 | 53 |
| 396 MHz | 7.3 | 11.2 | 52 | 4.1 | 5.8 | 47 |
| 300 MHz | 5.5 | 8.5 | 49 | 3.1 | 4.4 | 45 |

At the three highest limits the governor has already gone down to about 840 MHz
with two cores and 1128 MHz with one, so the rows are nearly the same. A cold
iPad starts at 16.9 tokens per second.

## Screen

After three minutes without a touch the screen dims, after six it goes dark.
A touch or a key brings it back.

## When it hangs

After a crash the kernel stays on the USB port and takes another one
(`tools/ipad-mini4.py kernel IMAGE`). If a program does not go on,
`tools/ipad-mini4.py rescue` leaves it first. If neither helps, hold the home
and the power button until the iPad restarts; it then starts iPadOS as before.
If a program keeps the USB port for five seconds, the kernel leaves it by itself;
if the port stays stuck after that, the iPad restarts.

On the device, 30 of 30 kernels started right after `rescue` worked, at rest, while
loading and out of a reply, and a port jammed on purpose was free after 5.0 seconds.
Before that, one iPad stopped answering after a rescue. The cause was not found.

## Boot arguments of the iPad alone

- `bmllm.cores=1` leaves the second core asleep
- `bmllm.clock=1..7` starts at another clock step
- `bmllm.beside=off` does not look for a model beside the kernel
- `bmllm.debug=on` lets the host read and write device registers (for development)

Third-party notices: [`platform/ipad-mini4/THIRD-PARTY.md`](../platform/ipad-mini4/THIRD-PARTY.md).
