# Several devices, one AI

`devices.py` lets an iPad mini 4, an Android phone and this Mac work on the same
questions. Everything goes over USB; no question leaves the devices.

```sh
cargo build --release -p platform-hosted --bin bmllm-worker                                  # Mac
cargo build --release -p platform-hosted --bin bmllm-worker --target aarch64-linux-android   # phone
(cd kernel && ./mkimage.sh --features ipad-mini4)                                            # iPad

tools/devices/devices.py check                                  # links, heat, speed
tools/devices/devices.py ask MODEL.gguf "Question 1" "Question 2"
tools/devices/devices.py split MODEL.gguf "Question"
tools/devices/devices.py clean                                  # deletes the folder on the phone
```

The phone needs USB debugging. The iPad must already run this project's kernel
([guide](../../docs/IPAD-MINI4.md)); `--ipad-kernel` names the image that it gets.
`--devices phone,mac` picks the devices and, for `split`, their order.

**The phone without Android** is the device `metal` instead of `phone`, as in
`--devices ipad,metal`. The tool starts this project's kernel in the phone's
memory with `fastboot boot`, sends it the model, and restarts the phone into
Android at the end. Nothing is written to the phone. If the kernel hangs, or
after 30 minutes, the phone restarts by itself. The same kernel does for every
model. Build it once, for a POCO F3 with an unlocked bootloader (`--dtb`: see
[`alioth-bootimg.sh`](../alioth-bootimg.sh)):

```sh
tools/alioth-bootimg.sh --dtb alioth.dtb --out target/alioth/work.img --cmdline 'bmllm.stage=2
  bmllm.mode=work bmllm.model=usb bmllm.usb=acm bmllm.smmu=usb-bypass bmllm.smp=on bmllm.pool=f0
  bmllm.cpufreq=10 bmllm.memclk=2092 bmllm.failsafe=reset bmllm.wdt=on bmllm.deadline=1800'
```

- **`ask`**: each device holds the whole model and takes the next question when it
  is free. This gives more answers in the same time. One answer is not faster.
- **`split`**: each device holds some layers, so a model can be larger than the
  memory of one. One word then takes the time of all parts and the ways between
  them, so it is slower than one fast device that can hold it all.
  `--cut 8` gives the first 8 layers to the first device.

The Mac only passes messages on. With `--mac-helps` it answers too, and in
`split` it takes over for a device that is lost. A device at 80 °C gets no new
question until it is down to 70 °C, and at 85 °C a device stops by itself.

## Measured on 2026-12-31

| | there and back, 16 bytes | 4096 bytes | 64 KB |
|---|---|---|---|
| iPad mini 4 | 0.09 ms | 0.84 ms | 10.4 ms |
| POCO F3, Android | 1.4 ms | 2.2 ms | 13 ms |
| POCO F3, without Android | 0.09 ms | 0.75 ms | 10.0 ms |

Qwen3.5 0.8B Q4_0, greedy, tokens per second after a prompt of 21 and of 257 tokens:

| | reads | writes |
|---|---|---|
| phone alone, driven step by step | 153 / 174 | 35 / 35 |
| Mac alone | 504 / 590 | 98 / 97 |
| iPad alone | 37 / 32 | 15 / 14 |
| phone (layers 1 to 8) and Mac (9 to 24) | 311 / 503 | 59 / 54 |
| iPad (1 to 8) and Mac (9 to 24) | 111 / 104 | 46 / 45 |
| phone (1 to 16) and iPad (17 to 24) | 63 / 88 | 15 / 16 |
| iPad (1 to 8) and phone without Android (9 to 24) | 83 / 107 | 28 / 28 |

SmolLM2 135M Q4_0, prompts of 18 and 240 tokens:

| | reads | writes |
|---|---|---|
| iPad alone | 157 / 154 | 79 / 66 |
| phone alone, driven step by step | 630 / 686 | 144 / 102 |
| iPad (layers 1 to 12) and phone (13 to 30) | 208 / 366 | 94 / 76 |
| phone (1 to 18) and iPad (19 to 30) | 188 / 329 | 65 / 60 |
| phone alone without Android, step by step | 491 / 512 | 153 / 132 |
| iPad (1 to 12) and phone without Android (13 to 30) | 275 / 367 | 122 / 100 |

- **Shared questions** (`ask`, 12 stories of 100 tokens, SmolLM2): iPad and phone
  together wrote 290 tokens per second; in the same run the phone alone gave 220
  and the iPad 94. With the phone without Android it was 275 (185 and 92).
- **A model larger than the iPad's memory**: TinyLlama 1.1B F16 has 2.2 GB, the iPad
  2 GB. With layers 1 to 6 on the iPad and 7 to 22 on the phone it wrote 2.1 tokens
  per second.
- **Same results**: the checksums of all logits were the same for every split above
  and for the whole model, on the Mac or on one of the devices.
- **A lost device**: with the phone's worker killed in the middle of a reply, the
  others answered all questions (`ask`), and the Mac took over its layers and
  ended with the same words (`split`).
- **A broken link**: the iPad's USB link broke twice for half a second, not from the
  iPad's side. It keeps its model, so the tool connects again and goes on. With the
  port reset from the Mac four times in the middle of replies, all questions were
  answered (`ask`) and the words were the same (`split`).

So two devices help when the model does not fit into one, or with many questions.
One reply of a model that fits is fastest on the fastest device alone; a slow
device helps a slower one, not a faster one.

Guessing ahead was measured and not built. SmolLM2 135M gave the next token of
SmolLM2 1.7B (Q4_K_M) in 67% of 534 cases, so three guesses give 2.4 tokens a
round. The phone needs 80 ms to check three guesses and 46 ms for one token, and
the guesses take 25 ms on the phone or 39 ms on the iPad: 44 to 50 ms a token
instead of 46.

## Messages

`crates/device-worker/src/frame.rs` describes the format and `wire.py` is the
host's side: load facts, rewind, ask, tokens, text, one step of up to 16 tokens
or rows, echo. All devices keep their cache as F32 so that their results agree.
Splitting single layers between devices was not tried: it needs two exchanges a
layer, and one takes longer than the phone's whole layer.
