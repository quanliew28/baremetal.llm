# Review of the hardware code of phases 36 and 37

Independent review, 2026-12-25, of `integration/phase36-37` at `1edc63a8`,
then `90f72649` (the MMIO fix). The phone was not touched. No code was changed.
Nothing here was run on hardware.

## Findings

Line numbers are those of `90f72649`.

| # | Severity | How sure | Short |
|---|----------|----------|-------|
| 1 | important | confirmed, host test | A voice question stopped while it waits is kept and sent with the next one |
| 2 | important | confirmed, host test and trace | Voice can start the DSP only once per boot; the 60 s idle stop ends it |
| 3 | minor | trace | A stalled main loop leaves the microphone or speaker as it was; a panic leaves a camera on |
| 4 | minor | trace | The DSP's SMMU code does not check that the SMMU is on or faults unknown streams |
| 5 | minor | trace | Sound and pictures stay in memory after their turn |
| 6 | minor | trace | The camera's SMMU context is not put back "exactly as found" |

### 1. A stopped voice question is kept (privacy)

`crates/tui/src/app.rs:4739`, with `crates/tui/src/app/web.rs:195`.

State: a question by voice (or a web page's sound or picture) is sent during the
pause after a reply, so it waits (`thermal_prompt_queued`). Then Stop (volume
down). The `Cancel` branch clears only the flag. `app.media` keeps the sound and
the composer keeps "Answer what is said.". The next thing sent, whatever its
text, takes the media (`app.rs:3137`).

Test (scratch copy, `tui`): `web_send("Answer what is said.", Sound)` during a
cooldown, `UiAction::Cancel`, `web_forget_said()`, later send `hello`. Result:
`queued=false media_kept=true prompt="Answer what is said."`, and the chat line
is `> [sound] hello`. `camera_drop` drops pictures only, and Cancel does not
call it.

Fix, in the `thermal_prompt_queued` branch: `self.media = None;`, and if the
waiting message came from `web_send`, clear the composer (or give back what was
typed before).

### 2. The DSP cannot be started a second time

`drivers/audio/src/voice.rs:318-322` and `:425-431`;
`crates/lpass-dsp/src/dsp.rs:169-170`.

After 60 s idle, voice calls `io.dsp.stop()`. The next press calls `start()`,
which runs the start steps again. Step 1 refuses because the DSP's SMP2P item,
made by the first run, is still in shared memory: "the DSP has run since the
phone was started". `listen` then calls `fail`, and voice is off until the next
boot. The same follows a `bmllm.adsp=`, `bmllm.mic=` or `bmllm.speaker=` step
in the same boot. So a spoken conversation works until the first quiet minute.

Test (scratch copy, `lpass-dsp`, its own `Sim`): start to the last step, stop,
start again gives
`Err(Stopped { step: 1, why: "the DSP has run since the phone was started" })`.

The documents disagree: AUDIO-DSP.md:59 says a second run stops at step 1;
VOICE-CONVERSATION.md:92 says the DSP is stopped when idle and before a
restart. The voice test with a fake DSP that restarts cannot see it.

Fix: do not stop the DSP when idle; stop it only before a restart. Saving that
power needs a way to restart a stopped DSP, which is not written. Not verified:
whether the phone keeps the item (the code and its own message say it does).

### 3. Stall and panic do not turn everything off

`platform/alioth/src/failsafe.rs:340-378` (stall), `:135-138` (panic).

The stall branch records and reports but calls neither `audio::quiesce` nor
anything for the camera. `bmllm.wdt=on` is not the default, so a main loop that
never turns again leaves the amplifier powered (its input underruns) and the
microphone open until the person restarts the phone. A panic quiets audio and
the DSP but leaves the camera streaming; this matters when the phone does not
reset (`bmllm.failsafe` without reset). The mark on the screen stays in both
cases, so it is not a hidden recording.

Fix: in the `Stalled` arm call `crate::audio::quiesce()`; give the camera a
`quiesce()` (sensor reset low is enough) and call it on panic and reset.

### 4. DSP SMMU: global state not checked

`crates/lpass-dsp/src/smmu.rs:107-113`.

`find` reads `SCR0` for bit 3 only. With `CLIENTPD` (bit 0) set, the tables
confine nothing; with `USFCFG` (bit 10) clear, a second stream of the DSP with
no entry passes to all memory. The camera's `smmu::up` checks both. On this
phone the logged `SCR0` is `0x00260406` (on, unknown streams fault), so it does
not apply today.

Fix: refuse both, as the camera does.

### 5. Data left in memory

- Camera frames stay in the `FRAMES` buffer (`platform/alioth/src/camera.rs:39`,
  `:211-213`) after close, until the next open.
- The DSP's `AUDIO` pages (`platform/alioth/src/adsp.rs:61`) keep the recorded
  periods after stop.
- The voice `discard` action (`drivers/audio/src/voice.rs:405-409`) frees
  `heard` without zeroing it; `over` zeroes it first.

Nothing reads these again, and nothing is written to storage. Fix: zero them on
close, stop and discard.

### 6. Camera SMMU context left programmed

`drivers/camera/src/smmu.rs:3` and `:175-207`. The undo list turns the context
off, flushes it and clears faults. `CBAR`, `CBA2R`, `TCR`, `TTBR0` and `MAIR0`
keep our values. The context was unused and is off, so I see no effect; either
restore them or correct the comment.

## Question 4: the camera hang

Cause found (by the coordinator too, independently): in the release build of
`1edc63a8`, the match scan in `camera::smmu` read `S2CR` with
`ldr w18, [x12], #0x4`. The hypervisor traps the SMMU registers and gets no
syndrome for a load with write-back, so it cannot complete it. The DSP and USB
scans happened to compile to plain loads. The loop itself is bounded (87 match
entries here).

### Review of `platform/alioth/src/mmio.rs` (`90f72649`)

Right. `ldr w` / `str w` with a base register only; `ldr w` zero-extends, so
the `u32` output needs no `mov`; the `asm!` has no `nomem`, so it is not moved
across other memory accesses; `options` are correct; the safety contract
matches the callers. The camera, DSP, audio and USB SMMU accessors use it. In
my build of `90f72649` (`alioth-smp,alioth-gpu-infer`) `camera::smmu` has no
write-back access. `platform/alioth` host tests: 62 pass.

`gpu/mod.rs:88-113` has its own copy of the same two functions; one can go.

### Other registers still read or written by `read_volatile`/`write_volatile`

I searched the disassembly of that build for write-back or pair forms at
instructions the line table gives to the two volatile functions.

| Where | Instruction made now | Target | Risk |
|---|---|---|---|
| `usb/dwc3.rs:628`, from `:1864` (`qscratch_read`, twice) | `ldr w9, [x27, #0x20]!` | USB wrapper registers | only if trapped; this path is how USB comes up today, so it is not |
| `platform/qemu-virt/src/gic.rs:107` | `str w9, [x8, #0x80]!` | GIC redistributor | runs in every alioth boot (`boot.rs:521`); a GIC is the sort of block a hypervisor traps, so change it |

The other hits are RAM (framebuffer, ramoops, DMA rings, firmware region,
heap), where write-back is harmless.

No such form now, but the compiler may choose one after any change, so these
are worth moving to the plain accessors (all `platform/alioth/src` unless
said): `spmi.rs:573,597`; `gpu/start.rs:249,254` if the address is a register;
`memclk.rs:28,63,65`; `touch.rs:107,124,126`; `camera.rs:112,117,119` (RPMh);
`cpufreq.rs:107,115`; `ufs_gpt.rs:70,142`; `ufs_state.rs:44`;
`watchdog.rs:51,59`; `failsafe.rs:157`; `usb/dwc3.rs:628,638`;
`drivers/sm8250/src/{tsens.rs:157,163, tlmm.rs:202,207, geni_spi.rs:314,319,
epss.rs:69, gcc.rs:201-249, rng.rs:67-76}`; `gic.rs` as above. The `sm8250`
drivers cannot use `platform-alioth`'s module, so the pair of functions would
have to move to a crate both can see.

Limit of this search: one build and one feature set, and it relies on the line
table.

## Checked and found right

Speaker:
- Volume, gain and boost are read back every 100 ms. Every path to the DSP's
  playback goes through the limiter (500 Hz high pass, -20 dBFS mean square per
  block, -12 dBFS peak). Speech 10 s, play 120 s, idle 30 s, stall 500 ms.
- Every error path pulls the reset line (GPIO 114) low. Panic and both restart
  paths call `audio::quiesce`. A dead DSP closes the path; a hung one is a
  stall fault after 500 ms. An I2C bus reading all ones is a fault; all zeros is
  caught by the level check. The earpiece is never powered.
- Against Linux v6.12 `cs35l41`: the B2 errata writes, register addresses, fault
  bits, power up and down done bits, OTP status, amplifier and boost enables,
  amplifier gain code 0 as the lowest, and the digital volume (signed 11 bits,
  0.125 dB, bits 13:3, so -40 dB is as written). OTP trim unpacking is left out;
  it does not raise the level.

Microphone and camera:
- The marks are drawn in the top margin, which the dim and blank shade does not
  cover. The microphone opens only on a press with `bmllm.voice=on`, the serial
  `talk` command with the same word, or a `bmllm.mic=` step; a camera on a press
  with `bmllm.camera=on` or a `bmllm.cam` step. The meter logs only levels. No
  sound or picture is logged or stored; the transcript shows a tag.

DSP: the image plan and placement are bounds and overlap checked; shared memory
reads and writes are bounds checked; GLINK head, tail, length, intent and offer
counts are bounded; APR decode and buffer returns check index, generation and
size; commands time out; the SMMU maps only the audio pages for stream 0x1801
and refuses a stream already taken; stop is bounded and allocates nothing.

Camera: buffer layout, table and guard checks; unmapped guard pages; `S2CR`
written before `SMR` and undone in the other order; power off order (reset,
clocks, power, mark last); every failed open unwinds; taken streams refused;
table delays capped.

`rng.rs`: bounded polls, checks for zero, repeat and stuck values, zeroes the
output on failure. Buttons: two equal looks, a button held at boot is ignored.

Unsafe: the notes in `adsp.rs`, `audio.rs`, `camera.rs`, `failsafe.rs`
(`REBOOT_LINE`) and the arbiter page mapping in `mmu.rs` hold as far as I
traced them.

## Not reached

- Not read or only in part: `drivers/audio` `sim.rs` and voice tests;
  `drivers/camera` `clocks.rs`, `csiphy.rs`, `i2c.rs`, `isp.rs`,
  `exposure.rs`, `sensor.rs`, `table.rs`; `lpass-dsp` `q6.rs` and most tests;
  `pcm` conversation; `mmu.rs` block splitting.
- Not compared with any reference: the `AMP_OUT_MUTE` bit, camera register
  values, DSP message layouts.
- Cache maintenance and cross core ordering were read, not tested.

## Tests run

`cargo test -j 3 -p <crate>`, existing tests: `lpass-dsp` 22 pass, 1 ignored;
`phone-audio` 50 pass; `camera` 34 pass, 2 ignored; `sm8250` 46 pass;
`platform/alioth` (run in its folder) 62 pass. Kernel release build for
`aarch64-unknown-none` with `alioth-smp,alioth-gpu-infer`: builds. The two new
tests for findings 1 and 2 were run in a copy outside the repository. `fmt` and
`clippy` were not run, as no code changed.

## What was done about the findings (2026-12-25, by the integrator)

In commit `06abcc98` unless said.

| # | Done |
| --- | --- |
| 1 | Fixed, with a test: stopping drops the sound that waits. |
| 2 | Fixed: the DSP is not stopped for being idle. Several turns in one boot ran on the phone. |
| 3 | Fixed: a stall, a panic and a restart quiet the microphone, the loudspeaker and the camera. Not produced on the phone. |
| 4 | Fixed: refused unless the SMMU is on and faults unknown streams. |
| 5 | Fixed: the camera's frames and the DSP's sound pages are wiped. |
| 6 | Left: the context is off and its streams fault, so nothing passes. The claim "exactly as found" was the mistake. |
| Question 4 | All 32-bit register accesses named there now use one plain load or store. |
