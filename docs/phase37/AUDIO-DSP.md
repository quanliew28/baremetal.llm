# The audio DSP

`bmllm.adsp=N` starts the phone's audio DSP (ADSP) from the phone's own
firmware, up to step N, and stops it again. Without the word nothing is read or
written.

**Status, 2026-12-25: VERIFIED ON BARE-METAL DEVICE**, steps 1 to 8 and as part
of a spoken conversation; see [`HARDWARE-VALIDATION.md`](HARDWARE-VALIDATION.md).

## Before it can run

1. **The kernel must map two regions without caches.** It maps them
   write-back today, and step 3 refuses ("the kernel maps the shared or the
   DSP's memory cached"), so only steps 1 and 2 can run. The DSP does not see
   our caches: writing back a cached line of the shared memory can undo what
   the DSP wrote in it. In `platform/alioth/src/mmu.rs`, `init`, after the loop
   over `dma_nc` and `gpu_nc` (compiles; not run):

   ```rust
   // Shared with processors that do not see our caches: the shared memory
   // and the audio DSP's image region.
   for (base, size) in [(0x8090_0000, 0x20_0000), (0x8bb0_0000, 0x250_0000)] {
       map_nc_range(FramebufferRange { base, size })?;
   }
   ```

2. **A panic or a reset must stop the DSP first.** Add
   `crate::adsp::quiesce();` as the first line of `on_fatal` and of
   `system_reset_now` in `platform/alioth/src/failsafe.rs`. It does nothing
   unless a DSP runs, takes no lock, allocates nothing and ends within about
   two seconds. Until then a panic in the middle of a run leaves the DSP
   running until the restart.
3. **Firmware** on the model disk as `/adsp/adsp.mdt` and `/adsp/adsp.bNN`,
   with `bmllm.models=dsu`.

## Running it

One step more each time: `bmllm.adsp=1`, then 2, to 8. Each step logs
`BMLLM: adsp: N: about to …` before it touches anything, then `done` or
`FAILED: …`. At the first surprise it undoes what it did. The run ends with
`BMLLM: adsp: OK up to step N, stopped` or `BMLLM: adsp: FAIL …`.

| Step | Touches | Undone by |
| --- | --- | --- |
| 1 | reads the device tree and the shared memory | nothing to undo |
| 2 | checks the image's headers, no hardware | nothing to undo |
| 3 | secure world: INIT_IMAGE, MEM_SETUP (PAS 1) | nothing (see below) |
| 4 | writes the segments at 0x8bb00000, reads them back | nothing (see below) |
| 5 | shared memory lock 0x01f43000; makes items 429, 478, 479 | items stay; they are inert |
| 6 | IPCC 0x408000, RPMh lcx and lmx, AOSS 0x0c300000, AUTH_AND_RESET | stop bit, SHUTDOWN, "off" to AOSS, rails back, IPCC off |
| 7 | GLINK through the shared memory: channels `apr_audio_svc`, `IPCRTR` | as 6 |
| 8 | APR: core state and service versions; then SMMU stream 0x1801 over 64 KiB | as 6, then the SMMU's registers restored |

- The secure world's refusal ends the run. There is no second try.
- After a failure or a stop before step 6 the secure world is not told to shut
  down (the reference does so only for a started DSP). Restart the phone
  before trying again.
- A second run without a restart stops at step 1 ("the DSP has run since the
  phone was started").
- If the secure world does not shut the DSP down, the log says so in capitals:
  restart the phone.

## Where to expect the first surprise

- Step 1: the shared memory's partition is not as expected.
- Step 3: the secure world refuses the header.
- Step 6: "did not say it is up". The reference and Android see it up after
  some 40 ms; we wait 10 s.
- Step 7 or 8: the audio services may want the DSP's service locator, over the
  `IPCRTR` channel. We answer its greeting only. Unverified.
- Step 8: "the SMMU does not give the DSP our buffers". If the boot loader
  left anything that covers stream 0x1801, we leave it alone; the reference
  also reuses or passes through, which this does not.
- With `bmllm.stall=` set: the steps can wait tens of seconds inside one turn
  of the program. Not tried.

## Memory, caches, streams

- **Image region.** `pil_adsp_region@8bb00000`, 0x2500000 bytes, `no-map` in
  the phone's device tree. Our heap leaves out every reserved node, so the
  allocator never had it; step 1 checks that the boot device tree reserves it.
- `mmu.rs` maps every `no-map` region as ordinary memory, not only these. Once
  the secure world protects one, a speculative read could fault. Unmapping the
  other `no-map` regions would be safer. Not observed.
- **Shared memory** at 0x80900000, 2 MiB. Our writes are words, made under its
  hardware lock when they allocate.
- **Buffers.** 64 KiB, static, cleaned after we write and invalidated before we
  read. The DSP reaches them as stream 0x1801 through page tables of ours, at
  0x10000000 with the stream number in bits 32 to 35. Its context maps them
  uncached.
- **Shared with our other drivers.** RPMh: the one active TCS of the apps RSC,
  also used by touch and `memclk`, all on the boot core, and `send_active`
  refuses a busy one. SMEM and IPCC: nobody else here. SMMU: the USB code
  takes a free match register and context too; we skip the ones in use.

## Rails

`lcx.lvl` and `lmx.lvl`: level 384 while starting (`qcom,vdd_cx-uV-uA`), given
back when the DSP says it has taken over, to level 16
(`qcom,init-voltage-level`). If the boot loader had a higher vote of its own in
the same RSC slot, our "back" lowers it; not known to be the case.

## The sound API

`lpass_dsp::audio::Audio` (`crates/lpass-dsp/src/audio.rs`), implemented by
`platform_alioth::adsp::Adsp`. The caller sets the pins and the codecs, the
bit clock before playback, and **shows the mark on the screen** from
`open_playback` or `open_capture` until it is closed. Nothing of the samples is
logged.

## Differences from the reference

- Its default region 0x86700000 (64 MiB) is for another phone; on alioth that
  address is the Wi-Fi firmware's region. Its alioth profile and the device
  tree agree on 0x8bb00000 and 0x2500000.
- It restarts a DSP that has run already; we stop.
- It maps the shared memory write-combining; see "Before it can run".

## Licences

`crates/qcom-ipc` stays out of the kernel. The whole crate is left out of the
workspace and the public snapshot; the part that makes it so is what follows
GPL-2.0 Linux sources: the SMEM and SMP2P layouts in `smem.rs` and `smp2p.rs`,
and functions mirroring Linux in `mdt.rs`, `smp2p.rs`, `scm.rs`, `ipcc.rs`,
`glink.rs` and `fastrpc.rs` (`docs/phase23.1/review-d.md`, Ld-4).
`lpass-dsp` depends on none of it and was written from the reference's and the
device tree's facts.
