# Wi-Fi: starting the firmware

2026-12-25. `drivers/qca6390/src/{mhi.rs,mhi/,qrtr.rs,wlfw.rs,wlfw/,start.rs}`; simulated chip in `sim/start.rs`.
Host tests run against a simulation. What has run on the phone: [`PHONE.md`](PHONE.md).

## Order

1. `Mhi::start`: read the block offsets (BHI, BHIE, doorbells), lay out contexts, rings and the image in the arena, reset the
   chip (`ath11k`'s global reset), send the first 512 KiB of `amss20.bin` over BHI, set the contexts, ask for M0, send the
   whole image over BHIE, wait for mission mode (AMSS or WFW), start channels 20 and 21 (IPCR).
2. `Control::start` then says hello over QRTR and waits for WLFW (service 69, instance 1).
3. `Control::poll` runs `Wlfw`: indication register, host capabilities, memory request (answered from the arena, wiped,
   1 MiB aligned), capabilities, `regdb.bin` (type 4), board file (ELF type 1), M3, "firmware ready".
4. The caller sets up the copy engine rings, then `wlfw.run(shadow registers)`: log setting, WLAN configuration, mode
   mission. `running()` means the commands part may start.
5. `wlfw.stop` sends mode "off" (no answer is accepted after 1 s); `Mhi::stop` resets the chip. Then the link holds it in
   reset, and only then may the arena be wiped.

`wlfw.calibrate` sends mode 7 instead of step 4 (Android does this). After `calibration_done()` the whole start is repeated
with `calibrated = true`. Whether the chip needs it is not known; `ath11k` runs this chip without it.

## What the others must provide

- **Link**: `Regs` (BAR 0 by chip offset, window included, up to `0x1f80xxx`/`0x1e4xxxx`), bus mastering after `confine`,
  and MSI enabled with at least 3 vectors written to an unused arena address (the event rings name vectors 1 and 2, BHI 0).
- **Commands (`hal`)**: the shadow register list for `run`, and the copy engine rings set up before it.
- **Arena**: about 16 MiB for this part (image ~5 MiB, firmware memory 6.9 MiB plus alignment, buffers 0.8 MiB, M3).
- **Board file**: the chip reports board id 0xff on this phone, so `Firmware::board` chooses by the phone's model
  (Android: `bd_k11agl.elf`).

## Limits and bounds

Start steps are bounded: BHI and BHIE 5 s each, ready 5 s, mission 10 s, command 2 s, each WLFW answer 10 s, each wait for an
indication 30 s (calibration 60 s), service 10 s. `poll` handles at most one pass of each event ring. No recovery: any error
ends the start; reset and begin again. A crash (SYS_ERR, RDDM, dead link) is `FirmwareGone`; the RDDM dump is not collected.

## Not verified on the phone

- That the chip takes the reset, the load and the ring set-up as here; that MHI works with the MSI written but not serviced.
- The offsets and `BHI` version of the running chip (HakiOS saw: BHI 0x100, BHIE 0x224, doorbells 0x300 and 0x700).
- That `CTRLLIMIT`/`DATALIMIT` take the arena's end as they are.
- Host capability flags: `ath11k`'s (for non-Qualcomm platforms), one client. Android says two clients.
- Memory mode 0, the event ring count (2, `ath11k`'s; HakiOS used 3), the order of `regdb` then board (Android's).
- QRTR header version of this firmware (1 expected; 3 also read).

## First run: what should be printed

```text
wifi: mhi version 0xdeadbeef len 0x100 bhi 0x100 bhie 0x224 chdb 0x300 erdb 0x700
wifi: ltssm 0x111, l1ss fix set
wifi: q6 cookie ..., reset cause ...
wifi: reset done, status before ...
wifi: first image taken
wifi: mhi ready, contexts set, M0 asked for
wifi: whole image taken (N bytes)
wifi: mission mode, environment 2
wifi: channels 20 and 21 running
wifi: firmware's service found
wifi: firmware asks for 2 segments, 7012352 bytes      (0x5e0000 type 1, 0xd8000 type 4)
wifi: chip id 0x0 family 0xb, board id 0xff, soc ..., firmware 0x1016046e
wifi: regdb sent, ... bytes
wifi: board file sent, ... bytes, type 1
wifi: firmware ready
```

The version may read `0x1000000` if the chip is not cold. Wrong signs: `Surprise` on the offsets (link or window), a
`Timeout` naming a step, `Fault` (SMMU: the chip reached outside the arena), `FirmwareGone`.
