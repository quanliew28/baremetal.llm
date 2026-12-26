# Wi-Fi: the link part

2026-12-25. `drivers/qca6390/src/pcie.rs` (+ `pcie/`, `sim/`), `platform/alioth/src/wifi.rs`, `kernel/src/wifi.rs`.
What has run on the phone: [`PHONE.md`](PHONE.md). Host tests use a made-up phone; it shows the driver's logic, not that the
registers are right.

## Use

Boot word `bmllm.wifi_step=0..3`, in the screen (TUI) mode's start, beside the camera's words. Each line is sent to the
computer before the next action.

| Step | Does |
| --- | --- |
| 0 | reads gpio 20, 21, 79, 80, 81 and PCIe0's GCC registers. Writes nothing. |
| 1 | supplies, link, ID; then stops |
| 2 | as 1, plus BAR 0, WLAON power control, prints the MHI registers; stops |
| 3 | as 2, plus SMMU context, BDF-to-SID table, MSI into the arena, bus master; waits 100 ms; stops |

For the other parts: `Link::start(bus)` (no DMA), `link.master(bus, msi_word_in_arena, say)`, `link.read/write(bus, offset)`
(chip offsets, window handled; all ones when the link is not up), `link.fault(bus)`, `link.msi()` (address, data 0x800),
`link.stop(bus)`. `Link` implements the start part's `LinkRegs`. MSI: all 32 vectors are enabled and unmasked, to one
arena word given to `master` (the start part needs 3); the 32 MiB arena covers its 16 MiB. `Link` is not stopped by dropping it. The platform's `Phone` and `Ram` are private; the glue part will
need them made public.

## Order

1. PERST (79) and WLAN_EN (20) driven low. Votes `smpa4` 1800, `smpa6` 950, `smpa5` 1900, `smpc8` 1350, `ldoa9` 1200,
   `ldoa5` 880 mV, `cx.lvl` NOM, 1 ms apart. Switching supplies get voltage and enable; LDOs also high-power mode.
   Nothing is voted off.
2. 100 ms. CLKREQ (80) to function 1, WAKE (81) input, both pull-up. WLAN_EN high, 16 mA. 10 ms.
3. GCC: power domain, two clock sources to the crystal, four branches, gating off, five votes, two resets.
4. PARF, 99 PHY writes, PIPE vote, PHY ready, 10 ms, PERST high, root port settings, LTSSM, link up.
5. Window 0 on the endpoint's configuration, ID `0x110117cb`; BAR 0 sized (1 MiB) and put at `0x60300000`.
6. WLAON power control: bits 0 and 2 cleared.
7. `confine`, SID table, MSI (32 vectors, unmasked), then bus mastering.

Stop: MSI and bus mastering off, PERST low, WLAN_EN low, **then** SMMU released and arena wiped, LTSSM off, PHY off,
GCC and pins 80, 81 put back. Pins 20 and 79 stay driven low. Supplies stay. PARF and root port registers are not put
back; the power domain is off again if it was before.

`quiesce()` (panic, stall, restart) writes pins 79 and 20 low, only if WLAN_EN was raised.

## Memory and confinement

32 MiB from the heap, 2 MiB aligned, below 4 GiB, never freed. Cache cleaned and invalidated around every access
(the arena is uncached in the kernel's map too: `mmu::make_uncached`). SMMU: one match register (stream 0x1c01,
the chip, exactly: this phone's hypervisor drops an entry that also covers the root port's 0x1c00, seen 2026-12-25) and one unused context, 2 MiB blocks, identity, the arena only. Refused if SCR0 lets unmatched streams pass,
if anyone matches the streams, or a write does not hold. PCIe0's window `0x60000000` is already device memory in
`mmu::init` (its default for the low 10 GiB); nothing was added there.

## Facts and where from

| Fact | From |
| --- | --- |
| Supply names, voltages; pins and pin settings; PHY writes; PHY status and power-down offsets; streams; address map | phone's device tree |
| Supply order, 100 ms, BAR address, WLAON `0x6`→`0x2`, window `0x4000003f`, 32 vectors and data 0x800, 5 GT/s x1 | `ANDROID-REFERENCE.md` |
| GCC offsets and bits, PARF/root port values and order, ATU use, BDF-to-SID hash and entry, cold MHI values | HakiOS `umi_pcie.c` (facts only) |
| BAR window scheme, chip version register 0x224 | `ath11k` `pci.c`, `pcic.c` |
| SMMU register setup | this repository's `lpass-dsp` and `camera` |

## Not verified, or doubtful

- Everything, on the phone.
- The PHY reference clock source: HakiOS runs it from the 19.2 MHz crystal; the device tree lists 100 MHz (its list
  seems shifted by one). Followed HakiOS. If the PHY or the link times out, try this first.
- No interconnect bandwidth vote (the device tree has `msm-bus` vectors). DMA may be slow or stall.
- The meaning of several root port and PARF values is not known to us; they are HakiOS's.
- An RPMh vote replaces the applications processor's own earlier vote for that supply. Whether the boot loader left a
  higher one on the shared supplies cannot be read.
- `SOC version` lines in step 2 are for the log only; `window 0x3c` at offset 0x224 is our guess from Android's window value.
- Whether PCIe0's streams and a context are free in the SMMU.
- The hardware may refuse 2 MiB blocks or the uncached mapping of a `dma-coherent` master: the other drivers here
  mapped 4 KiB pages.

## What the first run should print

Step 0: five `gpio` lines and eight `gcc` lines, `step done`. No value is predicted; a reset here means a pin or
register belongs to another processor.

Step 1: `link: PHY ready`, `link: up, speed 2 width 1`, `endpoint: ID 0x110117cb`, `stopping: ...`, `step done`.

Step 2, in addition: `MHIREGLEN 0x100`, `MHIVER 0xdeadbeef` or `0x1000000`, `CHDBOFF 0x300`, `ERDBOFF 0x700`,
`BHIOFF 0x100`, `BHIEOFF 0x224`, `BHI version 0x1...`, `BHI execution environment 0x0`, `wlaon: 0x6 then 0x2`.
The cold values are HakiOS's on a sister phone.

Step 3: `arena: 32 MiB`, `dma: confined...`, `MSI word is 0x0` (nothing was asked of the chip), `step done`, and no
`SMMU:` line. `step failed: Fault` means the chip reached outside the arena.

Wrong: `Supply(..)` (RPMh), `Timeout("PCIe0's power domain"|"a voted clock")` (GCC), `Timeout("the PHY")`,
`Timeout("the link")` (chip not powered or PERST), `ID 0xffffffff` (no chip answers), `NotConfined` with an `SMMU:` line.

## On the phone, 2026-12-25 (VERIFIED ON BARE-METAL DEVICE)

Step 0: all pins low, clocks off. Step 1: link up at speed 2, width 1, ID `0x110117cb`. Step 2: BAR 0, WLAON `0x6` then `0x2`,
MHIREGLEN `0x100`, MHIVER `0xdeadbeef`, BHIOFF `0x100`, BHIEOFF `0x224`, chip version `0x400a0200` (family 4, device 0xa, 2.0, as
Android reads it), BHI version 1, environment 0. The version is not readable at `0x1e00224` (all ones).
