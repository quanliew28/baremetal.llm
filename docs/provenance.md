# Third-party provenance

This repository is Apache-2.0. GPL sources may only be read as documentation;
no GPL code is copied. Each agent appends its own section.

## Agent B — TUI font and framebuffer drivers

### Spleen bitmap font 2.1.0 (included)

* Source: <https://github.com/fcambus/spleen>, release 2.1.0
  (`spleen-2.1.0.tar.gz`, files `spleen-8x16.bdf` and `spleen-16x32.bdf`).
* Copyright (c) 2018-2024, Frederic Cambus.
* Licence: BSD-2-Clause. The full notice is reproduced at
  `docs/licenses/SPLEEN-LICENSE.txt`; the generated data header in
  `crates/tui/src/render/font_data.rs` also carries the copyright and licence
  reference.
* Use: Phase 14 embeds a bounded Unicode subset of Spleen 8x16, 12x24 and
  16x32: Basic Latin, Latin-1 Supplement, common General Punctuation, Box
  Drawing U+2500..257F, Block Elements U+2580..259F and the project's own
  U+FFFD replacement glyph. `tools/gen-spleen-font.py` converts the BDF files
  to const Rust tables; existing Spleen glyph shapes are not modified.
  U+2010..=U+2015 dashes (absent from Spleen 2.1.0) and U+FFFD are
  project-authored shapes derived from Spleen's ASCII hyphen, U+2500 rule and
  `?` glyph. The generator script is our own code and is kept in `tools/`.

### Fusion Pixel Font 12px Mono 2026.11.10 (optional `cjk` feature only)

* Source: <https://github.com/TakWolf/fusion-pixel-font>, release 2026.11.10
  (`fusion-pixel-font-12px-monospaced-bdf-v2026.11.10.zip`, file
  `fusion-pixel-12px-monospaced-zh_hans.bdf`).
* Copyright (c) 2022, TakWolf (https://takwolf.com).
* Licence: SIL Open Font License 1.1. Full text at
  `docs/licenses/FUSION-PIXEL-OFL.txt`; the generated table header in
  `crates/tui/src/render/font_data_cjk.rs` carries the copyright and licence
  reference.
* Use: an optional bounded 12x12 subset (GB2312 level-1 hanzi 3755 + kana 176
  + KS X 1001 Hangul syllables 2350 = 6281 glyphs) converted by
  `tools/gen-cjk-font.py` into packed rows; each glyph is composed from its
  BDF BBX/bitmap into a 12x12 cell without altering its shapes. It is compiled
  only when the `tui` crate's non-default `cjk` cargo feature is enabled
  (measured +163,848 bytes to the embedded-model `aarch64-unknown-none` kernel
  image; default builds omit it).

### QEMU fw_cfg / ramfb documentation (read only, no code copied)

Read to implement the `Ramfb` driver in `drivers/framebuffer/src/lib.rs`:

* QEMU v9.2.0, commit `ae35f033b874c627d81d51070187fbf55f0bf1a7`.
* Files: `docs/specs/fw_cfg.rst` (MMIO register offsets, DMA descriptor
  layout, big-endian control fields and `FW_CFG_FILE_DIR` entry layout),
  `hw/display/ramfb.c` (`RAMFBCfg` 28-byte layout, `etc/ramfb` item, `XR24`
  fourcc and width/height limits), `hw/nvram/fw_cfg.c` and
  `include/hw/nvram/fw_cfg.h` (DMA control bits and completion semantics).
* Licence of those QEMU files: GPL-2.0-or-later (documentation only). No source
  code, comments or tables were copied; the driver was written independently
  from the documented register/struct formats.

### Linux simple-framebuffer DT binding (read only, no code copied)

* Linux v6.12, commit `adc218676eef25575469234709c2d87185ca223a`.
* File: `Documentation/devicetree/bindings/display/simple-framebuffer.yaml`
  (GPL-2.0). Read for the meaning of the device-tree `simple-framebuffer`
  region passed to `SimpleFb`; no code copied.

# Provenance

This file records third-party sources read or reused by baremetal.llm, with exact pins.
No third-party source code has been copied into the repository by Agent A (Phase 0 hardware research);
all project sources below were read as documentation/reference only. Device dumps in `docs/hardware/raw/`
were produced read-only from the project's own phone with serial/cpuid/oled_wp/IMEI/MAC identifiers removed.

## Agent A (hardware research, Phase 0) — pinned external references

Retrieval date for all pins: 2026-12-15 (UTC). Commit hashes were obtained with `git ls-remote` / GitHub API;
shallow clones and raw-file fetches were done in a git-ignored scratch area.

### Core project repositories

| Key | Reference | Pinned commit / tag | Licence (as published) | What was used |
|---|---|---|---|---|
| `OUNPU` | https://github.com/quanliew28/OpenUnifiedNPU | commit `5c1e160fecbb0694623e5a2787947f30dd24790b` (HEAD) | Apache-2.0 | `README.md`, `docs/hardware/poco-f3.md` — cross-check of this phone's Android 17/PixelOS build identity, FastRPC/cDSP/HVX/HTA/HMX findings, NPU/FastRPC device nodes, GPU/Turnip results. Documentation only. |
| `PMOS` | https://github.com/nasaarmas/pmaports-alioth | commit `fef537b30e81c05cd226ca6b13ca3c888c361240` (HEAD) | no repo-level licence file returned by API; device package references postmarketOS conventions | `README.md`, `device-xiaomi-alioth/deviceinfo`, `linux-postmarketos-qcom-sm8250-alioth/0001-Added-POCO-F3-dts-panel-and-touchscreen-drivers.patch`, `Notes/dts/alioth_lineageos.dts` — UART pins, confirmed boot-image offsets (`deviceinfo_flash_offset_*`, page size 4096), empty-controller/EFI_ZBOOT notes, vendor DTS touch/panel/regulator facts, `panel-samsung-ams667xx01.c` and `ft8756.c` protocol reference (GPL-2.0-only; read only, not copied). |
| `STEAMOS` | https://github.com/xmkxabc/steamosforalioth | commit `febf41c9c6fccad3f348bd224c47aad93f324709` (HEAD, 2026-10-25; upstream work credited to ShouChenICU) | GPL-2.0 (README/Licences section) | `README.md`, `docs/alioth.md`, `docs/alioth-hardware.md`, `docs/alioth-journal.md`, `docs/logs/2026-10-23-first-boot-dmesg.log`, `docs/logs/2026-10-23-android-device-enumeration.txt`, `external-and-mods/kernel-sm8250/dts/sm8250-xiaomi-alioth.dts`, `external-and-mods/kernel-sm8250/patches/0018-input-add-focaltech-ft8756.patch`, `external-and-mods/kernel-common/mkbootimg-v0.py`, `flash-alioth.sh` — alioth mainline boot log (EL1, PSCIv1.1, GICv3, 19.2 MHz timer, reserved memory, simpledrm at `0x9c000000`), `fastboot boot` v0 failure observation, flash-path boot image geometry, simple-framebuffer DTS, ramoops non-persistence finding, touch/power/hardware facts. GPL source only read as documentation. |
| `MUQCOM` | https://github.com/vueDev-k/Mu-Qcom | commit `da65a559b38756bb7fac8be07b399634a27ff0be` (HEAD) | BSD-2-Clause (GitHub API) | `ImageResources/DTBs/alioth.{dtb,dts}`, `BootShim/` presence — Project Mu UEFI port reference for alioth. Not copied. |
| `LINUX` | https://github.com/torvalds/linux | commit `741be8d29b7ed4f9410ff8e70589e93b816f150a` (HEAD on 2026-12-15; latest tag `v7.3` = `c03c1a14507dfaf8b856c2608f9ac216021fc222`) | GPL-2.0 (docs under GPL-2.0/BSD-2-Clause as marked) | `Documentation/arch/arm64/booting.rst` (ARM64 Image header, x0 DTB, EL/caches/timer entry contract), `drivers/watchdog/qcom-wdt.c` and `Documentation/devicetree/bindings/watchdog/qcom-wdt.yaml` (APSS WDT probe/ping behavior, KPSS offsets), `arch/arm64/boot/dts/qcom/sm8250.dtsi` (mainline watchdog/GIC/timer nodes). Checked at this commit: `arch/arm64/boot/dts/qcom/sm8250-xiaomi-alioth.dts` and `.dtsi` are **not present** (404). |
| `FASTRPC` | https://github.com/qualcomm/fastrpc | commit `cee3789f0dad7238908acf3c6fded7d17a71ba6a` (HEAD) | Qualcomm licence in `LICENSE.txt` (BSD-style; see file) | `README.md`, repository layout (`public_headers/`, `inc/`, `src/`, `idl/`) — FastRPC architecture reference. Not copied. |
| `MESA` | https://gitlab.freedesktop.org/mesa/mesa | tag `mesa-26.3.2` → peeled commit `959338a325b2ef29977b68cd67fd34df39a97093` (annotated tag object `836d3e166a4ca671463fb12fd4d1370e68032863`) | MIT-style Mesa licence | Pinned reference for Adreno 650 freedreno/Turnip/freedreno display stack cited by external alioth ports. No files copied. |
| `LLAMACPP` | https://github.com/ggml-org/llama.cpp | tag `b13305` → commit `0dd4d22689a7583fc6ffed2e2259b4179c8152b3` | MIT | Pinned reference for GGUF/quantisation compatibility research context; not read in Phase 0 beyond pinning. |
| `LLAMA2C` | https://github.com/karpathy/llama2.c | commit `350e04fe35433e6d2941dce5a1f53308f87058eb` (HEAD) | MIT | Pinned reference for minimal inference-engine design context; not copied. |

### alioth mainline / UEFI / alternative-OS projects

| Key | Reference | Pinned commit / tag | Licence | What was used |
|---|---|---|---|---|
| `HAKIOS` | https://github.com/xiongnemo/hakios-alioth (branch `alioth`) | commit `678f84d1989ef118074871bfd1cd88cfdfe26ad2` (HEAD, 2026-12-14) | mixed; `LICENSE`/`NOTICE` state XNU patch under APSL-2.0, project files per directory, BSD-2-Clause-Patent for UEFI-derived pieces, vendor firmware not redistributable | `README.md`, `docs/alioth/status.md`, `docs/alioth/boot-args.md`, `devices/redmi-k40/README.md`, `devices/redmi-k40/boot.args`, `devices/redmi-k40/tools/mkimage.py`, `devices/redmi-k40/loader/loader.c`, `devices/redmi-k40/overlays/xnu/files/...` (alioth DSI/GPU/touch code read as behavior reference), `devices/redmi-k40/kit/*` — `fastboot boot` v1/2048 geometry, RAM-only recovery, GOP framebuffer 1080x2400@0x9C000000, SMC Haven virtual watchdog IDs/arming, qualcomm hypervisor EL2 behavior, touch/panel identity and replacement-panel quirks. GitHub issues #3 (2026-12-01) and #4 (2026-12-04) for aftermarket panel touch firmware behavior (community reports, not commits). No code copied. |
| `UNIXNU-DEV` | https://github.com/FFT-infra/UniXNU-alioth | commit `8540a2638aeb768567cc25f478572b7225be0a7d` (HEAD, 2026-11-20) | no top-level licence file in repository listing; project docs/source consulted as reference only | `README.md`, `porting.toml`, `board.toml`, `dts/alioth.dts`, `docs/boot-arguments.md`, `docs/evidence/2026-10-31-userspace-stall.md`, `docs/evidence/2026-11-01-gpu-presentation-fix76-78.md`, `kits/alioth-touch/*` (FocalTech FTS5652/0x5652 protocol, GPIOs, registers, polling), `scripts/check-alioth.py` references — framebuffer address/stride (0x9c000000, 0x10e0), GOP/DPU source, `fastboot boot` usage, watchdog not-armed statement, touch details. GPL/vendor-compatible source only read, not copied. |
| `UNIXNU` | https://github.com/FFT-infra/UniXNU | commit `279ed14ec316d3a62c869e08f3932c08f7372b1d` (HEAD) | no top-level licence file consulted; reference only | `scripts/unixnu/bootimg.py`, `scripts/unixnu/boot_template.py` (Android boot image builder, ARM64 header check, gzip + appended DTB, verified-derived geometry). Not copied. |
| `UEFI-ALIOTH` | https://github.com/FFT-infra/uefi-alioth | commit `caa7509987ca521843112463ec89ad76c47b582e` (HEAD) | Project Silicium / Project Mu BSD-2-Clause-Patent (per HakiOS NOTICE) | `README.md`, `Platforms/Xiaomi/aliothPkg/Library/MemoryMapLib/MemoryMapLib.c` ("Display Reserved" 0x9C000000 len 0x02400000, HYP 0x80000000 len 0x600000, UEFI FD 0x9FC00000), `Resources/Configs/alioth.toml` (boot_image header_version 1, base 0x10000000, kernel_offset 0x8000, ramdisk_offset 0x16000000, tags_offset 0x100, pagesize 2048), `BootShim/BootShim.S` (ARM64 Image header requirement). Not copied. |
| `EDK2MSM` | https://github.com/edk2-porting/edk2-msm | commit `e1952621f419f8db60ed28271264e1b5184c571d` (HEAD) | BSD-2-Clause-Patent (Project Renegade edk2-msm) | `Platform/Qualcomm/sm8250/sm8250.fdf` existence/HTTP 200 checked at this commit (SM8250 UEFI platform reference). Not copied. |
| `SM8250ML` | https://github.com/sm8250-mainline/linux | commit `4fa4fe25ab35ea69b63006418217e38835fa379d` (branch `sm8250/v6.2`, HEAD; other branches up to `sm8250/v6.4` `9240620c50f7464c03311d1505772e6a38e9d748`) | GPL-2.0 | Mainline SM8250 device-tree baseline reference; branch `sm8250/v6.2` does **not** contain an alioth DTS (alioth DTS lives in pmaports/SteamOS/LineageOS/HakiOS/UniXNU ports). Not copied. |
| `LINEAGE` | https://github.com/LineageOS/android_kernel_xiaomi_sm8250 (branch `lineage-24.0`) | commit `e581642becc45d61f36136f36db9f9b19c74b434` (HEAD) | GPL-2.0 | `arch/arm64/boot/dts/vendor/qcom/alioth-sm8250.dtsi`, `alioth-sm8250-overlay.dts`, `xiaomi-sm8250-common.dtsi`, `dsi-panel-k11a-38-08-0a-dsc-cmd.dtsi`, `arch/arm64/boot/dts/vendor/bindings/arm/msm/msm_watchdog.txt`, `drivers/soc/qcom/watchdog_v2.c`, `drivers/watchdog/qcom-wdt.c`, `drivers/power/reset/msm-poweroff.c`, `arch/arm64/configs/vendor/xiaomi/{alioth,sm8250-common}.config` — vendor touch/panel/watchdog/pstore configuration reference. GPL source only read as documentation; no code copied. |
| `LINUXNEXT` | https://git.kernel.org/pub/scm/linux/kernel/git/next/linux-next.git | commit `18bc3012f24ca15c0650f707cbaf55e49d3d64f8` (HEAD on 2026-12-15) | GPL-2.0 | Checked for an upstream alioth DTS (`arch/arm64/boot/dts/qcom/sm8250-xiaomi-alioth.dts`/`.dtsi`): both HTTP 404 at this commit. No upstream alioth DTS found. |
| `WIKI` | https://wiki.postmarketos.org/wiki/Xiaomi_POCO_F3_(xiaomi-alioth) (now redirects to Nura Wiki) | MediaWiki revision `oldid=112835` (last edited 2026-12-12), retrieved 2026-12-15 | CC BY-SA 4.0 (site footer) | Hardware inventory/status table for alioth: AMOLED 1080x2400 120 Hz, UFS 3.1, `samsung,ams667xx01`, `focaltech,ft3658` touch, `qcom,adreno-650`, `qcom,sm8250-qmp-ufs-phy`, qca6391/ath11k, UART pin location, installation notes. |
| `LINARO` | https://www.linaro.org/blog/initial-u-boot-release-for-qualcomm-platforms/ (Casey Connolly, 2024-08-21), retrieved 2026-12-15 | web article (no commit) | Linaro blog content | Qualcomm boot flow: SBL1 loads TrustZone, hypervisor from `hyp`, EDK2/ABL; hypervisor runs at EL2 and Linux is primary VM at EL1; replacing `hyp` allows booting Linux at EL2 with KVM. Used for EL2 ownership/EL1 entry explanation. |

### Device-derived data (this repo)

* `docs/hardware/raw/*` — sanitized read-only dumps from the connected POCO F3 (`adb` serial omitted, Magisk root,
  Android 17 custom build `CP2A.260605.016`), collected 2026-12-15. Includes `/proc/iomem`, `/proc/cpuinfo`,
  `/proc/interrupts`, `/proc/bus/input/devices`, `/dev/block/by-name`, sysfs display/touch/watchdog/ramoops/cpufreq/
  battery/thermal excerpts, boot_a/vendor_boot_a header parse, and key nodes extracted from `/sys/firmware/fdt`.
  `androidboot.serialno`, `androidboot.cpuid`, `androidboot.oled_wp` values are redacted; no IMEI/MAC/account data
  was collected or committed.

# Provenance and third-party notices

## Agent D — Shared inference core

Pinned reference: **ggml-org/llama.cpp** commit
`5f5aa6d05823365c1a1334eec8da508204b94742` (MIT licence), cloned only into
the git-ignored `tools/models/.cache/llama.cpp` and used as a build-time
conversion/parity oracle. No llama.cpp source is copied into the Apache-2.0
crates; the following files were read as documentation for algorithm/format
semantics:

* `src/llama-vocab.cpp` — `llm_tokenizer_spm_session`, `tokenize` /
  `tokenizer_st_partition`, token piece conversion (`llm_tokenizer_spm`,
  `token_to_piece`, `byte_to_token`). Reimplemented in Rust in
  `crates/tokenizer/src/lib.rs`.
* `src/llama-vocab.cpp` and `src/llama-arch.cpp` — GGUF tokenizer/architecture
  key names and defaults.
* `ggml/src/ggml-cpu/ops.cpp` — `ggml_rope_cache_init` and `rotate_pairs`
  (`GGML_ROPE_TYPE_NORMAL`) for adjacent-pair RoPE frequencies/signs.
* `ggml/src/ggml-quants.c` — `quantize_row_q8_0_ref`, Q4_0/Q8_0 block layouts
  (the repo already depends on `compute`/`backend-scalar` defining these).
* `examples/simple/simple.cpp` / `include/llama.h` — API usage pattern for
  the original test helper `tools/models/ref_dump.cpp` (written for this repo,
  linked against the pinned llama.cpp build at test time; llama.cpp MIT).

TinyStories weights: source GGUFs from Hugging Face `ggml-org/tiny-llamas`
revision `99dd1a73db5a37100bd4ae633f4cfce6560e1567` (conversion of
`karpathy/tinyllamas`, MIT). TinyLlama-1.1B-Chat-v1.0 (HF revision
`fe8a4ea1ffedaf415f4da2f062534de366a451e6`, Apache-2.0) and SmolLM2-135M (HF
revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`, Apache-2.0; and its
Instruct variant, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`) and
Qwen3.5-0.8B (HF `Qwen/Qwen3.5-0.8B` revision
`2fc06364715b967f1860aea9cf38778875588b17`, Apache-2.0) are converted
from the official safetensors by the pinned llama.cpp
`convert_hf_to_gguf.py`; the GPT-2 BPE tokenizer rules and byte-to-unicode
mapping were reimplemented in Rust from `src/unicode.cpp` and
`src/llama-vocab.cpp` at the pinned commit (no code copied). All downloads are
SHA-256 verified by `tools/models/fetch.sh`, live in git-ignored paths, and
are not redistributed here. See `models/README.md` for pinned URLs, hashes
and the licence note on `ggml-org/tiny-llamas` (no separate LICENSE file
observed; upstream MIT).

## Agent A — kernel, `platform/qemu-virt`, `platform/alioth`

No third-party code was copied into any Agent A path. The boot header layout,
exception-vector layout, page-table descriptor encoding, GICv3
distributor/redistributor/CPU-interface register offsets, PL011 register
offsets, PSCI/SMCCC function IDs and generic-timer register names were written
from the public Arm architecture specifications (Arm Architecture Reference
Manual for A-profile; GICv3/GICv4 architecture specification; PSCI/SMCCC
specifications) and QEMU `virt` behaviour observed locally. No Linux/mainline
source files were copied or vendored; `docs/kernel.md` records the QEMU
version and the verification commands actually run.

### Follow-up round (inference/TUI/bench/alioth tooling)

* **AOSP `mkbootimg.py`** — `platform/system/tools/mkbootimg` commit
  `34bc8bfb493401f7aadbd3b434f9fbfa521e9301`, Apache-2.0. Fetched by
  `tools/alioth-bootimg.sh` into git-ignored `target/alioth/cache/` and
  verified by SHA-256; not copied into the repository. Used unmodified as
  the boot-image packing tool.
* **QEMU v11.1.0** (tag object `2c6a474b8ad0ae6a368a025d720c8aec7e499107`,
  commit `84f07211cc5b4fc6a371559bf8a5de4fb068e648`), GPL-2.0-or-later,
  read as documentation only for QMP input-send-event and virtio-mmio
  behaviour: `ui/input.c`, `hw/input/virtio-input.c`,
  `hw/input/virtio-input-hid.c`, `hw/virtio/virtio-mmio.c`,
  `include/hw/virtio/virtio-mmio.h`,
  `include/standard-headers/linux/virtio_mmio.h` (modern v2 queue register
  offsets 0x080/0x090/0x0a0). No QEMU code or comments were copied.
* **Linux mainline** commit
  `741be8d29b7ed4f9410ff8e70589e93b816f150a` (fetched 2026-12-15),
  GPL-2.0, read as documentation only for the `persistent_ram_buffer` header
  layout and console-zone signature in `fs/pstore/ram_core.c` and
  `fs/pstore/ram.c`; the alioth ramoops writer is original code implementing
  that documented 12-byte header (`DBGC`). No Linux code copied.
* **Agent C input stack** (`input-drivers`, `crates/tui/src/input`,
  `drivers/sm8250` TSENS/EPSS, `benchmark::thermal_gate`) is integrated by
  merging integration and used through its public APIs; Agent A did not copy
  its code; the kernel links the crates directly (Agent C's fixed
  `input-drivers::VirtioInput` and shared `touch-transform` crate).

## Agent C — input stack, virtio-input, FT3658U, GENI SPI/TLMM

No third-party code is vendored or copied into `crates/tui/src/input/`,
`drivers/input/` or `drivers/sm8250/`. The following sources were read as
documentation for register layouts and protocol formats; each is GPL-2.0 unless
noted, and the implementations are independent rewrites of the documented
interface.

### Linux v6.12 (register/interface documentation only)

* Commit `adc218676eef25575469234709c2d87185ca223a`.
* `include/linux/soc/qcom/geni-se.h`, `drivers/soc/qcom/qcom-geni-se.c`,
  `drivers/spi/spi-geni-qcom.c`: GENI SE register offsets, `M_CMD` opcodes,
  clock-divider/oversampling rules, packing algorithm, FIFO watermark/status
  fields and SPI mode-0 setup order used by `drivers/sm8250/src/geni_spi.rs`.
* `drivers/pinctrl/qcom/pinctrl-msm.c`, `pinctrl-msm.h`,
  `pinctrl-sm8250.c`: TLMM per-GPIO register stride/fields and SM8250 pin
  function table used by `drivers/sm8250/src/tlmm.rs`.
* Licence: GPL-2.0. No source text, comments or tables were copied.

### Xiaomi `alioth-r-oss` kernel (touch documentation only)

* Repository `MiCode/Xiaomi_Kernel_OpenSource`, branch `alioth-r-oss`, commit
  `2fdca387269615872d4ff798e8da7d33345c1338`.
* Files read: `drivers/input/touchscreen/focaltech_spi/{focaltech_config.h,
  focaltech_common.h,focaltech_core.c,focaltech_core.h,focaltech_spi.c,
  focaltech_flash.c,Makefile}`, `focaltech_flash/focaltech_upgrade_ft3658u.c`,
  `arch/arm64/configs/vendor/alioth_user_defconfig`.
* Used for: FT3658U chip type/id pair, FTS SPI frame and CRC, report layout,
  reset/chip-id timing, optional firmware-upgrade behaviour.
* Licence: GPL-2.0. No code copied; `drivers/input/src/ft3658u.rs` is an
  independent implementation. The vendor firmware blob (if ever needed) is
  proprietary and is not included.

### Vendor device tree (device data, read-only adb)

* `/sys/firmware/fdt` captured read-only from the project phone and decoded
  with `dtc`.
* Used for: GENI SE4/wrapper addresses, SPI mode/frequency/CS, reset GPIO 33,
  IRQ GPIO 39, PM8150A L1/L10 supplies, controller display coordinates.
* Evidence copies: `docs/hardware/raw/dt-key-facts.txt` (Phase 0).

### VIRTIO specification / QEMU (wire format documentation only)

* Virtual I/O Device (VIRTIO) Version 1.2, sections 4.2 (virtio-mmio) and 5.8
  (input device).
* QEMU v9.2.0 commit `ae35f033b874c627d81d51070187fbf55f0bf1a7`,
  `hw/virtio/virtio-mmio.c`, `hw/input/virtio-input*.c` (GPL-2.0, read as
  documentation). No QEMU code copied.
## Agent G — `backend-aarch64` and OpenUnifiedNPU audit

### OpenUnifiedNPU (read only, no code copied)

* Source: <https://github.com/quanliew28/OpenUnifiedNPU>, shallow clone at
  commit `5c1e160fecbb0694623e5a2787947f30dd24790b` (2026-12-15,
  `Merge P17 HMX Stage 1: opt-in unified HMX experiment, negative result`).
* Licence: Apache License 2.0 (`LICENSE`); `NOTICE` carries
  `OpenUnifiedNPU Copyright 2026 The OpenUnifiedNPU contributors` and lists
  interoperability references only (qualcomm/fastrpc headers BSD-3-Clause,
  Android NDK interfaces Apache-2.0, LLVM/clang headers Apache-2.0 WITH
  LLVM-exception; Mesa/glslang built locally, not vendored; device vendor
  libraries not distributed). Workspace crates `ash` (MIT OR Apache-2.0) and
  `libloading` (ISC) are not vendored.
* Files consulted for [`docs/ounpu-audit.md`](ounpu-audit.md):
  `README.md`, `docs/architecture.md`, `Cargo.toml`,
  `crates/ounpu-core/src/lib.rs`, `crates/ounpu-ops/src/{activation,attention,norm,quant,rope,softmax}.rs`,
  `backends/cpu/src/{lib,kernels,fast,q8,gemm,pool,affinity,f16_reference,split_k}.rs`,
  `crates/openunifiednpu/src/kv_cache.rs`, `crates/ounpu-whisper/src/fastmath.rs`,
  and `docs/research/ggml-llm-feasibility.md` (which cites llama.cpp commit
  `305f2a129372a0cdaccfb932b28c28e0b84d3376`, MIT, for GGML layouts).
* Use: architecture/kernel audit and comparison only. **No source code,
  comments, tables or data were copied or vendored**; the OpenUnifiedNPU
  audit is referenced in `docs/ounpu-audit.md` and `docs/kernels.md`, and the
  crate `backends/aarch64` was written independently against this repository's
  frozen `compute::Backend` and GGML block layouts (defined by
  `crates/compute` and `backends/scalar`). No third-party notice needs to be
  carried into the built artifacts; `backends/ounpu` was not created because
  no freestanding reusable crate exists upstream at the pin.

### Standard AArch64 instruction references

* GNU Arm Architecture Reference Manual / ACLE names for NEON, `SDOT`,
  `FCVTL`, `FCVTAS`; Rust `core::arch::aarch64` intrinsics and
  `core::arch::asm!` provide the instruction encodings. No third-party source
  code is included.

### Agent G Phase 10 — TinyLlama-1.1B benchmark weights (not committed)

Downloaded/derived only into git-ignored paths for HostDevelopment
performance benchmarking; no weights or model files are committed.

* Source repository: <https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF>
  at pinned commit `52e7645ba7c309695bec7ac98f4f005b139cf465`.
  Hugging Face model metadata reports `license: apache-2.0` (upstream
  TinyLlama-1.1B-Chat-v1.0 is Apache-2.0 by TinyLlama).
* Downloaded `tinyllama-1.1b-chat-v1.0.Q8_0.gguf` (saved as
  `models/tinyllama-q8_0.gguf`, SHA-256
  `a4c9bb1dbaa372f6381a035fa5c02ef087aaa1ff1f843a56a22328114f03fc59`).
* Upstream `Q4_0` (`tinyllama-1.1b-chat-v1.0.Q4_0.gguf`, SHA-256
  `da3087fb14aede55fde6eb81a0e55e886810e43509ec82ecdc7aa5d62a03b556`) was
  downloaded but contains `output.weight` as ggml_type 14 (`Q6_K`), which
  this engine's frozen `GgmlType` does not support. A pure Q4_0 copy
  (`models/tinyllama-q4_0-pure.gguf`, SHA-256
  `03eff53094a1ce4742a45045b9c028c4e370d334517279e05c7b01c0a9c7fe1d`) was
  therefore generated locally with the already-pinned llama.cpp
  `llama-quantize --pure --allow-requantize ... Q4_0` (pinned commit
  `5f5aa6d05823365c1a1334eec8da508204b94742`, MIT, see
  `tools/models/fetch.sh`/`models/README.md`). The derived file is used only
  for benchmark timings, not parity vectors.
* No model bytes are tracked by git (`models/*` except `README.md` is
  ignored).
## Agent F — benchmark instrumentation and comparison tooling

- **SHA-256** (`crates/benchmark/src/sha256.rs`): independently written
  `no_std` implementation of the public FIPS 180-4 standard (constants from
  the standard; test vectors from FIPS 180-4). No source code was copied from
  any third-party implementation.
- **Statistics / t-table** (`crates/benchmark/src/stats.rs`): own code; the
  two-sided 95% Student-t critical values for `df = 1..=120` (rounded to 4
  decimal places) and the normal `1.96` approximation above 120 are standard
  tabulated mathematical values.
- **SVG charts** (`tools/benchcmp/src/svg.rs`): hand-rolled writer emitting
  SVG 1.1 primitives; no chart library or copied SVG code.
- **Prompt corpus** (`benchmarks/prompts/benchmark_corpus.txt`): original
  text written for this repository (no third-party licence).
- **`serde_json`** (used only by host-only `tools/benchcmp`): crates.io
  `serde_json` v1.0.157 with its transitive dependencies (`serde_core`,
  `itoa`, `memchr`, `zmij`, ...), dual licensed MIT / Apache-2.0, obtained
  unmodified via Cargo and pinned in `Cargo.lock`. Not linked into any
  `no_std`, kernel, Android JNI or bare-metal build.
- **TinyStories** model files are only used locally for hosted verification
  (see `models/README.md`); no weights are committed.

## Agent E — Android edition dependencies

No third-party source code was copied into the repository by Agent E. The
Android project uses unmodified third-party build tools and libraries fetched
from their normal Maven/Cargo/Gradle distributions, all under compatible
licences:

* **`jni` crate 0.21.1** (with `jni-sys`, `cesu8`, `combine`, `thiserror`,
  `log`, etc. pinned in `platform/android/Cargo.lock`), crates.io, dual
  MIT / Apache-2.0. Used only by `platform/android` for the JNI boundary.
* **Gradle wrapper 8.14.3** (`apps/android/gradlew`,
  `gradlew.bat`, `gradle/wrapper/gradle-wrapper.jar` generated by Gradle
  8.14.3), Apache-2.0. The wrapper JAR and scripts are the unmodified
  generated files; the distribution is downloaded by the wrapper.
* **Android Gradle Plugin 8.13.2**, **Kotlin 2.2.21** (Android + Compose
  compiler plugins), Apache-2.0.
* **AndroidX Jetpack Compose BOM 2025.10.01** (`compose.ui`,
  `compose.foundation`, `compose.material3` 1.4.0), `activity-compose`
  1.11.0, `lifecycle-viewmodel-compose`/`lifecycle-runtime-compose` 2.9.4,
  `core-ktx` 1.15.0 — Apache-2.0. These AARs merge the signature-level
  `org.baremetal.llm.DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION` into
  the manifest; no INTERNET or storage permission is requested.
* **kotlinx-coroutines-android 1.10.2**, Apache-2.0.
* Android SDK platform 36 / build-tools 36.0.0 / NDK 28.2.13676358 are used
  only as build toolchains (not redistributed). The native cdylib dynamically
  links only Android system libraries (libc, libm, libdl, liblog).
* TinyStories GGUF weights used for local emulator verification are described
  in `models/README.md`; no weights are committed.
* The Android APK bundles `assets/LICENSE` (project Apache-2.0),
  `assets/NOTICE`, `assets/THIRD_PARTY_NOTICES.txt` (jni MIT notice;
  AndroidX/Kotlin/kotlinx-coroutines Apache-2.0 note; Spleen BSD-2 note for
  the TUI which the Android UI does not use), `assets/SPLEEN-LICENSE.txt` and
  `assets/model-licenses.json` (SHA-256 → licence map for the eight
  TinyStories test GGUFs, MIT via ggml-org/tiny-llamas/karpathy/tinyllamas;
  unknown models are shown as N/A). The in-app About/licences entry and the
  model-licence dialog display these text assets; model weights are not
  packaged in the APK.

## Agent C — Phase 12 thermal/EPSS (documentation only)

* Linux v6.12 commit `adc218676eef25575469234709c2d87185ca223a`,
  GPL-2.0, read as documentation and not copied:
  `drivers/thermal/qcom/tsens-v2.c`, `drivers/thermal/qcom/tsens.c`,
  `drivers/thermal/qcom/tsens.h`,
  `Documentation/devicetree/bindings/thermal/qcom-tsens.yaml`,
  `drivers/cpufreq/qcom-cpufreq-hw.c` and `arch/arm64/boot/dts/qcom/
  sm8250.dtsi` (TSENS/EPSS register fields, LUT decoding, sensor-id/zone
  mapping, trip temperatures). The LUT row decoder in
  `drivers/sm8250/src/epss.rs` was rewritten on 2026-12-22 around the
  project's own `DOMAIN_STATE` decoder; it previously followed
  `qcom_cpufreq_hw_read_lut()`. The rewrite is not a clean-room one: its
  author had seen the earlier version.
* Vendor alioth DTB captured read-only from the device earlier in the project
  (TSENS windows and vendor 75 °C/110 °C thermal trips); Phase 0 summaries in
  `docs/hardware/raw/`. No third-party code was copied.

## Phase 15 alioth (Agent A)

* Alioth stage 1/2 and boot-image work used only in-tree crates and the
  project's own Phase 0 audit/device facts (`docs/hardware/boot-path.md`,
  `docs/hardware/device-inventory.md`, `docs/kernel.md`,
  `docs/deployment.md`). No Linux kernel code was copied; the FDT binding
  rules (4/8-byte cells inherited per node, `/reserved-memory` children,
  GICv3 timer PPI ordering) and the AArch64 boot/MMU/barrier sequences were
  implemented from the architectural/DT specification knowledge already
  recorded in the project, and the `persistent_ram` DBGC header layout remains
  documented in `platform/alioth/src/ramoops.rs` as before.
* Sanitized alioth DTB/DTS came from the read-only Phase 0 capture in the main
  checkout and was used only from the git-ignored `target/alioth/`, never
  committed.

## Phase 16 USB-ACM (DWC3 device-mode CDC-ACM, unverified on hardware)

No third-party code was copied into `crates/usb-acm` or
`platform/alioth/src/usb/`. Register offsets, event/TRB layouts, endpoint
command encodings and CDC-ACM descriptor/class-request formats were written
from the public specifications and from the following sources read as
documentation only:

* **Synopsys DesignWare Core USB3 (DWC3) databook** register/TRB/event
  formats as documented in the public Linux and U-Boot headers; no Synopsys
  source code is involved (the databook itself is not redistributed).
* **Linux v6.12**, commit `adc218676eef25575469234709c2d87185ca223a`
  (GPL-2.0, read only, not copied): `drivers/usb/dwc3/core.h` (register
  offsets, GCTL/DCFG/DCTL/DSTS/DEVTEN/DEPCMD bits, TRB fields, event union),
  `drivers/usb/dwc3/gadget.h` (DEPCFG/DEPXFERCFG field encoding),
  `drivers/usb/dwc3/gadget.c` (event decoding, DEPSTARTCFG/DEPCFG/DEPXFERCFG/
  STARTTRANSFER/ENDTRANSFER flow, bus-reset/connect-done handling),
  `drivers/usb/dwc3/core.c` (core soft reset, PHY setup, event buffer setup),
  `drivers/usb/dwc3/ep0.c` (EP0 setup/data/status TRB flow, SET_ADDRESS,
  SET_CONFIGURATION). The driver in this repository is an independent rewrite
  with its own structure; no Linux code, comments or tables were copied.
* **U-Boot v2024.10** (`drivers/usb/dwc3/core.h` and `gadget.c`, GPL-2.0,
  fetched read-only 2026-12-16 as a cross-check of event word decoding and
  endpoint event constants). No code copied.
* **HakiOS alioth** (`xiongnemo/hakios-alioth`), commit
  `678f84d1989ef118074871bfd1cd88cfdfe26ad2`: `devices/redmi-k40/loader/loader.c`
  (alioth DWC3 base `0xa600000`, register dump/own-link diagnostics),
  `devices/redmi-k40/overlays/xnu/files/bsd/dev/hakios.dwc3.{c,h}` and
  `hakios.dwc3regs.h` (MIT-licensed per its SPDX header, itself derived from
  Asahi Linux m1n1 v1.4.17 `usb_dwc3.c` via FFT-infra/QcomXnuUsbDebug; read as
  a bare-metal reference for polled DWC3 operation, event ring handling,
  endpoint numbering, CDC-ACM descriptor set and host-tested quirks such as
  keeping an armed EP0 SETUP across bus reset and re-initializing data
  endpoints at SET_CONFIGURATION). No HakiOS/m1n1 code or comments were
  copied; our `crates/usb-acm` core and `platform/alioth/src/usb/` layer are
  original code.
* **USB 2.0 specification** (control transfer stages, standard requests,
  descriptors, endpoint types) and **USB Class Definitions for
  Communications Devices (CDC) 1.2** plus the **USB Interface Association
  Descriptor ECN** (CDC-ACM functional descriptors, `SET_LINE_CODING`
  `0x20`, `GET_LINE_CODING` `0x21`, `SET_CONTROL_LINE_STATE` `0x22`,
  `SEND_BREAK` `0x23`, IAD/device class `0xEF/0x02/0x01` combination).
  Protocol specifications, no code copied.
* **pid.codes** (`https://pid.codes`) for the open test VID `0x1209`; the PID
  `0x0001` and strings are test values only and are documented as such, not
  as a production USB ID assignment.
* Device facts (wrapper/core/PHY addresses, `maximum-speed = "high-speed"`,
  no `dma-coherent`, Android UDC state) came from the git-ignored live DT
  `target/alioth/alioth-sanitized.dts` and the Phase 0 audit
  (`docs/hardware/alioth-capability-matrix.md`, `docs/hardware/boot-path.md`);
  the sanitized DTS is never committed.

- **Qualcomm QSCRATCH VBUS override (Phase 16, `platform/alioth/src/usb/dwc3.rs`)**:
  register facts only — QSCRATCH at DWC3 base + `0xf8800`, `HS_PHY_CTRL`
  (`+0x10`) bits `UTMI_OTG_VBUS_VALID` (20) / `SW_SESSVLD_SEL` (28),
  `SS_PHY_CTRL` (`+0x30`) bit `LANE0_PWR_PRESENT` (24) — as named in the
  mainline Linux `drivers/usb/dwc3/dwc3-qcom.c` (GPL-2.0, read for
  register facts; no code copied). Motivated by the first hardware test:
  the controller initialised but produced no events and the host saw no
  device.
- **SM8250 apps SMMU / USB SID (Phase 16 triage)**: apps SMMU at `0x15000000`
  and USB stream ID `0x0` as stated in the mainline `sm8250.dtsi`; SMMUv2
  register offsets (sCR0, IDR0, sGFSR, SMRn, S2CRn) from the Arm SMMU
  architecture specification. Facts only, no code copied.

### PC 8x8 bitmap font (public domain, included)

* Source: <https://github.com/dhepper/font8x8> `font8x8_basic.h` by Daniel
  Hepper, **Public Domain**, itself based on Marcel Sondaar's `font8_8.asm`
  with the IBM PC VGA 8x8 glyphs (stated public domain).
* Use: printable ASCII U+0020..007E only, converted by
  `tools/gen-pc8x8-font.py` into `crates/tui/src/render/font_data_pc8x8.rs`
  (bit order reversed to MSB = leftmost). Exposed as `BitmapFont::Pc8x8x2` /
  `Pc8x8x3` (integer-scaled); the alioth stage-2 screen console uses 3x.
- **SM8250 EPSS frequency control (Phase 16)**: `DOMAIN_STATE +0x20` and
  writing the LUT index to `PERF_STATE +0x320`, as in mainline Linux
  `drivers/cpufreq/qcom-cpufreq-hw.c` (`epss_soc_data`, GPL-2.0, read for
  register facts; no code copied).

## Phase 17 A — GPT and alioth UFS reference facts

* UEFI Specification 2.11, [§5 GPT disk layout](https://uefi.org/specs/UEFI/2.11/05_GUID_Partition_Table_Format.html),
  for the protective MBR, header and array locations and CRCs, entry sizes,
  and UTF-16LE names. The Rust implementation is original.
* JEDEC JESD223, [UFSHCI standard listing](https://www.intertekinform.com/en-us/standards/jedec-jesd223g-2026-1137237_saig_jedec_jedec_3914220/),
  identifies the host interface. Register offsets and field meanings were
  checked against Linux v6.12 (`adc218676eef25575469234709c2d87185ca223a`),
  [`include/ufs/ufshci.h`](https://github.com/torvalds/linux/blob/adc218676eef25575469234709c2d87185ca223a/include/ufs/ufshci.h)
  (GPL-2.0-or-later). The probe uses only numeric offsets for CAP, VER, HCS
  and HCE. The same Linux pin provides the SM8250 DTS (BSD-3-Clause) for
  host/PHY, clocks, interconnects, power domains and stream IDs, and
  `drivers/ufs/{core/ufshcd,host/ufs-qcom}.c` and `drivers/soc/qcom/ice.c`
  (GPL-2.0 family) for protocol, platform and crypto facts. No Linux code
  or comments were copied.
* T10 [SBC-3 working draft](https://t10.org/ftp/t10/document.05/05-344r0.pdf)
  for SCSI data-in and capacity command semantics. STEAMOS (Phase 0 pin above)
  supplies the reference alioth rail names and the other unit's LUN geometry.
  The project Android dumps supply the target MMIO addresses and partition
  paths. Android Open Source Project encryption documentation and LineageOS
  `sm8250-common` at `da4ba935256abcc07973fb17d6b7729058fc9f9b`
  (`rootdir/etc/fstab.qcom`, BSD-style notice) were consulted for Android
  encryption and the board-family configuration.
## Phase 17 Agent B — virtio-blk, FAT32, disk image tool

No third-party code was copied into `crates/fs-fat32`, `tools/mkdisk` or
`platform/qemu-virt/src/virtio_blk.rs`; the implementation is original Rust.
The following specifications and sources were read as documentation only:

* **Virtual I/O Device (VIRTIO) Version 1.2** (OASIS), sections 3.1 (device
  status/feature negotiation), 4.2 (virtio-mmio: magic/version/device-id,
  feature select/read/write, queue select/num/ready/notify, 64-bit queue
  address registers at 0x080/0x090/0x0a0, config space at 0x100), and 5.2
  (block device: request header `type/reserved/sector`, types 0 IN / 1 OUT /
  4 FLUSH, status byte 0/1/2, config capacity in 512-byte sectors,
  `VIRTIO_BLK_F_RO` bit 5 and `VIRTIO_BLK_F_FLUSH` bit 9). Register offsets
  and request encodings are protocol facts; no code copied.
* **QEMU 11.1.4** (`qemu-system-aarch64 -M virt,gic-version=3`) observed
  locally with `-global virtio-mmio.force-legacy=false` and
  `-drive if=none,file=...,format=raw,id=d0 -device virtio-blk-device,drive=d0`
  and `dumpdtb` showing 32 `virtio,mmio` nodes at `0x0a000000 + 0x200*slot`.
  QEMU source was not read or copied for this workstream; behaviour was
  confirmed by running the emulator and reading its DTB/command line.
* **Microsoft FAT32 File System Specification** (FAT32 BPB fields, FSInfo
  signatures, FAT entry masking/end-of-chain, short 8.3 and VFAT long-name
  entries, checksums, `.`/`..` entries) and **Apple Disk Utility** file-system
  notes for host interoperability. `crates/fs-fat32` is an original
  implementation of the documented on-disk structures and the crash-ordered
  publication/recovery scheme described in `docs/phase17/filesystem.md`.
  `tools/mkdisk` writes the same structures from the same specification.
* **No new third-party crate** was added for filesystem or disk-image
  creation: `crates/fs-fat32` and `tools/mkdisk` use only the repository's
  existing Apache-2.0 crates and Rust `core`/`alloc`/`std`.
## Agent D — Phase 16 touch review and probe

### Device-tree facts (live read-only capture)

The touch dependency facts and MMIO addresses used by
`platform/alioth/src/touch.rs` and `drivers/sm8250/src/{gcc,geni_spi,tlmm}.rs`
come from the project's live read-only FDT capture (the same git-ignored
`target/alioth/alioth-sanitized.dts` cited by `docs/hardware/usb-dwc3.md`,
never committed) and the committed raw dumps:

* `docs/hardware/raw/dt-key-facts.txt` §touch: `spi@990000` reg `<0x990000
  0x4000>`, clock-names `se-clk`, `m-ahb`, `s-ahb`, SPI pin pinctrl, reset
  GPIO 33, IRQ GPIO 39, PM8150A L1/L10 supplies, display coordinates.
* `docs/hardware/raw/proc-iomem.txt`: `qcom,qupv3_0_geni_se@9c0000` window
  (`009c0000-009c1fff`), TLMM `pinctrl@f000000`.
* `docs/hardware/raw/sysfs-touch.txt`, `proc-interrupts.txt` (msmgpio 39 edge).
* Live DT nodes (read as device data only): `qcom,gcc@100000` (`reg
  <0x100000 0x1f0000>`, phandle used by `spi@990000`), `qupv3_se4_spi_pins`
  (`gpio8/9/10` function `qup4`, drive 6, bias-disable+pull-down),
  `ts_cs_active` (`gpio11` function `qup4`, drive 16, pull-up), `pmx_ts_active`
  (`gpio33/39` function `gpio`, drive 8, pull-up), `rpmh-regulator-ldoc1`
  (pm8150a_l1 1.8 V) and `rpmh-regulator-ldoc10` (pm8150a_l10 3.0 V),
  `focaltech@0` (`reset-gpio <&tlmm 0x21>`, `irq-gpio <&tlmm 0x27>`).

### Linux v6.12 (register facts only, no code copied)

Commit `adc218676eef25575469234709c2d87185ca223a`, GPL-2.0, read as
documentation only; the probe decoders and constants are independent code:

* `drivers/clk/qcom/gcc-sm8250.c`: GCC SM8250 clock controller register map
  and QUPv3 wrap0/SE4 clocks — `gcc_qupv3_wrap_0_m_ahb_clk` halt `0x17004`,
  enable vote `0x52008` bit 6; `gcc_qupv3_wrap_0_s_ahb_clk` halt `0x17008`,
  vote bit 7; `gcc_qupv3_wrap0_s4_clk` halt `0x174cc`, vote bit 14;
  `gcc_qupv3_wrap0_s4_clk_src` `cmd_rcgr = 0x174d0`; GCC GDSC list and
  `usb30_prim_gdsc` `gdscr = 0xf004` (matches DT `qcom,gdsc@10f004`).
* `drivers/clk/qcom/clk-branch.{c,h}`: `CBCR_CLK_OFF` bit 31,
  `CBCR_NOC_FSM_STATUS` bits [30:28], halt polarity (`BRANCH_HALT`: 1 = halted).
* `drivers/clk/qcom/clk-rcg2.c`: `CMD_ROOT_OFF` bit 31, `CFG_RCGR` fields
  (src divider [7:0], src select [10:8], mode [13:12]), M/N/D offsets
  `+0x8/+0xc/+0x10`.
* Write path (UNVALIDATED, `bmllm.touch=on` only): `CMD_ROOT_EN` = bit 1 of
  `CMD_RCGR` (`clk-rcg2.c`) and the QUPv3 wrap0 enable-vote register
  `0x52008` bits 6/7/14 (`gcc-sm8250.c`) are the only GCC writes
  (`enable_qupv3_se4_clocks`); RCG source/divider are never written.
* `drivers/clk/qcom/gdsc.c`: `GDSCR` `PWR_ON_MASK` bit 31 and completion bits
  (used only for the informational `usb30_prim_gdsc` status).

## Phase 16 touch physical bring-up (2026-12-16)

Linux 6.6.118 GKI common tree, commit
`c4127a25dcf3c8923daffa62632816f6acf0e135` (GPL-2.0), read as documentation
only; all code is independent and only register facts were taken:

* `drivers/clk/qcom/gcc-sm8250.c`: `gcc_qupv3_wrap0_core_clk` vote bit 8
  (halt `0x23000`), `gcc_qupv3_wrap0_core_2x_clk` vote bit 9 (halt
  `0x23008`), all wrap0 branches `BRANCH_HALT_VOTED` on `0x52008`;
  `gcc_qupv3_wrap_0_s_ahb_clk` `hwcg_reg` `0x17008` bit 1; SE4 RCG parent
  `P_BI_TCXO` (19.2 MHz) and DFS.
* `drivers/pinctrl/qcom/pinctrl-sm8250.c`: per-pin tile (west/south/north)
  and tile offsets `0x100000`/`0x500000`/`0x900000`; `REG_SIZE 0x1000`;
  INTR_CFG/INTR_STATUS offsets. Until 2026-12-22,
  `drivers/sm8250/src/tlmm.rs` held a 180-entry pin→tile table generated from
  the tile column of that file's pin list. It was removed. The driver now knows
  only the six touch pins: numbers from the phone's device tree, addresses
  exercised on the phone (`docs/phase16/touch-support-matrix.md`). The tile
  assignment was first learned from the file above.
* `drivers/pinctrl/qcom/pinctrl-msm.c`: two-bit detection field encoding
  (rising 1, falling 2, both 3), polarity bit, `intr_raw_status_bit` 4,
  status acknowledged by writing 0.
* `drivers/soc/qcom/rpmh-rsc.c`: RSC register layout (v2 and v3 offsets),
  TCS control/enable/trigger sequence, CMD_MSGID (length 4, write, response
  required), CMD_STATUS completion bit 16, `RSC_DRV_ID` version field.
* `drivers/soc/qcom/cmd-db.c`: cmd-db header magic, 8 slave headers, 24-byte
  entries with the resource address at +16.
* `drivers/regulator/qcom-rpmh-regulator.c`: VRM register offsets (voltage
  +0, enable +4, mode +8) and PMIC5 LDO mode HPM = 7.
* `include/linux/soc/qcom/geni-se.h`, `drivers/spi/spi-geni-qcom.c`:
  `SE_GENI_TX_FIFO_STATUS` `0x800` and its word-count mask, and the
  approach of servicing TX/RX FIFOs during one command.

Device data (vendor DT capture, `alioth.dts`, read-only):
`rsc@18200000` DRV 2 at `0x18220000`, `qcom,tcs-offset = <0xd00>`,
`qcom,tcs-config = <2 2 0 3 1 3 3 1>` (ACTIVE TCS ids 0–1); cmd-db reserved
memory at `0x80860000` size `0x20000`; `rpmh-regulator-ldoc10` 3.0–3.3 V and
`rpmh-regulator-ldoc1` 1.8 V. Values read from the phone at runtime: RSC
version `0x00020000`, cmd-db `ldoc10 = 0x41200`, `ldoc1 = 0x42d00`.

## DDR/LLCC bandwidth request (2026-12-19)

Linux v6.12 (GPL-2.0), read as documentation only; `drivers/sm8250/src/rpmh.rs`
(BCM part) and `platform/alioth/src/memclk.rs` are original code.

* `drivers/interconnect/qcom/bcm-voter.c`, `icc-rpmh.{c,h}`: vote formula,
  1000x scale (kB/s to B/s), aux data layout, commit on the last command of
  each VCD.
* `drivers/interconnect/qcom/sm8250.c`: which BCMs carry CPU-to-DDR traffic
  (`MC0`, `ACV` mask BIT(3), `SH0`, `SH4`), bus widths and channels.
* `include/soc/qcom/tcs.h`: `BCM_TCS_CMD` bit layout.

Device data: rates from the live DT `ddr-bw-opp-table` / `llcc-bw-opp-table`
(the 2736 MHz row is listed for this phone's `ddr_device_type` 8, but it
measured exactly like 2092 MHz). Addresses and
units are read from cmd-db at run time: `MC0` 0x50000 (unit 2700000, width 16,
VCD 0), `ACV` 0x5007c (VCD 11), `SH0` 0x50004 and `SH4` 0x50014 (unit 4000000,
width 64, VCD 1).

## Phase 17 read-only UFS commands (2026-12-16)

Linux 6.6.118 GKI common tree, commit
`c4127a25dcf3c8923daffa62632816f6acf0e135` (GPL-2.0), read as documentation
only; `drivers/sm8250/src/ufs.rs` and `platform/alioth/src/ufs_gpt.rs` are
independent code:

* `include/ufs/ufshci.h`: UFSHCI register offsets (UTRLBA/UTRLBAU/UTRLDBR/
  UTRLCLR/UTRLRSR, UTMRLBA), the UTRD layout (request descriptor header
  bit-fields, UCD base, response/PRDT offset and length in dwords),
  `ALIGNED_UPIU_SIZE` 512, the PRD entry layout, `UTP_CMD_TYPE_UFS_STORAGE`,
  `UTP_DEVICE_TO_HOST`, `OCS_INVALID_COMMAND_STATUS`.
* `include/ufs/ufs.h`, `include/uapi/scsi/scsi_bsg_ufs.h`: UPIU transaction
  codes (command 0x01, response 0x21), the read flag 0x40, the UPIU header
  and command layouts.
* `drivers/ufs/core/ufshcd.c`: UTRLCLR semantics (write 0 to clear a slot).
* `arch/arm64/boot/dts/qcom/sm8250.dtsi`: UFS `iommus` stream IDs
  `0x0e0`/`0x4e0`.

SCSI READ CAPACITY(10) / READ(10) CDB formats are the T10 SBC standard.
Device values were read on the phone (`bmllm.ufs=state`); see the evidence
README.

## Android DSU / liblp facts (2026-12-16)

Observed on the device and in AOSP format documentation (no code copied):
DSU metadata lives at `/metadata/gsi/dsu/<slot>/lp_metadata` as a liblp image
(geometry block, then header + tables); extents are 512-byte sectors on block
device `userdata`, `target_type` 0 = linear. `gsi_tool install --gsi-size N`
reads the image from stdin. Image files are pinned and written through f2fs
encryption, so raw blocks are ciphertext unless written through a dm-linear
target over the same extents.

## Phase 18 — exFAT, split GGUF, storage hardening and backend interfaces

Each Phase 18 worker (A, C, D; F for interfaces/docs) appends here. No
third-party source code was copied into any new Phase 18 file, and the
`Cargo.lock` diff adds no third-party crate (only the workspace crate
`fs-exfat` and workspace dependencies).

* **exFAT (workstream A, `crates/fs-exfat`, `tools/mkdisk/src/exfat.rs`) —
  Microsoft exFAT file system specification (2019, Microsoft Docs).** The
  read-only parser, shared image builder, malformed/mutation tests and
  `mkdisk --fs exfat` output were written from scratch from Microsoft's
  published exFAT specification plus the repository's `storage-api` /
  `block-device` contracts. The specification is documentation; the Rust
  implementation is original under Apache-2.0 and compatible with the
  project licence. No GPL code (including Linux `fs/exfat`) and no
  `mkfs.exfat`/`newfs_exfat` source was copied or consulted as source.
  Cross-check evidence: an optional local macOS `hdiutil`-generated raw image
  supplied through `BMLLM_EXFAT_MAC_IMAGE` (not committed; test skips when
  unset). See `docs/phase18/exfat.md`.
* **Split GGUF (workstream D, `crates/model-format`,
  `crates/model-store/src/{split,load,catalog,inspect,provider}.rs`) —
  `ggml-org/llama.cpp` `gguf-split` convention, MIT licence.** The shard
  naming `<name>-00001-of-0000N.gguf` and the `split.no`, `split.count`,
  `split.tensors.count` metadata semantics follow the documented llama.cpp
  `gguf-split` convention and are reimplemented in original Rust; no
  llama.cpp source was copied. Existing Phase 0/Agent D pins in this file
  remain the reference pins for llama.cpp (MIT → compatible with
  Apache-2.0); Phase 18 D does not record a new exact upstream commit for the
  `gguf-split` convention (LOW provenance follow-up).
  Split tests use the repository's own synthetic GGUF builder; no weights are
  committed.
* **Storage hardening and memory/lifecycle fixes (workstream C: `crates/gpt`,
  `crates/fs-fat32` tests, `platform/alioth/src/ufs_*.rs`, `crates/inference-core`)**
  reuse only the existing Phase 17 references already listed above (UEFI
  2.11 GPT layout, AOSP liblp metadata format facts, Microsoft FAT32
  specification, Linux GKI/mainline documentation-only reads for UFS/liblp/DT
  facts). All edits are original project code; no new third-party source was
  introduced.
* **Accelerator interfaces and Phase 18 documentation (workstream F:
  `crates/backend-api`, `docs/phase18/accelerator-architecture.md` and internal Phase 18 records)** are original work written from the
  frozen `compute::Backend` contract and this repository's own audit/docs.
  `docs/ounpu-audit.md` (OpenUnifiedNPU, Apache-2.0, pin
  `5c1e160fecbb0694623e5a2787947f30dd24790b`) was read for architecture
  facts only; no OpenUnifiedNPU code, comments or tables were copied, and no
  Android/FastRPC/QNN/DSP code is included. No new external crate dependency
  was added.
* **Copied-GPL check (Phase 18 review):** static inspection of the
  `main..phase18` diff found no GPL headers, no vendored GPL source blocks
  and no file that appears copied from a GPL source (internal record).

## Phase 21 `crates/qcom-ipc` wire layouts (Linux v6.12, interface facts only)

The crate is not in the public source snapshot.

* Source: mainline Linux v6.12, `drivers/soc/qcom/smem.c` and
  `drivers/soc/qcom/smp2p.c` (GPL-2.0).
* Use: the SMEM header, table-of-contents and partition layouts and the SMP2P
  item layout (magic values, field offsets and sizes, about 37 named
  constants in `crates/qcom-ipc/src/smem.rs` and `smp2p.rs`) follow those
  files so the codecs interoperate with the firmware. The parsing and state
  machine code is written independently; no function bodies or comments
  were copied. The layouts are source-cited and not verified on the device.
* Phase 23 licensing review: listed for owner review (F23-LIC-1).

## USB network card and web page (2026-12-24)

- CDC-ECM descriptors, requests and notifications: the USB-IF class documents CDC 1.2 and ECM 1.2, layouts only. No
  driver source was read or copied.
- TCP/IP: `smoltcp` 0.14.0 from crates.io, licence 0BSD, and its dependency `managed`, 0BSD. Added to the allow-list in
  `deny.toml`.
- The page `crates/web-chat/src/page.html` was written for this project and loads nothing from elsewhere.

## LFM3-Omni-2B (2026-12-24)

- Model facts, order of operations, prompt layout and tensor names: llama.cpp b12099 (MIT), its `tools/mtmd` and model
  code, read as the reference. `crates/inference-core/src/{lfm3,vision,audio,speech}.rs` are our own Rust; no llama.cpp
  source is in this repository. The programs in `tools/lfm3/*.cpp` call its public interface and are built against a copy
  the user fetches.
- The model files (`LiquidAI/LFM3-Omni-2B-GGUF`, LFM Open License 1.0) are not distributed.
- Two spoken test clips, made with a commercial system voice, are left out of the public source; the test skips them.

## Adreno 650 driver and kernels (2026-12-23)

- `drivers/adreno`: packet, register, descriptor and dispatch layouts from Mesa (MIT), commit and files in
  `drivers/adreno/MESA-NOTICE.md`. Start-up values are hardware facts, partly from GPL-2.0 kernels read as documentation
  only, partly recorded on the owner's phone; no code was copied. Sources: `docs/phase26/SOURCE-PROVENANCE.md`.
- `crates/kgsl`: our own definitions of the Android kernel's public user interface (`msm_kgsl.h`, GPL-2.0 WITH
  Linux-syscall-note).
- `tools/adreno-compiler/artifacts`: our own kernels, compiled with Mesa.
- Qualcomm's and Xiaomi's GPU firmware is not distributed. Images that hold it must not be shared.

## HTTPS (2026-12-25)

- `crates/net-tls` uses `rustls`, `ring`, `rustls-webpki`, `x25519-dalek` and `webpki-roots` from crates.io; versions, licences
  and the reasons: `docs/phase36/HTTPS.md`. ISC, BSD-3-Clause and CDLA-Permissive-2.0 were added to `deny.toml`.
- `crates/net-tls/ring-asm`: assembly files of `ring` 0.17.14, unchanged, because its build leaves them out where there is no
  operating system. Its licence files are beside them, and a test compares the version.
- The root certificates are Mozilla's list as `webpki-roots` packs it. A release that contains them must carry the text of
  CDLA-Permissive-2.0.

## Hardware random generator (2026-12-25)

- `drivers/sm8250/src/rng.rs`: registers and the clock's vote bit from Linux v6.12 (`drivers/crypto/qcom-rng.c`,
  `drivers/clk/qcom/gcc-sm8250.c`, GPL-2.0), read as documentation and not copied, and the phone's device tree.

## The phone's microphone and loudspeaker (2026-12-25)

- `drivers/audio`, `platform/alioth/src/audio.rs`: our own code. Addresses, register values, order and timing read as facts
  from HakiOS (`xiongnemo/hakios-alioth`: `hakios.mic.c`, `hakios.speaker.c`, `hakios.sound.c`; the files state no licence;
  no code or comment copied): SoundWire master and codec set-up, TX macro decimator, LPASS pins, I2C timing, CS35L41 order,
  mute bit, clock and port settings.
- CS35L41 register names, the revision B2 errata and the volume and gain fields: Linux v6.12 `include/sound/cs35l41.h`,
  `sound/soc/codecs/cs35l41.c`, `cs35l41-lib.c` (GPL-2.0), read as documentation and not copied.
- Pins, addresses of the amplifiers, mic bias, SoundWire version and device id: the phone's device tree.
- Nothing from the phone's own amplifier files is in the repository.
## Audio DSP (2026-12-25)

`crates/lpass-dsp`, `platform/alioth/src/adsp.rs`. No code or comments were copied; the facts:

- HakiOS for alioth (`hakios.adsp.c`, the APR part of `hakios.sound.c`, the capture part of `hakios.mic.c`; no licence
  stated): the order of the start and stop, shared memory items, SMP2P bits, GLINK commands and intents, the AOSS mailbox
  words and messages, secure call numbers, APR header, AFE/ADM/ASM opcodes, payload layouts, ports and clocks, the SMMU
  register setup. Many of these layouts are also Linux's (GPL-2.0); no Linux source was opened for them here.
- The phone's device tree: the DSP's and shared memory's regions, IPCC, AOSS, the lock, SMMU base and stream, rail levels.
## Internal cameras (2026-12-25)

- `drivers/camera`, `platform/alioth/src/camera.rs`, `tools/phase37/camtable.py`: our own code. Facts (register addresses
  and values, order and timing, the module files' layout) read from HakiOS for this phone (`xiongnemo/hakios-alioth`, commit
  `86cf98b`; the files state no licence): `hakios.camera.c`, `userland/src/camera_isp.c`, `tools/alioth-camsensor.py`,
  `tools/umi-camsensor-v2.py`, `tools/alioth-camtuning.py`. No code or comments were copied. Pins, addresses and voltages
  were checked against the phone's device tree.
- The sensors' register tables come from files of the phone's own Android. Neither those files nor tables made from them
  are in the repository or may be shared.

## Wi-Fi: licence of the ported parts

`docs/licenses/ATH11K-BSD-3-CLAUSE-CLEAR.txt`: the text of `LICENSES/preferred/BSD-3-Clause-Clear` of Linux v6.12,
retrieved from `github.com/torvalds/linux` at tag `v6.12` (2026-12-25), with the copyright lines of the ported files.
It has to go with every copy, source or boot image, and into the public export.

## Wi-Fi: firmware start (2026-12-25)

`drivers/qca6390/src/{mhi,qrtr,wlfw,start}.rs`.

- Ported from Linux v6.12 `drivers/net/wireless/ath/ath11k` (BSD-3-Clause-Clear, notices kept in the files):
  `mhi/reset.rs` (global reset, `pci.c`, `mhi.c`, `hw.c`'s two register addresses) and `wlfw.rs` (messages, item tags,
  order, copy engine and service tables, `qmi.c`, `qmi.h`, `hw.c`). The MHI channel and event ring tables are `mhi.c`'s.
- MHI registers, ring and context formats, BHI and BHIE order: Linux v6.12 `drivers/bus/mhi` (GPL-2.0), read as
  documentation and written anew; no code or comment copied.
- QRTR packet formats and flow control: Linux v6.12 `net/qrtr`, `include/uapi/linux/qrtr.h` (GPL-2.0 or BSD-3-Clause
  for `ns.c`), facts only.
- HakiOS for alioth (`umi_mhi.c`, `umi_pcie.c`, `umi_wifi.c`; no code copied): the cold chip's register values, what was
  seen to work, the unanswered mode "off".
- `docs/wifi/ANDROID-REFERENCE.md`: order, sizes and types seen on this phone under Android.
## Wi-Fi link (2026-12-25)

- `drivers/qca6390/src/pcie.rs` and `pcie/`, `platform/alioth/src/wifi.rs`, `kernel/src/wifi.rs`: our own code. The
  table of which fact came from where is in `docs/wifi/LINK.md`.
- The phone's device tree: supplies, pins, PHY writes (`qcom,phy-sequence`), SMMU streams, PCIe addresses.
- The phone's own Android boot log (`docs/wifi/ANDROID-REFERENCE.md`).
- HakiOS for this phone (`xiongnemo/hakios-alioth`, `overlays/xnu/files/bsd/dev/umi_pcie.c`, `umi_rpmh.c`): registers,
  values and order, facts only; written anew.
- Linux v6.12 `ath11k` (`pci.c`, `pcic.c`, BSD-3-Clause-Clear): the BAR window and two chip registers. No code ported.
## Wi-Fi station (2026-12-25)

- `crates/wlan`: our own code. Frame, element and handshake formats from IEEE 802.11 as facts; no Linux, hostap or HakiOS
  code was copied. Test vectors (IEEE 802.11 annex J, RFC 3394, RFC 4493): the numbers as printed in hostap's
  `common_module_tests.c` and `crypto_module_tests.c` and in RFC 4493. Cryptography: RustCrypto crates (MIT or
  Apache-2.0) and `subtle` (BSD-3-Clause).

## Wi-Fi: rings, copy engines, HTC and WMI (2026-12-25)

`drivers/qca6390/src/{hal,ce,htc,wmi}.rs` and `hal/`, `wmi/`.

- Ported from Linux v6.12 `drivers/net/wireless/ath/ath11k` (BSD-3-Clause-Clear, notices kept in the files): ring ids,
  entry sizes, register offsets and set-up (`hal.c`, `hal.h`, `hal_desc.h`), shadow registers (`hal.c`, `pcic.c`), the
  copy-engine and service tables (`ce.c`, `hw.c`), HTC (`htc.c`, `htc.h`), WMI records, commands, events, service bits,
  the chip's resource configuration (`wmi.c`, `wmi.h`, `hw.c`), regulatory rules (`wmi.c`, `reg.c`), and the order of
  commands (`core.c`, `mac.c`).
- The rule for radar channels (5250 to 5730 MHz refused whatever the flags say) is this project's.

## Wi-Fi: data path (2026-12-25)

`drivers/qca6390/src/dp.rs`, `dp/`, `sim/dp.rs`.

- Ported from Linux v6.12 `drivers/net/wireless/ath/ath11k` (BSD-3-Clause-Clear, notices kept in the files): `dp.c`,
  `dp.h`, `dp_tx.c`, `dp_rx.c`, `dp_rx.h`, `hal.c`, `hal_tx.c`, `hal_rx.c`, `hal_desc.h`, `rx_desc.h`, `hw.c`
  (REO set-up, the descriptor layout this chip uses), `core.c` (the chip's parameters, the default frame mode), `wmi.h`
  (encapsulation and default-routing values).
- `dp/decap.rs`, `dp/io.rs`, `dp/pool.rs`, `sim/dp.rs`: our own code (frame formats from IEEE 802.11 and RFC 1042).
- HakiOS for alioth (`lx_bus.c`; no licence stated, no code copied): one fact, that ath11k runs in Ethernet frame mode
  on this phone family and Wi-Fi works that way.

## Wi-Fi: the radio (2026-12-25)

`drivers/qca6390/src/radio.rs`, `radio/`; `platform_alioth::wifi::radio`.

- Ported from Linux v6.12 `drivers/net/wireless/ath/ath11k` (BSD-3-Clause-Clear, notice kept in `radio/run.rs`): the
  order of starting, joining and leaving (`core.c`, `mac.c`, `dp_tx.c`), the radio settings made at start, that the
  integrity key stays in the host, and how a protected management frame is laid out for the firmware.
- The rest is our own code. No GPL or HakiOS code was used.

## iPad mini 4 (2026-12-31)

`platform/ipad-mini4`, `tools/ipad-gpu`.

- Taken over from MIT sources, with the notices in `platform/ipad-mini4/THIRD-PARTY.md`: from the `powervr` driver of
  Orchard Linux (its files are "GPL-2.0-only OR MIT"; used under MIT) the order of the GPU's start and the layout of what
  host and firmware share; from Orchard's Mesa the compiler that made the four programs in `src/gpu/programs`, with the
  changes in `tools/ipad-gpu/mesa.patch`; from m1n1 the way the second core is started.
- The programs' own source is `tools/ipad-gpu/bmkern.c`, our own code.
- Read for facts only, no code copied: the GPL parts of Orchard Linux.
- Not included: Apple's firmware for the touch screen and the GPU. The user takes it from Apple's restore image.
