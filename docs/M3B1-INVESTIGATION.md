# M3-B.1 — Joyeuse firmware boot-contract investigation

**Status:** `PARTIAL`. This report records offline static observations. It does not establish runtime boot behavior or a payload handoff contract.

## Artifact location and identity

Previously extracted artifacts were found outside the repository at:

`/home/kenky-super/joyeuse-fw-analysis/joyeuse_eea_global_images_V14.0.5.0.SJZEUXM_20230613.0000.00_12.0_eea/images/`

The matching package archive was already present at:

`/home/kenky-super/Scaricati/joyeuse_eea_global_images_V14.0.5.0.SJZEUXM_20230613.0000.00_12.0_eea_a94f3350b5.tgz`

No artifact was extracted, copied, moved, or modified during this investigation. Recalculated SHA-256 values matched all seven M1-recorded values:

| File | Result |
|---|---|
| `boot.img` | MATCH — `90482f50af16306efae3a9da8411b7ffe4eeec4da45174a3ae552ad4bfb2d694` |
| `recovery.img` | MATCH — `41f72ff1920b1388a46b84b91b5ed0e0acea99a78cf8a04afb7edc5290771e6f` |
| `dtbo.img` | MATCH — `16b073c4c108e6b41e9a0e7f5575ffb20bf0cfe3b4577306bad8084362d5f065` |
| `vbmeta.img` | MATCH — `fd58efc220d61793cdc45357cbe639474dcb2b1596a2258e91f1958fdf30e7fe` |
| `abl.elf` | MATCH — `5dcd28a91ea83b921dd74084e71473e3f0d69115975ec414e42b70b92bbbba55` |
| `xbl.elf` | MATCH — `92f7bed9ae488a1cf5212753b504f417669f9b56c21b1ddd13f9c4c64a379e35` |
| `hyp.mbn` | MATCH — `fb45db30a9b6a723b26f128c4856bcd98949e9588f489b961462b7b4b7ba17ae` |

## ELF observations

Direct ELF metadata from `readelf`; addresses below are ELF metadata, not proof of runtime load locations.

| File | Class / type / machine | Entry point | `PT_LOAD` summary | Sections/symbols/dynamic |
|---|---|---:|---|---|
| `abl.elf` | ELF32 `EXEC`, ARM | `0x9fa00000` | One LOAD: VMA/PAddr `0x9fa00000`, file/memory size `0x30000`, RWE, alignment `0x1000`. | No section headers, symbols, or dynamic section. |
| `xbl.elf` | ELF64 `EXEC`, AArch64 | `0x1481f908` | Fourteen LOAD segments; segments have VMA=PAddr in this file, multiple regions and alignments `0x1000`. | No section headers, symbols, or dynamic section. |
| `hyp.mbn` | ELF64 `EXEC`, AArch64 | `0x80040000` | Two LOAD segments; main segment at `0x80040000`, file size `0x5e8b0`, memory size `0x23c000`, RWE, alignment `0x1000`. | No section headers, symbols, or dynamic section. |

`llvm-objdump` produced an initial AArch64 disassembly for XBL showing an SMC instruction, but no symbols were available to identify its purpose or prove the call is on the boot path. Its attempt to disassemble `hyp.mbn` reported an unexpected end of file; no complete disassembly conclusion is made. ABL disassembly with available generic ARM output was not reliably interpretable.

Printable strings are leads only. XBL strings include UEFI, secure boot/authentication, memory map, ramdump and recovery terms. `hyp.mbn` strings include PSCI, SMC, image-authentication, DTB and memory-mapping terms. No execution path was established from strings.

## Android boot images

Both `boot.img` and `recovery.img` have Android magic and header version 2, header size 1660, page size 4096, kernel size 14,950,689 and kernel-address field `0x8000`. Both contain a ramdisk-address field `0x1000000`; ramdisk sizes are 797,657 (`boot.img`) and 17,160,930 (`recovery.img`). Both headers declare DTB size 2,166,134 and DTB-address field `0x1f00000`. `recovery.img` declares a recovery-DTBO size of 5,622,020 and image-relative offset `0x1ea2000`; `boot.img` declares zero for those fields. Both OS-version fields are `0x16000176`.

These are direct header observations. Image-relative section offsets and address fields do not prove physical runtime placement or payload handoff. No `vendor_boot.img` was found in the extracted `images/` directory; dependencies beyond the observed v2 image layout remain unverified.

## AVB observations and tool limits

`vbmeta.img` begins with `AVB0`; its header declares required AVB version 1.0, algorithm type 1, authentication block size 320, auxiliary block size 2752, rollback index 0, flags 0, rollback-index location 0, a 520-byte public-key blob, and no public-key metadata. Static descriptor parsing found chain-partition, property, hash and hashtree descriptor tags. Printable strings include `vbmeta_system`, `boot`, `dtbo2`, `vendor`, the Joyeuse build fingerprint and security-patch metadata.

`avbtool` and `unpack_bootimg` were not installed. Descriptor tag presence and strings do not establish full descriptor semantics, trusted-key validation, successful signature verification, or which AVB decisions the device made. No authentication mechanism was changed or bypassed.

## Evidence boundary and remaining UNKNOWNs

The artifacts establish file hashes, ELF/header metadata, image-header fields and static strings. They do not prove the actual XBL/ABL execution sequence, runtime load addresses, fastboot behavior, image acceptance, or the state at a custom payload entry. In particular, these remain `UNKNOWN`:

- Payload loading/entry mechanism and entry address/register contract.
- Entry EL and secure/non-secure state; MMU, caches, coherency and DAIF state.
- DTB actually handed to a custom payload and its address/lifetime.
- Safe RAM ownership, including firmware, secure-world, hypervisor and active DMA regions.
- PSCI availability/conduit and secondary CPU startup from a custom entry.
- `fastboot boot` support/reliability and any RAM-only recovery path.
- Whether image header address fields correspond to effective runtime placement.

## Recommendation

**NO-GO for device bring-up and payload execution.** Continue offline analysis only until the boot contract, memory ownership and safe recovery/loading path are evidenced. M3-B remains `NOT STARTED — READY TO BEGIN`; the partial sub-investigations do not authorize device operations.
