# D6 — Evidence Consolidation & Validation

**Status:** `PARTIAL — CONSOLIDATION RECORDED; PROVENANCE, ORIGINAL-ARTIFACT AVAILABILITY, REPRODUCIBILITY AND CROSS-VALIDATION GAPS REMAIN`

This dossier indexes the D1–D5 evidence already present in the repository. It
does not repeat device acquisition, alter historical evidence, or establish
bare-metal capability. D6 remains PARTIAL because provenance gaps,
original-artifact availability, reproducibility and cross-validation remain
open. D1 provenance uncertainty does not automatically block D5.

## 1. Evidence sources and provenance

| Area | Canonical repository evidence | Classification and limitation |
|---|---|---|
| D1 identity/environment | `docs/M1-DEVICE-INVENTORY.md`, §12 D1; D1 status summarized in `docs/joyeuse-fork/ROADMAP.md` | Original digest in SHA256SUMS: `f7c1d95902b0a64b727aa140d4e70b33ba799f39fdde97d73324299ec5615762`. Current transcript hash: `fb71103340670b806ac1ffcf08951cc3d0489f8d6123912967c8f32dfa6eb7b1`. The current transcript contains later material, including D2. No independent original transcript copy was found, so the original digest cannot be independently verified against the original bytes. D1 acquisition and identity/environment observations remain documented. |
| D2 Device Tree | `docs/M1-DEVICE-INVENTORY.md`, §12 D2; M1 source inventory | Live-DT values are operator-recorded observations. Exact bootloader selection/application and memory ownership are not established. |
| D3 CPU/memory/interrupt topology | `docs/M1-DEVICE-INVENTORY.md`, §12 D3 | Linux observations do not establish payload CPU state, complete RAM ownership, or payload interrupt routing. D3 remains partial. |
| D4 timer/clock | `docs/M1-DEVICE-INVENTORY.md`, §12 D4; `docs/M4.2-ARM-GENERIC-TIMER-RESEARCH.md` | D4.1–D4.6 research and evidence are recorded with limitations. DT properties and Linux framework observations do not prove payload access. |
| D5 peripheral/I/O | `docs/D5-PERIPHERAL-IO-INVENTORY.md` | Separate unprivileged and privileged read-only acquisition reports. D5 remains PARTIAL because of its own unresolved technical discrepancies and evidence limitations. D1 transcript provenance is a separately documented limitation and does not automatically block D5. |
| GIC model context | `docs/M4.1-GIC-RESEARCH.md` | Host-side descriptive model only; not device initialization or runtime attestation. |

M3 boot-contract context is documented in `docs/M3B2-BOOT-CONTRACT.md`,
`docs/M3B3-REMEDIATION-REPORT.md`, `docs/M3B3-INDEPENDENT-REVIEW.md`, and
`docs/M3-PARTIAL-STATUS-AND-M4-BOUNDARY.md`. These do not replace D1–D5
acquisition evidence or authorize device bring-up.

## 2. Consolidated status

- **COMPLETE:** individual bounded research/host-side items may be complete
  within their stated scope; this does not imply D6 completion.
- **COMPLETE WITH LIMITATIONS:** D4.1–D4.6 research/evidence/design status as
  recorded in the M4.2 document; architectural and vendor/runtime gaps remain.
- **PARTIAL:** D2 and D3 evidence records retain unresolved evidence or
  limitations. D4 overall remains partial.
- **D1:** COMPLETE WITH PROVENANCE LIMITATION.
  D1 acquisition and identity/environment observations are documented.
  Independent verification of the original transcript bytes is unavailable.
- **D5:** PARTIAL.
  D5-specific technical discrepancies and evidence limitations remain
  unresolved. D5 is not automatically blocked by the D1 provenance limitation.
- **D6:** PARTIAL.
  Evidence consolidation is documented, but provenance, original artifact
  availability, reproducibility and cross-validation gaps remain open.
- **UNRESOLVED:** the discrepancies and unknowns below remain open. No values
  are normalized into a definitive hardware claim without source evidence.

## 3. Known discrepancies and unresolved facts

The following are carried forward without speculative resolution:

1. **D1 transcript identity:** the original digest
   `f7c1d95902b0a64b727aa140d4e70b33ba799f39fdde97d73324299ec5615762` is
   preserved in SHA256SUMS. The currently available transcript has hash
   `fb71103340670b806ac1ffcf08951cc3d0489f8d6123912967c8f32dfa6eb7b1` and
   contains material subsequent to the D1 capture, including D2. No
   independent copy of the original transcript was found, so the original
   digest cannot be independently verified against the original bytes. This
   is a provenance limitation and does not invalidate the documented D1
   acquisition or observations.
2. **GICR size:** D5's privileged transcript reports `0x1000`; M1 and M4.1
   record `0x100000`. The original raw DT artifact is not consolidated here
   for independent re-decoding. `UNRESOLVED`.
3. **DSI interrupt cells:** D5 records parent MDP `#interrupt-cells = 1` and
   raw DSI `interrupts = <4 0>`. No raw-DT proof resolving the mismatch is
   recorded. `UNRESOLVED`.
4. **Interrupt-parent inheritance:** D5 preserves pinctrl, MDP and SPMI raw
   interrupt cells but does not establish their effective inherited parent
   from sufficient repository evidence. `UNRESOLVED`.
5. **USB sysfs hierarchy:** separate unprivileged and privileged observations
   associate `a600000.ssusb` and `a600000.dwc3` with different driver entries.
   Their exact parent/child relationship is not proven. `UNRESOLVED`.
6. **Timer/GIC runtime:** DT PPI tuples, Linux IRQ/domain names and framework
   selections do not establish a payload INTID, routing, delivery or ownership.
7. **Boot/runtime contract:** payload entry EL/security state, MMU/cache,
   register access, memory ownership, and recoverable execution path remain
   unresolved as documented by M3.

## 4. Reproducibility and acquisition limits

D5 preserves the reported commands, exit results, privilege contexts and
acquisition timestamps in its own document. The consolidated D1–D4 material
is distributed across M1 and M4 documents; this dossier does not claim that
all original acquisition transcripts, raw DTB/DTBO artifacts, or their hashes
are present here. Where an original artifact or exact vendor source is absent,
the corresponding interpretation remains limited or unknown.

The evidence classes remain distinct: `DEVICE-OBSERVED` for Android/Linux
runtime observations; `DEVICE-OBSERVED-AS-DT` for properties read from the
device-exposed tree; `SOURCE-DOCUMENTED`/`SOURCE-VERIFIED` for identified
source declarations; `INFERRED` for bounded deductions; and `UNKNOWN` where
not established. A Device Tree declaration or Linux driver binding is not
proof of bare-metal access, ownership, initialization, or functionality.

## 5. Safety and authorization boundary

The D1–D5 evidence described here is historical/operator-supplied. No new
device operation was performed to create this dossier. No MMIO or register
access, write, reboot, flash, firmware change, payload execution, or hardware
initialization is authorized or implied. D1–D6 roadmap text itself does not
authorize future device commands.

## 6. D6 disposition

The repository evidence has been indexed and its principal known limitations
are consolidated. The roadmap's D6 criteria also require original acquisitions,
hashes, methods, dates/conditions, provenance, reproducibility and comparison
across D1–D5. Those materials are not all independently available in this
repository. Therefore D6 is **PARTIAL**, not complete, because provenance
limitations, unavailable original artifacts, incomplete reproducibility and
incomplete cross-validation remain open. Independent verification of the
original D1 transcript is not an automatic D5 prerequisite. Future closure
requires validating the relevant original artifacts without promoting source
or Linux observations to payload evidence.
