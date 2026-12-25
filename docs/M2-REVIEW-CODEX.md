# M2 — Revisione Tecnica Indipendente (`platform/joyeuse/`)

**Branch:** `review/m2-joyeuse`
**Oggetto:** Revisione indipendente di `docs/M2-DESIGN-JOYEUSE.md` e dello scheletro `platform/joyeuse/`
**Data:** 2026-12-25
**Verdetto:** **APPROVED WITH CHANGES**

---

## 1. Controlli eseguiti

| Controllo | Comando | Esito |
|---|---|---|
| Test unitari host | `cargo test --manifest-path platform/joyeuse/Cargo.toml` | **PASS** (`3 passed; 0 failed`) |
| Clippy | `cargo clippy --manifest-path platform/joyeuse/Cargo.toml -- -D warnings` | **PASS** (1 warning: `unused dependency platform-api`) |
| Check `aarch64-unknown-none` | `cargo check --manifest-path platform/joyeuse/Cargo.toml --target aarch64-unknown-none` | **BLOCKED (ambiente)**: target `aarch64-unknown-none` non installato (`can't find crate for core`) |
| Isolamento git / regressioni | `git status -sb` | **PASS**: nessuna modifica a `platform/alioth/`, `platform/qemu-virt/`, `drivers/sm8250/` o `kernel/` |

Nessuna operazione su telefono (`adb`/`fastboot`) è stata eseguita. M3 non è stato implementato.

---

## 2. Problemi critici

**Nessuno.** Lo scheletro non contiene codice `unsafe`, non effettua accessi MMIO, non dipende da `drivers/sm8250/`, non inventa indirizzi fisici mancanti (`TIMER_FREQ_HZ`, `CONT_SPLASH_REGION`, `RAMOOPS_REGION`, `DRAM_BANKS` sono correttamente `None` / `&[]`) e non altera `alioth` né QEMU.

---

## 3. Problemi minori

1. **`facts.rs` — matching troppo permissivo (`model` / `compatible`):**
   - `model.contains("Redmi Note 9 Pro")` corrisponde anche a varianti fuori scope (`gram` / India), non solo a `joyeuse` (Global).
   - `compatible.contains("atoll")` e `compatible.contains("sm7125")` sono stringhe SoC-level condivise da altri dispositivi `miatoll`/SM7125 (`curtana`, `excalibur`, `gram`).
   - Impatto attuale basso (funzione non ancora usata in `boot.rs`), ma da stringere prima di M3.
2. **`platform/joyeuse/Cargo.toml` — dipendenza non ancora usata:**
   - `platform-api` genera `warning: unused dependency platform-api` in compilazione e `clippy`.
3. **`board.rs` — allineamento con `docs/HARDWARE-JOYEUSE.md`:**
   - `USB_DWC3_BASE = 0x0a60_0000` deriva da `androidboot.usbcontroller=a600000.dwc3` (corretto come base del controller), ma PHY/clock/reset restano `UNKNOWN`: già documentato, ma va mantenuto chiaro che non è ancora utilizzabile in M3.
   - `GICD_BASE`/`GICR_BASE` provengono da patch DTS SM7125 e coincidono con `alioth`: vanno comunque ricontrollati sul FDT reale di `joyeuse` in M4.
4. **Target `aarch64-unknown-none` non verificato in questo ambiente:**
   - Il codice usa correttamente `#![cfg_attr(not(test), no_std)]`, ma la compilazione effettiva per `aarch64-unknown-none` è `BLOCKED` finché il target non è installato (`rustup target add aarch64-unknown-none`).

---

## 4. Correzioni consigliate (prima di M3)

1. Stringere `facts::is_joyeuse_board_match` affinché riconosca esplicitamente `joyeuse` / `xiaomi,joyeuse` (e opzionalmente il token `sm7125`/`atoll` solo come *check di compatibilità SoC*, separato dall'identità della board).
2. Mantenere `platform-api` solo quando il primo trait di piattaforma viene effettivamente implementato, oppure rimuoverla temporaneamente per eliminare il warning.
3. Installare `aarch64-unknown-none` nell'ambiente di build per rendere riproducibile il `cargo check --target aarch64-unknown-none`.
4. Prima di creare `mmu.rs` / `boot.rs` (M3), completare la cattura read-only dal telefono reale per `/memory`, `/reserved-memory`, `cont_splash`, `ramoops`, `CNTFRQ_EL0` e `fastboot boot`.

---

## 5. Valutazione per punto

1. **Architettura e isolamento:** **OK** — `[workspace]` autonomo, isolato da root e da `sm8250`.
2. **Costanti in `board.rs`:** **OK** — nessuna costante inventata; valori `UNKNOWN` lasciati a `None`/`&[]`.
3. **Topologia CPU in `topology.rs`:** **OK** — 6× Cortex-A55 + 2× Cortex-A76 coerente con Kryo 465; ordinamento MPIDR correttamente segnalato come da verificare su device.
4. **Controlli in `facts.rs`:** **DA STRINGERE** (vedi problema minore #1).
5. **`no_std` e AArch64:** **OK a livello di sorgente**; build cross-target **BLOCKED** per target mancante nell'ambiente.
6. **Dipendenze Cargo e workspace:** **OK** (con 1 warning per `platform-api` non usata).
7. **Compatibilità con `kernel/`:** **OK** — rispecchia lo stesso pattern di `platform/alioth/` e `platform/qemu-virt/`.
8. **Riusabilità `platform/qemu-virt/`:** **OK come piano** — da verificare caso per caso su device in M4 (GICv3, timer, PSCI).
9. **Regressioni per `alioth` / QEMU:** **NESSUNA** — nessun file esistente di `alioth`, `qemu-virt`, `sm8250` o `kernel` è stato modificato.

---

## 6. Differenze rispetto alla proposta iniziale

- La proposta iniziale considerava sufficienti `model.contains("Redmi Note 9 Pro")` e `compatible.contains("atoll")` come match positivo in `facts.rs`. Questa revisione raccomanda di **separare** il match della board (`joyeuse` / `xiaomi,joyeuse`) dal match del SoC (`sm7125` / `atoll`) per evitare falsi positivi su `gram`/`curtana`/`excalibur`.
- La proposta iniziale non evidenziava la mancanza del target `aarch64-unknown-none` nell'ambiente di test locale.

---

## 7. Verdetto

**APPROVED WITH CHANGES** — La struttura M2 di `platform/joyeuse/` è pulita, sicura e non introduce regressioni. Prima di avviare M3 è sufficiente stringere `facts.rs`, risolvere il warning su `platform-api` quando opportuno e raccogliere i dati hardware mancanti (`DRAM`, `reserved-memory`, `cont_splash`, `ramoops`, `CNTFRQ_EL0`) dal dispositivo reale in modalità read-only.

---

## 8. Aggiornamento post-correzioni (branch `review/m2-joyeuse`)

Tutti i problemi minori segnalati sono stati risolti senza modificare `alioth`, `qemu-virt`, `drivers/sm8250/` o `kernel/` e senza avviare M3:

1. **`facts.rs` stretto a `joyeuse`:** `is_joyeuse_board_match` ora accetta solo entry NUL-separate `"xiaomi,joyeuse"` / `"joyeuse"` in `compatible` oppure il token `"joyeuse"` in `model`. Rifiuta esplicitamente `"Redmi Note 9 Pro"`, `"qcom,sm7125"`, `"qcom,atoll"`, `"xiaomi,miatoll"`, `"xiaomi,gram"`, `"xiaomi,alioth"` e `"linux,dummy-virt"`.
2. **`platform-api` rimossa temporaneamente da `platform/joyeuse/Cargo.toml`:** eliminato il warning `unused dependency`; verrà reintrodotta quando il primo trait di piattaforma sarà implementato.
3. **Cross-check `aarch64-unknown-none` eseguito:** `rustup target list --installed` ha confermato che `aarch64-unknown-none` è già installato. Dopo la rimozione di `platform-api`, `cargo check --target aarch64-unknown-none` passa con zero errori e zero warning.

| Controllo (post-correzioni) | Esito |
|---|---|
| `cargo test --manifest-path platform/joyeuse/Cargo.toml` | **PASS** (`3 passed; 0 failed`) |
| `cargo clippy --manifest-path platform/joyeuse/Cargo.toml -- -D warnings` | **PASS** (`0 warnings`) |
| `cargo check --manifest-path platform/joyeuse/Cargo.toml --target aarch64-unknown-none` | **PASS** (`0 warnings`) |

---

## 8. Follow-up dopo le correzioni M2

Questa sezione aggiorna i rilievi sopra, che descrivono lo stato precedente dello scheletro.

| Rilievo precedente | Stato aggiornato |
|---|---|
| Matching permissivo su modello/SoC | Corretto: match solo `xiaomi,joyeuse` o il model esatto del DTS pinato; `qcom,sm7125` e `qcom,atoll` da soli vengono rifiutati. |
| Dipendenza `platform-api` inutilizzata | Rimossa dal crate M2 finché non viene implementato un trait. |
| Costanti GIC e DWC3 esposte come runtime config | Rimosse; M2 non espone indirizzi MMIO runtime. Il DTS pinato può essere consultato, ma valori e condizioni di accesso vanno validati nel contesto della piattaforma futura. |
| Topologia 6×A55 + 2×A76 | Rimossa dal codice M2 perché il DTS usato in questa verifica dichiara otto CPU e non prova l'assegnazione fisica dei cluster o l'ordine MPIDR. |
| Target `aarch64-unknown-none` assente | Superato nell'ambiente corrente; il target risulta installato e `cargo check` è passato. |

**Verifica follow-up:** `cargo fmt --manifest-path platform/joyeuse/Cargo.toml -- --check`, `cargo test --manifest-path platform/joyeuse/Cargo.toml` (3 passati), `cargo clippy --manifest-path platform/joyeuse/Cargo.toml --all-targets -- -D warnings`, `cargo check --manifest-path platform/joyeuse/Cargo.toml --target aarch64-unknown-none` — tutti PASS. Nessun test su telefono.
