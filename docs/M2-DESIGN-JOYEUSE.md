# M2 — architettura `platform/joyeuse/`

**Stato:** proposta e scheletro host-testabile; nessun servizio hardware implementato
**Target:** Xiaomi Redmi Note 9 Pro, codename `joyeuse`; board DTS `xiaomi,joyeuse`, SoC compatible `qcom,sm7125`
**Fonti hardware:** mainline Linux commit [`a79543c10b2022bbe6bc557a4c2f945f3b959e9e`](https://github.com/torvalds/linux/commit/a79543c10b2022bbe6bc557a4c2f945f3b959e9e); i dettagli e i limiti sono in [`HARDWARE-JOYEUSE.md`](HARDWARE-JOYEUSE.md).
**Baseline software:** fork commit `658faf7057f20fbd82d7a8eeaf0be502d547dc3e`.

## 1. Decisione architetturale

`platform/joyeuse` è un crate Rust `no_std` autonomo, host-testabile e non membro del workspace root. In M2 non dipende dal crate `drivers/sm8250`, non esegue MMIO e non contiene `unsafe`. Il suo compito è tenere isolati i futuri servizi board-specific e rendere testabili i piccoli dati puri di identificazione.

Il crate non è ancora collegato al binario `kernel`: il kernel continua ad avere solo i percorsi QEMU e alioth. L’integrazione dell’entry point e la selezione del target sono lavoro M3, dopo la raccolta del contratto di boot. Questa scelta mantiene invariati i percorsi esistenti e impedisce che una build joyeuse venga scambiata per un target già avviabile.

```text
kernel/
  ├─ platform/qemu-virt   # emulazione invariata
  ├─ platform/alioth      # POCO F3 / SM8250 invariato
  └─ platform/joyeuse     # nuovo confine SM7125, inizialmente disconnesso
```

## 2. Layout M2 esistente

```text
platform/joyeuse/
  Cargo.toml               # crate standalone con workspace proprio
  Cargo.lock               # risoluzione locale del crate standalone
  src/lib.rs               # crate no_std; nessun MMIO o unsafe
  src/board.rs             # identity string e campi runtime non disponibili come None
  src/facts.rs             # matching puro della board, coperto da test host
  src/topology.rs          # conteggio logico dichiarato dal DTS, senza cluster/MPIDR
```

`SOURCE-VERIFIED`: la board DTS upstream dichiara `model = "Xiaomi Redmi Note 9 Pro (Global)"`, compatible `xiaomi,joyeuse` e `qcom,sm7125`. Il DTS comune include otto nodi CPU abilitati via PSCI. Questo non è `DEVICE-TESTED` e non definisce l’entry state o una mappatura MPIDR.

Il matching rifiuta i soli compatible generici `qcom,sm7125` e `qcom,atoll`: non sono identificatori sufficienti della board joyeuse. Il conteggio CPU nel modulo `topology` è esclusivamente bookkeeping sul numero di nodi della sorgente; non codifica big.LITTLE, frequenze, cluster o affinity ID.

## 3. File da creare o modificare nelle milestone successive

| File / area | Milestone | Scopo e prerequisito |
|---|---|---|
| `platform/joyeuse/src/boot.rs` | M3 | Contratto d’ingresso e raccolta dei registri architetturali; prima servono formato immagine, EL, registri argomento, MMU/cache state e DTB effettivi. |
| `platform/joyeuse/src/memory.rs` e `mmu.rs` | M3 | Parsing delle memory bank e riservate, allocator/MMU; servono DTB firmware-matched e regole di memoria sicura. Nessuna mappa fissa prima delle fonti. |
| `kernel/Cargo.toml` | M3 | Feature e dipendenza esplicite per selezionare la piattaforma joyeuse; mantenere target e feature QEMU/alioth indipendenti. |
| `kernel/src/main.rs`, `kernel/src/lib.rs` o dispatch equivalente | M3 | Collegare il kernel al crate solo quando entry e linking sono definiti; includere controllo per selezioni board incompatibili. |
| `kernel/linker.ld` e `kernel/build.rs` | M3 | Modificare solo se il contratto immagine e il posizionamento sono accertati; niente address preso da alioth. |
| `platform/joyeuse/src/gic.rs`, `timer.rs` | M4 | Binding e servizio GIC/timer. Il DTS mainline dichiara GICv3 e timer ARM, ma frequenza, accesso EL, redistributor e IRQ live devono essere riconciliati prima dell’uso. |
| `platform/joyeuse/src/console.rs` (o `uart.rs`) | M4 | Console iniziale soltanto se UART/pinmux/clock sono verificati. In caso contrario il design deve scegliere un altro canale documentato senza inventarne uno. |
| `platform/joyeuse/src/display.rs` | M5 | Solo eventuale framebuffer già fornito dal bootloader; base/formato/ownership/cache verificati prima di scrivere pixel. Nessuna inizializzazione DSI in questa fase. |
| `platform/joyeuse/src/input.rs` e driver dedicato | M5 | Solo dopo identificazione controller, bus, IRQ, reset e alimentazioni nel DTS corretto. |
| `platform/joyeuse/src/storage/` e adattatori | M6 | Path read-only iniziale; prima identificare UFS/SD, stato firmware, DMA/IOMMU e finestra controllore. Riutilizzare i trait e filesystem generici. |
| `kernel/src/infer.rs` / selezione backend | M7–M8 | Collegare prima scalar, poi backend AArch64 con feature rilevate; richiede validazione numerica e test target separati. |

Non si propone un crate generico `sm7125` in M2: il progetto supporta un solo device e non ha ancora dimostrato quali driver possano essere condivisi con altre implementazioni SM7125. I driver strettamente board-specifici possono restare nel crate piattaforma; un crate driver separato si giustifica quando esiste un’interfaccia riusabile verificata.

## 4. Componenti riusabili

| Componente | Decisione |
|---|---|
| `crates/inference-core`, `compute`, `model-format`, `tokenizer`, `exec-graph`, `platform-api`, telemetry, benchmark, TUI | Riutilizzare senza inserire accessi hardware o matematica specifica joyeuse. |
| `backends/scalar` | Conservare come riferimento numerico e fallback. |
| `backends/aarch64` | Candidato per M7; verificare feature detection e parity su ARM64 reale. La sola compilazione non dimostra l’esecuzione delle istruzioni opzionali. |
| `crates/storage-api`, `block-device`, `gpt`, `fs-fat32`, `fs-exfat`, `fs-mount`, `model-store` | Riutilizzare le astrazioni e parti read-only dopo aver collegato un backend device con limiti DMA e storage verificati. |
| `drivers/framebuffer`, `drivers/input`, `touch-transform`, `usb-acm` | Riutilizzare soltanto interfacce e componenti protocol-level compatibili. Il binding hardware e la sequenza di inizializzazione richiedono evidenza joyeuse. |
| `platform/qemu-virt` | Mantenerlo per emulazione e test generici; non usarlo come prova di compatibilità joyeuse. |
| `platform/alioth`, `drivers/sm8250` | Lasciarli come baseline e riferimento di architettura. Non importarli automaticamente nel crate joyeuse. |

## 5. Vincoli per le implementazioni M3–M8

- M3 non definisce un’immagine né un load address finché il boot chain joyeuse non è documentato. Non lanciare payload sul device in automatico.
- M3 gestisce memoria solo dalle informazioni del DTB effettivamente ricevuto; se mancano mappe o riservate sicure, arrestare l’inizializzazione invece di usare valori alioth o dati generici.
- M4 mantiene SMP disabilitato finché PSCI e affinity mapping non sono verificati. Nessun IRQ ID copiato da alioth.
- M5 non inizializza il pannello direttamente; framebuffer handoff e touch sono due verifiche distinte.
- M6 non scrive su storage; se il controller non può essere usato in modo read-only e senza interferire con firmware o dati Android, il caricamento modello resta bloccato.
- M7/M8 partono dalla correttezza scalar e usano solo feature ARM rilevate al runtime. Thermal safety e misure sostenute devono precedere benchmark di prestazioni.
- Ogni blocco `unsafe` hardware futuro deve documentare invarianti, limiti, mapping e prove nella documentazione di sicurezza del repository.

## 6. Stato e verifica di M2

- `SOURCE-VERIFIED`: identity string joyeuse/SM7125 e otto nodi CPU nel DTS mainline indicato sopra.
- `HOST-TESTED`: `cargo test --manifest-path platform/joyeuse/Cargo.toml` — 3 test superati.
- `HOST-TESTED`: `cargo fmt --manifest-path platform/joyeuse/Cargo.toml -- --check` e `cargo clippy --manifest-path platform/joyeuse/Cargo.toml --all-targets -- -D warnings` — superati.
- `UNKNOWN`: firmware-matched DTB, boot contract, memoria live, GIC/timer runtime, UART, display handoff, touch e storage runtime.
- `BLOCKED`: collegare il crate al kernel come target avviabile resta bloccato dal contratto d’ingresso e dalla mappa memoria mancanti.

**Esito M2: completato** per proposta e scheletro host-only. Confini e file futuri sono definiti; nessun percorso QEMU/alioth è stato modificato; il crate joyeuse passa test host puri e clippy. M2 non attesta un kernel avviabile e non ha eseguito operazioni sul telefono. La fonte principale resta il DTS mainline, non verificato rispetto al firmware installato.
