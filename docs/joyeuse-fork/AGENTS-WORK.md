Ruoli, responsabilità e coordinamento degli agenti AI

Progetto: Baremetal LLM – Xiaomi Redmi Note 9 Pro (joyeuse)
Repository upstream: https://github.com/quanliew28/baremetal.llm
Repository fork: https://github.com/testatanucleare13-create/joyeuse-baremetal.llm

Base tecnica di riferimento:

    Branch: review/m2-joyeuse

    Commit M2: ea475fc88d7ecb45dd10a77cdf941aba972bd131

1. Obiettivo del documento

Questo documento definisce l'organizzazione del lavoro tra gli agenti AI coinvolti nello sviluppo del porting bare-metal.

Ogni agente deve avere:

    un ruolo preciso;

    responsabilità definite;

    attività assegnate;

    file e directory di competenza;

    limiti operativi;

    criteri di completamento;

    modalità di consegna del lavoro.

Non devono esserci sovrapposizioni incontrollate o modifiche concorrenti agli stessi file.

Il progetto deve avanzare per fasi verificabili, mantenendo la compatibilità con il progetto upstream.
2. Regole generali obbligatorie

Queste regole valgono per tutti gli agenti.
2.1 Target hardware

Il dispositivo target di questo porting è esclusivamente:
Proprietà	Valore
Dispositivo	Xiaomi Redmi Note 9 Pro
Codename	joyeuse
SoC	Qualcomm Snapdragon 720G
Platform	SM7125
GPU	Adreno 618
Architettura	AArch64

Non confondere joyeuse con miatoll, gram, alioth o altri dispositivi Xiaomi.
2.2 Compatibilità upstream

Il progetto deve preservare il supporto esistente per:

    alioth – Qualcomm SM8250;

    QEMU – qemu-virt.

Non riutilizzare automaticamente configurazioni hardware di SM8250 su SM7125.

Ogni driver, indirizzo MMIO, configurazione interrupt o impostazione di memoria deve essere verificato per la piattaforma interessata.
2.3 Sicurezza del dispositivo

È vietato, senza autorizzazione esplicita dell'utente:

    Flashare partizioni.

    Cancellare partizioni.

    Formattare storage.

    Sbloccare o ribloccare il bootloader.

    Modificare firmware.

    Modificare partizioni Android.

    Avviare kernel sperimentali.

    Eseguire operazioni persistenti sul dispositivo.

Nessun agente deve eseguire operazioni distruttive o potenzialmente irreversibili.

Le ispezioni fisiche devono essere chiaramente read-only e autorizzate.
2.4 Sicurezza Git

È vietato:

    Eseguire git reset --hard.

    Eseguire git clean.

    Eseguire checkout forzati.

    Eliminare modifiche non attribuibili.

    Usare git add . indiscriminatamente.

    Usare git commit -a.

    Eseguire commit senza autorizzazione.

    Eseguire push senza autorizzazione.

    Eseguire merge senza autorizzazione.

Ogni agente deve lavorare in una directory o worktree indipendente.
2.5 Evidenze tecniche

Ogni affermazione tecnica deve essere classificata:

    UNKNOWN: informazione non verificata.

    SOURCE-VERIFIED: confermata da sorgenti precise.

    HOST-TESTED: verificata su host.

    EMULATED: verificata in emulazione.

    DEVICE-OBSERVED: osservata sul dispositivo reale.

    DEVICE-TESTED: testata su hardware reale.

    BLOCKED: verifica impossibile o bloccata.

Non trasformare una dichiarazione DTS in una prova di funzionamento hardware.
3. Assegnazione degli agenti
3.1 Codex – Implementazione e sviluppo tecnico

Ruolo: sviluppatore principale.

Codex è responsabile dell'implementazione software, dei test e della manutenzione tecnica del porting.
Responsabilità

    Analizzare il codice esistente.

    Comprendere l'architettura upstream.

    Implementare le funzionalità assegnate.

    Mantenere il codice modulare e compatibile con no_std quando richiesto.

    Eseguire i test pertinenti.

    Aggiornare la documentazione tecnica.

    Preparare rapporti di implementazione.

    Correggere i problemi individuati dalle revisioni, previa assegnazione.

Task attuale

M1 – Device Inventory

Codex deve:

    investigare l'hardware di joyeuse;

    studiare il boot environment;

    verificare CPU e topologia;

    ricostruire la memoria;

    investigare interrupt e timer;

    identificare display e touchscreen;

    investigare UART e USB;

    verificare UFS e storage;

    documentare le caratteristiche del firmware;

    identificare le condizioni necessarie per un futuro boot bare-metal.

File di competenza

    docs/M1-DEVICE-INVENTORY.md

    docs/BOOT-ENVIRONMENT-JOYEUSE.md

    docs/MEMORY-MAP-JOYEUSE.md

    docs/HARDWARE-JOYEUSE.md

    ROADMAP.md, solo per aggiornamenti relativi al task assegnato.

Limitazioni

Durante M1 Codex NON deve:

    implementare M3;

    scrivere codice di boot;

    aggiungere driver MMIO;

    inizializzare periferiche;

    inventare registri o indirizzi;

    modificare il supporto alioth;

    modificare il target QEMU;

    effettuare operazioni persistenti sul telefono.

Codex non può creare commit o fare push autonomamente.
3.2 Antigravity – Ricerca e analisi indipendente

Ruolo: ricercatore hardware e firmware.

Antigravity deve lavorare indipendentemente da Codex.

Il suo compito principale è verificare le informazioni tecniche e individuare eventuali errori, lacune o assunzioni.
Responsabilità

    Ricercare sorgenti Xiaomi specifiche per joyeuse.

    Analizzare kernel e device tree.

    Individuare le configurazioni SM7125.

    Analizzare il boot chain Qualcomm.

    Verificare le informazioni sul bootloader.

    Studiare le configurazioni RAM e reserved-memory.

    Verificare le dichiarazioni relative a GIC e timer.

    Identificare controller e periferiche.

    Confrontare fonti differenti.

    Individuare incompatibilità con le informazioni già documentate.

Metodo di lavoro

Per ogni informazione deve indicare:

    URL della sorgente.

    Repository.

    Commit esatto.

    Percorso del file.

    Nodo DTS o simbolo interessato.

    Significato tecnico.

    Livello di evidenza.

    Eventuali limitazioni.

Deliverable

Rapporti di ricerca indipendenti, ad esempio:

    docs/research/ANTIGRAVITY-BOOT-RESEARCH.md

    docs/research/ANTIGRAVITY-MEMORY-RESEARCH.md

    docs/research/ANTIGRAVITY-HARDWARE-RESEARCH.md

I nomi effettivi dei documenti devono essere concordati prima della creazione.
Limitazioni

Antigravity NON deve:

    modificare la directory di Codex;

    sovrascrivere i suoi documenti;

    implementare codice M3;

    integrare autonomamente le proprie conclusioni nel branch di Codex;

    modificare alioth o QEMU;

    fare commit o push senza autorizzazione.

Antigravity deve fornire risultati indipendenti, non duplicare il lavoro di implementazione di Codex.
3.3 GitHub Copilot – Revisione e controllo qualità

Ruolo: revisore indipendente.

Copilot deve verificare il lavoro degli altri agenti.
Responsabilità

    Revisionare il codice.

    Verificare la correttezza dell'architettura.

    Cercare regressioni.

    Controllare la compatibilità upstream.

    Verificare la qualità della documentazione.

    Controllare i test.

    Analizzare i diff Git.

    Verificare che i commit contengano esclusivamente i file autorizzati.

Revisione M1

Copilot deve controllare:

    attendibilità delle fonti;

    correttezza delle conclusioni;

    distinzione tra dati dichiarati e dati osservati;

    completezza dell'inventario;

    coerenza tra documentazione e codice;

    rispetto dei vincoli di sicurezza.

Deliverable

docs/M1-REVIEW-COPILOT.md

Il rapporto deve indicare:

    APPROVED;

    APPROVED WITH CHANGES;

    REJECTED.

Ogni problema deve essere accompagnato da motivazione e riferimento preciso.
Limitazioni

Copilot non deve:

    riscrivere autonomamente l'architettura;

    modificare il lavoro di Codex senza assegnazione;

    effettuare commit o push senza autorizzazione;

    dichiarare test eseguiti senza averli effettivamente eseguiti.

Se non dispone del terminale, deve dichiararlo chiaramente.
3.4 ChatGPT – Coordinamento e architettura

Ruolo: coordinatore tecnico del progetto.

ChatGPT deve aiutare l'utente a mantenere una visione complessiva del progetto.
Responsabilità

    Preparare i task per gli agenti.

    Definire i criteri di completamento.

    Controllare la coerenza con la roadmap.

    Confrontare i rapporti dei diversi agenti.

    Individuare contraddizioni.

    Analizzare problemi architetturali.

    Preparare prompt tecnici.

    Aiutare nella gestione Git.

    Valutare i rischi delle operazioni sul dispositivo.

    Proporre la fase successiva.

ChatGPT non deve considerare completato un task soltanto perché un agente dichiara di averlo completato.

Le conclusioni devono essere supportate da risultati verificabili.
3.5 Utente – Proprietario e responsabile delle autorizzazioni

L'utente mantiene il controllo finale.

Solo l'utente autorizza:

    modifiche architetturali importanti;

    operazioni sul dispositivo;

    operazioni persistenti;

    commit;

    push;

    merge;

    pubblicazione delle release;

    passaggio alla fase successiva della roadmap.

Gli agenti devono fermarsi quando è necessaria una decisione dell'utente.
4. Organizzazione dei repository

Ogni agente deve utilizzare un ambiente indipendente.

Struttura consigliata:

projects/
│
├── baremetal-main/
│   └── Repository principale
│
├── baremetal-codex/
│   └── Lavoro di Codex
│
├── baremetal-antigravity/
│   └── Lavoro di Antigravity
│
└── baremetal-review/
    └── Revisione indipendente

I branch devono essere separati.

Esempio:

main
│
├── review/m2-joyeuse
│
├── codex/m1-device-inventory
│
├── antigravity/m1-hardware-research
│
└── review/m1-validation

Non è obbligatorio utilizzare esattamente questi nomi, ma ogni attività deve avere un branch identificabile.
5. Flusso di lavoro obbligatorio

Ogni attività deve seguire questo processo.
Fase 1 – Assegnazione

Il coordinatore definisce:

    obiettivo;

    responsabile;

    directory;

    branch;

    file autorizzati;

    file esclusi;

    criteri di completamento.

Fase 2 – Verifica iniziale

L'agente controlla:

git status --short --branch
git branch --show-current
git log -1 --oneline
git remote -v

Se il branch o il commit non corrispondono alle istruzioni, deve fermarsi.
Fase 3 – Esecuzione

L'agente svolge esclusivamente il task assegnato.

Non deve anticipare attività successive.
Fase 4 – Test

Esegue i test pertinenti e registra i risultati reali.
Fase 5 – Consegna

Produce:

    elenco file modificati;

    descrizione del lavoro;

    fonti;

    risultati dei test;

    problemi residui;

    elementi UNKNOWN.

Fase 6 – Revisione

Un agente diverso verifica il risultato.
Fase 7 – Approvazione

L'utente valuta il rapporto e autorizza eventuali modifiche successive.
Fase 8 – Integrazione

L'integrazione nel branch principale avviene soltanto dopo revisione e autorizzazione.
6. Formato obbligatorio dei rapporti

Ogni agente deve terminare il proprio lavoro con questo schema:

TASK:
RESPONSABILE:
DIRECTORY:
BRANCH:
HEAD INIZIALE:
HEAD FINALE:

OBIETTIVO:
- ...

LAVORO ESEGUITO:
- ...

FILE MODIFICATI:
- ...

FILE NON MODIFICATI:
- ...

FONTI:
- ...

EVIDENZE:
- ...

TEST ESEGUITI:
- ...

RISULTATI:
- ...

PROBLEMI:
- ...

UNKNOWN:
- ...

BLOCKED:
- ...

COMMIT:
- Non eseguito, salvo autorizzazione.

PUSH:
- Non eseguito, salvo autorizzazione.

RACCOMANDAZIONE:
- ...

7. Stato attuale del progetto

Il progetto dispone già di una base M2.

Commit di riferimento:

ea475fc88d7ecb45dd10a77cdf941aba972bd131

Branch:

review/m2-joyeuse

M2 comprende:

    struttura del workspace platform/joyeuse;

    definizione della piattaforma;

    identificazione del dispositivo;

    topologia CPU;

    documentazione architetturale;

    revisione indipendente.

M2 non rappresenta un kernel avviabile e non dimostra che il dispositivo possa già eseguire il runtime bare-metal.
8. Priorità operative

L'ordine di lavoro è:

    Stabilizzare e completare la documentazione di progetto.

    Verificare M2 e preservare la base upstream.

    Completare M1 con Codex.

    Far verificare le evidenze ad Antigravity.

    Far revisionare i risultati a Copilot.

    Ottenere l'approvazione dell'utente.

    Solo successivamente pianificare M3.

Nessun agente può saltare una fase.
9. Principio fondamentale

Un agente, un compito, un ambiente di lavoro, un risultato verificabile.

La qualità e la sicurezza sono più importanti della velocità.

Ogni decisione tecnica deve essere tracciabile. Ogni modifica deve essere motivata. Ogni risultato deve poter essere verificato.

L'obiettivo finale è realizzare un runtime LLM bare-metal funzionante su joyeuse, senza sacrificare la compatibilità con alioth e QEMU e senza mettere a rischio il dispositivo.