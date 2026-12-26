# Phases 36 and 37: final report

2026-12-25. POCO F3 (alioth), started from RAM only; nothing was written to its storage. The numbers follow the brief's list.

## 1. Summary

The phone, without Android, now downloads models over HTTPS through a computer on the cable, answers programs written for
OpenAI's API, records with its own microphone, drives its own loudspeaker and takes pictures with its own cameras. LFM3-Omni-2B
described a picture from the front camera rightly.

What it does not do: reach the internet without a computer (no Wi-Fi driver), keep a downloaded model after a restart, or hold a
spoken conversation that is known to work. Whole spoken turns ran on the phone alone, but no spoken question was answered rightly;
only a clip from a computer's loudspeaker, weaker than the room, was tried.

## 2, 3. Commits and branch

Start: private `main` `41960a61`. Work: `integration/phase36-37`, code as checked: `d56a4544`. Not merged into `main`, not pushed.

## 4. Phases 29 to 35

Finished and merged before the start; what they left open is in [`BASELINE.md`](BASELINE.md).

## 5. Phase 36

DHCP client, router, DNS, HTTP client, TLS 1.2 and 1.3 with certificate checks, random numbers from the chip's generator, downloads
that go on after a cut and are checked by SHA-256, Hugging Face names, an early check that the phone can run the file, the API with
its key, and limits on who is answered. Study only: Wi-Fi. Asking a server
elsewhere is a tested library with no screen or connection yet ([`REMOTE-INFERENCE.md`](REMOTE-INFERENCE.md)). The Q4_1 weight type was added, since common files hold it.

## 6. Phase 37

Sound engine, resampling, voice detection, speech while the reply is written, a companion page for the browser's microphone and
camera, the audio DSP started from the phone's own signed firmware, microphone, loudspeaker, spoken turn, and four camera sensors
with exposure and development. Prompts for writing down, translating and reading text. Studies: USB audio and cameras, sensors.

## 7. Modules

[`ARCHITECTURE.md`](../ARCHITECTURE.md), section 12, [`NETWORK-ARCHITECTURE.md`](NETWORK-ARCHITECTURE.md),
[`MULTIMEDIA-ARCHITECTURE.md`](../phase37/MULTIMEDIA-ARCHITECTURE.md).

## 8, 9. Builds and tests

`tools/verify-public.sh` on `d56a4544`, on an M5 MacBook Air: **33 of 33 stages pass, none blocked.**

| Stage | Result |
| --- | --- |
| Workspace tests | 2,356 passed, 0 failed, 54 left out (they need large models or a long time) |
| Platform tests | 75 passed |
| Storage tests | 263 passed, 5 left out |
| Builds | bare metal for QEMU and for the phone, no-std crates, Android library, lints for ARM and for x86-64 Linux |
| QEMU | ten runs: start, the same words as the reference, change of model, models and chats on disk |
| Others | reference numbers, faults on purpose, licences, known weaknesses, secrets, unsafe code, no writes to a device |

The first full run, on `958854e4`, was stopped after four failures: byte-wise loads in the Q4_1 kernel, a guard that no longer knew
a renamed register write, example addresses not yet allowed, and no Linux C compiler for the TLS library on a Mac. All were fixed.

## 10 to 14. Network

| Point | Result |
| --- | --- |
| DNS and internet | names are asked and answered through the relay; a missing name is reported in 0.1 s. The computer's own internet sharing was not tried |
| HTTPS | certificates checked against Mozilla's roots; refused without the date. Wrong names, expired and self-signed certificates are refused in host tests ([`HTTPS.md`](HTTPS.md)) |
| Downloads | files of 92 MB in 9.0 to 11.5 s, one gone on with after a cut, SHA-256 equal. A model the phone cannot run was stopped after 7 to 9 of 292 MB |
| OpenAI's program | 25 checks, no failures |
| USB speed | files up at about 17 MB/s (phase 29, not measured again); HTTPS downloads 8.0 to 10.2 MB/s |

## 15 to 18. Speech and pictures

| Point | Result |
| --- | --- |
| Speech to text | English right on clean clips; one Chinese clip right; **Malay not understood**; translation unreliable ([`SPEECH-RECOGNITION.md`](../phase37/SPEECH-RECOGNITION.md)). No partial results. Error rates not measured |
| Text to speech | works; slower than it plays on the phone, so longer replies have pauses |
| Conversation | first sound 8.9 s after a 1.6 s question sent as a file; with the phone alone the loudspeaker opened after 11.6 s |
| Pictures | question to whole answer 18 to 26 s with the phone's own camera; text in clean drawn signs is read rightly (on a computer) |

## 19 to 21. The phone's own hardware

| Part | State |
| --- | --- |
| Wi-Fi | not implemented. HakiOS shows it is possible on this phone; a large job ([`WIFI-FEASIBILITY.md`](WIFI-FEASIBILITY.md)) |
| Sound | microphone and amplifiers work; nobody has said whether the loudspeaker is heard. It is held very quiet, as the maker's protection program is not loaded |
| Cameras | main and front give pictures; ultra-wide and macro not tried; no person has looked at a picture |

## 22, 23. Memory, power and heat

Memory: [`MEMORY-BUDGET.md`](../phase37/MEMORY-BUDGET.md), measured on a computer or computed. In the camera and voice runs the chip was
at 43 to 52 C. No long run of the new functions was made. **Power was not measured**: the cable was in.

## 24. What hardware or its owner holds up

Someone to listen, speak and look at the pictures; the volume keys; a place to keep files on the phone; the computer's internet
sharing; a run on battery. USB microphones and cameras need the phone as USB host, which is not implemented.

## 25. Open faults

- No spoken question answered rightly yet (above).
- The main loop's longest turns are 14 to 173 ms in normal use and were up to 2 s around stopping a spoken reply; the aim was 20 ms.
- The camera's memory (32.4 MiB) is kept until a restart. Its SMMU context is off afterwards, but not exactly as it was found.
- A sensor's clock settings stay configured, with their branches off.
- The page's Stop for sound and the companion page were not tried in a browser against the phone.

## 26. To do it again

```sh
tools/verify-public.sh                                   # every check
python3 -c "import sys; sys.path.insert(0, 'tools/phase36'); from relay import Relay; Relay('192.168.77.2'); input()"
                                                         # the way out for bmllm.net_role=helper
python3 tools/phase36/openai_client.py                   # the API, with OpenAI's program
python3 tools/companion/companion.py                     # the browser's microphone and camera
```

Images for the microphone and the cameras: [`INTERNAL-AUDIO.md`](../phase37/INTERNAL-AUDIO.md) and
[`INTERNAL-CAMERA.md`](../phase37/INTERNAL-CAMERA.md). They hold files of your own phone and must not be shared.

## 27. Phase 38, proposed

1. A person speaking to the phone; then the noise floor, the level and the length of a turn.
2. Wi-Fi: the chip's identity over PCIe, then its firmware, then a WPA2 station.
3. A place on the phone where files may be kept, agreed with its owner first.
4. For applications: one owner for each of microphone, camera, speaker and network, asked for by name, with a mark while in use; time
   limits for each step; and speech made faster than it plays, or a smaller voice.

## Evidence

"Device" is bare metal on the phone. "Alone" means without a computer's help beyond power and the start.

| Feature | Implemented | Host tested | Emulated | Android | Device | Host-assisted | Alone | Speed | Limits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| HTTPS downloads | yes | yes | no | no | yes | yes | no | single runs | in memory only |
| Internet sharing of the computer | yes | yes | no | no | no router tried | - | - | no | |
| API as OpenAI's | yes | yes | no | no | yes | client on the computer | - | no | plain HTTP on the cable |
| Asking a server elsewhere | library only | yes | no | no | no | - | - | no | not connected to anything |
| Wi-Fi | no | - | - | - | - | - | - | - | study |
| Speech by files | yes | yes | no | no | yes | yes | no | single runs | |
| Browser microphone and camera | yes | yes | no | no | no | - | no | no | |
| Phone's microphone | yes | yes | no | no | yes | no | yes | levels | wrong answers so far |
| Phone's loudspeaker | yes | yes | no | no | driven, not heard | no | yes | no | very quiet |
| Main and front camera | yes | yes | no | no | yes | no | yes | single runs | not looked at by a person |
| Ultra-wide and macro camera | yes | yes | no | no | no | - | - | no | |
| Reading text in pictures | yes | yes | no | no | no | - | - | no | clean print only |
| USB audio, USB camera, motion sensors | no | - | - | - | - | - | - | - | studies |
| Buttons | yes | yes | no | no | no | - | - | no | needs a hand |
