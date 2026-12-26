# Phase 36: hardware validation

Phone: POCO F3 (alioth), started from RAM, nothing written to its storage. Dates are 2026-12-25. Scripts and raw logs are kept
outside the repository; the relay used is `tools/phase36/relay.py`.

| Check | Result | Class |
| --- | --- | --- |
| Hardware random generator: 256 KiB, bits and bytes counted | 52.5 ms, 1,049,240 ones of 2,097,152 bits; each byte value 939 to 1129 times | VERIFIED ON BARE-METAL DEVICE |
| `client` role with no DHCP server on the cable | says that it has no address, keeps running, gives the computer none | VERIFIED ON BARE-METAL DEVICE |
| Https without the date | refused at once, with the reason | VERIFIED ON BARE-METAL DEVICE |
| A date in 1970 from the page | refused | VERIFIED ON BARE-METAL DEVICE |
| Host name that does not exist | reported, but only after 31 s of new tries | VERIFIED ON BARE-METAL DEVICE |
| `stories260K.gguf`, 1,185,376 bytes, from huggingface.co | size known after 0.83 s, loaded in 0.8 s, SHA-256 equal to the one the server names | VERIFIED HOST-ASSISTED |
| `SmolLM2-135M-Instruct-Q4_0.gguf`, 91,893,088 bytes, all connections cut at 31,674,611 bytes | gone on by itself, 11.5 s in all, SHA-256 equal | VERIFIED HOST-ASSISTED |
| `SmolLM2-135M-Instruct.Q4_0.gguf` (QuantFactory), 91,726,912 bytes, no cut | 9.8 s, SHA-256 equal | VERIFIED HOST-ASSISTED |
| That file chosen on the page, then a question | loaded within 1 s, "The capital of France is Paris", 7 tokens | VERIFIED ON BARE-METAL DEVICE |
| `tools/phase36/openai_client.py` with `openai` 2.48.0 against the phone, SmolLM2-135M built in | 25 checks, 0 failures: key, model list, chat, system message, earlier turns, streaming, stop, limits, a client that leaves, two at once, the user's own chat beside it, a revoked key; no key on the console | VERIFIED ON BARE-METAL DEVICE |

**Host-assisted** means: the phone's own TCP/IP, DNS client, TLS, certificate check, HTTP and SHA-256 did the work. A program on
the computer answered the names it allows and passed the encrypted bytes on (`bmllm.net_role=helper`). It cannot read or change
them unnoticed.

Later the same day, build `d56a4544`, relay as above:

| Check | Result | Class |
| --- | --- | --- |
| Host name that does not exist | reported after 0.1 s; the 31 s above are fixed | VERIFIED HOST-ASSISTED |
| `gemma-3-270m-it-Q8_0.gguf`, a kind the engine does not have | paused after 1.7 s and 9.0 of 291.5 MB, with the reason | VERIFIED HOST-ASSISTED |
| The file with Q4_1 tensors that was refused before | 9.0 s, SHA-256 equal; loaded, answered at 106 tokens a second | VERIFIED ON BARE-METAL DEVICE |

## Found on the way

- A computer that gives itself a 169.254 address takes a new one now and then, so an image with a fixed gateway in that range
  stopped working. The `helper` role came from this.
- The second file has three tensors in Q4_1, which the engine does not have. The phone refused to load it, correctly, after the
  download. "Q4_0" in a file's name does not say that all its tensors are Q4_0.

## Not verified

- A way out through the operating system's own internet sharing, on macOS or Linux (`client` role with a router).
- Any network without a computer: there is no Wi-Fi driver (`WIFI-FEASIBILITY.md`).
- A download that is larger than the phone's free memory; files are kept in memory only.
