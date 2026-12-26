# Phase 36 and 37: where they began

2026-12-25. Start: private `main` at `41960a61`; work on `integration/phase36-37`.

| Earlier work | State at the start |
| --- | --- |
| Phases 29 to 35 | finished and merged; the full check had passed in all 33 stages. Reports: [status](../STATUS.md) and the pages of each phase |
| Files on the phone | in memory only. Permanent storage was not reached: nothing may write to the phone's storage |
| DSP | not usable without Android: no firmware in the repository |

What was there to build on:

| Area | Found | Missing |
| --- | --- | --- |
| Network | smoltcp over USB Ethernet, a DHCP server for one computer, the web page with a six-digit code, WebDAV | DHCP client, router, DNS, an outgoing connection, TLS, a clock, a random source |
| API | the page's own `/api/` | an interface other programs know |
| Sound | sounds as files in, replies as WAV out, through the web page | a sound engine, recording, the phone's own parts |
| Pictures | files through the web page | a camera, by any way |

Speed over USB before this work is in [`phase29/PHONE.md`](../phase29/PHONE.md).
