# Memory of a multimodal chat

Date: 2026-12-25. HOST MEASUREMENT of the engine's heap, counted by the allocator, 4 threads, 16-bit K/V, a chat of
2048 tokens: `cargo test -p tui --release --test lfm3_memory -- --ignored --nocapture`. Not the phone's memory map.

| Held while the model is loaded | MiB |
| --- | --- |
| text model file, Q4_0 | 1001 |
| encoders and voice file (repacked in place) | 258 |
| K/V of the chat | 45.2 |
| scratch | 3.3 |
| all, as counted | 1321 |

| Above that, while at work | peak MiB | stays |
| --- | --- | --- |
| a sound of 4 s | 15.8 | 0.4 |
| a sound of 60 s | 25.3 | 5.5 |
| a picture of 1024 x 1024 | 27.1 | none |
| a short sentence said | 26.9 | none |
| 200 characters said | 38.7 | none |
| a reply said while it is written | 32.4 | none |

The encoders and the voice are built for each use and freed after it, so their peaks do not add up: only one part runs
at a time. The sound of a reply is kept until the next turn: 48 000 bytes a second, at most 5.5 MiB, and the web
server copies it into each answer to `/api/said`. A recording on its way up is at most 1.9 MB, a picture 6 MiB.

100 turns of question and spoken reply ended with the same engine figures and sound sizes as the first.

## The spoken conversation on the phone (`bmllm.voice=on`)

Counted from the code, **not measured**.

| Buffer | At most |
| --- | --- |
| the recording, 16 kHz, reserved while listening, then handed to the model | 960 000 bytes |
| reply sound resampled and kept ready for the loudspeaker (0.5 s at 48 kHz) | about 48 000 bytes |
| a block on its way to the DSP | 1 920 bytes |
| the DSP's stream buffers (static, there with or without voice) | 65 536 bytes |

Added to them: the resamplers' tables, and the reply's WAV in the chat (48 000 bytes a second, as above), dropped when
the turn ends. On the host, 100 turns in a row left the voice's buffers empty.

## The chat screen's camera (`bmllm.camera=on`)

Computed from the code, not measured on the phone.

| | Size | Held |
| --- | --- | --- |
| the frames' buffer for the device: two slots of 16 MiB and guards | 32.4 MiB | from the first opening until restart; one only |
| a copy of a frame being developed | one frame of the mode, at most 16 MiB | one turn |
| the live view's picture | at most 3 bytes a pixel of half the view's width and height | while open |
| the taken picture | at most 0.75 MiB | until its question, then as any picture |

The buffer is taken from the heap at the first opening and kept, since a device that was not stopped could still write to
it. Without the boot word nothing is taken. A model's memory estimate is made before it, so a model that only just fits
may leave no room: the camera then fails to open and says so.
