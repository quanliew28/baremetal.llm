# Phase 37 on the phone

POCO F3 (alioth), RAM-only boots. Newest first.

## 2026-12-25: a spoken question, a spoken reply (VERIFIED HOST-ASSISTED)

Commit `0ac44de9`, CPU, LFM3-Omni-2B Q4_0 from the read-only DSU image. The sounds are recorded test files sent over
the cable; no live microphone. The model, the writing and the speech all ran on the phone. Runs `voice2` 15:57 and
16:02.

| What | Result |
| --- | --- |
| "Write down exactly what is said", 3.7 s of sound | "The train to the airport leaves at half past nine from platform four.", right; first word after 4.4 s, all after 5.3 s |
| "Answer what is said", 1.6 s of sound, reply spoken | "The capital of France is Paris."; first sound after 8.9 s, which includes the pause for cooling after the reply before |
| a reply of two sentences, spoken (text question) | first sound 10.9 s, 13.7 s of sound, 8.5 s of pauses |
| stop, while writing with speech asked for | 0.98 s and 1.26 s |
| longest turn of the main loop | 150 ms in the spoken turn; 1,674 and 1,972 ms around the stop |

The phone makes speech slower than it plays: replies of more than one sentence have pauses. The first run found that
speech asked for in the cooling pause was refused; it now waits (`0ac44de9`).

## 2026-12-25: the loudspeaker's amplifiers answer (VERIFIED ON BARE-METAL DEVICE)

`bmllm.speaker=1`, commit `b9b94d57`: both CS35L41 read over our own I2C, id 0x35a40, revision 0xb2, then reset again.
No sound was made.

## 2026-12-25: the audio DSP starts without Android (VERIFIED ON BARE-METAL DEVICE)

Runs `adsp1` (steps 1 to 4), `adsp6` and `adsp8`, commits `5961186b` and later. The firmware is the phone's own signed
image, inside a private test image; the secure world authenticated it.

| Step | Result |
| --- | --- |
| 3, 4 | the header taken by the secure world; 37 MiB written and read back |
| 6 | the DSP says it is up; asked to stop, it stops; the secure world shuts it down |
| 7 | GLINK channels open |
| 8 | ten audio services give their versions |

`speaker=2`: both amplifiers set up muted, each setting read back.

## 2026-12-25: microphone registers and a tone (VERIFIED ON BARE-METAL DEVICE)

- `mic=1`: with the DSP's votes and clocks the TX and VA macros and the SoundWire master (version 0x01050001) can be
  read.
- `speaker=3`: one second of 1 kHz at -20 dBFS, -40 dB digital, gain 0, boost off, was fed to the loudspeaker and taken;
  no protection bit; everything put back. **Whether it can be heard is not known.**

## 2026-12-25: the camera's look hung the core; found and fixed

`cam=1` stopped for good in the scan of the applications SMMU, four times. The compiler had made `ldr w, [x], #4` of
the loop. The hypervisor traps these registers, and a trapped load with write-back carries no description of the access
(ESR_EL2.ISV = 0), so it was never completed. That this is the cause is inferred from the instruction and shown by the
run after the fix, below. The audio DSP's and the USB code's scans of the same registers had plain loads by chance. All
three now use `platform/alioth/src/mmio.rs`. The new stall limit during hardware steps restarted the phone after about a
minute instead of 20.

## 2026-12-25: after the fix, and the microphone (VERIFIED ON BARE-METAL DEVICE)

- `cam=1`: ends well. 81 of 87 SMMU match entries free, 74 contexts, unmatched streams fault, the IFE's streams unused.
- `cam=2`: the main camera (IMX582) was powered, answered with chip ID 0x0582, and was put back. No picture yet.
- `mic=2`: the codec is device 1 on SoundWire, chip id 00 00 0d 01.
- `mic=3`: 10 s of capture at 48 kHz, rms -44.7 to -42.4 dBFS, peak -32.8 to -29.4 dBFS a second; all given back. Only
  levels were printed. Nobody made a known sound, so **this does not show that speech is picked up**.

## 2026-12-25: the camera's first frames (VERIFIED ON BARE-METAL DEVICE)

- `cam=3`, first try: "the CSID does not reset". A clear command sent after the first strobe erased the status that was
  then waited for; the test model had the same mistake. Both corrected.
- `cam=3` after that: the CSID's test pattern was written to memory after 6 polls; guards intact, 0 bytes past it.
- `cam=4`: the main camera (IMX582, 1920x1080, 4 lanes) gave a picture, developed to 540x960 and shown on the screen for
  5 s; guards intact; put back.
- `cam=4` with `cam_sensor=front`: the front camera (S5K3T2, chip ID 0x3142, 1280x720) works too. Its picture was nearly
  black, 2 of 255 on average, as the exposure followed the light on the main camera only. It now does on all four.

## 2026-12-25: a picture from the phone's camera in a question (VERIFIED ON BARE-METAL DEVICE)

`bmllm.camera=on`, LFM3-Omni-2B, the Camera button's console words, then "What do you see in this picture?". The phone lay
on its back.

| Camera | Exposure at the end | Answer |
| --- | --- | --- |
| front | 952 lines, gain 11.1, brightness 44 of 239 (43 wanted) | "a close-up, upward-angled shot of a plain white ceiling", a light along an edge, a small round object |
| main | black at the end of its range | "completely black", as is to be expected against a table |

Longest turn of the main loop: 90 ms with the main camera, 67 ms with the front one. No person has looked at the pictures, and the
main camera has not been pointed at anything yet.

## 2026-12-25: a conversation with the phone alone (IN PART VERIFIED ON BARE-METAL DEVICE)

`bmllm.voice=on`, LFM3-Omni-2B, no sound over the cable. A clip played by a computer's loudspeaker near the phone.

- Listening began 1.4 s after the word; the end of the sound was found; the model answered; the loudspeaker opened 11.6 s
  after the question. **The answer was wrong** ("A bird is chirping." to "What is the capital of France?").
- The same clip was not noticed at all in two other runs.
- `mic=3` with a 1000 Hz tone from the computer at two volumes: 0 % of the sound at 1000 Hz with the tone off, about -49 and
  -41 dBFS with it on. The microphone hears, and follows the level. The rest, -41 to -32 dBFS, comes and goes, with two thirds
  of it below 1 kHz, like the sound of a room.
- With the same clip and quiet noise added on a computer, the model answers "Paris". So the likely cause is that the clip was
  weaker at the phone than the room. That is **inferred, not shown**: a person speaking near the phone has not been tried.
