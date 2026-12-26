# Resampling

`resample::Resampler::new(from, to, method)`: 48, 44.1, 24, 22.05 and 8 kHz to 16 kHz, 24 to 48 kHz, and any supported
rate to itself (a copy).

## Method

`Sinc` is a polyphase FIR: a sinc with 32 zero crossings a side under a Kaiser window (beta 8), cutoff 0.92 of the lower
Nyquist frequency, one row of taps for each phase, each row scaled to a gain of one at 0 Hz. The table is computed in
`new`. `Linear` draws a straight line between two samples and is only the reference.

Input may come in pieces of any size; the output is the same, bit for bit, as from one piece. `n` input samples give
exactly `ceil(n * to / from)` outputs once `finish` is called. Before the start and after the end the input counts as
zero. An output waits for the input up to 32 zero crossings ahead: that is the latency below.

## Measured on the host

`cargo test -p pcm --release --test resample -- --nocapture`, tones of amplitude 0.5, the middle three quarters.

| Sinc | ripple, 0 to 0.83 of Nyquist | at the cutoff (0.92) | worst alias or image |
| --- | --- | --- | --- |
| 48 to 16 kHz | 0.0155 dB | -6.02 dB | -87.1 dB |
| 44.1 to 16 kHz | 0.0157 dB | -6.02 dB | -88.5 dB |
| 24 to 16 kHz | 0.0155 dB | -6.02 dB | -83.0 dB |
| 22.05 to 16 kHz | 0.0159 dB | -6.02 dB | -82.4 dB |
| 8 to 16 kHz | 0.0155 dB | -6.02 dB | -90.4 dB |
| 24 to 48 kHz | 0.0051 dB | -6.02 dB | -90.4 dB |

Going down, "alias" is the level of a tone above the output's Nyquist frequency (41 tones from 1.01 of it to 0.99 of the
input's) after conversion. Going up, it is the level of the image of a tone. So from 16 kHz out, speech is flat to
6.6 kHz and is 6 dB down at 7.36 kHz.

Linear, for comparison:

| Linear | gain | image or alias |
| --- | --- | --- |
| 48 to 16 kHz | 0.00 dB at 1 to 15 kHz | it keeps every third sample: all above 8 kHz folds back at full level |
| 44.1 to 16 kHz | -0.01 dB at 1 kHz, -0.72 at 7, -3.12 at 15 kHz | not filtered |
| 8 to 16 kHz | -0.34 dB at 1 kHz, -1.38 at 2, -4.47 at 3.5 kHz | -28.4, -16.7, -7.9 dB |

## Cost

A host figure (Apple M5, one thread, best of 7, 10 s of noise in 20 ms pieces), not the phone's:
`cargo test -p pcm --release --test resample -- --ignored --nocapture`

| Conversion | Sinc ms per second of sound | Linear | Sinc memory | Sinc latency |
| --- | --- | --- | --- | --- |
| 48 to 16 kHz | 1.92 | 0.17 | 2 304 B | 2.0 ms |
| 44.1 to 16 kHz | 1.77 | 0.17 | 115 344 B | 2.0 ms |
| 24 to 16 kHz | 0.77 | 0.10 | 1 536 B | 2.0 ms |
| 22.05 to 16 kHz | 0.58 | 0.11 | 115 920 B | 2.0 ms |
| 8 to 16 kHz | 0.34 | 0.06 | 1 024 B | 4.0 ms |
| 24 to 48 kHz | 1.02 | 0.17 | 1 024 B | 1.3 ms |
