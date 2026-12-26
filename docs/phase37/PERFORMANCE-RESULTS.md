# Phase 37: performance results

2026-12-25, POCO F3 without Android, LFM3-Omni-2B Q4_0 on the CPU. One run each: single values, not a benchmark.

| What | Value | How |
| --- | --- | --- |
| Question of 3.7 s written down: first word, all | 4.4 s, 5.3 s | sound file over the cable |
| Question of 1.6 s to the first sound of the answer | 8.9 s, a pause for cooling included | sound file over the cable |
| Reply of two sentences: first sound, sound, pauses in it | 10.9 s, 13.7 s, 8.5 s | text question |
| Stop while writing | 0.98 s and 1.26 s | |
| Phone's microphone: from the word to listening | 1.3 and 1.4 s, the DSP's start included | phone only |
| End of the recording to the loudspeaker's opening | not measured apart; 11.6 s from the question | phone only; the answer was wrong |
| Camera question: sent to the whole answer | 17.9 s with the main camera | phone only |
| Longest turn of the main loop with the live view | 67 and 90 ms | |
| Longest turn while a picture was read | 138 ms | |

**The aim of a conversation without waiting is not met**: speech is made slower than it plays, and a picture or a sound is
read on the CPU. Power was not measured: the cable was in.
