# Idle wait, screen blank, power profiles and the restart

The idle wait and the screen blank have run on the phone (below); so have the profiles ([PHONE.md](../phase29/PHONE.md)); the restart rules are
host tested. The idle wait makes the phone cooler (below); what it saves in power has not been measured.

## Idle wait (on by default since 2026-12-30, `bmllm.idle=off` turns it off)

On by default after 16 minutes on the POCO F3 without trouble: the main core rested 812 of 982 s and the idle phone stood at
40 to 43 °C, about 53 °C before.

After 500 ms without work the main core waits once a loop turn: `SEVL`, `WFE` to
use up an event that the loop's own locks left, and a second `WFE`. Its own
event stream (CNTKCTL_EL1, counter bit 15) wakes it at the latest 3.4 ms later.

The first form, `bmllm.idle=wfi`, froze the phone on 2026-12-25: the main loop
runs on core 7, the timer interrupt goes to core 0 alone, and so nothing ended
the first `WFI`. Core 0 kept feeding the watchdog, and the interface
had switched the deadline off, so nothing ends such a run but
the power button (still frozen after 43 minutes). Later images have the stall watch for this
([STABILITY.md](../phase29/STABILITY.md)). That option no longer exists.

VERIFIED ON DEVICE, 2026-12-25 ([evidence](evidence/idle-wait.txt)), about 95 s each:

| Image | Wait | Result |
| --- | --- | --- |
| `d2` | first form, `WFI` | froze; `STALL` after 8 s, watchdog reset, Android back with nobody there |
| `e1` | one `WFE` | alive, but 6.3 million waits of 34 ns: no rest at all |
| `e2` | `SEVL`, `WFE`, `WFE` | alive; 10,480 waits, 35.5 of 94.5 s, 3.4 ms each; main loop gap 27 ms |
| `d1` | off | alive |

What it saves in current or heat is not measured: the battery was full and the
cable in.

Work is: a reply, benchmark, verification or
setting being applied; input; any USB event, also one the tick handled; a
finger still queued; a file or chat on its way; a restart being prepared. A
redraw is not: it is finished before the wait. The other cores already wait in
`WFE`.

- Watchdog, USB and touch: the 100 Hz tick on core 0 serves them, as before.
- First touch: sampled by the tick, handled at most 3.4 ms plus one turn later.
- First USB packet: handled at most 3.4 ms later than with a spinning loop.
- Throughput: the first event ends the waiting for 500 ms, so a running
  transfer is served as before. Only its first packet, and a packet after a
  500 ms silence, can wait.
- A computer that causes a USB event more often than every 500 ms keeps the
  core from ever waiting. `status` shows whether it does.

`status` prints `TUI POWER idle= waits= waited_ms= up_ms=`, and the flight
record `REC idle waits= total_ms=`.

## Screen blank (Settings, "screen blank": off, 1, 5, 15 minutes)

After the chosen time without input the drawn colours are cut to a quarter;
after twice that every pixel is black. The panel stays on: no panel or DSI
command is sent, and the backlight setting is not touched. A touch, key or
command brings the picture back; the touch that does so reaches no control.

Never dimmed while: a reply, benchmark or verification runs; a heat warning or
cool-down is shown; a model or save error stands; a warning line has appeared
and nothing has been touched since.

Each change of level rewrites the whole framebuffer once. On the phone settings
are held in memory, so the choice lasts until restart. Default: off.

VERIFIED ON DEVICE, 2026-12-25, image `f1` (`dc47dae1`), chosen on the Settings screen by touches sent over the serial
line ([evidence](evidence/screen-blank.txt)): dim when asked at 66 s, black when asked again 128 s later, normal after
the next touch. Between those two questions the main core waited 65 % of the time. This is what the program reports;
nobody looked at the panel.

## Profiles (Settings, "profile")

A profile is a name for three settings that exist. None changes a clock, the
pause between turns or a guard. `all` is the number of workers
the engine has: four on the phone, not its eight cores.

| Profile | Workers | Screen blank | Telemetry refresh |
| --- | --- | --- | --- |
| battery saver | half of all | 1 min | 2000 ms |
| balanced | all | 5 min | 500 ms |
| performance | all | 15 min | 1000 ms |
| benchmark | all | off | 500 ms |
| recovery | 1 | 5 min | 1000 ms |

Any other combination reads "custom". Clock ceilings and the governor remain
boot arguments ([THERMAL-GOVERNOR.md](THERMAL-GOVERNOR.md)); a run-time setter
for them is not implemented. Battery saver is not known to save energy: fewer
workers also means a longer reply.

## Restart and power off

Reboot (screen or serial): cancel what is computed, save chat and settings,
start nothing new, wait at most 3 s for a file or chat on its way (a second
request does not wait), draw, then `SYSTEM_RESET` as before. There is no
separate flush: each save completes before it returns. A web transfer still
open after the wait is cut, and an unfinished file is not shown as finished.

"Power off (untried on this phone)" appears in Settings only with
`bmllm.poweroff=on`, and takes two taps. It does the same, then PSCI
`SYSTEM_OFF`; if the call returns, the phone restarts. With a charger attached
it may start again by itself. If the call never returns, only the watchdog
(`bmllm.wdt=on`) or the power key ends it.

The failsafe, deadline and watchdog resets do not go through any of this.
