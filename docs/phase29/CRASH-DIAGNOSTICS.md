# Crash diagnostics (brief 29.4)

## The open case

docs/usb-files/PHONE.md, sessions 4 and 5: the phone was in Android after about
554 MB of a 1 GB upload. The Mac's lid closed at 17:06:32 and Android's kernel
started at 17:06:42. No log was kept. **No cause is established.** What follows
is what the source can and cannot do.

The 10 seconds matter. A hardware watchdog bite comes 13 s after the last
service. So a hang that *began* when the lid closed cannot have been ended by
that watchdog before 17:06:45, and the phone then still has to start Android.
If the two clocks agree, a watchdog reset needs a hang that began before the
lid closed. The clocks were not compared, and the time from a reset to
Android's kernel on this phone has not been measured.

Which failsafe arguments that image was booted with is not recorded in
PHONE.md. `tools/alioth-bootimg.sh` refuses a stage-2 image without
`bmllm.failsafe=reset bmllm.wdt=on bmllm.deadline=<s>` unless `--no-failsafe`
is given.

## The explanations

"Trace" is what the next occurrence would leave with this change. A reset loses
all RAM: only what a host already received, and perhaps the ramoops console
(`bmllm.ramoops=1`), is left.

| # | Explanation | What the code can do | Trace |
|---|---|---|---|
| 1 | Watchdog | Armed only with `bmllm.wdt=on`; petted by core 0's 100 Hz tick. It bites only if that tick stops for 13 s: interrupts masked, a tick handler that does not return, or core 0 stopped. A main program that hangs does **not** stop it. A poll loop that does not return in the main program does not stop it either. In the tick, each USB command can wait 100 ms, but the pet comes first in every tick. | Heartbeats stop with no dump. |
| 2 | Boot deadline | Cannot act after the interface was drawn: `mark_done` disarms it. | `FAILSAFE deadline passed`, event `deadline`, `deadline_left_s`. |
| 3 | Intentional restart | A `reboot` line on the serial console, or Reboot on the Config screen (two taps). The web page and WebDAV have no restart request. | `rebooting via PSCI SYSTEM_RESET`. |
| 4 | Thermal | The chat's guard stops replies and does not reset. Resets for heat: the cpufreq policy at its critical temperature (only with `bmllm.cpufreq=`), and a hung GPU (not used in that run). The hardware has its own limits, which the code does not see. | `cpufreq CRITICAL`; `temp=` in the heartbeat. |
| 5 | Host suspend | No suspend event is enabled, and nothing in the code resets or changes power state. An idle link stops the stuck-output repair and the console wait. | event `usb-link 3`, `link=3`. |
| 6 | Disconnect, reconnect | VBUS is forced valid in software, so a pulled cable may give no event at all. A reset or disconnect ends transfers and keeps the device running. | events `usb-reset`, `usb-disconnect`, `usb-connect`. |
| 7 | Lost DWC3 events | Possible (ring overflow is counted). Effect: an endpoint that stays busy; no reset path. | event `usb-event-overflow`. |
| 8 | Cancellation defects | Found and fixed (USB-RECOVERY.md). Their effects are lost console text, a failed start and a repair; none of them writes outside the driver's buffers or resets. | `usb-cmd-fail`, `usb-repair`. |
| 9 | DMA ownership | DMA goes only to the static pool; files and the USB disk are copied to and from it by the processor. A cancel on DWC_usb31 waits 1 ms and does not confirm, so a late write could land in a reused buffer (wrong bytes, not wrong memory). The SMMU path is an identity map: a wrong TRB address could write anywhere; the addresses are fixed offsets. | none specific. |
| 10 | Memory exhaustion | Unlikely: about 7.9 GB were free in session 2 and file memory leaves 512 MiB. File data is allocated with `try_reserve`. | `heap used= high_sampled= largest_free=`; a panic. |
| 11 | Stack exhaustion | 256 KiB per core, no guard page. The canary is read only at a panic, so an overflow can corrupt `.bss` silently and later do anything. | `STACK OVERFLOW core n` after a panic. |
| 12 | Allocator failure | An allocation that cannot fail panics; with `bmllm.failsafe=reset` the phone resets 3 s later. | `PANIC at file:line`, record, `err=panic/<line>`. |
| 13 | Synchronous filesystem work | Stalls the interface, the network and the pages. It cannot restart the phone (see 1). | heartbeat `main=` grows. |
| 14 | Exception, interrupt | A synchronous exception reports and resets (with failsafe). Unknown interrupts are acknowledged and ignored. Nothing in the kernel unmasks SError, so an asynchronous abort may give no report at all. A bus access that the SoC's firmware treats as fatal would reset without a report. | `EXCEPTION esr= elr=`, `err=exception/<esr>`. |
| 15 | Power transition | No suspend states; only `wfi`/`wfe`. The phone was on its own battery with the cable to a Mac that went to sleep. What the charger hardware does then is outside this code. | none: the record just ends. |

Not excluded by the source: 3, 4 (hardware), 9, 11, 12, 14, 15, and 1 if the
hang began before the lid closed. 2 is excluded, and 13 alone cannot restart
the phone.

## The record

`crates/flight-recorder`: 64 events, gauges and service gaps in atomics. No
allocation, no lock, numbers only. A panic is noted by its line, never its
message.

| Printed | When |
|---|---|
| All of it | the console's `status` command (chat interface) |
| Gauges, gaps, last 16 events | panic, exception, failsafe reset (before it) |
| One line `BMLLM: REC hb ...` | every `bmllm.rec=<seconds>`, from the timer tick |
| `BMLLM: LAST BMLLM: REC ...` | at the next start with `bmllm.ramoops=1`, if the memory kept the old log |

Survival of the ramoops region over a reset is **not proven** on this phone
(`platform/alioth/src/ramoops.rs`; docs/hardware/boot-path.md records another
project finding it always empty). After a reset into Android, Android's pstore
takes the region, so `LAST` can only appear if no Android start came between.

Times are in milliseconds since the counter started; `-1` is "never". The heap
high mark is of one sample a second. Temperature, heap, main-loop and display
figures are fed by the chat interface only.

## For the next occurrence (PROPOSED, not tried)

1. Boot the same image arguments plus
   `bmllm.failsafe=reset bmllm.wdt=on bmllm.deadline=900 bmllm.rec=2 bmllm.ramoops=1`.
2. Log the serial port to a file on the Mac, with times, for the whole run.
3. Repeat: pull and replug the cable during a Finder copy, start the 1 GB
   `curl` upload, close the lid at about half, on battery.
4. If the phone is in Android, before anything else:
   `adb shell su -c 'cat /sys/fs/pstore/console-ramoops-0' | tail -100`,
   `adb shell getprop ro.boot.bootreason`,
   `adb shell su -c 'dmesg' | grep -iE 'pon|reset reason|watchdog'`.
