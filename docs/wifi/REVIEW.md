# Independent review of the Wi-Fi work

2026-12-25. Range `177a0109..2aaa5661`. Read and host tests only: the phone was not used, **nothing here has run on
hardware**, and no product code was changed.

No critical or high finding. **Medium 4, low 9, nit 6.** "Shown" means a test fails on it; "read" means it follows from
the code; "possible" means it depends on timing or on what the chip does, which I could not check.

The findings below are as reviewed at `2aaa5661`; their line numbers are of that commit. **All have been fixed since**;
see the table. Host tests only: nothing has run on the phone.

## What became of each finding

| | fix | host test | left open |
|---|---|---|---|
| R1 | A repeated commit counts only if it is the one processed, within the tries, and moves no deadline | yes | |
| R2 | `Radio::join` takes the security the person saw; WPA3 shown is never less; WPA3 is preferred for WPA2/3; names once joined with WPA3 are kept until power-off | yes | forgotten at restart (no storage); 16 names |
| R3 | Group packet numbers checked in the host, per key id, above message 3's counter, window of 64 | yes, simulated chip | **that the firmware fills `hdr_status` is not verified**; an unreadable number drops the frame |
| R4 | `docs/licenses/ATH11K-BSD-3-CLAUSE-CLEAR.txt`, `NOTICE`, `provenance.md` | | the reference tree has no `LICENSES/`: the text is Linux v6.12's from `github.com/torvalds/linux`. The public export must carry it |
| R5 | A lease overlapping the cable's subnet is refused; the screen says so | yes | |
| R6 | Only datagrams to a waiting port and segments of our connections reach the stack | yes, stray ACK too | a server whose connection the phone forgot gets no reset and waits out its own limit |
| R7 | Destination `aa:aa:03:00:00:00` and handshake frames for others are dropped | yes | |
| R8 | With PMF a switch needs an SA Query answer on the new channel; the network's power limit for that channel is applied | yes | the "silence until the move" mode is still not obeyed |
| R9 | A channel turning listen-only ends the link; no channel is started on a list for another country | first half | |
| R10 | `abort` queues the teardown itself, once | no: needs a firmware error during teardown | |
| R11 | One waiting block-ack step for each TID | yes | |
| R12 | The station waits 60 s for a scan, longer than the radio takes | yes | |
| R13 | The serial line, its copy and `Key` are wiped | no | the USB or UART buffers below, and the one-character input events, are not wiped |
| nits | `ce.rs` length 0, one channel list queued, `Bus` checks the address (`pcie::is_register`), comment, crash lines say places, asserts and `DOG BARK` only, two more hidden characters | crash lines and addresses | |

## Medium

### R1. Forged SAE commits keep a WPA3 join from ever ending (shown; fixed)

`crates/wlan/src/station/join.rs:517` and `:312`. Once our keys are computed, any SAE `commit` frame with status 0 (the
body is not looked at) sends a confirm again. It does not reset `tries`, so `send_auth` counts the `u8` up and moves the
deadline each time.

- Failing input: the real commit, the access point's confirm lost or delayed, then 256 frames
  `auth{algorithm 3, sequence 1, status 0}` with its address. Debug and test builds panic with "attempt to add with
  overflow". The release kernel has no overflow checks: the count wraps, and one such frame every second keeps the
  station in authentication for good, sending a confirm per frame.
- Fix: answer a repeated commit only if its scalar and element equal those already processed and `tries < TRIES`; never
  move the deadline for a frame that was not authenticated. Use `saturating_add`.
- Test: `forged_sae_commits_after_the_keys_neither_panic_nor_prolong`.

### R2. A network shown as WPA3 is joined with WPA2 if a stronger clone offers only that (read; fixed)

`crates/wlan/src/station/mod.rs:403` (`choose`), `:357` (`used_sae`). The screen's choice passes only the name and the
password. `used_sae` lives in the current goal, so it is false on the first join and after every restart.

- Failing state: the home network is WPA3 only, shown as `WPA3`. An attacker sends a louder beacon with the same name,
  WPA2-PSK. The station joins it and sends message 2, whose MIC allows the password to be guessed offline.
- `STATION.md` accepts this for transition networks; for a WPA3-only network it is not stated and other stations
  refuse it.
- Fix: carry the security the user saw into `Input::Connect` (or derive it from all heard access points of that name
  when the goal is made) and refuse WPA2 when it was `Wpa3`. Remembering it across restarts needs storage.

### R3. Replayed group frames are accepted (read; fixed)

`drivers/qca6390/src/dp/rx.rs:186-210`. Nothing checks the packet number of group-addressed data; `DATA.md` says so, and
says the hardware checks unicast only. The group key's counter from message 3 goes to the chip alone.

- Failing input: a recorded broadcast (ARP "who has", a DHCP message, any multicast datagram) sent again by anyone in
  range, without the key. It reaches the network stack each time.
- Fix: keep the last CCMP packet number per group key in the host (from the descriptor or the CCMP header the chip
  leaves), start it at message 3's counter, and drop what is not higher. Confirm first what the descriptor offers.

### R4. The BSD-3-Clause-Clear licence text is not in the repository (read; fixed)

`NOTICE:11`, the headers of `drivers/qca6390/src/{htc,ce,hal,wlfw,...}.rs`. The ported files carry the SPDX line and the
copyright lines, as in Linux, where the text lives in `LICENSES/`. Here `docs/licenses/` has no copy. The licence requires
the notice, the conditions and the disclaimer to go with source and binary copies.

- Failing state: any published copy or boot image.
- Fix: add `docs/licenses/ATH11K-BSD-3-CLAUSE-CLEAR.txt` and name it in `NOTICE`.

## Low

### R5. A hostile lease takes over connections meant for the computer on the cable (shown; fixed)

`crates/web-chat/src/net/wifi.rs:170-181`. The cable keeps an address only if it is *not* also on Wi-Fi's subnet. A DHCP
server giving `192.168.77.50/24` (or any wider subnet holding it) gets the connections to `192.168.77.2`. `NETWORK.md`
states the rule, but not that the access point decides it.

- Fix: refuse a Wi-Fi lease whose subnet overlaps the cable's, or let the cable win for its own subnet.
- Test: `a_lease_on_the_cables_subnet_does_not_take_the_computer_on_the_cable`.

### R6. A datagram from port 53 or 67 to a closed port is answered (shown; fixed)

`crates/web-chat/src/net/wifi.rs:107`. The filter looks at the source port only, so smoltcp replies with ICMP port
unreachable. `NETWORK.md` says "no port-unreachable" and the contract says nothing answers. (The reset for a stray ACK
is documented.)

- Fix: pass UDP only when its destination is a port a socket of ours is bound to (68, or a lookup's), and drop TCP that
  matches no connection of ours, which also ends the reset.
- Test: `a_datagram_from_port_53_to_a_closed_port_is_not_answered`.

### R7. A-MSDU injection is not mitigated (possible; fixed)

`drivers/qca6390/src/dp/rx.rs:186-210`. CVE-2020-24588: the "is an A-MSDU" bit is not authenticated unless both sides
do SPP. Nothing drops a subframe whose destination is `aa:aa:03:00:00:00`. Whether this chip's firmware drops it first
is not known. EAPOL is also delivered without looking at its destination.

- Fix: drop a delivered frame whose destination is `aa:aa:03:00:00:00`, and EAPOL not addressed to us.

### R8. Forged beacons move or cut a protected link (read; fixed)

`crates/wlan/src/station/join.rs:405`, `:661`. A channel switch announcement in a beacon is obeyed; beacons are not
protected even with PMF, and the channel switch mode ("stop sending until then") is ignored. After the switch the power
is only the lower of the old limit and the list's: the network's limits for the new channel are not applied
(`:682-697`).

- Fix: with PMF, after a switch run an SA Query and go back or leave if it is not answered (mac80211 does so).

### R9. A channel that becomes listen-only keeps being used (read; fixed)

`crates/wlan/src/station/mod.rs` `set_country`: only removal leaves the network; a new list that marks the channel
passive changes nothing. Also `drivers/qca6390/src/wmi/control.rs:202`: a list for another country than the one asked is
marked passive, but `usable` allows sending once a beacon was heard, and the station gets that list's code as the
country. The documents say "listen-only".

- Fix: leave when the joined channel turns passive; refuse to join while the list's code is not the one asked.

### R10. After an abort during teardown the old peer may stay (possible; fixed)

`drivers/qca6390/src/radio/run.rs:819`. `abort` clears the steps and sends `Disconnect`; with no goal left the station
says no `Down`, so no teardown is queued and `self.peer` and the data path's peer remain. The next `Step::Add` then waits
for queues that never flush and the radio is turned off by the timeout. I found no teardown step that returns
`Error::State` in normal operation.

- Fix: have `abort` queue `Step::Down` itself when a peer is set.

### R11. A flood of block-ack requests can push real steps out (possible; fixed)

`drivers/qca6390/src/radio/run.rs:60`, `:813`. Past 96 steps every step but `Down` is dropped silently. ADDBA requests
are unprotected without PMF and each makes a step; `Install`, `Eapol` or `Up` dropped during the handshake leaves the
station and the chip disagreeing.

- Fix: keep one pending block-ack step per TID, or bound only the block-ack steps.

### R12. A join can start before the radio is ready for it (possible; fixed)

`drivers/qca6390/src/radio/run.rs:705`. The comment says a join starts only after the scan is reported over and the
teardown is done, but the station's own 10 s scan deadline (`station/mod.rs:30`) calls `scanned` whatever the radio is
doing; the radio allows 25 s. `Start` then replaces `self.peer` under any queued teardown steps.

- Fix: give the station a deadline longer than the radio's, or defer `Start` until no step waits.

### R13. A password typed over the serial console stays in freed memory (read; fixed)

`crates/tui/src/input/source.rs:256`, `:528`. The line buffer is cleared, not wiped, and the `String`s made from it
(`text`, `SerialCommand::Key`) are dropped unwiped. The on-screen path uses `Zeroizing`.

- Fix: hold the line and `Key` in `Zeroizing`.

## Nits

- `drivers/qca6390/src/ce.rs:295`: a completed entry with length 0 returns without advancing `next`, so later messages
  are read from the wrong buffer. Only a broken chip sends one.
- `drivers/qca6390/src/wmi/control.rs:414`: each channel-list event queues a channel command; a flood from the chip
  fills the queue and turns the radio off.
- `platform/alioth/src/wifi.rs:283`, `:293`: `Bus::read` and `write` are safe and take any address. A range check would
  make the SAFETY note true on its own.
- `platform/alioth/src/failsafe.rs:354`: "Both only pull reset lines" is now three.
- `drivers/qca6390/src/mhi/boot.rs:258`: the crash lines printed from the firmware's memory are any printable run with
  `.c:<digit>`; nothing stops one holding a name or address.
- `crates/tui/src/screens/wifi.rs:19`: U+061C and U+FEFF pass the filter for hidden characters.

## Checked and found sound

- Parsing of management frames, elements, EAPOL, WMI records and events, HTC, QRTR and WLFW is bounds-checked; lists
  are bounded (64 networks, 1024 bytes of elements each, regulatory rules, memory segments, DNS records and aliases).
- Ring pointers from the chip, cookies (with generations), rx descriptor lengths and chains, and link descriptor
  addresses are validated.
- 4-way: no pairwise or group key reinstall, the replay counter moves only for frames with a good MIC, message 3's RSN
  elements are compared with the beacon's. SAE: scalar range, point on curve, reflection, constant-time compares,
  constant-round hunting and pecking. Keys and passwords in `wlan` are `Zeroizing`; command and send buffers are wiped.
- With keys in, clear data other than EAPOL is dropped; protected management frames are checked for replay; broadcast
  deauthentication is checked by BIP with its counter; unicast deauthentication under PMF starts an SA Query.
- `Debug` output and the console show no name, password, key, frame or hardware address (IP addresses are printed). A
  rejected serial `key` line is hidden.
- SMMU: bus mastering only after the streams are confined to the 32 MiB arena; refused writes are detected; the chip is
  in reset before detach and wipe; the arena is taken once and never given back. Panic, stall and reboot pull the reset
  lines. `make_uncached` does break-before-make on whole blocks that are the arena's alone.
- No web-server socket is in the Wi-Fi set; a lease's address, gateway and servers are validated; losing the link fails
  its connections and drops its lookups.
- Radar channels are refused at the list, the scan and the join; without a country nothing is transmitted; the power is
  the lower of the list's and the network's when joining.
- Main loop: `turn_on`, `turn_off` and `join` are long steps (300 s). `poll` is not, but its worst error path (crash
  dump, stop, resets) is seconds against a 60 s stall limit, and the timer tick feeds the watchdog meanwhile. Waits on
  the chip have deadlines.

## Not checked (in the review)

The RF, PHY and supply values against hardware; `hal/table.rs` and the descriptor layouts field by field against
ath11k; the firmware's own behaviour (PN checks, A-MSDU, fragments); the Cargo dependencies' code.

## What a first run should print

As `NETWORK.md`, "First run on the phone". One line is new and means R3's assumption is wrong:
`a group frame without a readable packet number: dropped`. Then broadcasts are lost (the router's ARP among them) and
`rxdesc.rs`, `HDR_STATUS`, has to be checked against what the chip writes. `bmllm.wifi_step` 0 to 7 are unchanged; the
register addresses are now checked, so a step that reads 0 where it read a value before points at `pcie::is_register`.
