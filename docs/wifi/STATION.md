# Station (`crates/wlan`)

No hardware. `Station::handle(Input, now_ms) -> Vec<Action>`. It has joined one real WPA2 network. What has run on the phone: [`PHONE.md`](PHONE.md).

## Order
`Country` (first) → `Connect` → `Scan` action → beacons as `Frame`, then `ScanDone` → `Start` → authentication (open or SAE) →
association (`Associated`) → four-way handshake (`SendEapol`, `InstallKey`) → `Up`. Call `Tick` at the last `WakeAt`.

## What the caller must do
- Do actions in order. Message 4 must have left the chip, under the old key, before the new pairwise key goes in.
- `Down` means: delete the peer and keys. It may come with no link, and again.
- `Frame.decrypted` only if the chip decrypted and verified it, with the encryption header and MIC taken off.
- Deliver the access point's beacons while up; without them the link is dropped (`BeaconLost`).
- A new `Scan` action replaces an earlier one; report `ScanDone` for the latest only.

## Limits
- WPA2-PSK (with or without management frame protection) and WPA3-SAE group 19. No enterprise, OWE, WEP, TKIP, FT,
  roaming, key caching, power saving, SA Query comeback times or transition-disable.
- A channel that turns listen-only under a link ends it. With management protection, a channel switch (beacons are not
  signed) must be followed by an answer to an SA Query on the new channel. The switch mode that asks for silence until
  the move is not obeyed.
- After a channel switch the link stays at 20 MHz. HE capabilities are sent only if the caller gives them.
- A forged unprotected deauthentication during the handshake (allowed by the standard) reads as a wrong password; three
  in a row stop the retries. A transition network can be offered as WPA2 only by an evil twin until WPA3 was joined once.
- Downgrades: a network shown as WPA3 is joined with WPA3 or not at all. For one shown as WPA2/3, an access point offering
  WPA3 is preferred over a louder one that does not, and once WPA3 was used with a name, nothing less is joined under it
  until the phone restarts (16 names are remembered, also across turning the radio off).
- Wiping: passwords, PMK, PTK and group keys are wiped; the insides of HMAC, AES and curve computations may not be.
- Constant time is what the crates give; it was not measured.

## Facts and checks
Formats and procedures: IEEE 802.11, written from knowledge of the standard. Cryptography: RustCrypto and `subtle`.
Vectors passed: PSK and PRF (annex J), SAE hunting-and-pecking and hash-to-element (annex J.10), RFC 3394, RFC 4493.
Vectors are the numbers as hostap's unit tests carry them; no hostap code is used.

## NOT verified
- No vector for BIP, for the SHA-256 key derivation used alone, for EAPOL MICs or for a whole handshake. The simulated
  access point shares this crate's primitives and frame code, so a shared misreading passes the tests.
- No real access point. Capability bytes of the default HT and VHT elements are our reading.
- Whether the firmware delivers protected management frames decrypted, and BIP frames with their MME.

## First run on the phone should show
Networks found (count, security, MHz, dBm; no names), then in order: Start, auth answer (status), association (status, AID),
EAPOL 1, 2, 3, 4, keys installed (kind, index), Up. Right: no `Down`, data flows. A `Down` reason names the step that failed.
If message 3 never comes with the right password, suspect the PTK or the MIC of message 2.
