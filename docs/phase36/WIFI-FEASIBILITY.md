# Wi-Fi on the POCO F3: feasibility

**Built since; this page is the study from before.** State: [`../wifi/PHONE.md`](../wifi/PHONE.md).

2026-12-25. Study only; no code, nothing run on the phone. This checks `docs/lfm3/WIFI.md` and adds regulatory
data and security. **Verdict: NOT IMPLEMENTED. Step 1 (chip identity over PCIe) is PROPOSED.** We have not
seen Wi-Fi work on this phone without Android ourselves.

**Correction, later on 2026-12-25:** HakiOS (`xiongnemo/hakios-alioth`, commit `86cf98b`, status page of 2026-12) reports Wi-Fi
working on this phone without Android or Linux: it joins WPA2 networks, 5 GHz preferred, with a driver of its own of
about 4,700 lines (`hakios.wifi.c`) and the phone's own firmware. So the size below, counted from Linux, overstates a
minimal station, and nothing known blocks one. It stays NOT IMPLEMENTED here; its facts may be used, not its code
without a licence check.

Sources: **DT** the phone's device tree; **M** Linux v6.12; **W** `docs/lfm3/WIFI.md`. "Inferred" marks our reading.

## Check of WIFI.md against the device tree

| Claim in W | DT | Result |
|---|---|---|
| QCA6390 | node `qcom,cnss-qca6390@b0000000`, `qcom,wlan-rc-num = 0` | agrees |
| On root complex 0 | `pcie0: qcom,pcie@1c00000` (`qcom,pci-msm`) | agrees |
| Five supplies, two the same | `aon` and `dig` = PM8150 S6 (0.95 V), `io` = PM8150 S4 (1.8 V), `rfa1` = PM8150 S5 (1.9 V), `rfa2` = PM8150A S8 (1.35 V) | agrees |
| An enable pin | `wlan-en-gpio` 20; also `bt-en` 21 and `sw-ctrl` 124 | agrees, W names one pin |
| SMMU confinement needed | `qcom,smmu-s1-enable` on the node | agrees |

Also in DT: a command-DB resource for the chip's power control (`qcom,cmd_db_name = "smpf2"`), and the MAC address
comes from stored calibration (`use-nv-mac`). `pil_wlan_fw` (1 MiB at `0x86700000`,
`docs/hardware/device-inventory.md`) is a reserved region; whether this chip uses it is not known.
The line counts, licences of driver parts and the board-file finding in W were not recounted here.

## Layers

| Layer | Have | Exists elsewhere | Lines, licence (W) | Who authenticates firmware |
|---|---|---|---|---|
| Supplies, enable pins | RPMh client for LDOs (`drivers/sm8250/src/rpmh.rs`); TLMM for six other pins | `cnss2` | GPL-2.0-only | none |
| PCIe host and PHY | nothing | `pcie-qcom`, designware, QMP PHY | 8,467, GPL-2.0 | none |
| SMMU context for PCIe | SMMU code for the GPU only | `arm-smmu` | not counted | none |
| MHI transport | nothing | `drivers/bus/mhi/host` | 5,087, GPL-2.0 | none |
| QMI, QRTR | nothing | `qmi_interface`, `net/qrtr` | 2,365, GPL-2.0 | none |
| Radio driver | nothing | `ath11k` | 60,849, BSD-3-Clause-Clear | the chip takes its own firmware over MHI (W) |
| Joining (802.11 state) | nothing | `mac80211`, two files | 11,724, GPL-2.0-only | |
| Passwords | SHA/AES crates not chosen | `wpa_supplicant` | BSD (hostap `COPYING`); not counted | |
| IP, DHCP, DNS, sockets | in this branch: `crates/web-chat/src/net/`, host-tested | | | |
| TLS | `crates/net-tls` is a stub in this branch | | | |

No ADSP, CDSP or SLPI is involved. The chip runs Qualcomm firmware of its own (W), which stays out of the
repository and is read from the phone or given by the user. Whether the chip itself refuses other firmware was not
checked.

## Regulatory data

- In `ath11k`, QCA6390 has `supports_regdb = false` and `current_cc_support = true` (M `ath11k/core.c`): the host
  does not hand it a rule database. Channel lists come back from the firmware (`ath11k_reg_handle_chan_list`,
  M `ath11k/reg.c`). Inferred: the host's part is to send a country code and obey the list returned.
- The public database for other drivers is `wireless-regdb` (ISC-style permission notice). It is a reference for a
  host-side cap, not a replacement for the firmware's table.
- Before transmitting: the user states the country; with none, do not transmit (scan passively at most). Never use
  channels or power beyond the returned list. Radar (DFS) channels stay unused until radar handling exists.

## WPA2, WPA3

- WPA2-PSK needs PBKDF2-HMAC-SHA1, the four-way handshake, AES key unwrap, and key install into the firmware.
  (IEEE 802.11-2020 clause 12.) Inferred: the firmware does the packet encryption once keys are installed.
- WPA3-Personal needs SAE (elliptic-curve exchange on P-256 at least) and protected management frames; then the
  same four-way handshake. (IEEE 802.11 clause 12; Wi-Fi Alliance WPA3 specification.)
- Permissive Rust crates exist for the primitives. None was evaluated here. `drivers/sm8250/src/rng.rs` gives random
  bytes; its quality for keys rests on the hardware and was not tested by us.

## What must exist before a network may be joined

1. The chip held to its own buffers by the SMMU. A firmware fault must not reach other memory.
2. A country code from the user and the firmware's channel list.
3. WPA2 or WPA3; open networks only for a named test network, asked for each time.
4. The passphrase typed on the phone, never logged, never in an error or `Debug` output.
5. Encryption and a real password for the web page, since others on the network can reach it (W).
6. DHCP client only, never a server, on this link (`docs/phase36/CONTRACTS.md`).
7. Off unless asked for.

## First thing to show, at low risk

Step 0, no new writes beyond what the project does already: read the four TLMM words for GPIO 20 (`CTL` at
`0x0f914000`, `IO` +4) and 21 (`0x0f915000`); both pins are in the north tile (M `pinctrl-sm8250.c`). Expected:
output low or input low (chip off), **unknown**. Harm: a pin owned by another execution environment would fault and
reset the phone; no state is changed. It needs `tile_of` in `tlmm.rs` to accept pins 20 and 21.

Step 1, PROPOSED, with the owner's word: power the five supplies at the DT voltages, raise GPIO 20, train PCIe
link 0, read configuration word 0, expect `0x110117cb`. Harm: a wrong voltage or supply order can damage the chip
or what shares S4, S5, S6 and S8. There is no one-register version: PCIe host and PHY come first.

## Honest total

Existing code that would have to be matched or ported is **88,492 lines** in the files W counted (8,467 + 5,087 +
2,365 + 60,849 + 11,724), before password handling, SMMU and power. About 69% of it (`ath11k`) may be used as a
source; the rest is GPL and would be written anew from described behaviour. A single chip in one mode needs less,
by an unknown amount. Inferred: this is tens of thousands of lines of new code and the largest item in these studies.
No time estimate is given; we have no basis for one.

**What would change the verdict:** step 1 succeeding (moves to "realistic"); a licence-compatible smaller driver;
or a USB network adapter or the computer's link covering the need, which needs no radio work at all.
