# How Android starts the Wi-Fi chip on this phone

Read from the kernel log of the POCO F3's own Android, 2026-12-25 (VERIFIED ON ANDROID). Facts for our own code; no serial numbers
or addresses.

| Step | What | Time |
| --- | --- | --- |
| Supplies | io 1.8 V, aon 0.95 V, dig 0.95 V, rfa1 1.9 V, rfa2 1.35 V, in this order | |
| Enable | Bluetooth's enable pin is off, so 100 ms wait, then WLAN_EN high | 105 ms |
| Link | endpoint reset held, PHY ready after 2 to 6 ms, 10 ms, reset released, link up after 16 ms: 5 GT/s, x1 | 33 ms |
| Endpoint | `17cb:1101`, BAR 0 at `0x60300000`, 1 MiB | |
| WLAON power control | window register `0x4000003f`, `0x1f8031c`: read 0x6, written 0x2; before switching off: 0x3 | |
| Window for the version | `0x4000003c`; family 4, device 0xa, version 2.0 | |
| MSI | 32 vectors, data 0x800; MHI has 3 from 0, wake 1 at 13 | |
| SMMU | addresses of the chip from `0xa0000000`, 256 MiB | |
| Firmware | `amss20.bin` started; mission mode 160 ms later (loading included) | |
| QRTR | the WLFW service arrives 0.7 s after mission mode: node 7, port 1 | |
| QMI | indication register, host capabilities (2 clients, calibration not done), then the request for memory about 1 s later | |
| Memory asked for | `0x5e0000`, type 1, and `0xd8000`, type 4; given at multiples of 1 MiB | |
| Capabilities | chip id 0, family 0xb, **board id 0xff**, firmware `0x1016046e` of 2023-10-12 | |
| Board files | first `regdb.bin` as type 4, then **`bd_k11agl.elf` as type 1**. The name comes from the phone's model and region, not from the board id | 40 ms |
| M3 | `m3.bin`, `0x411bc` bytes, address sent | |
| Ready | firmware initialised 6 ms after M3; then mode CALIBRATION (7), done 3.9 s later, and a second start in mission mode | |

The endpoint is put in reset, WLAN_EN lowered, and the supplies given back in reverse order.
