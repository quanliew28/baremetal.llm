//! The descriptors of all four layouts, against USB 2.0 chapter 9, the
//! interface association and CDC rules, and main's own bytes.

use usb_acm::control::{ControlPipe, SetupOutcome};
use usb_acm::{Descriptors, Speed};

// Printed by the builder of main at 8227fe73, compiled on its own.
const SERIAL_DEVICE: &str = "12010002ef02014009120100000101020301";
const SERIAL_HIGH: &str = "09024b000201008032080b000202020100090400000102020100052400100105240100010424020205240600010705810310000a09040100020a0000000705020200020007058202000200";
const SERIAL_FULL: &str = "09024b000201008032080b000202020100090400000102020100052400100105240100010424020205240600010705810310000a09040100020a0000000705020240000007058202400000";
const SERIAL_OTHER: &str = "09074b000201008032080b000202020100090400000102020100052400100105240100010424020205240600010705810310000a09040100020a0000000705020240000007058202400000";
const SERIAL_QUALIFIER: &str = "0a060002ef0201400100";
const SERIAL_STRINGS: &str = "040309041c0362006100720065006d006500740061006c002e006c006c006d002a0342004d004c004c004d00200061006c0069006f007400680020004300440043002d00410043004d00200361006c0069006f00740068002d00610063006d002d003000300030003100";
const NETWORK_DEVICE: &str = "12010002ef02014009120100000201020301";
const NETWORK_HIGH: &str = "09029a000401008032080b000202020100090400000102020100052400100105240100010424020205240600010705810310000a09040100020a0000000705020200020007058202000200080b020202060000090402000102060000052400200105240602030d240f0400000000ea050000000705840310000909040300000a00000009040301020a0000000705030200020007058302000200";
const NETWORK_FULL: &str = "09029a000401008032080b000202020100090400000102020100052400100105240100010424020205240600010705810310000a09040100020a0000000705020240000007058202400000080b020202060000090402000102060000052400200105240602030d240f0400000000ea050000000705840310000909040300000a00000009040301020a0000000705030240000007058302400000";
const NETWORK_OTHER: &str = "09079a000401008032080b000202020100090400000102020100052400100105240100010424020205240600010705810310000a09040100020a0000000705020240000007058202400000080b020202060000090402000102060000052400200105240602030d240f0400000000ea050000000705840310000909040300000a00000009040301020a0000000705030240000007058302400000";
const NETWORK_QUALIFIER: &str = "0a060002ef0201400100";
const NETWORK_STRINGS: &str = "040309041c0362006100720065006d006500740061006c002e006c006c006d002a0342004d004c004c004d00200061006c0069006f007400680020004300440043002d00410043004d00200361006c0069006f00740068002d00610063006d002d0030003000300031001a03300032003400320034004400340043003400430030003100";

const MAC: &str = "02424D4C4C01";

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn layouts() -> [(Descriptors, u16, u8, usize); 4] {
    let serial = Descriptors::test_device();
    let network = serial.with_network(MAC);
    [
        (serial, 0x0100, 2, 75),
        (network, 0x0200, 4, 154),
        (serial.with_storage(), 0x0300, 3, 98),
        (network.with_storage(), 0x0400, 5, 177),
    ]
}

fn strings(d: &Descriptors) -> Vec<u8> {
    let mut all = Vec::new();
    for index in 0..=255 {
        let mut out = [0; 255];
        if let Some(n) = d.string(index, &mut out) {
            all.extend_from_slice(&out[..n]);
        }
    }
    all
}

#[test]
fn layouts_without_a_disk_are_mains_in_every_descriptor() {
    let serial = Descriptors::test_device();
    let network = serial.with_network(MAC);
    for (d, want) in [
        (
            serial,
            [
                SERIAL_DEVICE,
                SERIAL_HIGH,
                SERIAL_FULL,
                SERIAL_OTHER,
                SERIAL_QUALIFIER,
                SERIAL_STRINGS,
            ],
        ),
        (
            network,
            [
                NETWORK_DEVICE,
                NETWORK_HIGH,
                NETWORK_FULL,
                NETWORK_OTHER,
                NETWORK_QUALIFIER,
                NETWORK_STRINGS,
            ],
        ),
    ] {
        let (high, high_len) = d.config(Speed::High);
        let (full, full_len) = d.config(Speed::Full);
        let (other, other_len) = d.other_speed_config();
        assert_eq!(
            [
                hex(&d.device()),
                hex(&high[..high_len]),
                hex(&full[..full_len]),
                hex(&other[..other_len]),
                hex(&d.device_qualifier()),
                hex(&strings(&d)),
            ],
            want
        );
    }
}

/// Walks a configuration as a host does and checks what must hold of any.
fn walk(config: &[u8], speed: Speed, interfaces: u8) -> Vec<(u8, u8)> {
    let bulk = if speed == Speed::High { 512 } else { 64 };
    assert_eq!(config[0], 9);
    assert_eq!(
        usize::from(u16::from_le_bytes([config[2], config[3]])),
        config.len()
    );
    assert_eq!(config[4], interfaces);
    let mut at = 0;
    let mut numbers = Vec::new();
    let mut alternates = Vec::new();
    let mut associations = Vec::new();
    let mut endpoints: Vec<(u8, u8)> = Vec::new();
    // Endpoints still owed by the last interface descriptor.
    let mut owed = 0;
    while at < config.len() {
        let len = usize::from(config[at]);
        assert!(len >= 2 && at + len <= config.len(), "length at {at}");
        let d = &config[at..at + len];
        match d[1] {
            4 => {
                assert_eq!((len, owed), (9, 0), "interface at {at}");
                owed = d[4];
                alternates.push((d[2], d[3]));
                if d[3] == 0 {
                    numbers.push(d[2]);
                }
            }
            5 => {
                assert_eq!(len, 7);
                assert!(owed > 0, "an endpoint nobody asked for at {at}");
                owed -= 1;
                let (address, kind) = (d[2], d[3]);
                assert_eq!(address & 0x70, 0);
                assert_ne!(address & 0x0f, 0);
                assert!(
                    endpoints.iter().all(|e| e.0 != address),
                    "{address:#x} twice"
                );
                let packet = u16::from_le_bytes([d[4], d[5]]);
                match kind {
                    2 => assert_eq!(packet, bulk),
                    3 => assert!(packet <= 64 && d[6] != 0),
                    _ => panic!("endpoint type {kind}"),
                }
                endpoints.push((address, kind));
            }
            11 => {
                assert_eq!(len, 8);
                // It stands before the first interface it names.
                assert!(numbers.iter().all(|&n| n < d[2]));
                associations.push((d[2], d[3]));
            }
            _ => {}
        }
        at += len;
    }
    assert_eq!(owed, 0);
    assert_eq!(numbers, (0..interfaces).collect::<Vec<_>>());
    for (first, count) in &associations {
        assert!(first + count <= interfaces);
    }
    for pair in associations.windows(2) {
        assert!(pair[0].0 + pair[0].1 <= pair[1].0, "associations overlap");
    }
    endpoints
}

#[test]
fn all_four_layouts_are_well_formed_at_both_speeds() {
    for (d, release, interfaces, length) in layouts() {
        assert_eq!(
            u16::from_le_bytes([d.device()[12], d.device()[13]]),
            release
        );
        for speed in [Speed::High, Speed::Full] {
            let (config, len) = d.config(speed);
            assert_eq!(len, length);
            let endpoints = walk(&config[..len], speed, interfaces);
            let mut want: Vec<(u8, u8)> = vec![(0x81, 3), (0x02, 2), (0x82, 2)];
            if d.network.is_some() {
                want.extend([(0x84, 3), (0x03, 2), (0x83, 2)]);
            }
            if d.storage {
                want.extend([(0x05, 2), (0x85, 2)]);
            }
            assert_eq!(endpoints, want);
            // The disk is one bulk-only SCSI interface, the last one.
            if d.storage {
                let disk = &config[len - 23..len];
                assert_eq!(disk[..9], [9, 4, interfaces - 1, 0, 2, 8, 6, 0x50, 0]);
            }
        }
        let (other, len) = d.other_speed_config();
        let (full, full_len) = d.config(Speed::Full);
        assert_eq!((other[1], len), (7, full_len));
        assert_eq!(other[2..len], full[2..full_len]);
    }
}

#[test]
fn get_descriptor_gives_those_bytes_cut_at_every_length() {
    for (d, ..) in layouts() {
        let (config, len) = d.config(Speed::High);
        let mut pipe = ControlPipe::new(d);
        for asked in 1..=300u16 {
            let [lo, hi] = asked.to_le_bytes();
            let outcome = pipe.on_setup(&[0x80, 6, 0, 2, 0, 0, lo, hi]);
            let want = len.min(usize::from(asked));
            assert_eq!(outcome, SetupOutcome::DataIn { len: want as u16 });
            assert_eq!(pipe.reply(), &config[..want]);
        }
    }
}

#[test]
fn the_disks_requests_go_to_its_interface_only() {
    for (d, ..) in layouts() {
        for interface in 0..8u8 {
            let mut pipe = ControlPipe::new(d);
            pipe.on_setup(&[0, 9, 1, 0, 0, 0, 0, 0]);
            let disk = d.storage_interface() == Some(interface);
            let lun = pipe.on_setup(&[0xa1, 0xfe, 0, 0, interface, 0, 1, 0]);
            if disk {
                assert_eq!(lun, SetupOutcome::DataIn { len: 1 });
                assert_eq!(pipe.reply(), [0]);
            } else {
                assert_ne!(
                    lun,
                    SetupOutcome::DataIn { len: 1 },
                    "interface {interface}"
                );
            }
            let reset = pipe.on_setup(&[0x21, 0xff, 0, 0, interface, 0, 0, 0]);
            assert_eq!(reset == SetupOutcome::ResetStorage, disk);
        }
        // Without a disk its endpoints are not there to be cleared.
        for endpoint in [0x05, 0x85] {
            let mut pipe = ControlPipe::new(d);
            pipe.on_setup(&[0, 9, 1, 0, 0, 0, 0, 0]);
            let cleared = pipe.on_setup(&[2, 1, 0, 0, endpoint, 0, 0, 0]);
            assert_eq!(cleared != SetupOutcome::Stall, d.storage);
        }
    }
}
