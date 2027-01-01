//! USB descriptor builder for a high-speed CDC-ACM serial port.
//!
//! The test identity (`0x1209:0x0001`) is for bring-up only and is not a
//! production USB ID assignment (pid.codes `0x1209` is the open test VID).

/// Open test VID from pid.codes. Test use only.
pub const TEST_VID: u16 = 0x1209;
/// Documented test PID. Test use only; not a production assignment.
pub const TEST_PID: u16 = 0x0001;

/// USB descriptor type codes used by the builder.
pub const DT_DEVICE: u8 = 1;
pub const DT_CONFIGURATION: u8 = 2;
pub const DT_STRING: u8 = 3;
pub const DT_INTERFACE: u8 = 4;
pub const DT_ENDPOINT: u8 = 5;
pub const DT_DEVICE_QUALIFIER: u8 = 6;
pub const DT_OTHER_SPEED_CONFIGURATION: u8 = 7;
pub const DT_INTERFACE_ASSOCIATION: u8 = 11;
pub const DT_CS_INTERFACE: u8 = 0x24;

/// Standard USB 2.0 string descriptor 0 language ID (English US).
pub const LANGID_EN_US: u16 = 0x0409;

/// Total length of the configuration descriptor (including the 8-byte IAD).
///
/// 9 config + 8 IAD + 9 comm interface + 5 header + 5 call mgmt + 4 ACM +
/// 5 union + 7 notify endpoint + 9 data interface + 7 bulk OUT + 7 bulk IN.
pub const CONFIG_LEN: usize = 75;
/// What the network function adds: 8 IAD + 9 comm interface + 5 header +
/// 5 union + 13 Ethernet + 7 notify endpoint + 9 + 9 data interface without and
/// with endpoints + 7 bulk OUT + 7 bulk IN.
pub const NET_LEN: usize = 79;
/// What the disk adds: one interface and its two bulk endpoints.
pub const DISK_LEN: usize = 23;
/// The longest configuration descriptor.
pub const CONFIG_MAX: usize = CONFIG_LEN + NET_LEN + DISK_LEN;

/// The network function's interfaces and endpoints.
pub const NET_COMM_INTERFACE: u8 = 2;
pub const NET_DATA_INTERFACE: u8 = 3;
pub const NET_NOTIFY: u8 = 0x84;
pub const NET_OUT: u8 = 0x03;
pub const NET_IN: u8 = 0x83;
/// The disk's endpoints. Its interface number depends on the layout:
/// [`Descriptors::storage_interface`].
pub const DISK_OUT: u8 = 0x05;
pub const DISK_IN: u8 = 0x85;
/// The longest Ethernet frame, without its checksum.
pub const NET_FRAME: usize = 1514;
/// String index of the MAC address the host is to use.
const MAC_STRING: u8 = 4;

/// Link speed selected for the configuration descriptor's bulk max packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Speed {
    Full,
    High,
}

/// Descriptor identity and strings for the CDC-ACM device.
///
/// Strings are ASCII/UTF-8 static strings; they are encoded to UTF-16LE on
/// demand by [`Descriptors::string`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Descriptors {
    pub vid: u16,
    pub pid: u16,
    pub bcd_device: u16,
    pub manufacturer: &'static str,
    pub product: &'static str,
    pub serial: &'static str,
    /// Also be a disk (mass storage, bulk-only, SCSI).
    pub storage: bool,
    /// The host's MAC address as 12 hexadecimal digits: also be a CDC-ECM
    /// network device.
    pub network: Option<&'static str>,
    /// The serial port's bulk IN endpoint.
    pub bulk_in: u8,
    /// What the device may draw from the host, in steps of 2 mA.
    pub power: u8,
}

impl Descriptors {
    /// Build a descriptor set with a custom identity.
    pub const fn new(
        vid: u16,
        pid: u16,
        bcd_device: u16,
        manufacturer: &'static str,
        product: &'static str,
        serial: &'static str,
    ) -> Self {
        Self {
            vid,
            pid,
            bcd_device,
            manufacturer,
            product,
            serial,
            network: None,
            storage: false,
            bulk_in: 0x82,
            power: 50,
        }
    }

    /// Asks the host for `milliamps`, 100 if not called and at most 500.
    pub const fn with_power(mut self, milliamps: u16) -> Self {
        assert!(milliamps <= 500);
        self.power = (milliamps / 2) as u8;
        self
    }

    /// For a controller whose endpoints have one direction each: bulk IN on
    /// `address` in place of 0x82. The network function uses 0x83 itself.
    pub const fn with_bulk_in(mut self, address: u8) -> Self {
        self.bulk_in = address;
        self
    }

    /// The same device with a network function beside the serial port.
    pub const fn with_network(mut self, host_mac: &'static str) -> Self {
        self.network = Some(host_mac);
        self.released()
    }

    /// The same device with a disk after its other functions.
    pub const fn with_storage(mut self) -> Self {
        self.storage = true;
        self.released()
    }

    /// Each layout has its own release number, for a host that remembers the
    /// interfaces.
    const fn released(mut self) -> Self {
        self.bcd_device = match (self.network.is_some(), self.storage) {
            (false, false) => 0x0100,
            (true, false) => 0x0200,
            (false, true) => 0x0300,
            (true, true) => 0x0400,
        };
        self
    }

    /// Interfaces of the configuration.
    pub const fn interfaces(&self) -> u8 {
        let other = if self.network.is_some() { 4 } else { 2 };
        other + self.storage as u8
    }

    /// The disk's interface number: the last one.
    pub const fn storage_interface(&self) -> Option<u8> {
        if self.storage {
            Some(self.interfaces() - 1)
        } else {
            None
        }
    }

    /// Bring-up identity: `0x1209:0x0001`, test use only.
    pub const fn test_device() -> Self {
        Self::new(
            TEST_VID,
            TEST_PID,
            0x0100,
            "baremetal.llm",
            "BMLLM alioth CDC-ACM",
            "alioth-acm-0001",
        )
    }

    /// USB device descriptor (18 bytes). Uses the IAD composite device class
    /// triplet `0xEF/0x02/0x01` because the configuration carries an IAD.
    pub fn device(&self) -> [u8; 18] {
        let mut d = [0u8; 18];
        d[0] = 18;
        d[1] = DT_DEVICE;
        d[2] = 0x00; // bcdUSB 2.00 little-endian
        d[3] = 0x02;
        d[4] = 0xEF; // Miscellaneous
        d[5] = 0x02; // Common Class
        d[6] = 0x01; // Interface Association Descriptor
        d[7] = 64; // bMaxPacketSize0
        put_u16(&mut d, 8, self.vid);
        put_u16(&mut d, 10, self.pid);
        put_u16(&mut d, 12, self.bcd_device);
        d[14] = 1; // iManufacturer
        d[15] = 2; // iProduct
        d[16] = 3; // iSerialNumber
        d[17] = 1; // bNumConfigurations
        d
    }

    /// Device qualifier descriptor (10 bytes), for a high-speed capable
    /// device that also advertises full-speed operation.
    pub fn device_qualifier(&self) -> [u8; 10] {
        let mut d = [0u8; 10];
        d[0] = 10;
        d[1] = DT_DEVICE_QUALIFIER;
        d[2] = 0x00;
        d[3] = 0x02;
        d[4] = 0xEF;
        d[5] = 0x02;
        d[6] = 0x01;
        d[7] = 64;
        d[8] = 1;
        d[9] = 0;
        d
    }

    /// Configuration descriptor (IAD + CDC comm + ACM + data interfaces,
    /// notification interrupt IN and bulk IN/OUT endpoints).
    pub fn config(&self, speed: Speed) -> ([u8; CONFIG_MAX], usize) {
        let max_packet: u16 = match speed {
            Speed::High => 512,
            Speed::Full => 64,
        };
        let mut d = [0u8; CONFIG_MAX];
        let mut o = 0usize;

        // Configuration (9)
        d[o] = 9;
        d[o + 1] = DT_CONFIGURATION;
        d[o + 4] = self.interfaces();
        d[o + 5] = 1; // bConfigurationValue
        d[o + 6] = 0; // iConfiguration
        d[o + 7] = 0x80; // bus powered, no remote wakeup
        d[o + 8] = self.power;
        o += 9;

        // Interface Association Descriptor (8): comm + data as one function
        d[o] = 8;
        d[o + 1] = DT_INTERFACE_ASSOCIATION;
        d[o + 2] = 0; // bFirstInterface
        d[o + 3] = 2; // bInterfaceCount
        d[o + 4] = 0x02; // CDC
        d[o + 5] = 0x02; // ACM
        d[o + 6] = 0x01; // AT commands (protocol 1)
        d[o + 7] = 0; // iFunction
        o += 8;

        // Communication interface 0 (9)
        d[o] = 9;
        d[o + 1] = DT_INTERFACE;
        d[o + 2] = 0; // bInterfaceNumber
        d[o + 3] = 0; // bAlternateSetting
        d[o + 4] = 1; // bNumEndpoints (notification)
        d[o + 5] = 0x02; // CDC communication
        d[o + 6] = 0x02; // ACM
        d[o + 7] = 0x01; // AT
        d[o + 8] = 0; // iInterface
        o += 9;

        // CDC Header functional descriptor (5)
        d[o] = 5;
        d[o + 1] = DT_CS_INTERFACE;
        d[o + 2] = 0x00; // Header
        put_u16(&mut d, o + 3, 0x0110); // bcdCDC 1.10
        o += 5;

        // CDC Call Management functional descriptor (5)
        d[o] = 5;
        d[o + 1] = DT_CS_INTERFACE;
        d[o + 2] = 0x01; // Call Management
        d[o + 3] = 0x00; // bmCapabilities: no call mgmt over data
        d[o + 4] = 1; // bDataInterface
        o += 5;

        // CDC ACM functional descriptor (4)
        d[o] = 4;
        d[o + 1] = DT_CS_INTERFACE;
        d[o + 2] = 0x02; // ACM
        d[o + 3] = 0x02; // bmCapabilities: line coding + control line state
        o += 4;

        // CDC Union functional descriptor (5)
        d[o] = 5;
        d[o + 1] = DT_CS_INTERFACE;
        d[o + 2] = 0x06; // Union
        d[o + 3] = 0; // master interface
        d[o + 4] = 1; // slave interface
        o += 5;

        // Notification endpoint 0x81: interrupt IN, 16 bytes, 10 ms/uframe
        o = endpoint(&mut d, o, 0x81, 0x03, 16, 10);

        // Data interface 1 (9)
        d[o] = 9;
        d[o + 1] = DT_INTERFACE;
        d[o + 2] = 1; // bInterfaceNumber
        d[o + 3] = 0; // bAlternateSetting
        d[o + 4] = 2; // bNumEndpoints
        d[o + 5] = 0x0A; // CDC data
        d[o + 6] = 0x00;
        d[o + 7] = 0x00;
        d[o + 8] = 0; // iInterface
        o += 9;

        // Bulk OUT endpoint 0x02 and bulk IN endpoint, 0x82 on most boards
        o = endpoint(&mut d, o, 0x02, 0x02, max_packet, 0);
        o = endpoint(&mut d, o, self.bulk_in, 0x02, max_packet, 0);

        debug_assert_eq!(o, CONFIG_LEN);
        if self.network.is_some() {
            o = network(&mut d, o, max_packet);
        }
        if let Some(number) = self.storage_interface() {
            // Mass storage (8), SCSI (6), bulk-only (0x50).
            d[o..o + 9].copy_from_slice(&[9, DT_INTERFACE, number, 0, 2, 8, 6, 0x50, 0]);
            o += 9;
            o = endpoint(&mut d, o, DISK_OUT, 2, max_packet, 0);
            o = endpoint(&mut d, o, DISK_IN, 2, max_packet, 0);
        }
        put_u16(&mut d, 2, o as u16);
        (d, o)
    }

    /// Other-speed configuration descriptor (type 7): same layout with
    /// full-speed bulk max packet size 64.
    pub fn other_speed_config(&self) -> ([u8; CONFIG_MAX], usize) {
        let (mut d, len) = self.config(Speed::Full);
        d[1] = DT_OTHER_SPEED_CONFIGURATION;
        (d, len)
    }

    /// Byte length of string descriptor `index` (0 = language, 1 = maker,
    /// 2 = product, 3 = serial), including the 2-byte header, or `None`.
    pub fn string_len(&self, index: u8) -> Option<usize> {
        match index {
            0 => Some(4),
            1 => Some(2 + 2 * self.manufacturer.chars().count()),
            2 => Some(2 + 2 * self.product.chars().count()),
            3 => Some(2 + 2 * self.serial.chars().count()),
            MAC_STRING => self.network.map(|mac| 2 + 2 * mac.len()),
            _ => None,
        }
    }

    /// Build string descriptor `index` into `out`. Returns the number of bytes
    /// written, or `None` if the index is unknown or `out` is too small.
    pub fn string(&self, index: u8, out: &mut [u8]) -> Option<usize> {
        let needed = self.string_len(index)?;
        if out.len() < needed || needed > 255 {
            return None;
        }
        out[0] = needed as u8;
        out[1] = DT_STRING;
        if index == 0 {
            put_u16(out, 2, LANGID_EN_US);
            return Some(4);
        }
        let text = match index {
            1 => self.manufacturer,
            2 => self.product,
            MAC_STRING => self.network?,
            _ => self.serial,
        };
        let mut o = 2;
        for unit in text.encode_utf16() {
            put_u16(out, o, unit);
            o += 2;
        }
        Some(o)
    }
}

/// Appends the CDC-ECM function (USB CDC 1.2 and ECM 1.2 subclass layouts).
fn network(d: &mut [u8; CONFIG_MAX], mut o: usize, max_packet: u16) -> usize {
    let (comm, data) = (NET_COMM_INTERFACE, NET_DATA_INTERFACE);
    let mut put = |bytes: &[u8]| {
        d[o..o + bytes.len()].copy_from_slice(bytes);
        o += bytes.len();
    };
    // Association: communication (2), Ethernet (6), no protocol.
    put(&[8, DT_INTERFACE_ASSOCIATION, comm, 2, 0x02, 0x06, 0, 0]);
    put(&[9, DT_INTERFACE, comm, 0, 1, 0x02, 0x06, 0, 0]);
    put(&[5, DT_CS_INTERFACE, 0x00, 0x20, 0x01]); // header, CDC 1.20
    put(&[5, DT_CS_INTERFACE, 0x06, comm, data]); // union
    let [lo, hi] = (NET_FRAME as u16).to_le_bytes();
    // Ethernet: MAC string, no statistics, frame size, no filters.
    put(&[
        13,
        DT_CS_INTERFACE,
        0x0f,
        MAC_STRING,
        0,
        0,
        0,
        0,
        lo,
        hi,
        0,
        0,
        0,
    ]);
    let [lo, hi] = max_packet.to_le_bytes();
    put(&[7, DT_ENDPOINT, NET_NOTIFY, 0x03, 16, 0, 9]);
    // Setting 0 has no endpoints: the host picks 1 to start the network.
    put(&[9, DT_INTERFACE, data, 0, 0, 0x0a, 0, 0, 0]);
    put(&[9, DT_INTERFACE, data, 1, 2, 0x0a, 0, 0, 0]);
    put(&[7, DT_ENDPOINT, NET_OUT, 0x02, lo, hi, 0]);
    put(&[7, DT_ENDPOINT, NET_IN, 0x02, lo, hi, 0]);
    o
}

fn put_u16(buf: &mut [u8], offset: usize, value: u16) {
    let le = value.to_le_bytes();
    buf[offset] = le[0];
    buf[offset + 1] = le[1];
}

fn endpoint(
    d: &mut [u8],
    offset: usize,
    address: u8,
    attributes: u8,
    max_packet: u16,
    interval: u8,
) -> usize {
    d[offset] = 7;
    d[offset + 1] = DT_ENDPOINT;
    d[offset + 2] = address;
    d[offset + 3] = attributes;
    put_u16(d, offset + 4, max_packet);
    d[offset + 6] = interval;
    offset + 7
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec::Vec;

    // What main sends with no disk, taken from its builder. A host remembers
    // interfaces, so not a byte may change.
    const SERIAL_DEVICE: [u8; 18] = [
        0x12, 0x01, 0x00, 0x02, 0xef, 0x02, 0x01, 0x40, 0x09, 0x12, 0x01, 0x00, 0x00, 0x01, 0x01,
        0x02, 0x03, 0x01,
    ];
    const SERIAL_CONFIG: [u8; 75] = [
        0x09, 0x02, 0x4b, 0x00, 0x02, 0x01, 0x00, 0x80, 0x32, 0x08, 0x0b, 0x00, 0x02, 0x02, 0x02,
        0x01, 0x00, 0x09, 0x04, 0x00, 0x00, 0x01, 0x02, 0x02, 0x01, 0x00, 0x05, 0x24, 0x00, 0x10,
        0x01, 0x05, 0x24, 0x01, 0x00, 0x01, 0x04, 0x24, 0x02, 0x02, 0x05, 0x24, 0x06, 0x00, 0x01,
        0x07, 0x05, 0x81, 0x03, 0x10, 0x00, 0x0a, 0x09, 0x04, 0x01, 0x00, 0x02, 0x0a, 0x00, 0x00,
        0x00, 0x07, 0x05, 0x02, 0x02, 0x00, 0x02, 0x00, 0x07, 0x05, 0x82, 0x02, 0x00, 0x02, 0x00,
    ];
    const NETWORK_DEVICE: [u8; 18] = [
        0x12, 0x01, 0x00, 0x02, 0xef, 0x02, 0x01, 0x40, 0x09, 0x12, 0x01, 0x00, 0x00, 0x02, 0x01,
        0x02, 0x03, 0x01,
    ];
    const NETWORK_CONFIG: [u8; 154] = [
        0x09, 0x02, 0x9a, 0x00, 0x04, 0x01, 0x00, 0x80, 0x32, 0x08, 0x0b, 0x00, 0x02, 0x02, 0x02,
        0x01, 0x00, 0x09, 0x04, 0x00, 0x00, 0x01, 0x02, 0x02, 0x01, 0x00, 0x05, 0x24, 0x00, 0x10,
        0x01, 0x05, 0x24, 0x01, 0x00, 0x01, 0x04, 0x24, 0x02, 0x02, 0x05, 0x24, 0x06, 0x00, 0x01,
        0x07, 0x05, 0x81, 0x03, 0x10, 0x00, 0x0a, 0x09, 0x04, 0x01, 0x00, 0x02, 0x0a, 0x00, 0x00,
        0x00, 0x07, 0x05, 0x02, 0x02, 0x00, 0x02, 0x00, 0x07, 0x05, 0x82, 0x02, 0x00, 0x02, 0x00,
        0x08, 0x0b, 0x02, 0x02, 0x02, 0x06, 0x00, 0x00, 0x09, 0x04, 0x02, 0x00, 0x01, 0x02, 0x06,
        0x00, 0x00, 0x05, 0x24, 0x00, 0x20, 0x01, 0x05, 0x24, 0x06, 0x02, 0x03, 0x0d, 0x24, 0x0f,
        0x04, 0x00, 0x00, 0x00, 0x00, 0xea, 0x05, 0x00, 0x00, 0x00, 0x07, 0x05, 0x84, 0x03, 0x10,
        0x00, 0x09, 0x09, 0x04, 0x03, 0x00, 0x00, 0x0a, 0x00, 0x00, 0x00, 0x09, 0x04, 0x03, 0x01,
        0x02, 0x0a, 0x00, 0x00, 0x00, 0x07, 0x05, 0x03, 0x02, 0x00, 0x02, 0x00, 0x07, 0x05, 0x83,
        0x02, 0x00, 0x02, 0x00,
    ];

    #[test]
    fn layouts_without_a_disk_are_as_on_main_byte_for_byte() {
        let serial = Descriptors::test_device();
        let network = serial.with_network("02424D4C4C01");
        for (desc, device, config) in [
            (serial, SERIAL_DEVICE, &SERIAL_CONFIG[..]),
            (network, NETWORK_DEVICE, &NETWORK_CONFIG[..]),
        ] {
            assert_eq!(desc.device(), device);
            let (d, len) = desc.config(Speed::High);
            assert_eq!(&d[..len], config);
        }
    }

    #[test]
    fn disk_follows_the_other_functions() {
        let serial = Descriptors::test_device();
        let network = serial.with_network("02424D4C4C01");
        let all = [
            serial,
            network,
            serial.with_storage(),
            network.with_storage(),
        ];
        assert_eq!(
            all.map(|d| (d.bcd_device, d.interfaces(), d.storage_interface())),
            [
                (0x0100, 2, None),
                (0x0200, 4, None),
                (0x0300, 3, Some(2)),
                (0x0400, 5, Some(4)),
            ]
        );
        assert_eq!(serial.with_storage().with_network("02424D4C4C01"), all[3]);
        for (plain, disk, number) in [(serial, all[2], 2), (network, all[3], 4)] {
            for (speed, lo, hi) in [(Speed::High, 0, 2), (Speed::Full, 64, 0)] {
                let (a, a_len) = plain.config(speed);
                let (b, b_len) = disk.config(speed);
                assert_eq!(b_len, a_len + DISK_LEN);
                assert_eq!(u16::from_le_bytes([b[2], b[3]]), b_len as u16);
                assert_eq!(b[4], number + 1);
                // What was there stays as it was.
                assert_eq!(a[5..a_len], b[5..a_len]);
                assert_eq!(
                    b[a_len..b_len],
                    [
                        9, 4, number, 0, 2, 8, 6, 0x50, 0, // interface
                        7, 5, 0x05, 2, lo, hi, 0, // OUT
                        7, 5, 0x85, 2, lo, hi, 0, // IN
                    ]
                );
            }
        }
    }

    #[test]
    fn device_descriptor_fields() {
        let desc = Descriptors::test_device();
        let d = desc.device();
        assert_eq!(d.len(), 18);
        assert_eq!(d[0], 18);
        assert_eq!(d[1], DT_DEVICE);
        assert_eq!(u16::from_le_bytes([d[2], d[3]]), 0x0200);
        assert_eq!((d[4], d[5], d[6]), (0xEF, 0x02, 0x01));
        assert_eq!(d[7], 64);
        assert_eq!(u16::from_le_bytes([d[8], d[9]]), TEST_VID);
        assert_eq!(u16::from_le_bytes([d[10], d[11]]), TEST_PID);
        assert_eq!((d[14], d[15], d[16], d[17]), (1, 2, 3, 1));
    }

    #[test]
    fn config_descriptor_layout_and_lengths() {
        let desc = Descriptors::test_device();
        let (d, len) = desc.config(Speed::High);
        assert_eq!(len, CONFIG_LEN);
        assert_eq!(d[0], 9);
        assert_eq!(d[1], DT_CONFIGURATION);
        assert_eq!(u16::from_le_bytes([d[2], d[3]]), CONFIG_LEN as u16);
        assert_eq!(d[4], 2);
        // Walk every sub-descriptor and confirm exact total length.
        let mut o = 0usize;
        let mut types = [0u8; 16];
        let mut n = 0usize;
        while o < len {
            let l = d[o] as usize;
            assert!(l >= 2, "zero/invalid descriptor length at {o}");
            assert!(o + l <= len);
            if n < types.len() {
                types[n] = d[o + 1];
            }
            n += 1;
            o += l;
        }
        assert_eq!(o, len);
        assert_eq!(
            &types[..n],
            &[
                DT_CONFIGURATION,
                DT_INTERFACE_ASSOCIATION,
                DT_INTERFACE,
                DT_CS_INTERFACE,
                DT_CS_INTERFACE,
                DT_CS_INTERFACE,
                DT_CS_INTERFACE,
                DT_ENDPOINT,
                DT_INTERFACE,
                DT_ENDPOINT,
                DT_ENDPOINT,
            ]
        );
        // IAD conformance: count=2, class CDC/ACM/AT.
        assert_eq!(
            &d[9..17],
            &[8, DT_INTERFACE_ASSOCIATION, 0, 2, 0x02, 0x02, 0x01, 0]
        );
        // Notification endpoint: interrupt IN 16 bytes.
        assert_eq!(&d[45..52], &[7, DT_ENDPOINT, 0x81, 0x03, 16, 0, 10]);
        // Bulk endpoints: max packet 512 at HS.
        assert_eq!(&d[61..68], &[7, DT_ENDPOINT, 0x02, 0x02, 0x00, 0x02, 0]);
        assert_eq!(&d[68..75], &[7, DT_ENDPOINT, 0x82, 0x02, 0x00, 0x02, 0]);
    }

    #[test]
    fn full_speed_and_other_speed_bulk_are_64() {
        let desc = Descriptors::test_device();
        let (d, len) = desc.other_speed_config();
        assert_eq!(len, CONFIG_LEN);
        assert_eq!(d[1], DT_OTHER_SPEED_CONFIGURATION);
        assert_eq!(u16::from_le_bytes([d[65], d[66]]), 64);
        assert_eq!(u16::from_le_bytes([d[72], d[73]]), 64);
    }

    #[test]
    fn string_descriptors_are_utf16le() {
        let desc = Descriptors::test_device();
        let mut buf = [0u8; 256];
        let n = desc.string(0, &mut buf).unwrap();
        assert_eq!(&buf[..n], &[4, DT_STRING, 0x09, 0x04]);
        let n = desc.string(1, &mut buf).unwrap();
        assert_eq!(buf[0] as usize, n);
        assert_eq!(
            (buf[0], buf[1]),
            ((2 + 2 * b"baremetal.llm".len()) as u8, DT_STRING)
        );
        let expected = b"baremetal.llm";
        assert_eq!(n, 2 + expected.len() * 2);
        for (i, &b) in expected.iter().enumerate() {
            assert_eq!(&buf[2 + i * 2..4 + i * 2], &[b, 0]);
        }
        assert!(desc.string(4, &mut buf).is_none());
        let mut tiny = [0u8; 4];
        assert!(desc.string(2, &mut tiny).is_none());
    }

    #[test]
    fn qualifier_fields() {
        let q = Descriptors::test_device().device_qualifier();
        assert_eq!(q[0], 10);
        assert_eq!(q[1], DT_DEVICE_QUALIFIER);
        assert_eq!(u16::from_le_bytes([q[2], q[3]]), 0x0200);
        assert_eq!((q[4], q[5], q[6]), (0xEF, 0x02, 0x01));
        assert_eq!((q[7], q[8], q[9]), (64, 1, 0));
    }

    #[test]
    fn network_function_follows_the_serial_port() {
        let plain = Descriptors::test_device();
        let net = plain.with_network("02424D4C4C01");
        for (speed, packet) in [(Speed::High, 512), (Speed::Full, 64)] {
            let (a, a_len) = plain.config(speed);
            let (b, b_len) = net.config(speed);
            assert_eq!((a_len, b_len), (CONFIG_LEN, CONFIG_LEN + NET_LEN));
            // The serial port is as before, but for the length and the count.
            assert_eq!(a[5..a_len], b[5..a_len]);
            assert_eq!((a[4], b[4]), (2, 4));
            let (mut o, mut interfaces, mut endpoints) = (0, Vec::new(), Vec::new());
            while o < b_len {
                let l = b[o] as usize;
                assert!(l >= 2 && o + l <= b_len);
                match b[o + 1] {
                    DT_INTERFACE => interfaces.push((b[o + 2], b[o + 3], b[o + 4])),
                    DT_ENDPOINT => {
                        endpoints.push((b[o + 2], u16::from_le_bytes([b[o + 4], b[o + 5]])))
                    }
                    _ => {}
                }
                o += l;
            }
            assert_eq!(o, b_len);
            assert_eq!(
                interfaces,
                [(0, 0, 1), (1, 0, 2), (2, 0, 1), (3, 0, 0), (3, 1, 2)]
            );
            assert_eq!(
                endpoints[3..],
                [(NET_NOTIFY, 16), (NET_OUT, packet), (NET_IN, packet)]
            );
        }
        let mut out = [0u8; 64];
        assert_eq!(net.string(4, &mut out), Some(26));
        assert_eq!((out[2], out[4], out[24]), (b'0', b'2', b'1'));
        assert_eq!(plain.string(4, &mut out), None);
    }
}
