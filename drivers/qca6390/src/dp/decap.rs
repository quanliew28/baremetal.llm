//! Ethernet II frames to and from the two shapes the chip takes and gives.

use alloc::vec::Vec;
use wlan::Mac;

pub const ETHER_HEADER: usize = 14;
pub const EAPOL: u16 = 0x888e;
pub const SNAP: [u8; 6] = [0xaa, 0xaa, 0x03, 0, 0, 0];

pub fn ethertype(frame: &[u8]) -> u16 {
    frame
        .get(12..14)
        .map_or(0, |b| u16::from_be_bytes([b[0], b[1]]))
}

/// The 802.11 data frame (to the access point, no QoS field, sequence number
/// left to the firmware) that carries an Ethernet II frame. `None`: too short.
pub fn to_native_wifi(ether: &[u8], bssid: Mac, protected: bool, out: &mut Vec<u8>) -> Option<()> {
    let destination = ether.get(..6)?;
    let source = ether.get(6..12)?;
    let kind = ether.get(12..14)?;
    out.clear();
    // Data, to DS; the protected bit asks for encryption.
    out.extend_from_slice(&[0x08, 0x01 | u8::from(protected) << 6, 0, 0]);
    out.extend_from_slice(&bssid.0);
    out.extend_from_slice(source);
    out.extend_from_slice(destination);
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(&SNAP);
    out.extend_from_slice(kind);
    out.extend_from_slice(ether.get(ETHER_HEADER..)?);
    Some(())
}

/// The Ethernet II frame an 802.11 data frame with an LLC/SNAP body carries.
pub fn from_native_wifi(frame: &[u8]) -> Option<Vec<u8>> {
    let control = u16::from_le_bytes([*frame.first()?, *frame.get(1)?]);
    // Version 0, type data, and not one of the subtypes without a body.
    if control & 0x000f != 0x0008 || control & 0x0040 != 0 {
        return None;
    }
    let to_ds = control & 0x0100 != 0;
    let from_ds = control & 0x0200 != 0;
    let four = to_ds && from_ds;
    let qos = control & 0x0080 != 0;
    let mut header = 24 + if four { 6 } else { 0 };
    if qos {
        header += if control & 0x8000 != 0 { 6 } else { 2 };
    }
    let address = |at: usize| frame.get(at..at + 6);
    let destination = address(if to_ds { 16 } else { 4 })?;
    let source = address(match (to_ds, from_ds) {
        (true, true) => 24,
        (false, true) => 16,
        _ => 10,
    })?;
    let snap = frame.get(header..header + 8)?;
    if snap[..6] != SNAP {
        return None;
    }
    let mut ether = Vec::with_capacity(ETHER_HEADER + frame.len() - header - 8);
    ether.extend_from_slice(destination);
    ether.extend_from_slice(source);
    ether.extend_from_slice(&snap[6..]);
    ether.extend_from_slice(&frame[header + 8..]);
    Some(ether)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn there_and_back() {
        let ap = Mac([2, 0, 0, 0, 0, 1]);
        let mut ether = vec![3u8; 6];
        ether.extend_from_slice(&[4; 6]);
        ether.extend_from_slice(&[0x08, 0x00, 1, 2, 3]);
        let mut wifi = Vec::new();
        to_native_wifi(&ether, ap, true, &mut wifi).unwrap();
        assert_eq!(wifi[..2], [0x08, 0x41]);
        assert_eq!(wifi.len(), 24 + 8 + 3);
        // As the access point would send it on: from DS, addresses swapped round.
        let mut down = wifi.clone();
        down[1] = 0x02;
        down[4..10].copy_from_slice(&[3; 6]);
        down[10..16].copy_from_slice(&ap.0);
        down[16..22].copy_from_slice(&[4; 6]);
        assert_eq!(from_native_wifi(&down).unwrap(), ether);
        for n in 0..32 {
            assert_eq!(from_native_wifi(&down[..n]), None);
        }
        assert_eq!(to_native_wifi(&ether[..13], ap, false, &mut wifi), None);
    }
}
