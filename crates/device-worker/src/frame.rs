//! Frames: `BMWK`, kind, three zeros, length, payload, CRC-32 of all behind
//! the mark. Numbers are little-endian.
//!
//! Two byte values are written as two bytes each ([`stuff`]): a serial port
//! keeps 0x1E for requests to the kernel. 0x1D twice, which is in no frame,
//! ends an unfinished one: the last host may have left in the middle. Text
//! between frames is the device's log.

use alloc::vec::Vec;

pub const MARK: [u8; 4] = *b"BMWK";
/// A step of 64 rows of 4096 numbers, or a long text.
pub const MOST: usize = 1 << 20;
const ESCAPE: u8 = 0x1D;
const LINK: u8 = 0x1E;
const HEAD: usize = 8;

pub fn crc32(mut crc: u32, bytes: &[u8]) -> u32 {
    crc = !crc;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = crc >> 1 ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

/// Appends a frame to `out`.
pub fn write(kind: u8, payload: &[u8], out: &mut Vec<u8>) {
    out.extend_from_slice(&MARK);
    let start = out.len();
    out.extend_from_slice(&[kind, 0, 0, 0]);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    let crc = crc32(0, &out[start..]);
    out.extend_from_slice(&crc.to_le_bytes());
}

/// `bytes` as they go over the wire.
pub fn stuff(bytes: &[u8], out: &mut Vec<u8>) {
    for &b in bytes {
        if matches!(b, ESCAPE | LINK) {
            out.extend_from_slice(&[ESCAPE, b ^ 0x20]);
        } else {
            out.push(b);
        }
    }
}

/// Puts frames together from single bytes; what is not one is dropped.
#[derive(Debug, Default)]
pub struct Reader {
    seen: usize,
    escaped: bool,
    frame: Vec<u8>,
}

impl Reader {
    /// The kind of a frame that ends with `byte`; [`Self::payload`] has the
    /// rest. A damaged frame gives `Err`.
    pub fn push(&mut self, byte: u8) -> Option<Result<u8, ()>> {
        let byte = if core::mem::take(&mut self.escaped) {
            if byte == ESCAPE {
                self.seen = 0;
                return None;
            }
            byte ^ 0x20
        } else if byte == ESCAPE {
            self.escaped = true;
            return None;
        } else {
            byte
        };
        if self.seen < MARK.len() {
            self.seen = match byte {
                b if b == MARK[self.seen] => self.seen + 1,
                b if b == MARK[0] => 1,
                _ => 0,
            };
            if self.seen == MARK.len() {
                self.frame.clear();
            }
            return None;
        }
        self.frame.push(byte);
        if self.frame.len() < HEAD {
            return None;
        }
        let len = self.word(4) as usize;
        if len > MOST {
            self.seen = 0;
            return Some(Err(()));
        }
        if self.frame.len() < HEAD + len + 4 {
            return None;
        }
        self.seen = 0;
        let good = crc32(0, &self.frame[..HEAD + len]) == self.word(HEAD + len);
        self.frame.truncate(HEAD + len);
        Some(if good { Ok(self.frame[0]) } else { Err(()) })
    }

    fn word(&self, at: usize) -> u32 {
        self.frame[at..at + 4]
            .iter()
            .rev()
            .fold(0, |w, b| w << 8 | u32::from(*b))
    }

    pub fn payload(&self) -> &[u8] {
        self.frame.get(HEAD..).unwrap_or(&[])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_with_every_byte_value_arrives_after_noise() {
        let payload: Vec<u8> = (0..=255).collect();
        let (mut frame, mut wire) = (Vec::new(), b"log BMW BMBM\n".to_vec());
        write(7, &payload, &mut frame);
        stuff(&frame, &mut wire);
        assert!(!wire.contains(&LINK));
        let mut reader = Reader::default();
        let got: Vec<_> = wire.iter().filter_map(|b| reader.push(*b)).collect();
        assert_eq!(got, [Ok(7)]);
        assert_eq!(reader.payload(), payload);
        assert_eq!(crc32(0, b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn a_damaged_or_endless_frame_is_told_and_the_next_one_works() {
        let mut wire = Vec::new();
        write(1, b"abc", &mut wire);
        wire[13] ^= 1;
        wire.extend_from_slice(b"BMWK\x01\0\0\0\xff\xff\xff\xff");
        write(2, b"", &mut wire);
        let mut reader = Reader::default();
        let got: Vec<_> = wire.iter().filter_map(|b| reader.push(*b)).collect();
        assert_eq!(got, [Err(()), Err(()), Ok(2)]);

        let mut wire = b"BMWK\x01\0\0\0\xff\0\0\0abc\x1d\x1d".to_vec();
        write(3, b"", &mut wire);
        let got: Vec<_> = wire.iter().filter_map(|b| reader.push(*b)).collect();
        assert_eq!(got, [Ok(3)]);
    }
}
