//! Record framing, CRC-32 and the little-endian field reader/writer.

use crate::PersistError;
use alloc::string::String;
use alloc::vec::Vec;

pub const MAGIC: [u8; 4] = *b"BMLP";
pub const HEADER_LEN: usize = 12;
pub const MAX_PAYLOAD: usize = 1 << 20;
pub(crate) const MAX_FILE_BYTES: usize = HEADER_LEN + MAX_PAYLOAD + 4;

/// Record kinds (stable numeric ids; never reuse).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum Kind {
    Settings = 1,
    Prefs = 2,
    ModelSel = 3,
    Conversation = 4,
    BenchEntry = 5,
    LogRecord = 6,
    Catalogue = 7,
    ChatNames = 8,
}

impl Kind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Settings => "settings",
            Self::Prefs => "prefs",
            Self::ModelSel => "model selection",
            Self::Conversation => "conversation",
            Self::BenchEntry => "benchmark entry",
            Self::LogRecord => "log record",
            Self::Catalogue => "model catalogue",
            Self::ChatNames => "chat names",
        }
    }
}

/// CRC-32/ISO-HDLC (IEEE 802.3, `zlib.crc32`), bitwise (records are small).
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

/// Wraps `payload` in a framed, CRC-protected record.
pub fn frame(kind: Kind, version: u16, payload: &[u8]) -> Result<Vec<u8>, PersistError> {
    if payload.len() > MAX_PAYLOAD {
        return Err(PersistError::TooLarge("record payload"));
    }
    let mut out = Vec::with_capacity(HEADER_LEN + payload.len() + 4);
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&(kind as u16).to_le_bytes());
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    let crc = crc32(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok(out)
}

/// A validated record (magic, bounds and CRC checked; version not yet).
#[derive(Debug)]
pub struct Frame<'a> {
    pub kind: u16,
    pub version: u16,
    pub payload: &'a [u8],
}

/// Parses one record at the start of `buf`; returns it and the bytes used.
pub fn parse_one(buf: &[u8]) -> Result<(Frame<'_>, usize), PersistError> {
    if buf.len() < HEADER_LEN + 4 {
        return Err(PersistError::Corrupt("truncated record"));
    }
    if buf[..4] != MAGIC {
        return Err(PersistError::Corrupt("bad magic"));
    }
    let kind = u16::from_le_bytes([buf[4], buf[5]]);
    let version = u16::from_le_bytes([buf[6], buf[7]]);
    let len = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize;
    if len > MAX_PAYLOAD {
        return Err(PersistError::Corrupt("payload length out of range"));
    }
    let total = HEADER_LEN + len + 4;
    if buf.len() < total {
        return Err(PersistError::Corrupt("truncated record"));
    }
    let stored = u32::from_le_bytes([
        buf[total - 4],
        buf[total - 3],
        buf[total - 2],
        buf[total - 1],
    ]);
    if crc32(&buf[..total - 4]) != stored {
        return Err(PersistError::Corrupt("checksum mismatch"));
    }
    Ok((
        Frame {
            kind,
            version,
            payload: &buf[HEADER_LEN..HEADER_LEN + len],
        },
        total,
    ))
}

/// Parses a single-record file of `kind`: exactly one record, no trailing
/// bytes. Returns `(version, payload)`.
pub fn parse_exact(buf: &[u8], kind: Kind) -> Result<(u16, &[u8]), PersistError> {
    let (f, used) = parse_one(buf)?;
    if used != buf.len() {
        return Err(PersistError::Corrupt("trailing bytes"));
    }
    if f.kind != kind as u16 {
        return Err(PersistError::Corrupt("wrong record kind"));
    }
    Ok((f.version, f.payload))
}

/// Field writer.
#[derive(Debug, Default)]
pub struct Writer {
    pub buf: Vec<u8>,
}

impl Writer {
    pub fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }
    pub fn bool(&mut self, v: bool) {
        self.buf.push(u8::from(v));
    }
    pub fn u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    pub fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    pub fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    pub fn f32(&mut self, v: f32) {
        self.u32(v.to_bits());
    }
    /// LEB128.
    pub fn varint(&mut self, mut v: u32) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                self.buf.push(b);
                return;
            }
            self.buf.push(b | 0x80);
        }
    }
    /// `u16 len` + UTF-8; fails if longer than 65535 bytes.
    pub fn str(&mut self, s: &str) -> Result<(), PersistError> {
        let len = u16::try_from(s.len()).map_err(|_| PersistError::TooLarge("string"))?;
        self.u16(len);
        self.buf.extend_from_slice(s.as_bytes());
        Ok(())
    }
    /// `u32 len` + UTF-8 (message text).
    pub fn text(&mut self, s: &str) -> Result<(), PersistError> {
        if MAX_PAYLOAD.saturating_sub(self.buf.len() + 4) < s.len() {
            return Err(PersistError::TooLarge("text"));
        }
        self.u32(s.len() as u32);
        self.buf.extend_from_slice(s.as_bytes());
        Ok(())
    }
}

/// Bounds-checked field reader.
#[derive(Debug)]
pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8], PersistError> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or(PersistError::Corrupt("field past end of payload"))?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    pub fn u8(&mut self) -> Result<u8, PersistError> {
        Ok(self.take(1)?[0])
    }
    pub fn bool(&mut self) -> Result<bool, PersistError> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(PersistError::Corrupt("bad bool")),
        }
    }
    pub fn u16(&mut self) -> Result<u16, PersistError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }
    pub fn u32(&mut self) -> Result<u32, PersistError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    pub fn u64(&mut self) -> Result<u64, PersistError> {
        let b = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(u64::from_le_bytes(a))
    }
    pub fn f32(&mut self) -> Result<f32, PersistError> {
        Ok(f32::from_bits(self.u32()?))
    }
    pub fn varint(&mut self) -> Result<u32, PersistError> {
        let mut v = 0u32;
        for shift in (0..35).step_by(7) {
            let b = self.u8()?;
            let part = u32::from(b & 0x7f);
            if shift == 28 && part > 0x0f {
                return Err(PersistError::Corrupt("varint overflow"));
            }
            v |= part << shift;
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err(PersistError::Corrupt("varint too long"))
    }
    pub fn str(&mut self) -> Result<String, PersistError> {
        let n = usize::from(self.u16()?);
        self.utf8(n)
    }
    pub fn text(&mut self) -> Result<String, PersistError> {
        let n = self.u32()? as usize;
        self.utf8(n)
    }
    fn utf8(&mut self, n: usize) -> Result<String, PersistError> {
        let b = self.take(n)?;
        core::str::from_utf8(b)
            .map(String::from)
            .map_err(|_| PersistError::Corrupt("invalid UTF-8"))
    }
    /// Fails if payload bytes remain (catches schema skew).
    pub fn finish(&self) -> Result<(), PersistError> {
        if self.pos == self.buf.len() {
            Ok(())
        } else {
            Err(PersistError::Corrupt("unexpected trailing payload bytes"))
        }
    }
    pub fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }
}

#[cfg(test)]
mod tests {
    use super::crc32;

    #[test]
    fn crc32_standard_check_vector() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
    }
}
