//! The small file beside a partial download that says what it is part of.

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write;
use file_share::{FileError, Volume};

/// Added to the target's name.
pub const RECORD_SUFFIX: &str = ".download";
pub const MAX_RECORD: usize = 16 * 1024;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Record {
    /// Without the query, which may hold a secret.
    pub url: String,
    /// A strong `ETag` or `Last-Modified`; empty if the server gives neither.
    pub identity: String,
    pub size: u64,
    /// Bytes that `prefix` is the SHA-256 of.
    pub committed: u64,
    pub prefix: [u8; 32],
    pub wanted: Option<[u8; 32]>,
    pub name: String,
}

pub(crate) fn hex(digest: &[u8; 32]) -> String {
    let mut out = String::new();
    for byte in digest {
        let _ = write!(out, "{byte:02x}");
    }
    out
}

pub(crate) fn unhex(text: &str) -> Option<[u8; 32]> {
    let text = text.as_bytes();
    if text.len() != 64 || !text.iter().all(u8::is_ascii_hexdigit) {
        return None;
    }
    let mut out = [0; 32];
    for (byte, pair) in out.iter_mut().zip(text.chunks(2)) {
        *byte = u8::from_str_radix(core::str::from_utf8(pair).ok()?, 16).ok()?;
    }
    Some(out)
}

impl Record {
    pub fn text(&self) -> String {
        let wanted = self.wanted.map_or_else(|| "-".to_string(), |w| hex(&w));
        let mut out = String::new();
        let _ = write!(
            out,
            "1\n{}\n{}\n{}\n{}\n{}\n{wanted}\n{}\n",
            self.url,
            self.identity,
            self.size,
            self.committed,
            hex(&self.prefix),
            self.name
        );
        out
    }

    pub fn parse(text: &str) -> Option<Record> {
        let mut lines = text.strip_suffix('\n')?.split('\n');
        if lines.next()? != "1" {
            return None;
        }
        let record = Record {
            url: lines.next()?.into(),
            identity: lines.next()?.into(),
            size: lines.next()?.parse().ok()?,
            committed: lines.next()?.parse().ok()?,
            prefix: unhex(lines.next()?)?,
            wanted: match lines.next()? {
                "-" => None,
                wanted => Some(unhex(wanted)?),
            },
            name: lines.next()?.into(),
        };
        (lines.next().is_none() && record.committed <= record.size).then_some(record)
    }

    pub fn read<V: Volume + ?Sized>(volume: &mut V, path: &str) -> Option<Record> {
        let size = usize::try_from(volume.stat(path).ok()?.size).ok()?;
        if size > MAX_RECORD {
            return None;
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(size).ok()?;
        bytes.resize(size, 0);
        let mut done = 0;
        while done < size {
            match volume.read_at(path, done as u64, &mut bytes[done..]) {
                Ok(0) | Err(_) => return None,
                Ok(n) => done += n,
            }
        }
        Record::parse(core::str::from_utf8(&bytes).ok()?)
    }

    /// Replaces the file in one step.
    pub fn write<V: Volume + ?Sized>(&self, volume: &mut V, path: &str) -> Result<(), FileError> {
        let text = self.text();
        if text.len() > MAX_RECORD {
            return Err(FileError::TooLarge);
        }
        let id = volume.create(path, Some(text.len() as u64), true)?;
        let done = volume
            .write_at(id, 0, text.as_bytes())
            .and_then(|()| volume.commit(id, None).map(|_| ()));
        if done.is_err() {
            volume.abort(id);
        }
        done
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_damage() {
        let record = Record {
            url: "https://a/x".into(),
            identity: "\"e\"".into(),
            size: 10,
            committed: 4,
            prefix: [7; 32],
            wanted: Some([0xab; 32]),
            name: "x.gguf".into(),
        };
        let text = record.text();
        assert_eq!(Record::parse(&text), Some(record));
        for cut in 0..text.len() {
            assert_eq!(Record::parse(&text[..cut]), None, "{cut}");
        }
        assert_eq!(Record::parse(&text.replace("\n4\n", "\n11\n")), None);
        assert_eq!(Record::parse(&(text + "more\n")), None);
        assert_eq!(unhex(&"é".repeat(32)), None);
        assert_eq!(unhex(&"+1".repeat(32)), None);
    }
}
