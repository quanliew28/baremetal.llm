//! QMI messages: a header of seven bytes and items of type, length, value.
//! Every length is checked against what is there.

use alloc::vec::Vec;

use crate::Error;

pub const REQUEST: u8 = 0;
pub const RESPONSE: u8 = 2;
pub const INDICATION: u8 = 4;
const HEADER: usize = 7;

fn bad() -> Error {
    Error::Malformed("QMI message")
}

/// Reads little-endian values from the front.
#[derive(Clone, Copy, Debug)]
pub struct Reader<'a>(pub &'a [u8]);

impl<'a> Reader<'a> {
    pub fn take(&mut self, n: usize) -> Result<&'a [u8], Error> {
        if n > self.0.len() {
            return Err(bad());
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], Error> {
        let mut a = [0; N];
        a.copy_from_slice(self.take(N)?);
        Ok(a)
    }

    pub fn u8(&mut self) -> Result<u8, Error> {
        Ok(u8::from_le_bytes(self.array()?))
    }

    pub fn u16(&mut self) -> Result<u16, Error> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    pub fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    pub fn u64(&mut self) -> Result<u64, Error> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    pub fn done(&self) -> Result<(), Error> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err(bad())
        }
    }
}

#[derive(Debug)]
pub struct Message<'a> {
    pub kind: u8,
    pub txn: u16,
    pub id: u16,
    items: &'a [u8],
}

impl<'a> Message<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Message<'a>, Error> {
        let mut r = Reader(bytes);
        let (kind, txn, id) = (r.u8()?, r.u16()?, r.u16()?);
        let len = usize::from(r.u16()?);
        let items = r.take(len)?;
        // Every item must fit before any is used.
        let mut walk = Reader(items);
        while !walk.0.is_empty() {
            walk.u8()?;
            let n = usize::from(walk.u16()?);
            walk.take(n)?;
        }
        Ok(Message {
            kind,
            txn,
            id,
            items,
        })
    }

    pub fn get(&self, tag: u8) -> Option<Reader<'a>> {
        let mut r = Reader(self.items);
        while !r.0.is_empty() {
            let t = r.u8().ok()?;
            let n = usize::from(r.u16().ok()?);
            let value = r.take(n).ok()?;
            if t == tag {
                return Some(Reader(value));
            }
        }
        None
    }

    /// `(result, error)` of a response.
    pub fn result(&self) -> Result<(u16, u16), Error> {
        let mut r = self.get(2).ok_or_else(bad)?;
        Ok((r.u16()?, r.u16()?))
    }
}

/// Builds one message.
#[derive(Debug)]
pub struct Writer(Vec<u8>);

impl Writer {
    pub fn new(kind: u8, txn: u16, id: u16) -> Writer {
        let mut v = Vec::new();
        v.push(kind);
        v.extend_from_slice(&txn.to_le_bytes());
        v.extend_from_slice(&id.to_le_bytes());
        v.extend_from_slice(&[0, 0]);
        Writer(v)
    }

    /// One item. Items longer than 65535 bytes are not built here.
    pub fn item(mut self, tag: u8, value: &[u8]) -> Writer {
        let n = value.len().min(usize::from(u16::MAX));
        self.0.push(tag);
        self.0.extend_from_slice(&(n as u16).to_le_bytes());
        self.0.extend_from_slice(&value[..n]);
        self
    }

    pub fn u8(self, tag: u8, v: u8) -> Writer {
        self.item(tag, &[v])
    }

    pub fn u32(self, tag: u8, v: u32) -> Writer {
        self.item(tag, &v.to_le_bytes())
    }

    pub fn u64(self, tag: u8, v: u64) -> Writer {
        self.item(tag, &v.to_le_bytes())
    }

    pub fn finish(mut self) -> Vec<u8> {
        let len = (self.0.len() - HEADER) as u16;
        self.0[5..7].copy_from_slice(&len.to_le_bytes());
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_message_as_on_the_wire() {
        let m = Writer::new(REQUEST, 0x0102, 0x22)
            .u32(1, 4)
            .u8(0x10, 0)
            .finish();
        assert_eq!(
            m,
            [0, 2, 1, 0x22, 0, 11, 0, 1, 4, 0, 4, 0, 0, 0, 0x10, 1, 0, 0]
        );
        let p = Message::parse(&m).unwrap();
        assert_eq!((p.kind, p.txn, p.id), (0, 0x0102, 0x22));
        assert_eq!(p.get(1).unwrap().u32(), Ok(4));
        assert!(p.get(3).is_none());
    }

    #[test]
    fn lengths_that_do_not_fit_are_refused() {
        let good = Writer::new(RESPONSE, 1, 2).item(2, &[0; 4]).finish();
        for n in 0..good.len() {
            assert!(Message::parse(&good[..n]).is_err(), "{n}");
        }
        let mut long_item = good.clone();
        long_item[8] = 200;
        assert!(Message::parse(&long_item).is_err());
        let mut long_message = good.clone();
        long_message[5] = 200;
        assert!(Message::parse(&long_message).is_err());
        assert_eq!(Message::parse(&good).unwrap().result(), Ok((0, 0)));
        let short = Writer::new(RESPONSE, 1, 2).item(2, &[0; 2]).finish();
        assert!(Message::parse(&short).unwrap().result().is_err());
    }
}
