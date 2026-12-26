//! DNS messages (RFC 1035): one question for the IPv4 addresses of a name, and
//! the reading of its answer. No state and no socket.

use alloc::vec::Vec;

use smoltcp::wire::Ipv4Address;

/// The longest name on the wire, and the longest label.
const MAX_NAME: usize = 255;
const MAX_LABEL: usize = 63;
/// Answer records read; the rest of a longer answer is not looked at.
const MAX_RECORDS: usize = 32;
/// Addresses kept of one name.
pub const MAX_ADDRESSES: usize = 8;
/// Aliases followed from one name.
const MAX_ALIASES: usize = 8;
const HEADER: usize = 12;
const TYPE_A: u16 = 1;
const TYPE_CNAME: u16 = 5;
const CLASS_IN: u16 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DnsError {
    /// Not a name that can be asked for.
    BadName,
    /// No more lookups at once.
    Busy,
    /// No name server is known.
    NoServer,
    TimedOut,
    /// The name does not exist.
    NotFound,
    /// The name exists and has no IPv4 address.
    NoAddress,
    /// The server said it could not or would not answer.
    ServerFailure,
    /// The answer did not fit, and there is no DNS over TCP here.
    Truncated,
    Malformed,
}

/// What an answer says.
#[derive(Debug, PartialEq, Eq)]
pub enum Answer {
    Found {
        addresses: Vec<Ipv4Address>,
        /// The shortest time to live on the way to them, in seconds.
        ttl: u32,
    },
    Failed(DnsError),
}

/// `name` as it goes on the wire, in lower case.
pub fn encode(name: &str) -> Result<Vec<u8>, DnsError> {
    let name = name.strip_suffix('.').unwrap_or(name);
    if name.len() + 2 > MAX_NAME {
        return Err(DnsError::BadName);
    }
    let mut out = Vec::with_capacity(name.len() + 2);
    for label in name.split('.') {
        let plain = |b: u8| b.is_ascii_alphanumeric() || b == b'-' || b == b'_';
        if label.is_empty() || label.len() > MAX_LABEL || !label.bytes().all(plain) {
            return Err(DnsError::BadName);
        }
        out.push(label.len() as u8);
        out.extend(label.bytes().map(|b| b.to_ascii_lowercase()));
    }
    out.push(0);
    Ok(out)
}

/// The question for `name`, which [`encode`] made.
pub fn question(id: u16, name: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER + name.len() + 4);
    // One question; recursion is asked for.
    for field in [id, 0x0100, 1, 0, 0, 0] {
        out.extend_from_slice(&field.to_be_bytes());
    }
    out.extend_from_slice(name);
    out.extend_from_slice(&TYPE_A.to_be_bytes());
    out.extend_from_slice(&CLASS_IN.to_be_bytes());
    out
}

fn u16_at(message: &[u8], at: usize) -> Option<u16> {
    let bytes = message.get(at..at.checked_add(2)?)?;
    Some(u16::from_be_bytes([bytes[0], bytes[1]]))
}

/// The name at `at`, in lower case and without pointers, and where what follows
/// it begins. A pointer must lead to before the piece it ends, so every jump
/// goes further back and none can go round.
fn name_at(message: &[u8], mut at: usize) -> Option<(Vec<u8>, usize)> {
    let mut name = Vec::new();
    let mut start = at;
    let mut after = None;
    loop {
        let length = usize::from(*message.get(at)?);
        match length {
            0 => {
                name.push(0);
                return Some((name, after.unwrap_or(at + 1)));
            }
            _ if length & 0xc0 == 0xc0 => {
                let target = usize::from(u16_at(message, at)? & 0x3fff);
                if target >= start || target < HEADER {
                    return None;
                }
                after.get_or_insert(at + 2);
                (at, start) = (target, target);
            }
            1..=MAX_LABEL => {
                let label = message.get(at + 1..at + 1 + length)?;
                if name.len() + length + 2 > MAX_NAME {
                    return None;
                }
                name.push(length as u8);
                name.extend(label.iter().map(u8::to_ascii_lowercase));
                at += 1 + length;
            }
            _ => return None,
        }
    }
}

struct Record {
    owner: Vec<u8>,
    kind: u16,
    ttl: u32,
    /// Where its data begins, and how long it is.
    data: usize,
    length: usize,
}

/// The record at `at` and where the next begins.
fn record(message: &[u8], at: usize) -> Option<(Record, usize)> {
    let (owner, at) = name_at(message, at)?;
    let kind = u16_at(message, at)?;
    let class = u16_at(message, at + 2)?;
    let ttl = u32::from(u16_at(message, at + 4)?) << 16 | u32::from(u16_at(message, at + 6)?);
    let length = usize::from(u16_at(message, at + 8)?);
    let data = at + 10;
    let end = data.checked_add(length).filter(|&e| e <= message.len())?;
    let record = Record {
        owner,
        // Another class is nothing we asked about.
        kind: if class == CLASS_IN { kind } else { 0 },
        // RFC 2181: a time with the top bit set counts as none.
        ttl: if ttl > i32::MAX as u32 { 0 } else { ttl },
        data,
        length,
    };
    Some((record, end))
}

/// What `message` says about `name`. `None`: it is not the answer to the
/// question with this `id`, and the wait goes on.
pub fn answer(message: &[u8], id: u16, name: &[u8]) -> Option<Answer> {
    let flags = u16_at(message, 2)?;
    let response = flags & 0x8000 != 0 && flags & 0x7800 == 0;
    if u16_at(message, 0)? != id || !response || u16_at(message, 4)? != 1 {
        return None;
    }
    let (asked, at) = name_at(message, HEADER)?;
    if asked != name || u16_at(message, at)? != TYPE_A || u16_at(message, at + 2)? != CLASS_IN {
        return None;
    }
    let failed = |why| Some(Answer::Failed(why));
    match flags & 0xf {
        0 => {}
        3 => return failed(DnsError::NotFound),
        _ => return failed(DnsError::ServerFailure),
    }
    if flags & 0x0200 != 0 {
        return failed(DnsError::Truncated);
    }
    let count = usize::from(u16_at(message, 6)?).min(MAX_RECORDS);
    let mut records = Vec::with_capacity(count);
    let mut at = at + 4;
    for _ in 0..count {
        let Some((found, next)) = record(message, at) else {
            return failed(DnsError::Malformed);
        };
        records.push(found);
        at = next;
    }
    Some(follow(message, &records, asked))
}

/// The addresses of `name`, by way of its aliases, in whatever order they came.
fn follow(message: &[u8], records: &[Record], mut name: Vec<u8>) -> Answer {
    let mut ttl = u32::MAX;
    for _ in 0..=MAX_ALIASES {
        let mut addresses = Vec::new();
        for r in records
            .iter()
            .filter(|r| r.owner == name && r.kind == TYPE_A)
        {
            let Some(&[a, b, c, d]) = message.get(r.data..r.data + r.length) else {
                return Answer::Failed(DnsError::Malformed);
            };
            if addresses.len() < MAX_ADDRESSES {
                addresses.push(Ipv4Address::new(a, b, c, d));
                ttl = ttl.min(r.ttl);
            }
        }
        if !addresses.is_empty() {
            return Answer::Found { addresses, ttl };
        }
        let alias = records
            .iter()
            .find(|r| r.owner == name && r.kind == TYPE_CNAME);
        let Some(alias) = alias else {
            return Answer::Failed(DnsError::NoAddress);
        };
        match name_at(message, alias.data) {
            Some((target, end)) if end == alias.data + alias.length => name = target,
            _ => break,
        }
        ttl = ttl.min(alias.ttl);
    }
    Answer::Failed(DnsError::Malformed)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID: u16 = 0x1234;

    fn name(text: &str) -> Vec<u8> {
        encode(text).unwrap()
    }

    /// An answer to the question for `a.test`, with these records after it.
    fn message(flags: u16, count: u16, records: &[u8]) -> Vec<u8> {
        let mut m = question(ID, &name("a.test"));
        m[2..4].copy_from_slice(&flags.to_be_bytes());
        m[6..8].copy_from_slice(&count.to_be_bytes());
        m.extend_from_slice(records);
        m
    }

    fn rr(owner: &[u8], kind: u16, ttl: u32, data: &[u8]) -> Vec<u8> {
        let mut r = owner.to_vec();
        r.extend(kind.to_be_bytes());
        r.extend(CLASS_IN.to_be_bytes());
        r.extend(ttl.to_be_bytes());
        r.extend((data.len() as u16).to_be_bytes());
        r.extend_from_slice(data);
        r
    }

    fn read(m: &[u8]) -> Option<Answer> {
        answer(m, ID, &name("a.test"))
    }

    fn failed(why: DnsError) -> Option<Answer> {
        Some(Answer::Failed(why))
    }

    /// A pointer to the question's name.
    const SAME: [u8; 2] = [0xc0, 12];

    #[test]
    fn names_are_checked() {
        assert_eq!(name("A.Test."), b"\x01a\x04test\x00");
        let long = "a".repeat(64);
        let longest = ["a"; 127].join(".");
        assert!(encode(&longest).is_ok());
        for bad in ["", ".", "a..b", "a b", "é.test", &long, &(longest + ".a")] {
            assert_eq!(encode(bad), Err(DnsError::BadName), "{bad}");
        }
    }

    #[test]
    fn addresses_and_aliases_are_followed() {
        let plain = message(0x8180, 1, &rr(&SAME, TYPE_A, 60, &[1, 2, 3, 4]));
        let found = |ttl| {
            Some(Answer::Found {
                addresses: alloc::vec![Ipv4Address::new(1, 2, 3, 4)],
                ttl,
            })
        };
        assert_eq!(read(&plain), found(60));
        // The address comes before the alias that leads to it.
        let mut records = rr(&name("b.test"), TYPE_A, 90, &[1, 2, 3, 4]);
        records.extend(rr(&SAME, TYPE_CNAME, 30, &name("B.test")));
        assert_eq!(read(&message(0x8180, 2, &records)), found(30));
    }

    #[test]
    fn what_is_not_the_answer_is_waited_past() {
        let good = message(0x8180, 1, &rr(&SAME, TYPE_A, 60, &[1, 2, 3, 4]));
        assert_eq!(answer(&good, ID + 1, &name("a.test")), None);
        assert_eq!(answer(&good, ID, &name("b.test")), None);
        // A question, and another opcode.
        for flags in [0x0100u16, 0x9180] {
            assert_eq!(read(&message(flags, 0, &[])), None);
        }
        assert_eq!(read(&good[..11]), None);
    }

    #[test]
    fn refusals_are_told_apart() {
        assert_eq!(read(&message(0x8183, 0, &[])), failed(DnsError::NotFound));
        for code in [1, 2, 5] {
            let m = message(0x8180 | code, 0, &[]);
            assert_eq!(read(&m), failed(DnsError::ServerFailure));
        }
        assert_eq!(read(&message(0x8380, 0, &[])), failed(DnsError::Truncated));
        assert_eq!(read(&message(0x8180, 0, &[])), failed(DnsError::NoAddress));
    }

    #[test]
    fn broken_answers_are_refused() {
        let here = (HEADER + name("a.test").len() + 4) as u8;
        let cut = rr(&SAME, TYPE_A, 60, &[1, 2, 3, 4]);
        for records in [
            // A pointer to itself, forward, into the header, and two that go round.
            rr(&[0xc0, here], TYPE_A, 60, &[1, 2, 3, 4]),
            rr(&[0xc0, 0xff], TYPE_A, 60, &[1, 2, 3, 4]),
            rr(&[0xc0, 0], TYPE_A, 60, &[1, 2, 3, 4]),
            rr(&[1, b'x', 0xc0, here], TYPE_A, 60, &[1, 2, 3, 4]),
            rr(&[0x80, 0], TYPE_A, 60, &[1, 2, 3, 4]),
            cut[..cut.len() - 1].to_vec(),
            rr(&SAME, TYPE_A, 60, &[1, 2, 3]),
            // An alias of itself.
            rr(&SAME, TYPE_CNAME, 60, &SAME),
        ] {
            let got = read(&message(0x8180, 1, &records));
            assert_eq!(got, failed(DnsError::Malformed), "{records:?}");
        }
        // More records named than there are.
        assert_eq!(read(&message(0x8180, 9, &cut)), failed(DnsError::Malformed));
    }

    #[test]
    fn no_bytes_make_the_reader_panic() {
        let mut records = rr(&SAME, TYPE_CNAME, 30, &name("b.test"));
        records.extend(rr(&name("b.test"), TYPE_A, 60, &[1, 2, 3, 4]));
        let good = message(0x8180, 2, &records);
        for length in 0..good.len() {
            let _ = read(&good[..length]);
        }
        for at in 0..good.len() {
            for byte in 0..=255 {
                let mut bad = good.clone();
                bad[at] = byte;
                let _ = read(&bad);
            }
        }
    }
}
