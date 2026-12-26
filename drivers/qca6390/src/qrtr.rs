//! QRTR, the packet layer on the IPCR channel: only what this one firmware
//! node needs. The chip announces its services after our hello; we watch for
//! one, send it data and answer flow control. A state machine from packets.

use alloc::vec;
use alloc::vec::Vec;

use crate::Error;

const HOST_NODE: u32 = 1;
const HOST_PORT: u32 = 0x4000;
const CONTROL_PORT: u32 = 0xffff_fffe;
const BROADCAST: u32 = 0xffff_ffff;
const HEADER: usize = 32;

const DATA: u32 = 1;
const HELLO: u32 = 2;
const BYE: u32 = 3;
const NEW_SERVER: u32 = 4;
const DEL_SERVER: u32 = 5;
const RESUME_TX: u32 = 7;

/// Packets sent before asking the other side to say it took them, and the most
/// sent without an answer.
const CONFIRM_EVERY: u32 = 5;
const UNCONFIRMED_MAX: u32 = 10;
/// Hellos answered; more are ignored.
const HELLOS_MAX: u32 = 4;

#[derive(Debug, PartialEq, Eq)]
pub enum Event {
    /// The service appeared.
    Found,
    /// It went away: the firmware is gone.
    Lost,
    /// A message from the service.
    Data(Vec<u8>),
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Received {
    /// Packets to send, in order.
    pub send: Vec<Vec<u8>>,
    pub event: Option<Event>,
}

/// The service looked for: its number and `version | instance << 8`.
#[derive(Debug)]
pub struct Qrtr {
    service: u32,
    instance: u32,
    server: Option<(u32, u32)>,
    unconfirmed: u32,
    hellos: u32,
    /// Packets received by kind (0: more than 15), for the log.
    seen: [u16; 16],
}

struct Header {
    kind: u32,
    src: (u32, u32),
    dst: (u32, u32),
    confirm: bool,
}

fn le16(b: &[u8], at: usize) -> Option<u32> {
    let b = b.get(at..at + 2)?;
    Some(u32::from(u16::from_le_bytes([b[0], b[1]])))
}

fn le32(b: &[u8], at: usize) -> Option<u32> {
    let b = b.get(at..at + 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// The header of version 1 or 2, and the payload its size names.
fn parse(packet: &[u8]) -> Option<(Header, &[u8])> {
    let (header, start, size) = match *packet.first()? {
        1 => (
            Header {
                kind: le32(packet, 4)?,
                src: (le32(packet, 8)?, le32(packet, 12)?),
                confirm: le32(packet, 16)? != 0,
                dst: (le32(packet, 24)?, le32(packet, 28)?),
            },
            HEADER,
            le32(packet, 20)?,
        ),
        3 => {
            let port = |p| if p >= 0xfffe { CONTROL_PORT } else { p };
            (
                Header {
                    kind: u32::from(*packet.get(1)?),
                    confirm: packet.get(2)? & 1 != 0,
                    src: (le16(packet, 8)?, port(le16(packet, 10)?)),
                    dst: (le16(packet, 12)?, port(le16(packet, 14)?)),
                },
                16 + usize::from(*packet.get(3)?),
                le32(packet, 4)?,
            )
        }
        _ => return None,
    };
    let payload = packet.get(start..)?.get(..usize::try_from(size).ok()?)?;
    Some((header, payload))
}

/// A version 1 packet, padded to a multiple of four.
fn build(kind: u32, src: u32, dst: (u32, u32), confirm: bool, payload: &[u8]) -> Vec<u8> {
    let mut p = vec![0; HEADER + payload.len().next_multiple_of(4)];
    for (i, word) in [
        1,
        kind,
        HOST_NODE,
        src,
        u32::from(confirm),
        payload.len() as u32,
        dst.0,
        dst.1,
    ]
    .into_iter()
    .enumerate()
    {
        p[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    p[HEADER..HEADER + payload.len()].copy_from_slice(payload);
    p
}

fn words<const N: usize>(w: [u32; N]) -> Vec<u8> {
    w.iter().flat_map(|w| w.to_le_bytes()).collect()
}

impl Qrtr {
    pub fn new(service: u32, instance: u32) -> Qrtr {
        Qrtr {
            service,
            instance,
            server: None,
            unconfirmed: 0,
            hellos: 0,
            seen: [0; 16],
        }
    }

    /// The first packet, sent when the channels run.
    pub fn hello() -> Vec<u8> {
        build(
            HELLO,
            CONTROL_PORT,
            (BROADCAST, CONTROL_PORT),
            false,
            &words([HELLO, 0, 0, 0, 0]),
        )
    }

    pub fn found(&self) -> bool {
        self.server.is_some()
    }

    /// A data packet to the service. `Full`: it has not confirmed enough yet.
    pub fn data(&mut self, payload: &[u8]) -> Result<Vec<u8>, Error> {
        let server = self.server.ok_or(Error::State("no service"))?;
        if self.unconfirmed >= UNCONFIRMED_MAX {
            return Err(Error::Full);
        }
        self.unconfirmed += 1;
        Ok(build(
            DATA,
            HOST_PORT,
            server,
            self.unconfirmed == CONFIRM_EVERY,
            payload,
        ))
    }

    pub fn receive(&mut self, packet: &[u8]) -> Result<Received, Error> {
        let (h, payload) = parse(packet).ok_or(Error::Malformed("QRTR packet"))?;
        let mut out = Received::default();
        let slot = usize::try_from(h.kind).ok().filter(|&k| k < 16);
        if let Some(n) = self.seen.get_mut(slot.unwrap_or(0)) {
            *n = n.saturating_add(1);
        }
        match h.kind {
            DATA => {
                // Anything not from the service to our port is not for us.
                if h.dst.1 != HOST_PORT || Some(h.src) != self.server {
                    return Ok(out);
                }
                if h.confirm {
                    out.send.push(build(
                        RESUME_TX,
                        HOST_PORT,
                        h.src,
                        false,
                        // Whole, though three words say it all: the firmware
                        // drops a shorter one and then sends no more.
                        &words([RESUME_TX, HOST_NODE, HOST_PORT, 0, 0]),
                    ));
                }
                out.event = Some(Event::Data(payload.to_vec()));
            }
            HELLO if self.hellos < HELLOS_MAX => {
                self.hellos += 1;
                out.send.push(build(
                    HELLO,
                    CONTROL_PORT,
                    (h.src.0, CONTROL_PORT),
                    false,
                    &words([HELLO, 0, 0, 0, 0]),
                ));
            }
            NEW_SERVER | DEL_SERVER => {
                let bad = Error::Malformed("QRTR server");
                let service = le32(payload, 4).ok_or(bad)?;
                let instance = le32(payload, 8).ok_or(bad)?;
                let node = le32(payload, 12).ok_or(bad)?;
                let port = le32(payload, 16).ok_or(bad)?;
                if service != self.service || instance != self.instance {
                    return Ok(out);
                }
                if h.kind == NEW_SERVER && self.server.is_none() {
                    self.server = Some((node, port));
                    out.event = Some(Event::Found);
                } else if h.kind == DEL_SERVER && self.server == Some((node, port)) {
                    self.server = None;
                    out.event = Some(Event::Lost);
                }
            }
            BYE if self.server.is_some_and(|s| s.0 == h.src.0) => {
                self.server = None;
                out.event = Some(Event::Lost);
            }
            RESUME_TX => self.unconfirmed = 0,
            _ => {}
        }
        Ok(out)
    }
}

/// The service's side of a packet, for the simulated chip and tests.
#[cfg(test)]
pub(crate) mod sim {
    use super::*;

    pub const NODE: u32 = 7;
    pub const PORT: u32 = 1;

    pub fn packet(kind: u32, src_port: u32, confirm: bool, payload: &[u8]) -> Vec<u8> {
        let mut p = build(kind, src_port, (HOST_NODE, HOST_PORT), confirm, payload);
        p[8..12].copy_from_slice(&NODE.to_le_bytes());
        p
    }

    pub fn data(message: &[u8], confirm: bool) -> Vec<u8> {
        packet(DATA, PORT, confirm, message)
    }

    pub fn hello() -> Vec<u8> {
        packet(HELLO, CONTROL_PORT, false, &words([HELLO, 0, 0, 0, 0]))
    }

    pub fn server(new: bool, service: u32, instance: u32) -> Vec<u8> {
        let kind = if new { NEW_SERVER } else { DEL_SERVER };
        packet(
            kind,
            CONTROL_PORT,
            false,
            &words([kind, service, instance, NODE, PORT]),
        )
    }

    pub fn resume_tx() -> Vec<u8> {
        packet(RESUME_TX, PORT, false, &words([RESUME_TX, NODE, PORT]))
    }

    /// `(kind, payload, asks for confirmation)` of a packet the host sent.
    pub fn read(packet: &[u8]) -> Option<(u32, Vec<u8>, bool)> {
        let (h, payload) = parse(packet)?;
        Some((h.kind, payload.to_vec(), h.confirm))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found() -> Qrtr {
        let mut q = Qrtr::new(69, 0x101);
        let r = q.receive(&sim::server(true, 69, 0x101)).unwrap();
        assert_eq!(r.event, Some(Event::Found));
        q
    }

    #[test]
    fn hello_is_answered_a_few_times_only() {
        let mut q = Qrtr::new(69, 0x101);
        for i in 0..8 {
            let r = q.receive(&sim::hello()).unwrap();
            assert_eq!(r.send.len(), usize::from(i < HELLOS_MAX));
        }
        assert_eq!(Qrtr::hello().len(), 52);
    }

    #[test]
    fn only_the_wanted_service_and_its_port_count() {
        let mut q = Qrtr::new(69, 0x101);
        for other in [(70, 0x101), (69, 0x201)] {
            let r = q.receive(&sim::server(true, other.0, other.1)).unwrap();
            assert_eq!(r.event, None);
        }
        assert_eq!(q.data(b"x"), Err(Error::State("no service")));
        let mut q = found();
        let mut wrong = sim::data(b"hi", false);
        wrong[12] = 9;
        assert_eq!(q.receive(&wrong).unwrap(), Received::default());
        let r = q.receive(&sim::data(b"hi", true)).unwrap();
        assert_eq!(r.event, Some(Event::Data(b"hi".to_vec())));
        assert_eq!(sim::read(&r.send[0]).unwrap().0, RESUME_TX);
        assert_eq!(r.send[0].len(), HEADER + 20);
        let r = q.receive(&sim::server(false, 69, 0x101)).unwrap();
        assert_eq!(r.event, Some(Event::Lost));
    }

    #[test]
    fn flow_control_stops_and_resumes() {
        let mut q = found();
        for i in 1..=UNCONFIRMED_MAX {
            let p = q.data(b"abc").unwrap();
            assert_eq!(p.len(), HEADER + 4);
            assert_eq!(sim::read(&p).unwrap().2, i == CONFIRM_EVERY);
        }
        assert_eq!(q.data(b"abc"), Err(Error::Full));
        q.receive(&sim::resume_tx()).unwrap();
        assert!(q.data(b"abc").is_ok());
    }

    #[test]
    fn bad_lengths_are_refused_and_nothing_panics() {
        let mut q = found();
        let mut long = sim::data(b"abcd", false);
        long[20..24].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(q.receive(&long).is_err());
        let good = sim::server(true, 69, 0x101);
        for n in 0..good.len() {
            let _ = q.receive(&good[..n]);
        }
        let mut v2 = vec![0; 20];
        v2[0] = 3;
        v2[3] = 255;
        assert!(q.receive(&v2).is_err());
    }
}
