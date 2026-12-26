//! APR: the header the DSP's audio services speak.

use alloc::vec::Vec;

use crate::bytes::{u16_at, u32_at};

pub const SVC_CORE: u8 = 3;
pub const SVC_AFE: u8 = 4;
pub const SVC_ASM: u8 = 7;
pub const SVC_ADM: u8 = 8;

const DOMAIN_ADSP: u8 = 4;
const DOMAIN_APPS: u8 = 5;
const SEQ_CMD: u16 = 2;
const HEADER: usize = 20;
/// The largest packet we send.
pub const MAX_PACKET: usize = 276;

/// Says how a command ended: the command's opcode and a status.
pub const BASIC_RSP_RESULT: u32 = 0x0001_10e8;

/// A packet to the DSP. `port` names what the command is for, in both
/// directions; the DSP echoes `token`.
pub fn encode(service: u8, port: u16, token: u32, opcode: u32, payload: &[u8]) -> Option<Vec<u8>> {
    let len = HEADER + payload.len();
    if len > MAX_PACKET {
        return None;
    }
    let mut out = Vec::with_capacity(len);
    let field = SEQ_CMD << 8 | ((HEADER / 4) as u16) << 4;
    out.extend_from_slice(&field.to_le_bytes());
    out.extend_from_slice(&(len as u16).to_le_bytes());
    for domain in [DOMAIN_APPS, DOMAIN_ADSP] {
        out.extend_from_slice(&[service, domain]);
        out.extend_from_slice(&port.to_le_bytes());
    }
    out.extend_from_slice(&token.to_le_bytes());
    out.extend_from_slice(&opcode.to_le_bytes());
    out.extend_from_slice(payload);
    Some(out)
}

/// A packet from the DSP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Packet<'a> {
    pub service: u8,
    pub port: u16,
    pub token: u32,
    pub opcode: u32,
    pub payload: &'a [u8],
}

impl Packet<'_> {
    /// Word `i` of the payload.
    pub fn word(&self, i: usize) -> Option<u32> {
        u32_at(self.payload, i.checked_mul(4)?)
    }
}

pub fn decode(data: &[u8]) -> Option<Packet<'_>> {
    let field = u16_at(data, 0)?;
    let size = usize::from(u16_at(data, 2)?).min(data.len());
    let header = usize::from((field >> 4) & 0xf) * 4;
    if header < HEADER || size < header {
        return None;
    }
    Some(Packet {
        service: *data.get(4)?,
        port: u16_at(data, 6)?,
        token: u32_at(data, 12)?,
        opcode: u32_at(data, 16)?,
        payload: &data[header..size],
    })
}
