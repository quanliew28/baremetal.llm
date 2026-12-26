//! EAPOL-Key frames (12.7.2).

use alloc::vec::Vec;

use crate::wire::Reader;

pub(crate) mod info {
    pub const VERSION: u16 = 7;
    pub const PAIRWISE: u16 = 1 << 3;
    pub const INSTALL: u16 = 1 << 6;
    pub const ACK: u16 = 1 << 7;
    pub const MIC: u16 = 1 << 8;
    pub const SECURE: u16 = 1 << 9;
    pub const ERROR: u16 = 1 << 10;
    pub const REQUEST: u16 = 1 << 11;
    pub const ENCRYPTED: u16 = 1 << 12;
}

const TYPE_KEY: u8 = 3;
const DESCRIPTOR_RSN: u8 = 2;
/// Where the MIC sits in the whole frame.
const MIC_AT: usize = 81;

pub(crate) struct KeyFrame<'a> {
    pub info: u16,
    pub replay: u64,
    pub nonce: [u8; 32],
    pub rsc: u64,
    pub mic: [u8; 16],
    pub data: &'a [u8],
    /// The frame as long as it says it is.
    whole: &'a [u8],
}

impl KeyFrame<'_> {
    /// The frame with its MIC field zero, which is what the MIC covers.
    pub fn without_mic(&self) -> Vec<u8> {
        let mut out = self.whole.to_vec();
        if let Some(mic) = out.get_mut(MIC_AT..MIC_AT + 16) {
            mic.fill(0);
        }
        out
    }
}

pub(crate) fn parse(bytes: &[u8]) -> Option<KeyFrame<'_>> {
    let mut r = Reader::new(bytes);
    let _version = r.u8()?;
    if r.u8()? != TYPE_KEY {
        return None;
    }
    let len = usize::from(r.be16()?);
    let whole = bytes.get(..4 + len)?;
    let mut r = Reader::new(whole.get(4..)?);
    if r.u8()? != DESCRIPTOR_RSN {
        return None;
    }
    let info = r.be16()?;
    let _key_length = r.be16()?;
    let replay = r.be64()?;
    let nonce = r.array()?;
    let _iv = r.array::<16>()?;
    // The receive sequence counter is sent low byte first.
    let rsc = u64::from_le_bytes(r.array()?);
    let _reserved = r.array::<8>()?;
    let mic = r.array()?;
    let data_len = r.be16()?;
    Some(KeyFrame {
        info,
        replay,
        nonce,
        rsc,
        mic,
        data: r.take(data_len.into())?,
        whole,
    })
}

pub(crate) struct Fields<'a> {
    pub info: u16,
    pub key_length: u16,
    pub replay: u64,
    pub nonce: [u8; 32],
    pub rsc: u64,
    pub data: &'a [u8],
}

/// A frame with a zero MIC; [`set_mic`] fills it.
pub(crate) fn build(f: &Fields<'_>) -> Vec<u8> {
    let len = 95 + f.data.len() as u16;
    let mut out = Vec::with_capacity(4 + usize::from(len));
    out.extend([2, TYPE_KEY]);
    out.extend(len.to_be_bytes());
    out.push(DESCRIPTOR_RSN);
    out.extend(f.info.to_be_bytes());
    out.extend(f.key_length.to_be_bytes());
    out.extend(f.replay.to_be_bytes());
    out.extend(f.nonce);
    out.extend([0; 16]);
    out.extend(f.rsc.to_le_bytes());
    out.extend([0; 8]);
    out.extend([0; 16]);
    out.extend((f.data.len() as u16).to_be_bytes());
    out.extend(f.data);
    out
}

pub(crate) fn set_mic(frame: &mut [u8], mic: &[u8; 16]) {
    if let Some(out) = frame.get_mut(MIC_AT..MIC_AT + 16) {
        out.copy_from_slice(mic);
    }
}
