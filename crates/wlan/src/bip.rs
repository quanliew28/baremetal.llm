//! BIP-CMAC-128 (12.5.4): group management frames are not hidden, but signed.

#[cfg(any(test, feature = "sim"))]
use crate::elements;
use crate::elements::id;
use crate::keys::{self, Key};
use crate::wire::Reader;

/// Header of a management frame.
const HEADER: usize = 24;

/// What the check of a group frame needs of its last element.
struct Mme {
    index: u16,
    ipn: u64,
    mic: [u8; 8],
}

fn mme(body: &[u8]) -> Option<Mme> {
    let at = body.len().checked_sub(18)?;
    let tail = body.get(at..)?;
    let mut r = Reader::new(tail);
    if r.u8()? != id::MME || r.u8()? != 16 {
        return None;
    }
    let index = r.le16()?;
    let mut ipn = [0; 8];
    ipn.iter_mut().zip(r.take(6)?).for_each(|(o, b)| *o = *b);
    Some(Mme {
        index,
        ipn: u64::from_le_bytes(ipn),
        mic: r.array()?,
    })
}

/// The MIC of a management frame whose last element's MIC field is zero.
fn mic_of(key: &Key, frame: &[u8]) -> Option<[u8; 8]> {
    let control = frame.get(..2)?;
    // Retry, power management and more data are not covered.
    let masked = [*control.first()?, control.get(1)? & !0x38];
    let cmac = keys::cmac(key, &[&masked, frame.get(4..22)?, frame.get(HEADER..)?]);
    cmac.get(..8)?.try_into().ok()
}

pub(crate) struct GroupKey {
    pub index: u16,
    pub key: Key,
    /// The last packet number taken.
    pub ipn: u64,
}

/// Whether a group-addressed frame is signed by the network and new. `body`
/// is the frame after its header. Deauthentication and disassociation only:
/// beacons are not protected.
pub(crate) fn check(keys: &mut [Option<GroupKey>; 2], frame: &[u8]) -> bool {
    let Some(mme) = frame.get(HEADER..).and_then(mme) else {
        return false;
    };
    let Some(key) = keys.iter_mut().flatten().find(|k| k.index == mme.index) else {
        return false;
    };
    let mut blank = frame.to_vec();
    let len = blank.len();
    if let Some(mic) = blank.get_mut(len - 8..) {
        mic.fill(0);
    }
    let good =
        mme.ipn > key.ipn && mic_of(&key.key, &blank).is_some_and(|m| keys::same(&m, &mme.mic));
    if good {
        key.ipn = mme.ipn;
    }
    good
}

/// Signs a group frame, for the test access point.
#[cfg(any(test, feature = "sim"))]
pub(crate) fn sign(frame: &mut alloc::vec::Vec<u8>, index: u16, key: &Key, ipn: u64) {
    let mut body = index.to_le_bytes().to_vec();
    body.extend(&ipn.to_le_bytes()[..6]);
    body.extend([0; 8]);
    elements::put(frame, id::MME, &body);
    let mic = mic_of(key, frame).unwrap();
    let len = frame.len();
    frame[len - 8..].copy_from_slice(&mic);
}
