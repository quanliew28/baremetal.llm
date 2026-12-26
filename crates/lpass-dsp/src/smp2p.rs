//! SMP2P: one item each way, holding named 32-bit words.

use crate::shared::Shared;

pub const ITEM_OURS: u16 = 429;
pub const ITEM_THEIRS: u16 = 443;
/// Bytes of an item: a header of 20 and 16 entries of 20.
pub const SIZE: u32 = 340;

const MAGIC: u32 = 0x504d_5324;
const VERSION: u32 = 1;
/// The feature "the restart is acknowledged".
const RESTART_ACK_FEATURE: u32 = 1;
const RESTART_DONE: u32 = 1 << 0;
const RESTART_ACK: u32 = 1 << 1;
const ENTRIES: u32 = 16;
const AT_FLAGS: u32 = 16;
const AT_NAMES: u32 = 20;

const OURS_NAME: &[u8] = b"master-kernel";
const THEIRS_NAME: &[u8] = b"slave-kernel";

/// Bits of the DSP's word.
pub const FATAL: u32 = 1 << 0;
pub const READY: u32 = 1 << 1;
pub const HANDOVER: u32 = 1 << 2;
pub const STOP_ACK: u32 = 1 << 3;
/// Bit of our word.
const STOP: u32 = 1 << 0;

fn name(n: &[u8]) -> [u8; 16] {
    let mut out = [0; 16];
    out[..n.len()].copy_from_slice(n);
    out
}

/// Where the value of the entry `n` is, if the item at `at` holds it.
fn value_at(s: &mut dyn Shared, at: u32, n: &[u8]) -> Option<u32> {
    if s.word(at) != MAGIC || s.word(at + 4) & 0xff != VERSION {
        return None;
    }
    let valid = (s.word(at + 12) >> 16).min(ENTRIES);
    (0..valid).find_map(|i| {
        let entry = at + AT_NAMES + 20 * i;
        let mut got = [0; 16];
        s.read(entry, &mut got);
        (got == name(n)).then_some(entry + 16)
    })
}

/// The DSP's word, 0 while it has none.
pub fn their_state(s: &mut dyn Shared, at: u32) -> u32 {
    value_at(s, at, THEIRS_NAME).map_or(0, |v| s.word(v))
}

/// Fills in our item: from processor 0 to 2, one entry, at zero.
pub fn init_ours(s: &mut dyn Shared, at: u32) {
    for off in (0..SIZE).step_by(4) {
        s.write32(at + off, 0);
    }
    s.barrier();
    s.write32(at, MAGIC);
    s.write32(at + 8, u32::from(crate::smem::ADSP) << 16);
    let n = name(OURS_NAME);
    for i in 0..4 {
        let at_word = i as usize * 4;
        let word = [n[at_word], n[at_word + 1], n[at_word + 2], n[at_word + 3]];
        s.write32(at + AT_NAMES + 4 * i, u32::from_le_bytes(word));
    }
    s.write32(at + 12, ENTRIES | 1 << 16);
    s.write32(at + 4, RESTART_ACK_FEATURE << 8);
    s.barrier();
    // The version last: from here the item is read.
    s.write32(at + 4, RESTART_ACK_FEATURE << 8 | VERSION);
    s.barrier();
}

/// What the DSP's ring asks of us: agree on the features, answer a restart.
/// Returns whether our item changed (ring the DSP then).
pub fn listen(s: &mut dyn Shared, ours: u32, theirs: u32) -> bool {
    if s.word(ours) != MAGIC || s.word(theirs) != MAGIC {
        return false;
    }
    let (mine, their) = (s.word(ours + 4), s.word(theirs + 4));
    if their & 0xff != VERSION || mine & 0xff != VERSION {
        return false;
    }
    let features = (mine >> 8) & (their >> 8);
    let mut changed = false;
    if features != mine >> 8 {
        s.write32(ours + 4, features << 8 | VERSION);
        changed = true;
    }
    if features & RESTART_ACK_FEATURE != 0 {
        let done = s.word(theirs + AT_FLAGS) & RESTART_DONE != 0;
        let flags = s.word(ours + AT_FLAGS);
        if done != (flags & RESTART_ACK != 0) {
            s.write32(ours + AT_FLAGS, flags ^ RESTART_ACK);
            changed = true;
        }
    }
    if changed {
        s.barrier();
    }
    changed
}

/// Sets or clears our "stop" bit. False if our item is not there.
pub fn set_stop(s: &mut dyn Shared, ours: u32, on: bool) -> bool {
    let Some(at) = value_at(s, ours, OURS_NAME) else {
        return false;
    };
    let now = s.word(at);
    s.write32(at, if on { now | STOP } else { now & !STOP });
    s.barrier();
    true
}
