//! Channel numbers, widths, and which the firmware's list allows.

use crate::elements::{self, id};
use crate::Channel;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Width {
    Mhz20,
    Mhz40,
    Mhz80,
}

/// The channel a network works on: its primary 20 MHz and the whole block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub primary_mhz: u16,
    pub width: Width,
    pub center_mhz: u16,
}

pub(crate) fn mhz_of(number: u8, five: bool) -> Option<u16> {
    let n = u16::from(number);
    match (five, n) {
        (false, 1..=13) => Some(2407 + 5 * n),
        (false, 14) => Some(2484),
        (true, 32..=177) => Some(5000 + 5 * n),
        _ => None,
    }
}

pub(crate) fn number_of(mhz: u16) -> u8 {
    let n = match mhz {
        2484 => 14,
        2412..=2472 => (mhz - 2407) / 5,
        5160..=5885 => (mhz - 5000) / 5,
        _ => 0,
    };
    n as u8
}

/// Listed for the country, and no radar to watch for.
pub(crate) fn allowed(list: &[Channel], mhz: u16) -> Option<Channel> {
    list.iter().copied().find(|c| c.mhz == mhz && !c.radar)
}

/// The widest block around `primary` that the network offers, the caller can
/// do and the list allows every 20 MHz part of.
pub(crate) fn block(ies: &[u8], primary: u16, widest: Width, list: &[Channel]) -> Block {
    let narrow = Block {
        primary_mhz: primary,
        width: Width::Mhz20,
        center_mhz: primary,
    };
    let fits = |b: &Block, parts: u16| {
        let low = b.center_mhz.saturating_sub(10 * (parts - 1));
        (0..parts).all(|i| allowed(list, low + 20 * i).is_some())
    };
    let five = primary > 4000;
    let ht = elements::find(ies, id::HT_OPERATION).and_then(|b| b.get(..2));
    let forty = match ht {
        // Byte 1: where the second 20 MHz is, and whether it may be used.
        Some(&[_, info]) if info & 4 != 0 => match info & 3 {
            1 => Some(primary.saturating_add(10)),
            3 => Some(primary.saturating_sub(10)),
            _ => None,
        },
        _ => None,
    };
    let Some(center40) = forty else {
        return narrow;
    };
    let vht = elements::find(ies, id::VHT_OPERATION).and_then(|b| b.get(..2));
    if let Some(&[1, segment]) = vht {
        if let Some(center_mhz) = mhz_of(segment, true) {
            let b = Block {
                primary_mhz: primary,
                width: Width::Mhz80,
                center_mhz,
            };
            if five && widest >= Width::Mhz80 && primary.abs_diff(center_mhz) <= 30 && fits(&b, 4) {
                return b;
            }
        }
    }
    let b = Block {
        primary_mhz: primary,
        width: Width::Mhz40,
        center_mhz: center40,
    };
    if widest >= Width::Mhz40 && fits(&b, 2) {
        b
    } else {
        narrow
    }
}
