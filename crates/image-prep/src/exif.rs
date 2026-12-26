//! The orientation, and nothing else: place, time and device are not read.

use crate::Orientation;

/// Entries looked through in the first directory.
const MAX_ENTRIES: u16 = 512;
const ORIENTATION: u16 = 0x0112;
const SHORT: u16 = 3;

/// The EXIF block of a JPEG, or `data` itself if it is one.
fn tiff(data: &[u8]) -> Option<&[u8]> {
    if let Some(mut rest) = data.strip_prefix(&[0xff, 0xd8]) {
        loop {
            let [0xff, marker, a, b, tail @ ..] = rest else {
                return None;
            };
            // Fill bytes before a marker.
            if *marker == 0xff {
                rest = &rest[1..];
                continue;
            }
            // The picture begins: no EXIF before it.
            if matches!(marker, 0xda | 0xd9) {
                return None;
            }
            let len = usize::from(u16::from_be_bytes([*a, *b])).checked_sub(2)?;
            let segment = tail.get(..len)?;
            if *marker == 0xe1 {
                if let Some(tiff) = segment.strip_prefix(b"Exif\0\0") {
                    return Some(tiff);
                }
            }
            rest = &tail[len..];
        }
    }
    Some(data.strip_prefix(b"Exif\0\0").unwrap_or(data))
}

fn find(data: &[u8]) -> Option<Orientation> {
    let tiff = tiff(data)?;
    let little = match tiff.get(..2)? {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let short = |at: usize| {
        let b: [u8; 2] = tiff.get(at..at.checked_add(2)?)?.try_into().ok()?;
        Some(if little {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    };
    let long = |at: usize| {
        let b: [u8; 4] = tiff.get(at..at.checked_add(4)?)?.try_into().ok()?;
        Some(if little {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    };
    if short(2)? != 42 {
        return None;
    }
    let directory = usize::try_from(long(4)?).ok()?;
    let entries = short(directory)?.min(MAX_ENTRIES);
    for i in 0..usize::from(entries) {
        let at = directory.checked_add(2 + i * 12)?;
        if short(at)? == ORIENTATION {
            let one = short(at + 2)? == SHORT && long(at + 4)? == 1;
            return Orientation::from_exif(one.then(|| short(at + 8)).flatten()?);
        }
    }
    None
}

/// The orientation a JPEG file or an EXIF block asks for; [`Orientation::Normal`]
/// if it says nothing that can be read.
pub fn exif_orientation(data: &[u8]) -> Orientation {
    find(data).unwrap_or_default()
}
