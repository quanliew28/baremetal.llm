//! The GPU's own small processor and its program: Apple's firmware file (an
//! "LDR" image) laid out in memory as its boot code expects it.
//!
//! The layout follows the `powervr` driver of Orchard Linux
//! (`pvr_apple_s8003.c`, MIT; see NOTICE).

use super::memory::Memory;

pub const SIZE: usize = 0x2_4000;
/// Where the boot code finds the segments and register writes to begin with.
const CONFIG: usize = 0x200;
/// Where it finds the addresses of the two first objects.
const HANDOVER: usize = 0xFF8;

/// A range of the small processor's addresses, and where it is in the image.
struct Segment {
    base: u32,
    size: u32,
    offset: u32,
}

const SEGMENTS: [Segment; 4] = [
    Segment {
        base: 0x1000_0000,
        size: 0x1_E000,
        offset: 0x1000,
    },
    Segment {
        base: 0x2000_0000,
        size: 0x3000,
        offset: 0x1_F000,
    },
    // The boot code itself.
    Segment {
        base: 0x4000_0000,
        size: 0x1000,
        offset: 0,
    },
    Segment {
        base: 0x6000_0000,
        size: 0x2000,
        offset: 0x2_2000,
    },
];

/// The register writes that this file holds.
pub const WRITES: usize = 27;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Thread {
    pub entry: u32,
    pub stack: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BadImage {
    /// Not such a file, or cut off.
    Format,
    /// It wants memory where there is none.
    Address(u32),
    Writes(usize),
    Threads,
}

fn half(file: &[u8], at: usize) -> Result<usize, BadImage> {
    let b = file.get(at..at.wrapping_add(2)).ok_or(BadImage::Format)?;
    Ok(usize::from(b[0]) | usize::from(b[1]) << 8)
}

fn word(file: &[u8], at: usize) -> Result<u32, BadImage> {
    Ok((half(file, at)? | half(file, at.wrapping_add(2))? << 16) as u32)
}

/// The bytes of a second-level block: two bytes of tag, two of length, the
/// data, and two of a checksum that the length counts too.
fn block(file: &[u8], at: u32) -> Result<&[u8], BadImage> {
    let at = at as usize;
    let len = half(file, at.wrapping_add(2))?
        .checked_sub(6)
        .ok_or(BadImage::Format)?;
    file.get(at + 4..at + 4 + len).ok_or(BadImage::Format)
}

fn place(address: u32, size: usize) -> Result<usize, BadImage> {
    let segment = &SEGMENTS[(address >> 29 & 3) as usize];
    let inside = (address & 0x7FFF_FFFF)
        .checked_sub(segment.base)
        .filter(|at| address >> 27 & 0xF != 0 && *at as usize + size <= segment.size as usize)
        .ok_or(BadImage::Address(address))?;
    Ok((segment.offset + inside) as usize)
}

/// Lays `file` out in `image`, which the GPU sees at `address`. The boot code
/// passes `first` on: the addresses of the first two objects.
pub fn unpack(
    file: &[u8],
    image: &Memory,
    address: u64,
    handover: u32,
    first: [u32; 2],
) -> Result<Thread, BadImage> {
    image.clear();
    if word(file, 0)? != 0x01AA_5500 {
        return Err(BadImage::Format);
    }
    let mut writes = [(0, 0); WRITES];
    let mut count = 0;
    let mut thread = None;
    let mut next = word(file, 8)?;
    let mut blocks = 0;
    while next != u32::MAX {
        let at = next as usize;
        blocks += 1;
        if blocks > file.len() / 12 {
            return Err(BadImage::Format);
        }
        let command = half(file, at)?;
        next = word(file, at.wrapping_add(4))?;
        let first = word(file, at.wrapping_add(8))?;
        if command & 0x10 != 0 {
            continue; // A comment.
        }
        match command & 0xF {
            0 => {
                let data = block(file, word(file, at + 12)?)?;
                image.put_bytes(place(first, data.len())?, data);
            }
            3 => {
                for entry in block(file, first)?.chunks_exact(16) {
                    let word = |i: usize| word(entry, 4 * i);
                    if word(0)? == 1 {
                        let found = Thread {
                            stack: word(1)?,
                            entry: word(2)?,
                        };
                        if thread.replace(found).is_some() {
                            return Err(BadImage::Threads);
                        }
                    }
                }
            }
            4 => {
                let size = word(file, at + 12)? as usize;
                // It may name its fast memory, which it clears itself.
                if !(0x8000_0000..0x8800_0000).contains(&first) {
                    let to = place(first, size)?;
                    image.part(to, size).clear();
                }
            }
            5 => {
                for entry in block(file, first)?.chunks_exact(12) {
                    if word(entry, 0)? != 2 || count == WRITES {
                        return Err(BadImage::Writes(count));
                    }
                    writes[count] = (word(entry, 4)?, word(entry, 8)?);
                    count += 1;
                }
            }
            _ => return Err(BadImage::Format),
        }
    }
    if count != WRITES {
        return Err(BadImage::Writes(count));
    }
    let mut at = CONFIG;
    let mut put = |register, value| {
        image.put32(at, register);
        image.put32(at + 4, value);
        at += 8;
    };
    for (i, s) in SEGMENTS.iter().enumerate().filter(|(i, _)| *i != 2) {
        let register = 0x0485_0000 + 0x10 * i as u32;
        let out = address + u64::from(s.offset);
        put(register, s.base | 0xF02);
        put(register + 4, s.size - 1);
        put(register + 8, out as u32);
        put(register + 12, 7 << 8 | (out >> 32) as u32);
    }
    for (register, value) in writes {
        put(register, value);
    }
    put(0, 0);
    image.put32(at, handover + HANDOVER as u32);
    image.put_words(HANDOVER, &first);
    thread.ok_or(BadImage::Threads)
}

#[cfg(test)]
pub mod tests {
    use super::super::memory::tests::memory;
    use super::*;

    /// A file with one piece of code, one thread and `WRITES` register writes.
    pub fn file(code_at: u32, writes: usize) -> Vec<u8> {
        let mut f = vec![0u8; 16];
        let l2 = |f: &mut Vec<u8>, data: &[u8]| {
            let at = f.len() as u32;
            f.extend([0, 0]);
            f.extend((data.len() as u16 + 6).to_le_bytes());
            f.extend(data);
            f.extend([0, 0, 0, 0]);
            f.truncate(f.len() / 4 * 4);
            at
        };
        let words = |w: &[u32]| w.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let code = l2(&mut f, b"codecode");
        let threads = l2(&mut f, &words(&[0, 1, 2, 3, 1, 0x100, 0x200, 0x300]));
        let list: Vec<u32> = (0..writes as u32)
            .flat_map(|i| [2, 0x0480_0000 + i, i])
            .collect();
        let config = l2(&mut f, &words(&list));
        let mut last = None::<usize>;
        for (command, words) in [
            (0u16, vec![code_at, code]),
            (0x10, vec![0]),
            (4, vec![0x2000_0010, 0x20]),
            (4, vec![0x8000_0080, 0x5000]),
            (3, vec![threads]),
            (5, vec![config]),
        ] {
            let at = f.len();
            match last {
                Some(last) => f[last + 4..last + 8].copy_from_slice(&(at as u32).to_le_bytes()),
                None => f[8..12].copy_from_slice(&(at as u32).to_le_bytes()),
            }
            last = Some(at);
            f.extend(command.to_le_bytes());
            f.extend((8 + 4 * words.len() as u16).to_le_bytes());
            f.extend(u32::MAX.to_le_bytes());
            words.iter().for_each(|w| f.extend(w.to_le_bytes()));
        }
        f[..4].copy_from_slice(&0x01AA_5500u32.to_le_bytes());
        f
    }

    #[test]
    fn lays_out_code_segments_and_writes() {
        let image = memory(SIZE, 0x8_0000_0000);
        let thread = unpack(
            &file(0x9000_0008, WRITES),
            &image,
            0xE1_C000_0000,
            0xC000_0000,
            [7, 8],
        );
        assert_eq!(
            thread,
            Ok(Thread {
                entry: 0x200,
                stack: 0x100
            })
        );
        assert_eq!(image.get32(0x1008), u32::from_le_bytes(*b"code"));
        assert_eq!(image.get32(0x200), 0x0485_0000);
        assert_eq!(image.get32(0x204), 0x1000_0F02);
        assert_eq!(image.get32(0x20C), 0x1_DFFF);
        assert_eq!(image.get32(0x214), 0xC000_1000);
        assert_eq!(image.get32(0x21C), 0x7E1);
        // The third segment described is number 3.
        assert_eq!(image.get32(0x240), 0x0485_0030);
        assert_eq!((image.get32(0x260), image.get32(0x264)), (0x0480_0000, 0));
        let end = 0x260 + 8 * WRITES;
        assert_eq!((image.get32(end), image.get32(end + 4)), (0, 0));
        assert_eq!(image.get32(end + 8), 0xC000_0FF8);
        assert_eq!((image.get32(0xFF8), image.get32(0xFFC)), (7, 8));
    }

    #[test]
    fn refuses_what_it_does_not_know() {
        let image = memory(SIZE, 0x8_0000_0000);
        let run = |f: &[u8]| unpack(f, &image, 0, 0, [0; 2]);
        assert_eq!(run(b"GGUF"), Err(BadImage::Format));
        assert_eq!(
            run(&file(0x1001_DFFC, WRITES)),
            Err(BadImage::Address(0x1001_DFFC))
        );
        assert_eq!(run(&file(0x1000_0000, 3)), Err(BadImage::Writes(3)));
        let whole = file(0x1000_0000, WRITES);
        for len in 0..whole.len() {
            assert!(run(&whole[..len]).is_err(), "{len}");
        }
    }

    /// With the real file at hand: `GPU_FIRMWARE=... cargo test`.
    #[test]
    fn the_real_file_unpacks() {
        let Ok(path) = std::env::var("GPU_FIRMWARE") else {
            return;
        };
        let image = memory(SIZE, 0x8_0000_0000);
        let bytes = std::fs::read(path).unwrap();
        let thread = unpack(&bytes, &image, 0xE1_C000_0000, 0xC000_0000, [1, 2]).unwrap();
        assert!(thread.entry != 0 && thread.stack != 0, "{thread:x?}");
        assert_ne!(image.get32(0), 0);
    }
}
