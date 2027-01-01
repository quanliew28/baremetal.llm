use super::*;
use std::vec::Vec;

/// A chip as the notes describe it: status words, two registers, and frames.
#[derive(Default)]
struct Chip {
    log: Vec<Vec<u8>>,
    answer: Vec<u8>,
    refuse: usize,
    frames: Vec<Vec<u8>>,
}

impl Wire for Chip {
    fn transfer(&mut self, bytes: &mut [u8]) -> Result<(), BusError> {
        self.log.push(bytes.to_vec());
        let back = match (bytes[0], bytes.len()) {
            (0x1A, 16) => [0x1F, 0x01, 0x48, 0x79].to_vec(),
            (0x1A, _) => core::mem::take(&mut self.answer),
            (0x18, _) => {
                let ok = self.refuse == 0;
                self.refuse = self.refuse.saturating_sub(1);
                self.answer = if ok { [0x4B, 0xC1] } else { [0x4C, 0xB1] }.to_vec();
                Vec::new()
            }
            (0x1C, _) => {
                self.answer = [0x4C, 0x39, 0x15, 0xC1, 0x43, 0x4D].to_vec();
                Vec::new()
            }
            (0x1E, _) => {
                self.answer = [0x4A, 0xD1].to_vec();
                Vec::new()
            }
            (0xEB, len) if bytes[2] == 0 => {
                assert_eq!(len, 16);
                let next = self.frames.first().map_or(0, |f| f.len() - 5);
                let mut head = [0; 16].to_vec();
                head[0] = 0xE1;
                head[1..3].copy_from_slice(&(next as u16).to_le_bytes());
                let check = sum(&head) as u16;
                head[14..].copy_from_slice(&check.to_le_bytes());
                head
            }
            (0xEB, len) => {
                let frame = self.frames.remove(0);
                assert_eq!(len, frame.len());
                frame
            }
            _ => Vec::new(),
        };
        bytes.fill(0);
        bytes[..back.len()].copy_from_slice(&back);
        Ok(())
    }
    fn wait_us(&mut self, _: u64) {}
}

fn frame(fingers: &[(u8, u8, i16, i16)]) -> Vec<u8> {
    let mut m = [0; FINGERS].to_vec();
    m[16] = fingers.len() as u8;
    for (id, state, x, y) in fingers {
        let mut r = [0; FINGER];
        (r[0], r[1]) = (*id, *state);
        r[4..6].copy_from_slice(&x.to_le_bytes());
        r[6..8].copy_from_slice(&y.to_le_bytes());
        m.extend(r);
    }
    let len = ((m.len() + 2) as u16).to_le_bytes();
    let mut f = [0xEA, 1, len[0], len[1], 0].to_vec();
    f[4] = 0u8.wrapping_sub(sum(&f) as u8);
    let check = (sum(&m) as u16).to_le_bytes();
    f.extend(m);
    f.extend(check);
    f
}

fn firmware() -> Vec<u8> {
    let mut out = [0; BLOB];
    let len = blob(&mut out, 0, &[7; 40]);
    out[..len].to_vec()
}

#[test]
fn a_blob_has_the_documented_bytes() {
    let data: Vec<u8> = (0..16).collect();
    let mut out = [0; BLOB];
    let len = blob(&mut out, 0x1000_9000, &data);
    let hex: std::string::String = out[..len].iter().map(|b| std::format!("{b:02x}")).collect();
    assert_eq!(
        hex,
        "18e1300100049000100000a4010003020504070609080b0a0d0c0f0e00780000"
    );
    // Shorter than a word: padded, but the sum is of the data.
    let len = blob(&mut out, 0x1000_9600, &[9]);
    assert_eq!((len, &out[12..20]), (20, &[0, 9, 0, 0, 0, 9, 0, 0][..]));
}

#[test]
fn only_a_whole_blob_is_firmware() {
    let mut file = firmware();
    assert!(is_firmware(&file));
    assert!(!is_firmware(&file[..file.len() - 4]));
    assert!(!is_firmware(&[]));
    file[20] ^= 1;
    assert!(!is_firmware(&file));
}

#[test]
fn the_start_sends_everything_in_order() {
    let mut chip = Chip {
        refuse: 2,
        ..Chip::default()
    };
    let file = firmware();
    let calibration = Calibration {
        touch: &[1; 1024],
        prox: &[2; 128],
    };
    let mut work = file.clone();
    assert_eq!(
        start(&mut chip, calibration, &file, &mut work),
        Ok(0x434D_15C1)
    );
    let at = |b: &Vec<u8>| u32::from(half(b, 6)) | u32::from(half(b, 8)) << 16;
    let blobs: Vec<_> = chip.log.iter().filter(|b| b[0] == 0x18).collect();
    let places: Vec<_> = blobs.iter().map(|b| (at(b), b.len())).collect();
    assert_eq!(
        places,
        [
            (0x1000_9600, 144), // twice refused
            (0x1000_9600, 144),
            (0x1000_9600, 144),
            (0x1000_9000, 1024),
            (0x1000_93F0, 32),
            (0, file.len()),
        ]
    );
    assert_eq!(*blobs[5], file);
    let last: Vec<_> = chip.log.iter().rev().take(2).collect();
    assert_eq!(
        *last[1],
        [0x1D, 0x53, 0x34, 0, 0x10, 0, 0, 1, 0, 0, 0, 0x45]
    );
    assert_eq!(
        *last[0],
        [0xEE, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xEE, 0]
    );
    chip.refuse = 99;
    assert_eq!(
        start(&mut chip, calibration, &file, &mut work),
        Err(Failure::Refused(0x1000_9600, 0x4CB1))
    );
}

#[test]
fn fingers_go_down_move_and_up_in_pixels() {
    let mut chip = Chip {
        frames: [
            frame(&[(5, 3, 0, 0)]),
            frame(&[(5, 4, -9, 15_973), (6, 3, 11_979, 7_987), (7, 3, 1, 1)]),
            frame(&[(6, 4, 5_990, 7_987), (5, 5, 0, 0)]),
            frame(&[]),
        ]
        .to_vec(),
        ..Chip::default()
    };
    let mut reader = Reader::new(1536, 2048);
    let mut seen = Vec::new();
    let mut sink = |e| {
        if let InputEvent::Touch {
            slot,
            phase,
            x,
            y,
            t_ns: 9,
        } = e
        {
            seen.push((slot, phase, x, y));
        }
    };
    for _ in 0..4 {
        assert_eq!(reader.read(&mut chip, 9, &mut sink), Ok(true));
    }
    assert_eq!(reader.read(&mut chip, 9, &mut sink), Ok(false));
    use TouchPhase::{Down, Move, Up};
    assert_eq!(
        seen,
        [
            (0, Down, 0, 2047),
            (0, Move, 0, 0),
            (1, Down, 1535, 1023),
            (0, Up, 0, 0),
            (1, Move, 768, 1023),
            (1, Up, 768, 1023),
        ]
    );
    // The tag changes with every frame, and the last two bytes are the sum.
    let tags: Vec<_> = chip
        .log
        .iter()
        .map(|b| (b[1], b[2], b[b.len() - 2]))
        .collect();
    assert_eq!(
        tags[..4],
        [(1, 0, 0xEC), (1, 1, 0xED), (2, 0, 0xED), (2, 1, 0xEE)]
    );
}

#[test]
fn a_damaged_frame_moves_nothing() {
    let mut bad = frame(&[(1, 3, 5, 5)]);
    bad[30] ^= 1;
    let mut chip = Chip {
        frames: [bad].to_vec(),
        ..Chip::default()
    };
    let mut reader = Reader::new(1536, 2048);
    let result = reader.read(&mut chip, 0, &mut |_| panic!("no event"));
    assert_eq!(result, Err(BusError::Crc));
    let mut late = [0u8; 16];
    late[1..4].copy_from_slice(&[0xE1, 0x56, 0]);
    late[15] = 0xE1u8.wrapping_add(0x56);
    assert_eq!(pending(&late), Some(0x56));
    late[15] ^= 1;
    assert_eq!(pending(&late), None);
}
