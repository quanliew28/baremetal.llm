//! Random hosts against a plain array as the truth, and random wrappers that
//! must never panic. The seeds are fixed, so a failure repeats.

use block_device::{BlockDevice, MemBlockDevice};
use usb_acm::msc::{Action, Bot, Config};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }
}

const BLOCKS: u64 = 48;
const COMMANDS: u32 = 220_000;

fn cbw(tag: u32, length: u32, input: bool, cdb: &[u8]) -> [u8; 31] {
    let mut w = [0; 31];
    w[..4].copy_from_slice(b"USBC");
    w[4..8].copy_from_slice(&tag.to_le_bytes());
    w[8..12].copy_from_slice(&length.to_le_bytes());
    w[12] = if input { 0x80 } else { 0 };
    w[14] = cdb.len() as u8;
    w[15..15 + cdb.len()].copy_from_slice(cdb);
    w
}

fn rw(rng: &mut Rng, write: bool, lba: u64, count: u32) -> Vec<u8> {
    let size = [10, 12, 16][rng.below(3) as usize];
    let mut c = vec![0; size];
    match size {
        10 => {
            c[0] = if write { 0x2a } else { 0x28 };
            c[2..6].copy_from_slice(&(lba as u32).to_be_bytes());
            c[7..9].copy_from_slice(&(count as u16).to_be_bytes());
        }
        12 => {
            c[0] = if write { 0xaa } else { 0xa8 };
            c[2..6].copy_from_slice(&(lba as u32).to_be_bytes());
            c[6..10].copy_from_slice(&count.to_be_bytes());
        }
        _ => {
            c[0] = if write { 0x8a } else { 0x88 };
            c[2..10].copy_from_slice(&lba.to_be_bytes());
            c[10..14].copy_from_slice(&count.to_be_bytes());
        }
    }
    c
}

/// Every case of BOT 6.7 comes up: the host's length and direction are often
/// not the command's.
fn model(block: u32, seed: u64, commands: u32) {
    let mut rng = Rng(seed);
    let bs = block as usize;
    let mut memory = vec![0; BLOCKS as usize * bs];
    let mut truth = memory.clone();
    let mut disk = MemBlockDevice::new(&mut memory, block);
    let mut bot = Bot::new(Config::default());
    let mut buf = vec![0; 65536];
    let mut out = Vec::new();
    let mut read = Vec::new();
    let (mut resets, mut passed) = (0, 0);

    for tag in 0..commands {
        // Mostly small transfers and small buffers, now and then large ones.
        let count = if rng.one_in(64) {
            rng.below(BLOCKS + 1) as u32
        } else {
            rng.below(4) as u32
        };
        let lba = rng.below(BLOCKS + 2);
        let room = match rng.below(4) {
            0 => 512,
            1 => 512 + rng.below(8192) as usize,
            2 => 4096,
            _ => 65536,
        };
        let kind = rng.below(10);
        let (cdb, device, input) = match kind {
            0..=3 => (rw(&mut rng, false, lba, count), count as usize * bs, true),
            4..=7 => (rw(&mut rng, true, lba, count), count as usize * bs, false),
            8 => (vec![0; 6], 0, true),
            _ => (vec![0x35, 0, 0, 0, 0, 0, 0, 0, 0, 0], 0, false),
        };
        let writes = matches!(kind, 4..=7);
        let good = kind >= 8 || lba + u64::from(count) <= BLOCKS;
        let device = if good { device } else { 0 };
        let mut length = count as usize * bs;
        let mut direction = input;
        if rng.one_in(8) {
            length = rng.below(4 * bs as u64 + 1) as usize;
        }
        if rng.one_in(16) {
            direction = !direction;
        }
        out.clear();
        if !direction {
            let fill = rng.next();
            out.extend((0..length).map(|i| (fill >> (i % 7)) as u8 ^ (i / 512) as u8));
        }
        read.clear();

        assert_eq!(
            bot.next(Some(&mut disk), &mut buf[..room]),
            Action::Receive { len: 512 }
        );
        bot.received(Some(&mut disk), &cbw(tag, length as u32, direction, &cdb));
        let reset_at = if rng.one_in(32) {
            rng.below(6)
        } else {
            u64::MAX
        };
        let mut taken = 0;
        let mut ended_short = false;
        let mut status = None;
        for step in 0.. {
            assert!(step < 1000, "stuck: seed {seed} command {tag}");
            if step == reset_at {
                if rng.one_in(2) {
                    bot.reset();
                } else {
                    bot.bus_reset();
                }
                resets += 1;
                break;
            }
            let action = bot.next(Some(&mut disk), &mut buf[..room]);
            // A transfer that did not start is asked for again.
            if rng.one_in(16) {
                assert_eq!(bot.next(Some(&mut disk), &mut buf[..room]), action);
            }
            match action {
                Action::Receive { len } => {
                    assert!(!direction && len % 512 == 0 && len <= room);
                    let mut n = len.min(out.len() - taken);
                    assert!(n > 0, "seed {seed} command {tag}");
                    if rng.one_in(64) {
                        n = rng.below(n as u64) as usize;
                        ended_short = true;
                    }
                    bot.received(Some(&mut disk), &out[taken..taken + n]);
                    taken += n;
                }
                Action::Send { len } => {
                    assert!(len <= room);
                    if rng.one_in(64) {
                        bot.halt_cleared(true);
                        continue;
                    }
                    bot.sent();
                    if bot.between_commands() {
                        assert_eq!(len, 13);
                        assert_eq!(buf[4..8], tag.to_le_bytes());
                        let residue = u32::from_le_bytes(buf[8..12].try_into().unwrap());
                        status = Some((buf[12], residue as usize));
                        break;
                    }
                    assert!(direction);
                    read.extend_from_slice(&buf[..len]);
                }
                Action::Stall { input, output } => {
                    assert!(input != output && input == direction);
                    bot.halt_cleared(input);
                }
                Action::Wait => panic!("wait"),
            }
        }

        // What the disk must hold now: the whole blocks that arrived.
        let writing = writes && good && !direction && device <= length;
        let arrived = if writing {
            taken.min(device) / bs * bs
        } else {
            0
        };
        let at = lba as usize * bs;
        if arrived > 0 {
            truth[at..at + arrived].copy_from_slice(&out[..arrived]);
        }
        if !writes && good && direction && kind < 4 {
            assert!(read.len() <= device.min(length));
            assert_eq!(read[..], truth[at.min(truth.len())..][..read.len()]);
        }
        let Some((status, residue)) = status else {
            continue;
        };
        passed += u32::from(status == 0);
        // The verdict of the thirteen cases.
        let phase = device > 0 && (length == 0 || direction != input || device > length);
        let expected = if !good {
            1
        } else if phase {
            2
        } else if ended_short && writes {
            1
        } else {
            0
        };
        assert_eq!(status, expected, "seed {seed} command {tag} kind {kind}");
        let processed = if direction { read.len() } else { arrived };
        assert_eq!(residue, length - processed, "seed {seed} command {tag}");
        if expected == 0 && direction {
            assert_eq!(read.len(), device);
        }
        if tag % 1024 == 0 {
            let mut copy = vec![0; truth.len()];
            disk.read_blocks(0, &mut copy).unwrap();
            assert!(copy == truth, "seed {seed} command {tag}");
        }
    }
    assert!(disk.bytes() == truth, "seed {seed}");
    assert!(resets > commands / 100 && passed > commands / 3);
}

#[test]
fn model_with_512_byte_blocks() {
    model(512, 0x9e37_79b9_7f4a_7c15, COMMANDS / 2);
}

#[test]
fn model_with_4096_byte_blocks() {
    model(4096, 0x2545_f491_4f6c_dd1d, COMMANDS / 2);
}

#[test]
fn random_wrappers_never_panic() {
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    let mut memory = vec![0; 32 * 512];
    let mut disk = MemBlockDevice::new(&mut memory, 512);
    let mut bot = Bot::new(Config::default());
    let mut buf = vec![0; 2048];
    let ops = [
        0x00, 0x03, 0x12, 0x1a, 0x1b, 0x1e, 0x23, 0x25, 0x28, 0x2a, 0x2f, 0x35, 0x5a, 0x88, 0x8a,
        0x8f, 0x91, 0x9e, 0xa0, 0xa8, 0xaa,
    ];
    for _ in 0..200_000 {
        let mut w = [0; 31];
        for b in &mut w {
            // Small values reach further into the commands.
            *b = match rng.below(3) {
                0 => 0,
                1 => rng.below(4) as u8,
                _ => rng.next() as u8,
            };
        }
        if !rng.one_in(16) {
            w[..4].copy_from_slice(b"USBC");
            w[12] &= 0x80;
            w[13] = 0;
            w[14] = 1 + rng.below(16) as u8;
        }
        if !rng.one_in(8) {
            w[15] = ops[rng.below(ops.len() as u64) as usize];
        }
        let size = if rng.one_in(32) {
            rng.below(32) as usize
        } else {
            31
        };
        bot.next(Some(&mut disk), &mut buf);
        bot.received(Some(&mut disk), &w[..size]);
        for _ in 0..rng.below(12) {
            if rng.one_in(64) {
                bot.medium_changed();
            }
            let room = rng.below(buf.len() as u64 + 1) as usize;
            let present = !rng.one_in(32);
            let lent: Option<&mut dyn BlockDevice> = if present { Some(&mut disk) } else { None };
            match bot.next(lent, &mut buf[..room]) {
                Action::Send { len } => {
                    assert!(len <= room);
                    bot.sent();
                }
                Action::Receive { len } => {
                    let n = rng.below(len as u64 + 1) as usize;
                    bot.received(Some(&mut disk), &buf[..n.min(buf.len())]);
                }
                Action::Stall { input, .. } => bot.halt_cleared(input),
                Action::Wait => assert!(room < 512),
            }
        }
        if rng.one_in(2) || !bot.between_commands() {
            bot.reset();
        } else {
            bot.bus_reset();
        }
    }
}
