//! Bulk-Only Transport 1.0 sections 5 and 6, and the block commands of SBC,
//! against a computer that is strict about what ends a transfer and a disk that
//! is a plain model. The expected answers are worked out here from the
//! specification's table, not taken from the transport.

use block_device::{BlockDevice, BlockError, BlockInfo};
use std::collections::HashMap;
use usb_acm::msc::{Action, Bot, Config};

/// A disk of any size: what was never written is made from its address.
struct Disk {
    bs: usize,
    blocks: u64,
    written: HashMap<u64, Vec<u8>>,
    bad: Option<u64>,
    flushes: usize,
}

fn pristine(lba: u64, bs: usize) -> Vec<u8> {
    (0..bs)
        .map(|i| (lba as usize).wrapping_mul(31).wrapping_add(i / 7) as u8)
        .collect()
}

impl Disk {
    fn new(bs: usize, blocks: u64) -> Self {
        Self {
            bs,
            blocks,
            written: HashMap::new(),
            bad: None,
            flushes: 0,
        }
    }
    fn block(&self, lba: u64) -> Vec<u8> {
        self.written
            .get(&lba)
            .cloned()
            .unwrap_or_else(|| pristine(lba, self.bs))
    }
    fn range(&self, lba: u64, len: usize) -> Result<u64, BlockError> {
        assert_eq!(len % self.bs, 0, "not whole blocks");
        let count = (len / self.bs) as u64;
        match lba.checked_add(count) {
            Some(end) if end <= self.blocks => Ok(count),
            _ => Err(BlockError::OutOfRange),
        }
    }
}

impl BlockDevice for Disk {
    fn info(&self) -> BlockInfo {
        BlockInfo {
            block_size: self.bs as u32,
            block_count: self.blocks,
            read_only: false,
        }
    }
    fn read_blocks(&mut self, lba: u64, buf: &mut [u8]) -> Result<(), BlockError> {
        let count = self.range(lba, buf.len())?;
        for (i, out) in (0..count).zip(buf.chunks_mut(self.bs)) {
            if self.bad == Some(lba + i) {
                return Err(BlockError::Io);
            }
            out.copy_from_slice(&self.block(lba + i));
        }
        Ok(())
    }
    fn write_blocks(&mut self, lba: u64, buf: &[u8]) -> Result<(), BlockError> {
        let count = self.range(lba, buf.len())?;
        for (i, data) in (0..count).zip(buf.chunks(self.bs)) {
            if self.bad == Some(lba + i) {
                return Err(BlockError::Io);
            }
            self.written.insert(lba + i, data.to_vec());
        }
        Ok(())
    }
    fn flush(&mut self) -> Result<(), BlockError> {
        self.flushes += 1;
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct Cbw {
    tag: u32,
    host: u32,
    input: bool,
    cdb: Vec<u8>,
}

impl Cbw {
    fn bytes(&self) -> [u8; 31] {
        let mut b = [0; 31];
        b[..4].copy_from_slice(b"USBC");
        b[4..8].copy_from_slice(&self.tag.to_le_bytes());
        b[8..12].copy_from_slice(&self.host.to_le_bytes());
        b[12] = if self.input { 0x80 } else { 0 };
        b[14] = self.cdb.len() as u8;
        b[15..15 + self.cdb.len()].copy_from_slice(&self.cdb);
        b
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Answer {
    /// What came in, or how many bytes of the data were taken.
    data: Vec<u8>,
    taken: usize,
    status: u8,
    residue: u32,
}

struct Host {
    bot: Bot,
    disk: Disk,
    buf: Vec<u8>,
    packet: usize,
    present: bool,
    tag: u32,
    /// Stop (to reset) after this many finished transfers.
    steps_left: usize,
}

#[derive(Debug)]
struct Stopped;

impl Host {
    fn new(disk: Disk, buffer: usize, max_transfer: usize, packet: usize) -> Self {
        Self {
            bot: Bot::new(Config {
                max_transfer,
                ..Config::default()
            }),
            disk,
            buf: vec![0; buffer],
            packet,
            present: true,
            tag: 0x1000,
            steps_left: usize::MAX,
        }
    }

    fn next(&mut self) -> Action {
        let disk: Option<&mut dyn BlockDevice> = match self.present {
            true => Some(&mut self.disk),
            false => None,
        };
        let action = self.bot.next(disk, &mut self.buf);
        let disk: Option<&mut dyn BlockDevice> = match self.present {
            true => Some(&mut self.disk),
            false => None,
        };
        // Asking again, as after a transfer that would not start, is the same.
        assert_eq!(self.bot.next(disk, &mut self.buf), action);
        match action {
            Action::Receive { len } => assert!(len > 0 && len % 512 == 0 && len <= self.buf.len()),
            Action::Send { len } => assert!(len <= self.buf.len()),
            _ => {}
        }
        action
    }

    fn received(&mut self, data: &[u8]) {
        let disk: Option<&mut dyn BlockDevice> = match self.present {
            true => Some(&mut self.disk),
            false => None,
        };
        self.bot.received(disk, data);
    }

    fn step(&mut self) -> Result<(), Stopped> {
        self.steps_left = self.steps_left.checked_sub(1).ok_or(Stopped)?;
        Ok(())
    }

    /// One command, as a computer runs it (BOT figures 1 to 3). `out` is what
    /// it would send; fewer bytes than `host` cuts the transfer short.
    fn run(&mut self, cbw: &Cbw, out: &[u8]) -> Result<Answer, Stopped> {
        self.step()?;
        assert!(matches!(self.next(), Action::Receive { len } if len >= 31));
        self.received(&cbw.bytes());
        let host = cbw.host as usize;
        let mut data = Vec::new();
        let mut taken = 0;
        if host > 0 && cbw.input {
            loop {
                self.step()?;
                match self.next() {
                    Action::Send { len } => {
                        data.extend_from_slice(&self.buf[..len]);
                        self.bot.sent();
                        assert!(data.len() <= host, "more than the computer asked for");
                        if len == 0 || len % self.packet != 0 || data.len() == host {
                            break;
                        }
                    }
                    Action::Stall { input: true, .. } => {
                        self.bot.halt_cleared(true);
                        break;
                    }
                    other => panic!("{other:?} while the computer reads data: {cbw:?}"),
                }
            }
        } else if host > 0 {
            assert!(out.len() <= host);
            // A computer with less than it promised ends with a short packet,
            // an empty one if need be.
            while taken < host {
                self.step()?;
                match self.next() {
                    Action::Receive { len } => {
                        let n = len.min(out.len() - taken);
                        self.received(&out[taken..taken + n]);
                        taken += n;
                        if n < len && out.len() < host {
                            break;
                        }
                        assert!(n > 0, "asked past the computer's data: {cbw:?}");
                    }
                    Action::Stall { output: true, .. } => {
                        self.bot.halt_cleared(false);
                        break;
                    }
                    other => panic!("{other:?} while the computer writes data: {cbw:?}"),
                }
            }
        }
        let mut stalls = 0;
        loop {
            self.step()?;
            match self.next() {
                Action::Stall {
                    input: true,
                    output: false,
                } => {
                    stalls += 1;
                    assert_eq!(stalls, 1, "halted twice for one status");
                    self.bot.halt_cleared(true);
                }
                Action::Send { len: 13 } => {
                    let csw = self.buf[..13].to_vec();
                    self.bot.sent();
                    assert_eq!(&csw[..4], b"USBS");
                    assert_eq!(csw[4..8], cbw.tag.to_le_bytes(), "tag");
                    let residue = u32::from_le_bytes(csw[8..12].try_into().unwrap());
                    assert!(residue <= cbw.host, "residue {residue} of {}", cbw.host);
                    return Ok(Answer {
                        data,
                        taken,
                        status: csw[12],
                        residue,
                    });
                }
                other => panic!("{other:?} instead of the status: {cbw:?}"),
            }
        }
    }

    fn command(&mut self, cdb: &[u8], host: u32, input: bool, out: &[u8]) -> Answer {
        self.tag = self.tag.wrapping_add(0x0101_0107);
        let cbw = Cbw {
            tag: self.tag,
            host,
            input,
            cdb: cdb.to_vec(),
        };
        self.run(&cbw, out).unwrap()
    }

    fn sense(&mut self) -> (u8, u8, u8) {
        let a = self.command(&[3, 0, 0, 0, 18, 0], 18, true, &[]);
        assert_eq!((a.status, a.data.len()), (0, 18));
        (a.data[2], a.data[12], a.data[13])
    }

    fn good(&mut self) {
        let a = self.command(&[0; 6], 0, false, &[]);
        assert_eq!((a.status, a.residue), (0, 0));
    }

    /// BOT 5.3.4: the class reset, then both halts.
    fn recover(&mut self, input_first: bool) {
        self.bot.reset();
        self.bot.halt_cleared(input_first);
        self.bot.halt_cleared(!input_first);
    }
}

#[derive(Clone, Copy, Debug)]
enum Form {
    Ten,
    Twelve,
    Sixteen,
}

fn cdb(write: bool, form: Form, lba: u64, count: u32) -> Vec<u8> {
    let mut c;
    match form {
        Form::Ten => {
            c = vec![if write { 0x2a } else { 0x28 }, 0];
            c.extend((lba as u32).to_be_bytes());
            c.push(0);
            c.extend((count as u16).to_be_bytes());
            c.push(0);
        }
        Form::Twelve => {
            c = vec![if write { 0xaa } else { 0xa8 }, 0];
            c.extend((lba as u32).to_be_bytes());
            c.extend(count.to_be_bytes());
            c.extend([0, 0]);
        }
        Form::Sixteen => {
            c = vec![if write { 0x8a } else { 0x88 }, 0];
            c.extend(lba.to_be_bytes());
            c.extend(count.to_be_bytes());
            c.extend([0, 0]);
        }
    }
    c
}

fn contents(disk: &Disk, lba: u64, len: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut at = lba;
    while out.len() < len {
        out.extend(disk.block(at));
        at += 1;
    }
    out.truncate(len);
    out
}

fn payload(len: usize, salt: u8) -> Vec<u8> {
    (0..len)
        .map(|i| (i % 253) as u8 ^ (i / 509) as u8 ^ salt)
        .collect()
}

/// One transfer of `count` blocks while the computer says `host` and `input`,
/// judged by the thirteen cases of section 6.7.
fn judged(h: &mut Host, write: bool, form: Form, lba: u64, count: u32, host: u32, input: bool) {
    let what = format!("write={write} {form:?} lba={lba} count={count} H={host} in={input}");
    let d = u64::from(count) * h.disk.bs as u64;
    let out = if input {
        Vec::new()
    } else {
        payload(host as usize, host as u8 ^ 0x5a)
    };
    let touched = |disk: &Disk| -> Vec<Vec<u8>> {
        (0..u64::from(count) + 2)
            .filter(|i| lba + i < disk.blocks)
            .map(|i| disk.block(lba + i))
            .collect()
    };
    let before = touched(&h.disk);
    let a = h.command(&cdb(write, form, lba, count), host, input, &out);
    let device_in = !write;
    let unchanged = |h: &Host| assert!(touched(&h.disk) == before, "{what}: disk changed");
    if d == 0 {
        // Cases 1, 4 and 9.
        assert_eq!((a.status, a.residue, a.data.len()), (0, host, 0), "{what}");
        unchanged(h);
    } else if host == 0 {
        // Cases 2 and 3.
        assert_eq!((a.status, a.residue), (2, 0), "{what}");
        unchanged(h);
    } else if input != device_in {
        // Cases 8 and 10.
        assert_eq!((a.status, a.data.len()), (2, 0), "{what}");
        assert_eq!(a.residue, host, "{what}");
        unchanged(h);
    } else if d > u64::from(host) {
        assert_eq!(a.status, 2, "{what}");
        if input {
            // Case 7.
            assert!(a.data == contents(&h.disk, lba, host as usize), "{what}");
            assert_eq!(a.residue, 0, "{what}");
        } else {
            // Case 13.
            assert_eq!(a.residue, host, "{what}");
            unchanged(h);
        }
    } else {
        // Cases 5, 6, 11 and 12.
        assert_eq!((a.status, a.residue), (0, host - d as u32), "{what}");
        if input {
            assert!(a.data == contents(&h.disk, lba, d as usize), "{what}");
        } else {
            assert!(
                contents(&h.disk, lba, d as usize) == out[..d as usize],
                "{what}"
            );
            let after = touched(&h.disk);
            assert!(
                after[count as usize..] == before[count as usize..],
                "{what}: past"
            );
        }
    }
    h.good();
}

#[test]
fn the_thirteen_cases_for_every_length_buffer_and_block() {
    for bs in [512usize, 4096] {
        for (buffer, max) in [(512, 65536), (1536, 65536), (65536, 65536), (65536, 4096)] {
            for packet in [64, 512] {
                let mut h = Host::new(Disk::new(bs, 2048), buffer, max, packet);
                for count in [0u32, 1, 2, 3, 17, 130] {
                    let d = count * bs as u32;
                    let lengths = [
                        0,
                        1,
                        31,
                        512,
                        d.saturating_sub(512),
                        d.saturating_sub(1),
                        d,
                        d + 1,
                        d + 64,
                        d + 512,
                        d + 70_000,
                    ];
                    for host in lengths {
                        for input in [false, true] {
                            for write in [false, true] {
                                let form = match (host + count) % 3 {
                                    0 => Form::Ten,
                                    1 => Form::Twelve,
                                    _ => Form::Sixteen,
                                };
                                judged(&mut h, write, form, 5, count, host, input);
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn the_last_block_and_one_past_it() {
    let edges = [1u64 << 11, 0xffff_ffff, 1 << 32, (1 << 32) + 1, 1 << 40];
    for blocks in edges {
        let mut h = Host::new(Disk::new(512, blocks), 4096, 65536, 512);
        for write in [false, true] {
            for form in [Form::Ten, Form::Twelve, Form::Sixteen] {
                let reach: u64 = match form {
                    Form::Sixteen => u64::MAX,
                    _ => u32::MAX.into(),
                };
                let last = (blocks - 1).min(reach);
                judged(&mut h, write, form, last, 1, 512, !write);
                if last + 1 != blocks {
                    continue;
                }
                for (lba, count) in [(blocks, 1u32), (blocks - 1, 2), (blocks - 3, 4)] {
                    if lba > reach {
                        continue;
                    }
                    let host = count * 512;
                    let out = vec![0xee; host as usize];
                    let out = if write { &out[..] } else { &[] };
                    let a = h.command(&cdb(write, form, lba, count), host, !write, out);
                    assert_eq!((a.status, a.residue, a.data.len()), (1, host, 0));
                    assert_eq!(
                        h.sense(),
                        (5, 0x21, 0),
                        "{form:?} {lba}+{count} of {blocks}"
                    );
                }
            }
        }
        assert!(h
            .disk
            .written
            .values()
            .all(|b| b[0] != 0xee || b[1] != 0xee));
    }
}

#[test]
fn numbers_that_would_overflow() {
    let mut h = Host::new(Disk::new(4096, u64::MAX), 8192, 65536, 512);
    // LBA plus length past 2^64.
    for (lba, count) in [(u64::MAX, 1), (u64::MAX - 1, 3), (u64::MAX - 5, u32::MAX)] {
        for write in [false, true] {
            let out = vec![1; 4096];
            let out = if write { &out[..] } else { &[] };
            let a = h.command(&cdb(write, Form::Sixteen, lba, count), 4096, !write, out);
            assert_eq!((a.status, a.residue), (1, 4096), "{lba}+{count}");
            assert_eq!(h.sense(), (5, 0x21, 0));
        }
    }
    // Byte counts past 2^32: the computer's 32 bits cannot name them.
    for count in [1u32 << 20, (1 << 20) + 1, 1 << 21, u32::MAX] {
        for form in [Form::Twelve, Form::Sixteen] {
            let a = h.command(&cdb(false, form, 0, count), 8192, true, &[]);
            assert_eq!((a.status, a.residue), (2, 0), "{count}");
            assert!(a.data == contents(&h.disk, 0, 8192));
            let a = h.command(&cdb(true, form, 0, count), 8192, false, &[7; 8192]);
            assert_eq!((a.status, a.residue), (2, 8192), "{count}");
        }
    }
    assert!(h.disk.written.is_empty());
}

#[test]
fn capacity_and_luns() {
    for blocks in [1u64, 2048, 0xffff_ffff, 1 << 32, (1 << 32) + 1, 1 << 50] {
        for bs in [512usize, 4096] {
            let mut h = Host::new(Disk::new(bs, blocks), 512, 65536, 512);
            let a = h.command(&[0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0], 8, true, &[]);
            let short = u32::try_from(blocks - 1).unwrap_or(u32::MAX);
            assert_eq!(a.data[..4], short.to_be_bytes(), "{blocks}");
            assert_eq!(a.data[4..], (bs as u32).to_be_bytes());
            let mut long = vec![0x9e, 0x10, 0, 0, 0, 0, 0, 0, 0, 0];
            long.extend(32u32.to_be_bytes());
            long.extend([0, 0]);
            let a = h.command(&long, 32, true, &[]);
            assert_eq!((a.status, a.data.len()), (0, 32));
            assert_eq!(a.data[..8], (blocks - 1).to_be_bytes());
            assert_eq!(a.data[8..12], (bs as u32).to_be_bytes());
            assert!(a.data[12..].iter().all(|&b| b == 0));
        }
    }
    let mut h = Host::new(Disk::new(512, 100), 512, 65536, 512);
    for allocation in [0u32, 8, 16, 4096] {
        let mut c = vec![0xa0, 0, 0, 0, 0, 0];
        c.extend(allocation.to_be_bytes());
        c.extend([0, 0]);
        let a = h.command(&c, allocation, true, &[]);
        let list = [0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        assert_eq!(a.status, 0);
        assert_eq!(a.data, list[..list.len().min(allocation as usize)]);
    }
}

fn expect_broken(h: &mut Host) {
    let both = Action::Stall {
        input: true,
        output: true,
    };
    assert_eq!(h.next(), both);
}

#[test]
fn a_bad_wrapper_holds_both_halts_until_the_reset() {
    let good = Cbw {
        tag: 9,
        host: 0,
        input: false,
        cdb: vec![0; 6],
    }
    .bytes();
    let mut bad: Vec<Vec<u8>> = vec![
        vec![],
        good[..1].to_vec(),
        good[..30].to_vec(),
        [&good[..], &[0]].concat(),
        [&good[..], &[0; 481]].concat(),
    ];
    let mut change = |at: usize, to: u8| {
        let mut b = good.to_vec();
        b[at] = to;
        bad.push(b);
    };
    for at in 0..4 {
        change(at, b'x');
    }
    for bit in 0..7 {
        change(12, 1 << bit);
        change(12, 0x80 | 1 << bit);
    }
    for lun in 1..16 {
        change(13, lun);
    }
    for bit in 4..8 {
        change(13, 1 << bit);
        change(14, 6 | 1 << bit.max(5));
    }
    change(14, 0);
    change(14, 17);
    for (n, wrapper) in bad.iter().enumerate() {
        let mut h = Host::new(Disk::new(512, 100), 1024, 65536, 512);
        h.next();
        h.received(wrapper);
        expect_broken(&mut h);
        // Clearing halts alone, in any order and number, changes nothing.
        for input in [true, false, false, true, true] {
            h.bot.halt_cleared(input);
            expect_broken(&mut h);
        }
        h.recover(n % 2 == 0);
        h.good();
    }
}

#[test]
fn halts_in_each_order_keep_the_pending_status() {
    for input in [false, true] {
        let mut h = Host::new(Disk::new(512, 100), 1024, 65536, 512);
        let cbw = Cbw {
            tag: 77,
            host: 4096,
            input,
            cdb: vec![0; 6],
        };
        h.next();
        h.received(&cbw.bytes());
        let halt = h.next();
        assert_eq!(
            halt,
            Action::Stall {
                input,
                output: !input
            }
        );
        // The other endpoint's halt is not this one's.
        h.bot.halt_cleared(!input);
        assert_eq!(h.next(), halt);
        h.bot.halt_cleared(input);
        assert_eq!(h.next(), Action::Send { len: 13 });
        // A computer that could not read the status clears IN and asks again.
        for _ in 0..3 {
            h.bot.halt_cleared(true);
            h.bot.halt_cleared(false);
            assert_eq!(h.next(), Action::Send { len: 13 });
            assert_eq!(h.buf[4..8], 77u32.to_le_bytes());
            assert_eq!(h.buf[8..13], [0, 16, 0, 0, 0]);
        }
        h.bot.sent();
        h.good();
    }
}

#[test]
fn a_reset_after_any_transfer_leaves_a_working_disk() {
    let commands: [(bool, u32, u32); 6] = [
        (false, 40, 40 * 512),
        (true, 40, 40 * 512),
        (true, 4, 8 * 512),
        (false, 8, 4 * 512),
        (false, 4, 8 * 512),
        (true, 0, 512),
    ];
    for bs in [512usize, 4096] {
        for (write, count, host) in commands {
            for steps in 0.. {
                let mut h = Host::new(Disk::new(bs, 500), 1536, 65536, 512);
                let out = payload(if write { host as usize } else { 0 }, 3);
                let cbw = Cbw {
                    tag: 1,
                    host,
                    input: !write,
                    cdb: cdb(write, Form::Ten, 10, count),
                };
                h.steps_left = steps;
                let finished = h.run(&cbw, &out).is_ok();
                h.steps_left = usize::MAX;
                h.recover(steps % 2 == 0);
                assert!(h.bot.between_commands());
                h.good();
                // What the disk holds is old blocks and whole new ones, the
                // new ones first.
                let mut new = true;
                for i in 0..u64::from(count) {
                    let block = h.disk.block(10 + i);
                    if block == pristine(10 + i, bs) {
                        new = false;
                    } else {
                        let at = i as usize * bs;
                        assert!(write && new && block == out[at..at + bs], "block {i}");
                    }
                }
                assert!(h.disk.block(9) == pristine(9, bs));
                let past = 10 + u64::from(count);
                assert!(h.disk.block(past) == pristine(past, bs));
                judged(&mut h, false, Form::Ten, 10, 3, 3 * bs as u32, true);
                if finished {
                    break;
                }
            }
        }
    }
}

#[test]
fn a_failing_disk_gives_what_went_before_and_says_so() {
    for buffer in [512, 2048, 65536] {
        for bad in [0u64, 1, 7, 31] {
            let mut h = Host::new(Disk::new(512, 100), buffer, 65536, 512);
            h.disk.bad = Some(20 + bad);
            let a = h.command(&cdb(false, Form::Ten, 20, 32), 32 * 512, true, &[]);
            assert_eq!(a.status, 1);
            assert!(a.data.len() as u64 <= bad * 512);
            assert_eq!(a.residue as usize, 32 * 512 - a.data.len());
            assert_eq!(h.sense(), (3, 0x11, 0));
            let out = payload(32 * 512, 9);
            let a = h.command(&cdb(true, Form::Ten, 20, 32), 32 * 512, false, &out);
            assert_eq!(a.status, 1);
            assert_eq!(h.sense(), (3, 0x0c, 0));
            // The residue never claims more than reached the disk.
            let written = 32 * 512 - a.residue as usize;
            assert!(written as u64 <= bad * 512);
            assert!(contents(&h.disk, 20, written) == out[..written]);
            assert!(a.taken <= 32 * 512);
        }
    }
}

struct Random(u64);

impl Random {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n
    }
}

#[test]
fn a_random_computer_against_a_model_of_the_disk() {
    const BLOCKS: u64 = 64;
    for seed in 1..=400u64 {
        let mut r = Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
        let bs = [512usize, 1024, 4096][r.below(3) as usize];
        let buffer = [512, 1024, 2560, 8192, 65536][r.below(5) as usize];
        let max = [512, 4096, 65536][r.below(3) as usize];
        let packet = [64, 512][r.below(2) as usize];
        let mut h = Host::new(Disk::new(bs, BLOCKS), buffer, max, packet);
        let mut model: Vec<Vec<u8>> = (0..BLOCKS).map(|i| pristine(i, bs)).collect();
        for n in 0..250 {
            let write = r.below(2) == 0;
            let lba = r.below(BLOCKS + 3);
            let count = r.below(8) as u32;
            let d = count as usize * bs;
            let ok = lba + u64::from(count) <= BLOCKS;
            let host = match r.below(4) {
                0 => r.below(d as u64 + 2000) as usize,
                1 => d + 512 * r.below(3) as usize,
                _ => d,
            };
            let input = if r.below(10) == 0 { write } else { !write };
            let out = payload(if input { 0 } else { host }, n as u8);
            // Sometimes the computer ends its data early, while the disk
            // still waits for it.
            let wanted = write && ok && !input && d > 0 && d <= host;
            let sent = match wanted && r.below(8) == 0 {
                true => r.below(d as u64) as usize,
                false => out.len(),
            };
            let form = [Form::Ten, Form::Twelve, Form::Sixteen][r.below(3) as usize];
            let cbw = Cbw {
                tag: r.below(u64::from(u32::MAX)) as u32,
                host: host as u32,
                input,
                cdb: cdb(write, form, lba, count),
            };
            let stop = r.below(15) == 0;
            h.steps_left = if stop {
                r.below(6) as usize
            } else {
                usize::MAX
            };
            let answer = h.run(&cbw, &out[..sent]);
            h.steps_left = usize::MAX;
            let what = format!("seed {seed} command {n} {cbw:?} sent {sent}");
            // Whole blocks of the data that the computer sent, from the first.
            if wanted {
                for i in 0..count as usize {
                    let at = i * bs;
                    let now = h.disk.block(lba + i as u64);
                    let arrived = at + bs <= sent;
                    if arrived && now == out[at..at + bs] {
                        model[lba as usize + i] = now;
                    } else {
                        // Only a cut may keep an arrived block away.
                        assert!(!arrived || answer.is_err(), "{what}: lost block {i}");
                    }
                }
            }
            for i in 0..BLOCKS {
                assert!(h.disk.block(i) == model[i as usize], "{what}: block {i}");
            }
            match answer {
                Err(Stopped) => h.recover(r.below(2) == 0),
                Ok(a) => {
                    let early = wanted && sent < d;
                    let want = match () {
                        () if !ok && host > 0 => Some(1),
                        () if d == 0 => Some(0),
                        () if host == 0 || input == write || d > host => Some(2),
                        () if early => Some(1),
                        () => Some(0),
                    };
                    if ok {
                        assert_eq!(Some(a.status), want, "{what}");
                    } else {
                        assert_eq!(a.status, 1, "{what}");
                    }
                    if a.status == 0 && ok && !input {
                        assert_eq!(a.residue as usize, host - d, "{what}");
                    }
                    if a.status == 0 && ok && input {
                        assert_eq!(a.data.len(), d, "{what}");
                        assert_eq!(a.residue as usize, host - d, "{what}");
                        let want = contents(&h.disk, lba.min(BLOCKS - 1), d);
                        assert!(a.data == want, "{what}: data");
                    }
                }
            }
            if r.below(40) == 0 {
                h.bot.bus_reset();
            }
            if r.below(40) == 0 {
                h.bot.medium_changed();
                let a = h.command(&[0; 6], 0, false, &[]);
                assert_eq!(a.status, 1);
                assert_eq!(h.sense(), (6, 0x28, 0));
                h.good();
            }
        }
    }
}
