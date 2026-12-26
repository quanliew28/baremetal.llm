//! The USB disk's protocol against a host that does what BOT 1.0 says.

use block_device::{BlockDevice, BlockError, BlockInfo, Lba};
use usb_acm::msc::{Action, Bot, Config, Events};

/// A disk in memory that counts what is asked of it.
struct Dev {
    data: Vec<u8>,
    block: u32,
    read_only: bool,
    reads: Vec<u32>,
    read_calls: usize,
    writes: usize,
    flushes: usize,
    bad_read: Option<u64>,
    bad_write: Option<u64>,
    bad_flush: bool,
}

impl Dev {
    fn new(blocks: usize, block: u32) -> Self {
        Self {
            data: (0..blocks * block as usize)
                .map(|i| (i / 7 + i / 512) as u8)
                .collect(),
            block,
            read_only: false,
            reads: vec![0; blocks],
            read_calls: 0,
            writes: 0,
            flushes: 0,
            bad_read: None,
            bad_write: None,
            bad_flush: false,
        }
    }
}

impl BlockDevice for Dev {
    fn info(&self) -> BlockInfo {
        BlockInfo {
            block_size: self.block,
            block_count: (self.data.len() / self.block as usize) as u64,
            read_only: self.read_only,
        }
    }
    fn read_blocks(&mut self, lba: Lba, buf: &mut [u8]) -> Result<(), BlockError> {
        let n = block_device::check_request(&self.info(), lba, buf.len())?;
        if self.bad_read.is_some_and(|b| b >= lba && b < lba + n) {
            return Err(BlockError::Io);
        }
        self.read_calls += 1;
        for i in lba..lba + n {
            self.reads[i as usize] += 1;
        }
        let at = lba as usize * self.block as usize;
        buf.copy_from_slice(&self.data[at..at + buf.len()]);
        Ok(())
    }
    fn write_blocks(&mut self, lba: Lba, buf: &[u8]) -> Result<(), BlockError> {
        let n = block_device::check_request(&self.info(), lba, buf.len())?;
        assert!(!self.read_only, "write to a read-only disk");
        if self.bad_write.is_some_and(|b| b >= lba && b < lba + n) {
            return Err(BlockError::Io);
        }
        self.writes += 1;
        let at = lba as usize * self.block as usize;
        self.data[at..at + buf.len()].copy_from_slice(buf);
        Ok(())
    }
    fn flush(&mut self) -> Result<(), BlockError> {
        if self.bad_flush {
            return Err(BlockError::Io);
        }
        self.flushes += 1;
        Ok(())
    }
}

fn dynamic(disk: &mut Option<Dev>) -> Option<&mut dyn BlockDevice> {
    disk.as_mut().map(|d| d as &mut dyn BlockDevice)
}

#[derive(Debug)]
struct Outcome {
    data: Vec<u8>,
    status: u8,
    residue: u32,
    stall_in: bool,
    stall_out: bool,
    taken: usize,
}

struct Host {
    bot: Bot,
    disk: Option<Dev>,
    buf: Vec<u8>,
    tag: u32,
}

impl Host {
    fn new(disk: Option<Dev>, buffer: usize) -> Self {
        Self {
            bot: Bot::new(Config::default()),
            disk,
            buf: vec![0; buffer],
            tag: 0x1234_0000,
        }
    }

    fn disk(&mut self) -> &mut Dev {
        self.disk.as_mut().unwrap()
    }

    fn next(&mut self) -> Action {
        self.bot.next(dynamic(&mut self.disk), &mut self.buf)
    }

    fn give(&mut self, data: &[u8]) {
        self.bot.received(dynamic(&mut self.disk), data);
    }

    fn cbw(&mut self, cdb: &[u8], length: u32, input: bool) -> [u8; 31] {
        self.tag += 1;
        let mut w = [0; 31];
        w[..4].copy_from_slice(b"USBC");
        w[4..8].copy_from_slice(&self.tag.to_le_bytes());
        w[8..12].copy_from_slice(&length.to_le_bytes());
        w[12] = if input { 0x80 } else { 0 };
        w[14] = cdb.len() as u8;
        w[15..15 + cdb.len()].copy_from_slice(cdb);
        w
    }

    fn start(&mut self, cdb: &[u8], length: u32, input: bool) {
        assert_eq!(self.next(), Action::Receive { len: 512 });
        let w = self.cbw(cdb, length, input);
        self.give(&w);
    }

    /// Data and status stages. `out` is what the host has to send.
    fn finish(&mut self, length: u32, out: &[u8]) -> Outcome {
        let mut r = Outcome {
            data: Vec::new(),
            status: 0xff,
            residue: 0,
            stall_in: false,
            stall_out: false,
            taken: 0,
        };
        for _ in 0..100_000 {
            let action = self.next();
            assert_eq!(self.next(), action, "next must repeat itself");
            match action {
                Action::Receive { len } => {
                    assert!(len % 512 == 0 && len <= self.buf.len());
                    let n = len.min(out.len() - r.taken);
                    assert!(n > 0, "asked for more than the host has");
                    let at = r.taken;
                    r.taken += n;
                    self.give(&out[at..at + n]);
                }
                Action::Send { len } => {
                    let bytes = self.buf[..len].to_vec();
                    self.bot.sent();
                    if self.bot.between_commands() {
                        assert_eq!(len, 13);
                        assert_eq!(&bytes[..4], b"USBS");
                        assert_eq!(bytes[4..8], self.tag.to_le_bytes());
                        r.residue = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
                        r.status = bytes[12];
                        assert!(r.data.len() <= length as usize);
                        return r;
                    }
                    assert_eq!(r.data.len() % 512, 0, "short piece before the last");
                    r.data.extend(bytes);
                }
                Action::Stall { input, output } => {
                    assert!(input != output);
                    r.stall_in |= input;
                    r.stall_out |= output;
                    self.bot.halt_cleared(input);
                }
                Action::Wait => panic!("wait"),
            }
        }
        panic!("no status");
    }

    fn run(&mut self, cdb: &[u8], length: u32, input: bool, out: &[u8]) -> Outcome {
        self.start(cdb, length, input);
        self.finish(length, out)
    }

    fn read(&mut self, cdb: &[u8], length: u32) -> Outcome {
        self.run(cdb, length, true, &[])
    }

    fn none(&mut self, cdb: &[u8]) -> Outcome {
        self.run(cdb, 0, false, &[])
    }

    /// REQUEST SENSE as (key, code, qualifier).
    fn sense(&mut self) -> (u8, u8, u8) {
        let r = self.read(&[3, 0, 0, 0, 18, 0], 18);
        assert_eq!((r.status, r.data.len()), (0, 18));
        (r.data[2], r.data[12], r.data[13])
    }

    fn fails(&mut self, cdb: &[u8], length: u32, input: bool, sense: (u8, u8, u8)) {
        let out = vec![0; length as usize];
        let r = self.run(cdb, length, input, if input { &[] } else { &out });
        assert_eq!(r.status, 1, "{cdb:02x?}");
        assert_eq!(r.residue, length, "{cdb:02x?}");
        assert_eq!(self.sense(), sense, "{cdb:02x?}");
    }
}

fn host() -> Host {
    Host::new(Some(Dev::new(64, 512)), 4096)
}

fn cdb10(op: u8, lba: u32, count: u16) -> [u8; 10] {
    let mut c = [0; 10];
    c[0] = op;
    c[2..6].copy_from_slice(&lba.to_be_bytes());
    c[7..9].copy_from_slice(&count.to_be_bytes());
    c
}

fn cdb12(op: u8, lba: u32, count: u32) -> [u8; 12] {
    let mut c = [0; 12];
    c[0] = op;
    c[2..6].copy_from_slice(&lba.to_be_bytes());
    c[6..10].copy_from_slice(&count.to_be_bytes());
    c
}

fn cdb16(op: u8, lba: u64, count: u32) -> [u8; 16] {
    let mut c = [0; 16];
    c[0] = op;
    c[2..10].copy_from_slice(&lba.to_be_bytes());
    c[10..14].copy_from_slice(&count.to_be_bytes());
    c
}

const READ: u8 = 0x28;
const WRITE: u8 = 0x2a;
const TUR: [u8; 6] = [0; 6];
const EJECT: [u8; 6] = [0x1b, 0, 0, 0, 2, 0];

fn check(r: &Outcome, status: u8, residue: u32, stall_in: bool, stall_out: bool) {
    assert_eq!(
        (r.status, r.residue, r.stall_in, r.stall_out),
        (status, residue, stall_in, stall_out)
    );
}

#[test]
fn case_01_hn_dn() {
    let r = host().none(&TUR);
    check(&r, 0, 0, false, false);
}

#[test]
fn case_02_hn_lt_di() {
    let r = host().none(&cdb10(READ, 0, 1));
    check(&r, 2, 0, false, false);
}

#[test]
fn case_03_hn_lt_do() {
    let mut h = host();
    let r = h.none(&cdb10(WRITE, 0, 1));
    check(&r, 2, 0, false, false);
    assert_eq!(h.disk().writes, 0);
}

#[test]
fn case_04_hi_gt_dn() {
    let r = host().read(&TUR, 512);
    check(&r, 0, 512, true, false);
}

#[test]
fn case_05_hi_gt_di() {
    let mut h = host();
    // Ends on a packet boundary: only a halt ends the host's transfer.
    let r = h.read(&cdb10(READ, 3, 2), 4096);
    check(&r, 0, 3072, true, false);
    assert_eq!(r.data, h.disk().data[1536..2560]);
    // Ends in a short packet: no halt needed.
    let r = h.read(&[0x12, 0, 0, 0, 255, 0], 255);
    check(&r, 0, 219, false, false);
}

#[test]
fn case_06_hi_eq_di() {
    let mut h = host();
    let r = h.read(&cdb10(READ, 0, 64), 32768);
    check(&r, 0, 0, false, false);
    assert_eq!(r.data, h.disk().data);
}

#[test]
fn case_07_hi_lt_di() {
    let mut h = host();
    for length in [100, 512, 1000, 5000] {
        let r = h.read(&cdb10(READ, 1, 16), length);
        check(&r, 2, 0, false, false);
        assert_eq!(r.data, h.disk().data[512..512 + length as usize]);
    }
    let r = h.read(&[0x12, 0, 0, 0, 36, 0], 8);
    check(&r, 2, 0, false, false);
    assert_eq!(r.data.len(), 8);
}

#[test]
fn case_08_hi_ne_do() {
    let mut h = host();
    let r = h.read(&cdb10(WRITE, 0, 1), 512);
    check(&r, 2, 512, true, false);
    assert_eq!(h.disk().writes, 0);
}

#[test]
fn case_09_ho_gt_dn() {
    let r = host().run(&TUR, 512, false, &[1; 512]);
    check(&r, 0, 512, false, true);
    assert_eq!(r.taken, 0);
}

#[test]
fn case_10_ho_ne_di() {
    let r = host().run(&cdb10(READ, 0, 1), 512, false, &[1; 512]);
    check(&r, 2, 512, false, true);
}

#[test]
fn case_11_ho_gt_do() {
    let mut h = host();
    let r = h.run(&cdb10(WRITE, 2, 1), 2048, false, &[9; 2048]);
    check(&r, 0, 1536, false, true);
    assert_eq!(r.taken, 512);
    assert_eq!(h.disk().data[1024..1536], [9; 512]);
    assert_ne!(h.disk().data[1536..2048], [9; 512]);
}

#[test]
fn case_12_ho_eq_do() {
    let mut h = host();
    let data: Vec<u8> = (0..8192).map(|i| (i % 251) as u8).collect();
    let r = h.run(&cdb10(WRITE, 8, 16), 8192, false, &data);
    check(&r, 0, 0, false, false);
    assert_eq!(h.disk().data[4096..12288], data);
}

#[test]
fn case_13_ho_lt_do() {
    let mut h = host();
    let r = h.run(&cdb10(WRITE, 0, 4), 512, false, &[1; 512]);
    check(&r, 2, 512, false, true);
    assert_eq!(h.disk().writes, 0);
}

#[test]
fn invalid_cbw_stalls_until_reset_recovery() {
    let mut h = host();
    let good = h.cbw(&TUR, 0, false);
    let mut bad: Vec<Vec<u8>> = vec![
        Vec::new(),
        good[..30].to_vec(),
        good.iter().copied().chain([0]).collect(),
    ];
    // Signature, reserved flag bits, LUN, and both impossible CDB lengths.
    for (at, value) in [(0, 0), (12, 1), (13, 1), (14, 0), (14, 17)] {
        let mut w = good.to_vec();
        w[at] = value;
        bad.push(w);
    }
    for w in bad {
        assert_eq!(h.next(), Action::Receive { len: 512 });
        h.give(&w);
        let both = Action::Stall {
            input: true,
            output: true,
        };
        for input in [true, false] {
            assert_eq!(h.next(), both);
            h.bot.halt_cleared(input);
        }
        // Clearing the halts is not enough; more wrappers are ignored.
        h.give(&good);
        assert_eq!(h.next(), both);
        h.bot.reset();
        h.bot.halt_cleared(true);
        h.bot.halt_cleared(false);
        assert_eq!(h.none(&TUR).status, 0);
    }
}

#[test]
fn a_reset_in_every_phase() {
    let write = cdb10(WRITE, 0, 32);
    let read = cdb10(READ, 0, 32);
    // (command, host length, direction, steps to take before the reset)
    let cases: [(&[u8], u32, bool, usize); 8] = [
        (&read, 16384, true, 0),   // data in, nothing sent
        (&read, 16384, true, 1),   // data in, under way
        (&write, 16384, false, 0), // data out, nothing received
        (&write, 16384, false, 2), // data out, under way
        (&TUR, 512, true, 0),      // halt of bulk IN
        (&TUR, 512, false, 0),     // halt of bulk OUT
        (&TUR, 0, false, 0),       // status
        (&read, 16384, true, 4),   // status after data
    ];
    for bus in [false, true] {
        for (cdb, length, input, steps) in cases {
            let mut h = host();
            h.start(cdb, length, input);
            for _ in 0..steps {
                match h.next() {
                    Action::Send { .. } => h.bot.sent(),
                    Action::Receive { len } => h.give(&vec![5; len]),
                    other => panic!("{other:?}"),
                }
            }
            h.next();
            if bus {
                h.bot.bus_reset();
            } else {
                h.bot.reset();
            }
            // Late completions of what was under way change nothing.
            h.bot.sent();
            h.give(&[0; 512]);
            assert!(h.bot.between_commands());
            let r = h.read(&cdb10(READ, 40, 1), 512);
            check(&r, 0, 0, false, false);
            assert_eq!(r.data, h.disk().data[40 * 512..41 * 512]);
        }
    }
}

#[test]
fn a_halted_status_is_sent_again() {
    let mut h = host();
    h.start(&TUR, 0, false);
    assert_eq!(h.next(), Action::Send { len: 13 });
    let first = h.buf[..13].to_vec();
    h.buf.fill(0);
    h.bot.halt_cleared(true);
    assert_eq!(h.next(), Action::Send { len: 13 });
    assert_eq!(h.buf[..13], first);
    h.bot.sent();
    assert_eq!(h.next(), Action::Receive { len: 512 });
}

#[test]
fn inquiry_and_its_pages() {
    let mut h = host();
    let r = h.read(&[0x12, 0, 0, 0, 36, 0], 36);
    check(&r, 0, 0, false, false);
    assert_eq!(r.data[..8], [0, 0x80, 4, 2, 31, 0, 0, 0]);
    assert_eq!(&r.data[8..], b"BMLLM   USB disk        0001");
    let r = h.read(&[0x12, 1, 0, 0, 255, 0], 255);
    assert_eq!(r.data, [0, 0, 0, 3, 0, 0x80, 0x83]);
    let r = h.read(&[0x12, 1, 0x80, 0, 255, 0], 255);
    assert_eq!(r.data, b"\x00\x80\x00\x09BMLLM0001");
    let r = h.read(&[0x12, 1, 0x83, 0, 255, 0], 255);
    assert_eq!(r.data, b"\x00\x83\x00\x15\x02\x01\x00\x11BMLLM   BMLLM0001");
    h.fails(&[0x12, 0, 0x80, 0, 36, 0], 36, true, (5, 0x24, 0));
    h.fails(&[0x12, 1, 0xb0, 0, 36, 0], 36, true, (5, 0x24, 0));
    h.fails(&[0x12, 2, 0, 0, 36, 0], 36, true, (5, 0x24, 0));
    // No medium is needed, and a zero allocation length is no data.
    h.disk = None;
    assert_eq!(h.read(&[0x12, 0, 0, 0, 36, 0], 36).status, 0);
    check(&h.none(&[0x12, 0, 0, 0, 0, 0]), 0, 0, false, false);
}

#[test]
fn a_long_serial_number_is_cut() {
    let mut h = host();
    h.bot = Bot::new(Config {
        serial: "0123456789012345678901234567890123456789",
        ..Config::default()
    });
    let r = h.read(&[0x12, 1, 0x83, 0, 255, 0], 255);
    assert_eq!(r.data.len(), 48);
}

#[test]
fn every_command_refuses_a_short_cdb_and_unknown_ones_are_refused() {
    let mut h = host();
    for (op, size) in [
        (0x00, 6),
        (0x03, 6),
        (0x12, 6),
        (0x1a, 6),
        (0x1b, 6),
        (0x1e, 6),
        (0x23, 10),
        (0x25, 10),
        (0x28, 10),
        (0x2a, 10),
        (0x2f, 10),
        (0x35, 10),
        (0x5a, 10),
        (0x88, 16),
        (0x8a, 16),
        (0x8f, 16),
        (0x91, 16),
        (0x9e, 16),
        (0xa0, 12),
        (0xa8, 12),
        (0xaa, 12),
    ] {
        let mut c = vec![0; size - 1];
        c[0] = op;
        h.fails(&c, 512, true, (5, 0x24, 0));
    }
    // MODE SELECT is refused like anything unknown.
    for op in [0x15, 0x55, 0x04, 0x08, 0x0a, 0x42, 0x85, 0xa1, 0xff] {
        h.fails(&[op; 16], 512, false, (5, 0x20, 0));
        h.fails(&[op; 6], 512, true, (5, 0x20, 0));
    }
}

#[test]
fn capacities() {
    let mut h = host();
    let r = h.read(&cdb10(0x25, 0, 0), 8);
    assert_eq!(r.data, [0, 0, 0, 63, 0, 0, 2, 0]);
    let mut c = [0; 16];
    c[0] = 0x9e;
    c[1] = 0x10;
    c[13] = 32;
    let r = h.read(&c, 32);
    check(&r, 0, 0, false, false);
    assert_eq!(r.data[..12], [0, 0, 0, 0, 0, 0, 0, 63, 0, 0, 2, 0]);
    let r = h.read(&cdb10(0x23, 0, 252), 252);
    assert_eq!(r.data, [0, 0, 0, 8, 0, 0, 0, 64, 2, 0, 2, 0]);
    c[1] = 0x11;
    h.fails(&c, 32, true, (5, 0x24, 0));
}

#[test]
fn mode_sense_tells_write_protect_and_the_cache() {
    let mut h = host();
    let six = |page, control: u8| [0x1a, 0, control << 6 | page, 0, 192, 0];
    let r = h.read(&six(0x3f, 0), 192);
    check(&r, 0, 168, false, false);
    assert_eq!(r.data[..7], [23, 0, 0, 0, 8, 18, 4]);
    let r = h.read(&six(8, 1), 192);
    assert_eq!(r.data[4..7], [8, 18, 0], "nothing can be changed");
    assert_eq!(h.read(&six(0, 0), 192).data, [3, 0, 0, 0]);
    let ten = [0x5a, 0, 8, 0, 0, 0, 0, 0, 192, 0];
    let r = h.read(&ten, 192);
    assert_eq!(r.data[..11], [0, 26, 0, 0, 0, 0, 0, 0, 8, 18, 4]);
    h.disk().read_only = true;
    assert_eq!(
        h.read(&six(8, 0), 192).data[..7],
        [23, 0, 0x80, 0, 8, 18, 0]
    );
    assert_eq!(h.read(&ten, 192).data[3], 0x80);
    h.fails(&six(0x1c, 0), 192, true, (5, 0x24, 0));
    h.fails(&six(8, 3), 192, true, (5, 0x39, 0));
    h.fails(&[0x1a, 0, 8, 1, 192, 0], 192, true, (5, 0x24, 0));
}

#[test]
fn read_and_write_10_12_16() {
    let mut h = host();
    for (k, op) in [(0, (0x28, 0x2a)), (1, (0xa8, 0xaa)), (2, (0x88, 0x8a))] {
        let cdb = |op, lba: u32, count: u32| match k {
            0 => cdb10(op, lba, count as u16).to_vec(),
            1 => cdb12(op, lba, count).to_vec(),
            _ => cdb16(op, lba.into(), count).to_vec(),
        };
        let data = vec![0x40 + k as u8; 1536];
        check(
            &h.run(&cdb(op.1, 61, 3), 1536, false, &data),
            0,
            0,
            false,
            false,
        );
        let r = h.read(&cdb(op.0, 61, 3), 1536);
        check(&r, 0, 0, false, false);
        assert_eq!(r.data, data);
        // Nothing to move, also just past the end.
        check(&h.none(&cdb(op.0, 64, 0)), 0, 0, false, false);
        check(&h.none(&cdb(op.1, 0, 0)), 0, 0, false, false);
        h.fails(&cdb(op.0, 62, 3), 1536, true, (5, 0x21, 0));
        h.fails(&cdb(op.1, 64, 1), 512, false, (5, 0x21, 0));
        h.fails(&cdb(op.0, 65, 0), 0, false, (5, 0x21, 0));
        let mut protect = cdb(op.0, 0, 1);
        protect[1] = 0x20;
        h.fails(&protect, 512, true, (5, 0x24, 0));
    }
    h.fails(&cdb16(0x88, u64::MAX, 2), 1024, true, (5, 0x21, 0));
    h.fails(&cdb16(0x8a, 0, u32::MAX), 1024, false, (5, 0x21, 0));
}

#[test]
fn write_protect_from_the_disk_or_the_config() {
    for from_config in [false, true] {
        let mut h = host();
        if from_config {
            h.bot = Bot::new(Config {
                read_only: true,
                ..Config::default()
            });
        } else {
            h.disk().read_only = true;
        }
        h.fails(&cdb10(WRITE, 0, 1), 512, false, (7, 0x27, 0));
        assert_eq!(h.disk().writes, 0);
        assert_eq!(h.read(&cdb10(READ, 0, 1), 512).status, 0);
    }
}

#[test]
fn verify_and_synchronize() {
    let mut h = host();
    check(&h.none(&cdb10(0x2f, 0, 64)), 0, 0, false, false);
    check(&h.none(&cdb16(0x8f, 63, 1)), 0, 0, false, false);
    h.fails(&cdb10(0x2f, 63, 2), 0, false, (5, 0x21, 0));
    let mut compare = cdb10(0x2f, 0, 1);
    compare[1] = 2;
    h.fails(&compare, 512, false, (5, 0x24, 0));
    assert_eq!(h.disk().flushes, 0);
    assert_eq!(h.bot.events(), Events::default());

    check(&h.none(&cdb10(0x35, 0, 0)), 0, 0, false, false);
    check(&h.none(&cdb16(0x91, 0, 64)), 0, 0, false, false);
    assert_eq!(h.disk().flushes, 2);
    assert!(h.bot.events().synchronised);
    assert!(!h.bot.events().synchronised, "events are cleared");
    h.fails(&cdb10(0x35, 65, 0), 0, false, (5, 0x21, 0));
    h.disk().bad_flush = true;
    h.fails(&cdb10(0x35, 0, 0), 0, false, (3, 0x0c, 0));
}

#[test]
fn force_unit_access_flushes() {
    let mut h = host();
    let mut c = cdb10(WRITE, 0, 1);
    c[1] = 8;
    assert_eq!(h.run(&c, 512, false, &[1; 512]).status, 0);
    assert_eq!(h.disk().flushes, 1);
}

#[test]
fn eject_load_and_prevent() {
    let mut h = host();
    // Stop and start leave the medium where it is.
    assert_eq!(h.none(&[0x1b, 0, 0, 0, 0, 0]).status, 0);
    assert_eq!(h.none(&[0x1b, 0, 0, 0, 1, 0]).status, 0);
    assert_eq!(h.none(&[0x1b, 0, 0, 0, 3, 0]).status, 0);
    assert_eq!(h.none(&[0x1b, 0, 0, 0, 0x12, 0]).status, 0);
    assert!(!h.bot.events().ejected);
    // Locked in.
    assert_eq!(h.none(&[0x1e, 0, 0, 0, 1, 0]).status, 0);
    h.fails(&EJECT, 0, false, (5, 0x53, 2));
    assert_eq!(h.none(&[0x1e, 0, 0, 0, 0, 0]).status, 0);
    assert_eq!(h.none(&EJECT).status, 0);
    assert!(h.bot.events().ejected);
    assert!(h.disk().flushes > 0);
    let gone = (2, 0x3a, 0);
    h.fails(&TUR, 0, false, gone);
    h.fails(&cdb10(READ, 0, 1), 512, true, gone);
    h.fails(&cdb10(WRITE, 0, 1), 512, false, gone);
    h.fails(&cdb10(0x25, 0, 0), 8, true, gone);
    h.fails(&cdb10(0x23, 0, 252), 252, true, gone);
    h.fails(&cdb10(0x2f, 0, 1), 0, false, gone);
    h.fails(&cdb10(0x35, 0, 0), 0, false, gone);
    h.fails(&[0x1b, 0, 0, 0, 3, 0], 0, false, gone);
    // Ejecting twice is harmless and is not a second event.
    assert_eq!(h.none(&EJECT).status, 0);
    assert!(!h.bot.events().ejected);
    // A bus reset does not bring it back.
    h.bot.bus_reset();
    h.fails(&TUR, 0, false, gone);
    h.bot.medium_changed();
    h.fails(&TUR, 0, false, (6, 0x28, 0));
    assert_eq!(h.none(&TUR).status, 0);
}

#[test]
fn a_changed_medium_is_reported_once() {
    let mut h = host();
    h.bot.medium_changed();
    // These three work through it.
    assert_eq!(h.read(&[0x12, 0, 0, 0, 36, 0], 36).status, 0);
    let mut luns = [0; 12];
    luns[0] = 0xa0;
    luns[9] = 16;
    let r = h.read(&luns, 16);
    assert_eq!(r.data, [0, 0, 0, 8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    h.fails(&cdb10(READ, 0, 1), 512, true, (6, 0x28, 0));
    assert_eq!(h.none(&TUR).status, 0);
    // REQUEST SENSE reports it itself, and then it is gone.
    h.bot.medium_changed();
    assert_eq!(h.sense(), (6, 0x28, 0));
    assert_eq!(h.sense(), (0, 0, 0));
    assert_eq!(h.none(&TUR).status, 0);
    luns[2] = 3;
    h.fails(&luns, 16, true, (5, 0x24, 0));
    h.fails(&[3, 1, 0, 0, 18, 0], 18, true, (5, 0x24, 0));
}

#[test]
fn no_disk_and_unusable_disks() {
    for disk in [None, Some(Dev::new(0, 512)), Some(Dev::new(4, 768))] {
        let mut h = Host::new(disk, 4096);
        h.fails(&TUR, 0, false, (2, 0x3a, 0));
        h.fails(&cdb10(0x25, 0, 0), 8, true, (2, 0x3a, 0));
    }
}

#[test]
fn a_read_error_ends_the_data_and_says_how_far_it_got() {
    let mut h = host();
    h.disk().bad_read = Some(9);
    let r = h.read(&cdb10(READ, 0, 32), 16384);
    check(&r, 1, 16384 - 4096, true, false);
    assert_eq!(h.sense(), (3, 0x11, 0));
    let r = h.read(&cdb10(READ, 9, 1), 512);
    check(&r, 1, 512, true, false);
}

#[test]
fn a_write_error_halts_the_rest() {
    let mut h = host();
    h.disk().bad_write = Some(9);
    let r = h.run(&cdb10(WRITE, 0, 32), 16384, false, &[7; 16384]);
    check(&r, 1, 16384 - 4096, false, true);
    assert_eq!(h.sense(), (3, 0x0c, 0));
    assert!(h.bot.events().written);
    // On the last piece there is nothing left to halt.
    let r = h.run(&cdb10(WRITE, 9, 1), 512, false, &[7; 512]);
    check(&r, 1, 512, false, false);
}

#[test]
fn a_short_or_empty_packet_ends_a_write() {
    let mut h = host();
    let before = h.disk().data.clone();
    for (sent, kept) in [(0, 0), (100, 0), (700, 512)] {
        let data = vec![0xee; sent];
        h.start(&cdb10(WRITE, 0, 4), 2048, false);
        assert_eq!(h.next(), Action::Receive { len: 2048 });
        h.give(&data);
        let r = h.finish(2048, &[]);
        check(&r, 1, 2048 - kept, false, false);
        assert_eq!(h.sense(), (0x0b, 0x4b, 0));
        assert_eq!(h.disk().data[kept as usize..], before[kept as usize..]);
    }
}

#[test]
fn medium_changes_under_a_command() {
    let mut h = host();
    h.start(&cdb10(READ, 0, 32), 16384, true);
    assert_eq!(h.next(), Action::Send { len: 4096 });
    h.bot.sent();
    h.bot.medium_changed();
    let r = h.finish(16384, &[]);
    assert_eq!((r.status, r.data.len()), (1, 0));
    assert_eq!(r.residue, 16384 - 4096);

    h.sense();
    h.start(&cdb10(WRITE, 0, 32), 16384, false);
    h.bot.medium_changed();
    let r = h.finish(16384, &[1; 16384]);
    assert_eq!((r.status, r.residue), (1, 16384));
    assert_eq!(h.disk().writes, 0);
}

#[test]
fn the_disk_is_taken_away_under_a_command() {
    let mut h = host();
    h.start(&cdb10(READ, 0, 32), 16384, true);
    h.disk = None;
    let r = h.finish(16384, &[]);
    check(&r, 1, 16384, true, false);
    assert_eq!(h.sense(), (2, 0x3a, 0));
}

#[test]
fn every_buffer_size_and_block_size_reads_each_block_once() {
    for block in [512, 4096] {
        for buffer in [512, 513, 1024, 1536, 4096, 6000, 12288, 65536] {
            let mut h = Host::new(Some(Dev::new(40, block)), buffer);
            let length = 33 * block;
            let r = h.read(&cdb10(READ, 3, 33), length);
            check(&r, 0, 0, false, false);
            let at = 3 * block as usize;
            assert_eq!(r.data, h.disk().data[at..at + length as usize]);
            assert!(h.disk().reads[3..36].iter().all(|&n| n == 1), "{buffer}");
            assert_eq!(h.disk().reads.iter().sum::<u32>(), 33);

            let data: Vec<u8> = (0..length).map(|i| (i % 241) as u8).collect();
            check(
                &h.run(&cdb10(WRITE, 7, 33), length, false, &data),
                0,
                0,
                false,
                false,
            );
            let at = 7 * block as usize;
            assert_eq!(h.disk().data[at..at + length as usize], data);
        }
    }
}

#[test]
fn max_transfer_limits_what_is_asked() {
    let mut h = Host::new(Some(Dev::new(64, 512)), 65536);
    h.bot = Bot::new(Config {
        max_transfer: 8192,
        ..Config::default()
    });
    h.start(&cdb10(READ, 0, 64), 32768, true);
    assert_eq!(h.next(), Action::Send { len: 8192 });
    let calls = h.disk().read_calls;
    assert_eq!(h.next(), Action::Send { len: 8192 });
    assert_eq!(h.disk().read_calls, calls, "staged data is not read again");
    assert_eq!(h.finish(32768, &[]).status, 0);
}

#[test]
fn a_buffer_under_a_packet_waits() {
    let mut h = Host::new(None, 511);
    assert_eq!(h.next(), Action::Wait);
}

/// Over 2 TiB; a block says its own number.
struct Huge(Vec<u64>);

impl Huge {
    const BLOCKS: u64 = 5 << 32;
}

impl BlockDevice for Huge {
    fn info(&self) -> BlockInfo {
        BlockInfo {
            block_size: 512,
            block_count: Self::BLOCKS,
            read_only: false,
        }
    }
    fn read_blocks(&mut self, lba: Lba, buf: &mut [u8]) -> Result<(), BlockError> {
        block_device::check_request(&self.info(), lba, buf.len())?;
        for (i, block) in buf.chunks_mut(512).enumerate() {
            for word in block.chunks_mut(8) {
                word.copy_from_slice(&(lba + i as u64).to_le_bytes());
            }
        }
        Ok(())
    }
    fn write_blocks(&mut self, lba: Lba, buf: &[u8]) -> Result<(), BlockError> {
        block_device::check_request(&self.info(), lba, buf.len())?;
        self.0.push(lba);
        Ok(())
    }
}

#[test]
fn a_disk_over_two_tebibytes() {
    let mut disk = Huge(Vec::new());
    let mut h = Host::new(None, 1024);
    // Runs one command on the huge disk and returns the data.
    let mut run = |cdb: &[u8], length: u32, input: bool| {
        let mut data = Vec::new();
        assert_eq!(
            h.bot.next(Some(&mut disk), &mut h.buf),
            Action::Receive { len: 512 }
        );
        let w = h.cbw(cdb, length, input);
        h.bot.received(Some(&mut disk), &w);
        loop {
            match h.bot.next(Some(&mut disk), &mut h.buf) {
                Action::Send { len } => {
                    let piece = h.buf[..len].to_vec();
                    h.bot.sent();
                    if h.bot.between_commands() {
                        assert_eq!(piece[12], 0, "{cdb:02x?}");
                        return (data, disk.0.clone());
                    }
                    data.extend(piece);
                }
                Action::Receive { len } => h.bot.received(Some(&mut disk), &vec![1; len]),
                other => panic!("{other:?}"),
            }
        }
    };
    let (data, _) = run(&cdb10(0x25, 0, 0), 8, true);
    assert_eq!(data, [255, 255, 255, 255, 0, 0, 2, 0]);
    let mut c = [0; 16];
    c[0] = 0x9e;
    c[1] = 0x10;
    c[13] = 32;
    let (data, _) = run(&c, 32, true);
    assert_eq!(data[..8], (Huge::BLOCKS - 1).to_be_bytes());
    let lba = Huge::BLOCKS - 9;
    // More than 4 GiB into the disk, and across a buffer boundary.
    let (data, _) = run(&cdb16(0x88, lba, 9), 9 * 512, true);
    for (i, block) in data.chunks(512).enumerate() {
        assert_eq!(block[..8], (lba + i as u64).to_le_bytes());
    }
    let (_, writes) = run(&cdb16(0x8a, lba, 2), 1024, false);
    assert_eq!(writes, [lba]);
}
