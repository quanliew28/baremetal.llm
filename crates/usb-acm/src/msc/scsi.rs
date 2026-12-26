//! The SCSI commands (SPC and SBC) of one removable disk.

use super::{Config, Events};
use block_device::{BlockDevice, BlockError, BlockInfo};

/// Longest reply that is not disk data.
pub(super) const REPLY: usize = 64;
pub(super) const MAX_BLOCK: usize = 4096;

/// Sense key, additional sense code and qualifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Sense(u8, u8, u8);

const NO_SENSE: Sense = Sense(0, 0, 0);
const NO_MEDIUM: Sense = Sense(2, 0x3a, 0);
const READ_FAILED: Sense = Sense(3, 0x11, 0);
const WRITE_FAILED: Sense = Sense(3, 0x0c, 0);
const INVALID_OPCODE: Sense = Sense(5, 0x20, 0);
pub(super) const INVALID_FIELD: Sense = Sense(5, 0x24, 0);
const OUT_OF_RANGE: Sense = Sense(5, 0x21, 0);
const NO_SAVED_PAGES: Sense = Sense(5, 0x39, 0);
const REMOVAL_PREVENTED: Sense = Sense(5, 0x53, 2);
pub(super) const CHANGED: Sense = Sense(6, 0x28, 0);
const PROTECTED: Sense = Sense(7, 0x27, 0);
/// The computer sent less than the command needs.
pub(super) const DATA_PHASE: Sense = Sense(0x0b, 0x4b, 0);

pub(super) fn read_error(e: BlockError) -> Sense {
    match e {
        BlockError::OutOfRange => OUT_OF_RANGE,
        BlockError::NotReady => NO_MEDIUM,
        _ => READ_FAILED,
    }
}

pub(super) fn write_error(e: BlockError) -> Sense {
    match e {
        BlockError::OutOfRange => OUT_OF_RANGE,
        BlockError::NotReady => NO_MEDIUM,
        BlockError::ReadOnly => PROTECTED,
        _ => WRITE_FAILED,
    }
}

/// The data stage a command wants.
#[derive(Clone, Copy, Debug)]
pub(super) enum Plan {
    None,
    Reply(usize),
    Read {
        lba: u64,
        bytes: u64,
        block: usize,
    },
    Write {
        lba: u64,
        bytes: u64,
        block: usize,
        fua: bool,
    },
}

#[derive(Debug)]
pub(super) struct Lun {
    pub(super) config: Config,
    pub(super) events: Events,
    /// Of the last failed command, for REQUEST SENSE.
    sense: Sense,
    /// A medium change not yet reported.
    attention: bool,
    ejected: bool,
    prevented: bool,
}

fn be16(b: &[u8]) -> u16 {
    u16::from_be_bytes([b[0], b[1]])
}

fn be32(b: &[u8]) -> u32 {
    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

fn be64(b: &[u8]) -> u64 {
    u64::from(be32(b)) << 32 | u64::from(be32(&b[4..]))
}

/// Space-padded printable ASCII, as INQUIRY wants it.
fn ascii(to: &mut [u8], from: &[u8]) {
    to.fill(b' ');
    for (to, &c) in to.iter_mut().zip(from) {
        *to = if (0x20..0x7f).contains(&c) { c } else { b'?' };
    }
}

fn in_range(info: BlockInfo, lba: u64, count: u32) -> Result<(), Sense> {
    match lba.checked_add(count.into()) {
        Some(end) if end <= info.block_count => Ok(()),
        _ => Err(OUT_OF_RANGE),
    }
}

impl Lun {
    pub(super) fn new(config: Config) -> Self {
        Self {
            config,
            events: Events::default(),
            sense: NO_SENSE,
            attention: false,
            ejected: false,
            prevented: false,
        }
    }

    pub(super) fn fail(&mut self, sense: Sense) {
        self.sense = sense;
    }

    /// An eject outlives a bus reset; a removal lock does not.
    pub(super) fn bus_reset(&mut self) {
        self.sense = NO_SENSE;
        self.prevented = false;
    }

    pub(super) fn medium_changed(&mut self) {
        self.sense = NO_SENSE;
        self.attention = true;
        self.ejected = false;
        self.prevented = false;
    }

    /// The disk, if the computer may use it.
    pub(super) fn medium<'a>(
        &self,
        disk: Option<&'a mut dyn BlockDevice>,
    ) -> Result<&'a mut dyn BlockDevice, Sense> {
        let disk = match disk {
            Some(disk) if !self.ejected => disk,
            _ => return Err(NO_MEDIUM),
        };
        let info = disk.info();
        if info.block_count == 0 || !matches!(info.block_size, 512 | 1024 | 2048 | 4096) {
            return Err(NO_MEDIUM);
        }
        Ok(disk)
    }

    fn read_only(&self, info: Option<BlockInfo>) -> bool {
        self.config.read_only || info.is_some_and(|i| i.read_only)
    }

    /// Run one command of 1 to 16 bytes. An error is its CHECK CONDITION.
    pub(super) fn execute(
        &mut self,
        disk: Option<&mut dyn BlockDevice>,
        cdb: &[u8],
        reply: &mut [u8; REPLY],
    ) -> Result<Plan, Sense> {
        let mut c = [0; 16];
        let given = cdb.len().min(16);
        c[..given].copy_from_slice(&cdb[..given]);
        let op = c[0];
        reply.fill(0);
        // INQUIRY, REPORT LUNS and REQUEST SENSE work through a unit attention.
        if !matches!(op, 0x03 | 0x12 | 0xa0) {
            self.sense = NO_SENSE;
            if self.attention {
                self.attention = false;
                return Err(CHANGED);
            }
        }
        let size = match op {
            0x00 | 0x03 | 0x12 | 0x1a | 0x1b | 0x1e => 6,
            0x23 | 0x25 | 0x28 | 0x2a | 0x2f | 0x35 | 0x5a => 10,
            0xa0 | 0xa8 | 0xaa => 12,
            0x88 | 0x8a | 0x8f | 0x91 | 0x9e => 16,
            _ => return Err(INVALID_OPCODE),
        };
        let check = |ok: bool| if ok { Ok(()) } else { Err(INVALID_FIELD) };
        check(given >= size)?;
        let reply_of = |len: usize, allocation: usize| Ok(Plan::Reply(len.min(allocation)));
        match op {
            // TEST UNIT READY
            0x00 => {
                self.medium(disk)?;
                Ok(Plan::None)
            }
            // REQUEST SENSE, fixed format only
            0x03 => {
                check(c[1] & 1 == 0)?;
                let mut sense = core::mem::replace(&mut self.sense, NO_SENSE);
                if sense == NO_SENSE && self.attention {
                    self.attention = false;
                    sense = CHANGED;
                }
                reply[0] = 0x70;
                reply[2] = sense.0;
                reply[7] = 10;
                reply[12] = sense.1;
                reply[13] = sense.2;
                reply_of(18, c[4].into())
            }
            // INQUIRY
            0x12 => {
                let len = self.inquiry(c[1], c[2], reply)?;
                reply_of(len, be16(&c[3..]).into())
            }
            // MODE SENSE (6): no block descriptor.
            0x1a => {
                let (len, protected) = self.mode_sense(disk, &c, 4, reply)?;
                reply[0] = (len - 1) as u8;
                reply[2] = protected;
                reply_of(len, c[4].into())
            }
            // MODE SENSE (10)
            0x5a => {
                let (len, protected) = self.mode_sense(disk, &c, 8, reply)?;
                reply[..2].copy_from_slice(&((len - 2) as u16).to_be_bytes());
                reply[3] = protected;
                reply_of(len, be16(&c[7..]).into())
            }
            // START STOP UNIT
            0x1b => self.start_stop(disk, c[4]),
            // PREVENT ALLOW MEDIUM REMOVAL
            0x1e => {
                self.prevented = c[4] & 1 != 0;
                Ok(Plan::None)
            }
            // READ FORMAT CAPACITIES: one descriptor, formatted medium.
            0x23 => {
                let info = self.medium(disk)?.info();
                let blocks = u32::try_from(info.block_count).unwrap_or(u32::MAX);
                reply[3] = 8;
                reply[4..8].copy_from_slice(&blocks.to_be_bytes());
                reply[8..12].copy_from_slice(&info.block_size.to_be_bytes());
                reply[8] = 2;
                reply_of(12, be16(&c[7..]).into())
            }
            // READ CAPACITY (10): all ones sends the computer to the (16).
            0x25 => {
                let info = self.medium(disk)?.info();
                let last = u32::try_from(info.block_count - 1).unwrap_or(u32::MAX);
                reply[..4].copy_from_slice(&last.to_be_bytes());
                reply[4..8].copy_from_slice(&info.block_size.to_be_bytes());
                Ok(Plan::Reply(8))
            }
            // SERVICE ACTION IN (16): only READ CAPACITY (16).
            0x9e => {
                check(c[1] & 0x1f == 0x10)?;
                let info = self.medium(disk)?.info();
                reply[..8].copy_from_slice(&(info.block_count - 1).to_be_bytes());
                reply[8..12].copy_from_slice(&info.block_size.to_be_bytes());
                reply_of(32, be32(&c[10..]) as usize)
            }
            // READ and WRITE (10), (12) and (16)
            0x28 => self.transfer(disk, &c, be32(&c[2..]).into(), be16(&c[7..]).into(), false),
            0x2a => self.transfer(disk, &c, be32(&c[2..]).into(), be16(&c[7..]).into(), true),
            0xa8 => self.transfer(disk, &c, be32(&c[2..]).into(), be32(&c[6..]), false),
            0xaa => self.transfer(disk, &c, be32(&c[2..]).into(), be32(&c[6..]), true),
            0x88 => self.transfer(disk, &c, be64(&c[2..]), be32(&c[10..]), false),
            0x8a => self.transfer(disk, &c, be64(&c[2..]), be32(&c[10..]), true),
            // VERIFY without data: the range is all there is to check. With
            // BYTCHK the computer would send data to compare: refused.
            0x2f | 0x8f => {
                check(c[1] & 0xe6 == 0)?;
                let (lba, count) = if op == 0x2f {
                    (be32(&c[2..]).into(), be16(&c[7..]).into())
                } else {
                    (be64(&c[2..]), be32(&c[10..]))
                };
                in_range(self.medium(disk)?.info(), lba, count)?;
                Ok(Plan::None)
            }
            // SYNCHRONIZE CACHE: the whole disk, whatever range is named.
            0x35 | 0x91 => {
                let (lba, count) = if op == 0x35 {
                    (be32(&c[2..]).into(), be16(&c[7..]).into())
                } else {
                    (be64(&c[2..]), be32(&c[10..]))
                };
                let disk = self.medium(disk)?;
                in_range(disk.info(), lba, count)?;
                self.flush(disk)?;
                Ok(Plan::None)
            }
            // REPORT LUNS: LUN 0 alone.
            0xa0 => {
                check(c[2] <= 2)?;
                reply[3] = 8;
                reply_of(16, be32(&c[6..]) as usize)
            }
            _ => Err(INVALID_OPCODE),
        }
    }

    fn inquiry(&self, flags: u8, page: u8, reply: &mut [u8; REPLY]) -> Result<usize, Sense> {
        let config = &self.config;
        if flags & 2 != 0 {
            return Err(INVALID_FIELD);
        }
        if flags & 1 == 0 {
            if page != 0 {
                return Err(INVALID_FIELD);
            }
            // Direct access, removable, SPC-2.
            reply[..5].copy_from_slice(&[0, 0x80, 4, 2, 31]);
            ascii(&mut reply[8..16], &config.vendor);
            ascii(&mut reply[16..32], &config.product);
            ascii(&mut reply[32..36], &config.revision);
            return Ok(36);
        }
        let serial = config.serial.len().min(32);
        let len = match page {
            // The list of pages.
            0x00 => {
                reply[4..7].copy_from_slice(&[0x00, 0x80, 0x83]);
                3
            }
            // Unit serial number.
            0x80 => {
                ascii(&mut reply[4..4 + serial], config.serial.as_bytes());
                serial
            }
            // Identification: one T10 name, vendor then serial number.
            0x83 => {
                let id = 8 + serial;
                reply[4..8].copy_from_slice(&[2, 1, 0, id as u8]);
                ascii(&mut reply[8..16], &config.vendor);
                ascii(&mut reply[16..16 + serial], config.serial.as_bytes());
                4 + id
            }
            _ => return Err(INVALID_FIELD),
        };
        reply[1] = page;
        reply[3] = len as u8;
        Ok(4 + len)
    }

    /// Fill the pages after a header of `head` bytes. Returns the length and
    /// the header's device-specific byte (write protect).
    fn mode_sense(
        &self,
        disk: Option<&mut dyn BlockDevice>,
        c: &[u8; 16],
        head: usize,
        reply: &mut [u8; REPLY],
    ) -> Result<(usize, u8), Sense> {
        let (control, page, subpage) = (c[2] >> 6, c[2] & 0x3f, c[3]);
        if control == 3 {
            return Err(NO_SAVED_PAGES);
        }
        let all = page == 0x3f && (subpage == 0 || subpage == 0xff);
        if !(all || matches!(page, 0 | 0x08) && subpage == 0) {
            return Err(INVALID_FIELD);
        }
        let read_only = self.read_only(disk.map(|d| d.info()));
        let protected = if read_only { 0x80 } else { 0 };
        if page == 0 {
            return Ok((head, protected));
        }
        // The caching page. A completed write is only promised to last after a
        // flush, which is what "write cache enabled" tells the computer. None
        // of it can be changed, so the mask (control 1) is all zeros.
        reply[head] = 0x08;
        reply[head + 1] = 0x12;
        if control != 1 && !read_only {
            reply[head + 2] = 0x04;
        }
        Ok((head + 20, protected))
    }

    fn flush(&mut self, disk: &mut dyn BlockDevice) -> Result<(), Sense> {
        disk.flush().map_err(write_error)?;
        self.events.synchronised = true;
        Ok(())
    }

    fn start_stop(&mut self, disk: Option<&mut dyn BlockDevice>, byte: u8) -> Result<Plan, Sense> {
        // A power condition change: there is nothing to power down.
        if byte & 0xf0 != 0 {
            return Ok(Plan::None);
        }
        let (start, load_eject) = (byte & 1 != 0, byte & 2 != 0);
        if start {
            // Loading cannot bring an ejected disk back: that is for
            // `medium_changed`.
            if load_eject {
                self.medium(disk)?;
            }
            return Ok(Plan::None);
        }
        if load_eject && self.prevented {
            return Err(REMOVAL_PREVENTED);
        }
        // Stopping or ejecting: what was written must be down first.
        if let Ok(disk) = self.medium(disk) {
            self.flush(disk)?;
            if load_eject {
                self.ejected = true;
                self.events.ejected = true;
            }
        }
        Ok(Plan::None)
    }

    /// READ and WRITE of every length.
    fn transfer(
        &mut self,
        disk: Option<&mut dyn BlockDevice>,
        c: &[u8; 16],
        lba: u64,
        count: u32,
        write: bool,
    ) -> Result<Plan, Sense> {
        // No protection information on this disk.
        if c[1] & 0xe0 != 0 {
            return Err(INVALID_FIELD);
        }
        let info = self.medium(disk)?.info();
        if write && self.read_only(Some(info)) {
            return Err(PROTECTED);
        }
        in_range(info, lba, count)?;
        let block = info.block_size as usize;
        let bytes = u64::from(count) * u64::from(info.block_size);
        Ok(if write {
            Plan::Write {
                lba,
                bytes,
                block,
                fua: c[1] & 8 != 0,
            }
        } else {
            Plan::Read { lba, bytes, block }
        })
    }
}
