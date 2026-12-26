//! Bulk-Only Transport 1.0: command wrapper, data stage, status wrapper, the
//! thirteen cases of section 6.7 and reset recovery. Section numbers below are
//! that specification's.

use super::scsi::{self, Lun, Plan, Sense};
use super::Action;
use block_device::BlockDevice;

/// Every bulk OUT request is a multiple of this, the high-speed packet size
/// (and a multiple of the full-speed one).
const PACKET: usize = 512;
const CBW_LEN: usize = 31;
const CSW_LEN: usize = 13;
const PASSED: u8 = 0;
const FAILED: u8 = 1;
const PHASE_ERROR: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    Command,
    DataIn,
    DataOut,
    /// Halt an endpoint, then give the status once the computer clears it.
    StallIn,
    StallOut,
    Status,
    /// Bad command wrapper: both endpoints stay halted until a reset (6.6.1).
    Broken,
}

#[derive(Clone, Copy, Debug)]
enum Data {
    Reply,
    Disk { lba: u64, block: usize, fua: bool },
}

#[derive(Debug)]
pub(super) struct Wire {
    state: State,
    tag: [u8; 4],
    status: u8,
    /// Bytes the computer expects (H).
    host: u32,
    /// Bytes the data stage will carry, never more than `host`.
    len: u32,
    /// Bytes carried over the bus so far.
    moved: u32,
    /// Bytes processed: what the residue is counted from.
    done: u32,
    data: Data,
    /// Size of the OUT transfer last asked for.
    asked: usize,
    /// Size of the IN transfer whose bytes are already in the buffer.
    staged: Option<usize>,
    /// The medium was swapped under a running command.
    stale: bool,
    reply: [u8; scsi::REPLY],
    /// One block, for buffers smaller than a block and for split writes.
    block: [u8; scsi::MAX_BLOCK],
    cached: Option<u64>,
}

impl Wire {
    pub(super) fn new() -> Self {
        Self {
            state: State::Command,
            tag: [0; 4],
            status: PASSED,
            host: 0,
            len: 0,
            moved: 0,
            done: 0,
            data: Data::Reply,
            asked: 0,
            staged: None,
            stale: false,
            reply: [0; scsi::REPLY],
            block: [0; scsi::MAX_BLOCK],
            cached: None,
        }
    }

    pub(super) fn reset(&mut self) {
        self.state = State::Command;
        self.asked = 0;
        self.staged = None;
        self.stale = false;
        self.cached = None;
    }

    pub(super) fn medium_changed(&mut self) {
        self.cached = None;
        if matches!(self.data, Data::Disk { .. })
            && matches!(self.state, State::DataIn | State::DataOut)
        {
            self.stale = true;
        }
    }

    pub(super) fn between_commands(&self) -> bool {
        matches!(self.state, State::Command | State::Broken)
    }

    pub(super) fn next(
        &mut self,
        lun: &mut Lun,
        disk: Option<&mut dyn BlockDevice>,
        buf: &mut [u8],
    ) -> Action {
        let room = buf.len().min(lun.config.max_transfer.max(PACKET)) / PACKET * PACKET;
        if room == 0 {
            return Action::Wait;
        }
        if self.state == State::DataIn {
            match self.staged {
                Some(len) if len <= buf.len() => return Action::Send { len },
                _ => match self.fill(lun, disk, &mut buf[..room]) {
                    Ok(len) => {
                        self.staged = Some(len);
                        return Action::Send { len };
                    }
                    // Data is still owed, so the halt is what tells the computer.
                    Err(sense) => {
                        lun.fail(sense);
                        self.status = FAILED;
                        self.state = State::StallIn;
                    }
                },
            }
        }
        match self.state {
            State::Command => {
                self.asked = PACKET;
                Action::Receive { len: PACKET }
            }
            State::DataOut => {
                let left = (self.len - self.moved) as usize;
                self.asked = left.div_ceil(PACKET).saturating_mul(PACKET).min(room);
                Action::Receive { len: self.asked }
            }
            State::StallIn => Action::Stall {
                input: true,
                output: false,
            },
            State::StallOut => Action::Stall {
                input: false,
                output: true,
            },
            State::Status => {
                buf[..4].copy_from_slice(b"USBS");
                buf[4..8].copy_from_slice(&self.tag);
                buf[8..12].copy_from_slice(&(self.host - self.done).to_le_bytes());
                buf[12] = self.status;
                self.staged = Some(CSW_LEN);
                Action::Send { len: CSW_LEN }
            }
            State::Broken => Action::Stall {
                input: true,
                output: true,
            },
            State::DataIn => Action::Wait,
        }
    }

    /// Put the next piece of the data stage into `out`, a multiple of 512
    /// bytes long. Every piece but the last is a multiple of 512 too.
    fn fill(
        &mut self,
        lun: &Lun,
        disk: Option<&mut dyn BlockDevice>,
        out: &mut [u8],
    ) -> Result<usize, Sense> {
        let at = self.moved as usize;
        let left = (self.len - self.moved) as usize;
        let Data::Disk { lba, block, .. } = self.data else {
            let n = left.min(out.len());
            let from = self.reply.get(at..at + n).ok_or(scsi::INVALID_FIELD)?;
            out[..n].copy_from_slice(from);
            return Ok(n);
        };
        if self.stale {
            return Err(scsi::CHANGED);
        }
        let disk = lun.medium(disk)?;
        let here = lba + (at / block) as u64;
        let offset = at % block;
        if offset == 0 && left >= block && out.len() >= block {
            let n = left.min(out.len()) / block * block;
            disk.read_blocks(here, &mut out[..n])
                .map_err(scsi::read_error)?;
            return Ok(n);
        }
        if self.cached != Some(here) {
            self.cached = None;
            disk.read_blocks(here, &mut self.block[..block])
                .map_err(scsi::read_error)?;
            self.cached = Some(here);
        }
        let n = left.min(out.len()).min(block - offset);
        out[..n].copy_from_slice(&self.block[offset..offset + n]);
        Ok(n)
    }

    pub(super) fn sent(&mut self) {
        let Some(n) = self.staged.take() else {
            return;
        };
        match self.state {
            State::DataIn => {
                self.moved = self.moved.saturating_add(n as u32).min(self.len);
                self.done = self.moved;
                if self.moved < self.len {
                    return;
                }
                // A short packet ends the computer's transfer by itself. When
                // the data ends on a packet boundary only a halt can (6.7.2).
                // 64 is the full-speed packet; a needless halt is harmless.
                self.state = if self.done < self.host && self.done.is_multiple_of(64) {
                    State::StallIn
                } else {
                    State::Status
                };
            }
            State::Status => self.state = State::Command,
            _ => {}
        }
    }

    pub(super) fn halt_cleared(&mut self, input: bool) {
        match (self.state, input) {
            (State::StallIn, true) | (State::StallOut, false) => self.state = State::Status,
            // The computer halted or gave up on an IN transfer: send it again.
            (State::DataIn | State::Status, true) => self.staged = None,
            _ => {}
        }
    }

    pub(super) fn received(
        &mut self,
        lun: &mut Lun,
        disk: Option<&mut dyn BlockDevice>,
        data: &[u8],
    ) {
        // Nothing was asked for, or a reset took the request back.
        let asked = core::mem::take(&mut self.asked);
        if asked == 0 {
            return;
        }
        match self.state {
            State::Command => self.command(lun, disk, data),
            State::DataOut => self.data_out(lun, disk, data, asked),
            _ => {}
        }
    }

    fn command(&mut self, lun: &mut Lun, disk: Option<&mut dyn BlockDevice>, cbw: &[u8]) {
        // Valid (6.2.1) and meaningful (6.2.2): one LUN, no reserved bits.
        if cbw.len() != CBW_LEN
            || &cbw[..4] != b"USBC"
            || cbw[12] & 0x7f != 0
            || cbw[13] != 0
            || !(1..=16).contains(&cbw[14])
        {
            self.state = State::Broken;
            return;
        }
        self.tag.copy_from_slice(&cbw[4..8]);
        self.host = u32::from_le_bytes([cbw[8], cbw[9], cbw[10], cbw[11]]);
        let input = cbw[12] & 0x80 != 0;
        self.len = 0;
        self.moved = 0;
        self.done = 0;
        self.status = PASSED;
        self.staged = None;
        self.stale = false;
        self.cached = None;
        self.data = Data::Reply;
        let cdb = &cbw[15..15 + usize::from(cbw[14])];
        let plan = match lun.execute(disk, cdb, &mut self.reply) {
            Ok(plan) => plan,
            Err(sense) => {
                lun.fail(sense);
                self.status = FAILED;
                Plan::None
            }
        };
        // What the device means to move (D), and in which direction.
        let (wanted, device_in) = match plan {
            Plan::None => (0, input),
            Plan::Reply(n) => (n as u64, true),
            Plan::Read { lba, bytes, block } => {
                self.data = Data::Disk {
                    lba,
                    block,
                    fua: false,
                };
                (bytes, true)
            }
            Plan::Write {
                lba,
                bytes,
                block,
                fua,
            } => {
                self.data = Data::Disk { lba, block, fua };
                (bytes, false)
            }
        };
        let halt = if input {
            State::StallIn
        } else {
            State::StallOut
        };
        self.state = if self.host == 0 {
            // Cases 1, 2 and 3.
            if wanted != 0 {
                self.status = PHASE_ERROR;
            }
            State::Status
        } else if wanted == 0 {
            // Cases 4 and 9.
            halt
        } else if input != device_in {
            // Cases 8 and 10.
            self.status = PHASE_ERROR;
            halt
        } else if wanted > u64::from(self.host) {
            self.status = PHASE_ERROR;
            if input {
                // Case 7: send what fits.
                self.len = self.host;
                State::DataIn
            } else {
                // Case 13: write nothing rather than part of a command.
                halt
            }
        } else {
            // Cases 5, 6, 11 and 12; `wanted` fits in `host`.
            self.len = wanted as u32;
            if input {
                State::DataIn
            } else {
                State::DataOut
            }
        };
    }

    fn data_out(
        &mut self,
        lun: &mut Lun,
        disk: Option<&mut dyn BlockDevice>,
        data: &[u8],
        asked: usize,
    ) {
        let want = asked.min((self.len - self.moved) as usize);
        let data = &data[..data.len().min(want)];
        let short = data.len() < want;
        let at = self.moved;
        self.moved += data.len() as u32;
        let mut result = self.write(lun, disk, at, data);
        if result.is_ok() && short {
            // The computer ended early; an unfinished block is dropped.
            result = Err(scsi::DATA_PHASE);
        }
        if let Err(sense) = result {
            lun.fail(sense);
            self.status = FAILED;
        } else if self.moved < self.len {
            return;
        }
        // Halt only if the computer still has data to push (cases 9 and 11).
        self.state = if !short && self.moved < self.host {
            State::StallOut
        } else {
            State::Status
        };
    }

    /// Write the whole blocks that `data`, at byte `at` of the stage, completes.
    fn write(
        &mut self,
        lun: &mut Lun,
        disk: Option<&mut dyn BlockDevice>,
        at: u32,
        mut data: &[u8],
    ) -> Result<(), Sense> {
        let Data::Disk { lba, block, fua } = self.data else {
            return Err(scsi::DATA_PHASE);
        };
        if self.stale {
            return Err(scsi::CHANGED);
        }
        let disk = lun.medium(disk)?;
        let mut at = at as usize;
        while !data.is_empty() {
            let here = lba + (at / block) as u64;
            let offset = at % block;
            let (taken, wrote) = if offset == 0 && data.len() >= block {
                let n = data.len() / block * block;
                // Even a write that fails may have changed the disk.
                lun.events.written = true;
                disk.write_blocks(here, &data[..n])
                    .map_err(scsi::write_error)?;
                (n, n)
            } else {
                let n = data.len().min(block - offset);
                self.block[offset..offset + n].copy_from_slice(&data[..n]);
                if offset + n == block {
                    lun.events.written = true;
                    disk.write_blocks(here, &self.block[..block])
                        .map_err(scsi::write_error)?;
                    (n, block)
                } else {
                    (n, 0)
                }
            };
            self.done += wrote as u32;
            at += taken;
            data = &data[taken..];
        }
        if fua && at == self.len as usize {
            disk.flush().map_err(scsi::write_error)?;
        }
        Ok(())
    }
}
