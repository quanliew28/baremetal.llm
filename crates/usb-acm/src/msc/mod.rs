//! USB mass storage: Bulk-Only Transport 1.0 and the SCSI commands a computer
//! sends to a removable disk. One LUN, no hardware, no allocation.
//!
//! The driver asks [`Bot::next`] what to do, does it, and reports back with
//! [`Bot::received`] or [`Bot::sent`]. The disk is lent for each call.

mod bot;
mod scsi;

use block_device::BlockDevice;

/// What the driver gives the transport once.
#[derive(Clone, Copy, Debug)]
pub struct Config {
    /// Largest transfer to ask for. Rounded down to 512 bytes, at least 512.
    pub max_transfer: usize,
    /// Refuse writes even if the disk would take them.
    pub read_only: bool,
    /// INQUIRY strings, in printable ASCII padded with spaces.
    pub vendor: [u8; 8],
    pub product: [u8; 16],
    pub revision: [u8; 4],
    /// ASCII, for VPD pages 80 and 83; cut to 32 bytes.
    pub serial: &'static str,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            max_transfer: 64 * 1024,
            read_only: false,
            vendor: *b"BMLLM   ",
            product: *b"USB disk        ",
            revision: *b"0001",
            serial: "BMLLM0001",
        }
    }
}

/// The driver's next step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Start a bulk OUT transfer of this many bytes (a multiple of 512).
    Receive { len: usize },
    /// Send the first `len` bytes of the buffer on bulk IN.
    Send { len: usize },
    /// Halt these endpoints. Repeated until the computer clears the halt.
    Stall { input: bool, output: bool },
    /// Nothing can be done (the buffer is under 512 bytes).
    Wait,
}

/// What happened since the last call of [`Bot::events`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Events {
    /// The computer ejected the disk.
    pub ejected: bool,
    /// A write reached the disk (perhaps one that then failed).
    pub written: bool,
    /// The disk was flushed on the computer's request.
    pub synchronised: bool,
}

/// The transport and the one logical unit behind it. About 4 KiB.
#[derive(Debug)]
pub struct Bot {
    lun: scsi::Lun,
    wire: bot::Wire,
}

impl Bot {
    pub fn new(config: Config) -> Self {
        Self {
            lun: scsi::Lun::new(config),
            wire: bot::Wire::new(),
        }
    }

    /// The same action comes back until `sent` or `received`. For `Send` the
    /// data is put into `buf` once: leave it there until `sent`.
    pub fn next(&mut self, disk: Option<&mut dyn BlockDevice>, buf: &mut [u8]) -> Action {
        self.wire.next(&mut self.lun, disk, buf)
    }

    /// A bulk OUT transfer is complete. Fewer bytes than asked for means a
    /// short packet: the computer's transfer has ended.
    pub fn received(&mut self, disk: Option<&mut dyn BlockDevice>, data: &[u8]) {
        self.wire.received(&mut self.lun, disk, data);
    }

    /// The bulk IN transfer is complete.
    pub fn sent(&mut self) {
        self.wire.sent();
    }

    /// CLEAR_FEATURE(ENDPOINT_HALT) on bulk IN (`input`) or bulk OUT.
    pub fn halt_cleared(&mut self, input: bool) {
        self.wire.halt_cleared(input);
    }

    /// Bulk-Only Mass Storage Reset.
    pub fn reset(&mut self) {
        self.wire.reset();
    }

    /// USB bus reset or a new configuration.
    pub fn bus_reset(&mut self) {
        self.wire.reset();
        self.lun.bus_reset();
    }

    /// Another medium, or the same one given back after an eject.
    pub fn medium_changed(&mut self) {
        self.wire.medium_changed();
        self.lun.medium_changed();
    }

    pub fn events(&mut self) -> Events {
        core::mem::take(&mut self.lun.events)
    }

    /// No command is under way, so the disk may be taken away.
    pub fn between_commands(&self) -> bool {
        self.wire.between_commands()
    }
}
