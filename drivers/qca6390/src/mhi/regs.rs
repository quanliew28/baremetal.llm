//! Register offsets and ring formats of MHI, and the trait the link gives.

use crate::Bus;

/// BAR 0 of the chip by the offsets the chip uses. The link handles the
/// register window behind offsets past the BAR's direct part.
pub trait LinkRegs {
    fn read(&mut self, bus: &mut impl Bus, offset: u32) -> u32;
    fn write(&mut self, bus: &mut impl Bus, offset: u32, value: u32);
}

/// Size of BAR 0. An offset the chip names past this is refused.
pub const BAR_LEN: u32 = 0x10_0000;

pub const REG_LEN: u32 = 0x00;
pub const VERSION: u32 = 0x08;
pub const CFG: u32 = 0x10;
pub const CHDBOFF: u32 = 0x18;
pub const ERDBOFF: u32 = 0x20;
pub const BHIOFF: u32 = 0x28;
pub const BHIEOFF: u32 = 0x2c;
pub const CTRL: u32 = 0x38;
pub const STATUS: u32 = 0x48;
pub const CCABAP: u32 = 0x58;
pub const ECABAP: u32 = 0x60;
pub const CRCBAP: u32 = 0x68;
pub const CRDB: u32 = 0x70;
pub const CTRLBASE: u32 = 0x80;
pub const CTRLLIMIT: u32 = 0x88;
pub const DATABASE: u32 = 0x98;
pub const DATALIMIT: u32 = 0xa0;

pub const CTRL_RESET: u32 = 1 << 1;
pub const CTRL_STATE: u32 = 0xff00;
pub const STATUS_READY: u32 = 1 << 0;
pub const STATUS_SYSERR: u32 = 1 << 2;

pub const STATE_M0: u32 = 2;
pub const STATE_SYS_ERR: u32 = 0xff;

pub const EE_PBL: u32 = 0;
pub const EE_SBL: u32 = 1;
pub const EE_AMSS: u32 = 2;
pub const EE_RDDM: u32 = 3;
pub const EE_WFW: u32 = 4;
pub const EE_MAX: u32 = 8;

/// From `BHIOFF`.
pub const BHI_VERSION_MAJOR: u32 = 0x04;
pub const BHI_IMGADDR: u32 = 0x08;
pub const BHI_IMGSIZE: u32 = 0x10;
pub const BHI_IMGTXDB: u32 = 0x18;
pub const BHI_INTVEC: u32 = 0x20;
pub const BHI_EXECENV: u32 = 0x28;
pub const BHI_STATUS: u32 = 0x2c;
pub const BHI_ERRCODE: u32 = 0x30;
/// Bytes of BHI the host touches.
pub const BHI_LEN: u32 = 0x40;

/// From `BHIEOFF`.
pub const BHIE_TXVECADDR: u32 = 0x2c;
pub const BHIE_TXVECSIZE: u32 = 0x34;
pub const BHIE_TXVECDB: u32 = 0x3c;
pub const BHIE_TXVECSTATUS: u32 = 0x44;
pub const BHIE_LEN: u32 = 0x7c;

pub const SEQUENCE_MASK: u32 = 0x3fff_ffff;

/// One ring element, 16 bytes.
pub const ELEMENT: u32 = 16;
/// One channel, event or command context, 44 bytes.
pub const CONTEXT: u32 = 44;
/// Offsets inside a context of the four 64-bit ring words.
pub const CTX_RBASE: u32 = 12;
pub const CTX_RLEN: u32 = 20;
pub const CTX_RP: u32 = 28;
pub const CTX_WP: u32 = 36;

pub const TYPE_TRANSFER: u32 = 0x02;
pub const TYPE_START_CHAN: u32 = 0x12;
pub const TYPE_STATE_EVENT: u32 = 0x20;
pub const TYPE_COMMAND_EVENT: u32 = 0x21;
pub const TYPE_TX_EVENT: u32 = 0x22;
pub const TYPE_EE_EVENT: u32 = 0x40;

pub const CC_SUCCESS: u32 = 1;
pub const CC_EOT: u32 = 2;

/// Interrupt at the end of this transfer.
pub const TRE_IEOT: u32 = 1 << 9;

/// Where a crashed chip leaves its memory (BHIE's receiving half).
pub(super) const BHIE_RXVECADDR: u32 = 0x60;
pub(super) const BHIE_RXVECSIZE: u32 = 0x68;
pub(super) const BHIE_RXVECDB: u32 = 0x70;
pub(super) const BHIE_RXVECSTATUS: u32 = 0x78;
