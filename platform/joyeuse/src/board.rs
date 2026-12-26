//! Board facts usable by the joyeuse platform.
//!
//! M2 deliberately exports no physical addresses or MMIO accessors. The pinned
//! mainline DTS has source-declared values, but the firmware-matched live DT and
//! payload handoff have not been verified. Promote a value into runtime config
//! only in the milestone that validates its provenance and use conditions.

pub const PROFILE: platform_api::board::Board = platform_api::board::Board::Joyeuse;

/// The exact joyeuse board-compatible string in the pinned mainline DTS.
pub const BOARD_COMPATIBLE: &str = PROFILE.compatible();
/// The SoC-compatible string in the pinned mainline DTS.
pub const SOC_COMPATIBLE: &str = PROFILE.soc_compatible();

/// Runtime architectural timer frequency.
///
/// `UNKNOWN`: read `CNTFRQ_EL0` at entry and reconcile it with the live DT
/// before providing a clock service.
pub const TIMER_FREQ_HZ: Option<u64> = None;

/// Usable DRAM banks `(base, size)` for a future allocator.
///
/// `UNKNOWN`: the generic mainline memory node leaves size zero for the
/// bootloader to fill. Do not initialize an allocator from this placeholder.
pub const DRAM_BANKS: &[(u64, u64)] = &[];

/// Runtime framebuffer range `(base, size)`, if the bootloader hands one over.
///
/// `UNKNOWN`: mainline DTS metadata alone does not establish live scanout,
/// ownership, cache policy, or lifetime at a bare-metal entry point.
pub const FRAMEBUFFER_REGION: Option<(u64, u64)> = None;
