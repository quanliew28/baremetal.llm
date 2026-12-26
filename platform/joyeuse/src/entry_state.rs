//! Host-only representation of early boot entry state for `joyeuse`.
//!
//! This module does **not** read CPU system registers, does **not** touch MMIO,
//! and does **not** initialize the MMU, caches, interrupts, or CPUs. All fields
//! default to explicit `Unknown` states so validation fails closed unless every
//! prerequisite is established with evidence.
//!
//! ## DTB validation scope (M3-A limitation)
//!
//! [`validate_dtb_header`] performs bounded, allocation-free, zero-`unsafe`
//! validation of a caller-supplied `&[u8]` slice:
//! 1. The 40-byte big-endian Flattened Devicetree (FDT) header, bounds, magic,
//!    supported version, and 8-byte aligned non-overflowing address.
//! 2. The memory reservation map (`off_mem_rsvmap`), verifying a real `(0, 0)`
//!    terminator entry inside `totalsize`.
//! 3. A minimal bounded traversal of the structure block (`off_dt_struct`) to
//!    extract the **root node's** `compatible` property and verify it against
//!    [`crate::facts::is_joyeuse_board_match`].
//!
//! **This does NOT prove complete FDT structural validity** (it does not
//! validate property payload semantics, phandles, or full devicetree schema)
//! and does **not** prove physical memory safety or runtime accessibility.
//! Consequently, [`BootEntryState::validate_for_early_bringup`] keeps
//! [`DtbStatus::HeaderValidated`] fail-closed with
//! [`EntryValidationError::DtbHeaderOnlyNotSufficient`].

use crate::facts::is_joyeuse_board_match;

/// Big-endian Flattened Devicetree magic number (`0xd00dfeed`).
pub const FDT_MAGIC: u32 = 0xd00d_feed;
/// Size in bytes of the standard 10-field FDT v17 header.
pub const FDT_HEADER_SIZE: usize = 40;
/// Minimum supported FDT header version. M3-A accepts v17 only because it
/// requires the v17 `size_dt_struct` header field.
pub const FDT_MIN_VERSION: u32 = 17;
/// Maximum supported FDT header version.
pub const FDT_MAX_VERSION: u32 = 17;

const FDT_BEGIN_NODE: u32 = 1;
const FDT_END_NODE: u32 = 2;
const FDT_PROP: u32 = 3;
const FDT_NOP: u32 = 4;
const FDT_END: u32 = 9;

/// AArch64 exception level observed (or unknown) at payload entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExceptionLevel {
    #[default]
    Unknown,
    El0,
    El1,
    El2,
    El3,
}

/// Security state placeholder (cannot be read directly from NS EL1/EL2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SecurityState {
    #[default]
    Unknown,
    Secure,
    NonSecure,
}

/// State of an architectural control bit (MMU, data cache, instruction cache).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ToggleState {
    #[default]
    Unknown,
    Enabled,
    Disabled,
}

/// DAIF interrupt-mask state at entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DaifState {
    #[default]
    Unknown,
    Known {
        debug_masked: bool,
        serror_masked: bool,
        irq_masked: bool,
        fiq_masked: bool,
    },
}

impl DaifState {
    /// Returns `true` only when DAIF is known and all four exceptions are masked.
    pub const fn all_masked(&self) -> bool {
        matches!(
            self,
            Self::Known {
                debug_masked: true,
                serror_masked: true,
                irq_masked: true,
                fiq_masked: true,
            }
        )
    }
}

/// Errors produced by bounded FDT header, reserve-map, and root-compatible
/// validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DtbValidationError {
    NullAddress,
    UnalignedAddress,
    AddressOverflow,
    BufferTooShort,
    BadMagic {
        observed: u32,
    },
    UnsupportedVersion {
        version: u32,
        last_comp_version: u32,
    },
    InvalidTotalSize {
        totalsize: u32,
        buffer_len: usize,
    },
    SectionOutOfBounds,
    MalformedReserveMap,
    MissingReserveMapTerminator,
    MalformedStructure,
    MissingRootCompatible,
    BoardMismatch,
}

/// Opaque proof produced **only** by [`validate_dtb_header`] after inspecting
/// a bounded byte slice. There is no unconditional constructor.
///
/// The proof binds the validated physical address, buffer length, header
/// `totalsize`, and header `version` together as private fields so callers
/// cannot pair a proof from one DTB/address with another.
/// It does not hash or retain the bytes; it is a validation-result snapshot,
/// not cryptographic content identity, and is never authoritative for bring-up.
///
/// This proves bounded **header + reserve-map terminator + root-compatible**
/// checks only — never full FDT validity or safe physical accessibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DtbHeaderProof {
    addr: u64,
    buffer_len: usize,
    totalsize: u32,
    version: u32,
    _sealed: (),
}

impl DtbHeaderProof {
    pub const fn addr(&self) -> u64 {
        self.addr
    }

    pub const fn buffer_len(&self) -> usize {
        self.buffer_len
    }

    pub const fn totalsize(&self) -> u32 {
        self.totalsize
    }

    pub const fn version(&self) -> u32 {
        self.version
    }
}

/// Validation status of the DTB handed over at entry (`x0`).
///
/// Notice [`DtbStatus::HeaderValidated`] wraps [`DtbHeaderProof`] directly
/// (with no separate caller-supplied `addr` field), preventing reuse of a proof
/// with a different address.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DtbStatus {
    #[default]
    Unknown,
    Missing,
    Unaligned {
        addr: u64,
    },
    MagicMismatch {
        addr: u64,
        observed: u32,
    },
    /// Bounded header, reserve-map terminator, and root-node `compatible`
    /// matched `joyeuse`. Does **not** prove full FDT structural validity.
    HeaderValidated(DtbHeaderProof),
}

fn read_be_u32(bytes: &[u8], offset: usize) -> Result<u32, DtbValidationError> {
    let end = offset
        .checked_add(4)
        .ok_or(DtbValidationError::SectionOutOfBounds)?;
    let slice = bytes
        .get(offset..end)
        .ok_or(DtbValidationError::BufferTooShort)?;
    Ok(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_be_u64(bytes: &[u8], offset: usize) -> Result<u64, DtbValidationError> {
    let end = offset
        .checked_add(8)
        .ok_or(DtbValidationError::MalformedReserveMap)?;
    let slice = bytes
        .get(offset..end)
        .ok_or(DtbValidationError::MalformedReserveMap)?;
    Ok(u64::from_be_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

fn align4(offset: usize) -> Result<usize, DtbValidationError> {
    let rem = offset & 3;
    if rem == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(4 - rem)
            .ok_or(DtbValidationError::MalformedStructure)
    }
}

fn check_section(offset: u32, size: u32, totalsize: u32) -> Result<(), DtbValidationError> {
    let end = offset
        .checked_add(size)
        .ok_or(DtbValidationError::SectionOutOfBounds)?;
    if offset < FDT_HEADER_SIZE as u32 || end > totalsize {
        return Err(DtbValidationError::SectionOutOfBounds);
    }
    Ok(())
}

/// Validates the FDT memory reservation map for a real `(0, 0)` terminator
/// entry within `[off_mem_rsvmap, totalsize)`.
fn validate_reserve_map(
    bytes: &[u8],
    off_mem_rsvmap: u32,
    totalsize: u32,
) -> Result<usize, DtbValidationError> {
    if off_mem_rsvmap & 0x7 != 0 {
        return Err(DtbValidationError::MalformedReserveMap);
    }
    let start =
        usize::try_from(off_mem_rsvmap).map_err(|_| DtbValidationError::MalformedReserveMap)?;
    let limit = usize::try_from(totalsize).map_err(|_| DtbValidationError::MalformedReserveMap)?;
    if start < FDT_HEADER_SIZE || start >= limit || limit > bytes.len() {
        return Err(DtbValidationError::SectionOutOfBounds);
    }

    let mut cur = start;
    while cur < limit {
        let end = cur
            .checked_add(16)
            .ok_or(DtbValidationError::MalformedReserveMap)?;
        if end > limit {
            return if cur == start {
                Err(DtbValidationError::MalformedReserveMap)
            } else {
                Err(DtbValidationError::MissingReserveMapTerminator)
            };
        }
        let addr = read_be_u64(bytes, cur)?;
        let size = read_be_u64(bytes, cur + 8)?;
        if addr == 0 && size == 0 {
            return Ok(end);
        }
        cur = end;
    }

    Err(DtbValidationError::MissingReserveMapTerminator)
}

fn read_cstr(
    bytes: &[u8],
    start: usize,
    limit: usize,
) -> Result<(&str, usize), DtbValidationError> {
    if start >= limit || limit > bytes.len() {
        return Err(DtbValidationError::MalformedStructure);
    }
    let slice = &bytes[start..limit];
    let Some(nul_pos) = slice.iter().position(|&b| b == 0) else {
        return Err(DtbValidationError::MalformedStructure);
    };
    let s = core::str::from_utf8(&slice[..nul_pos])
        .map_err(|_| DtbValidationError::MalformedStructure)?;
    let after_nul = start
        .checked_add(nul_pos)
        .and_then(|v| v.checked_add(1))
        .ok_or(DtbValidationError::MalformedStructure)?;
    Ok((s, after_nul))
}

/// Bounded traversal of the FDT structure block to verify that the **root**
/// node contains a `compatible` property matching `joyeuse`.
fn validate_root_compatible(
    bytes: &[u8],
    off_struct: u32,
    size_struct: u32,
    off_strings: u32,
    size_strings: u32,
) -> Result<(), DtbValidationError> {
    if off_struct & 0x3 != 0 {
        return Err(DtbValidationError::MalformedStructure);
    }
    let struct_start =
        usize::try_from(off_struct).map_err(|_| DtbValidationError::MalformedStructure)?;
    let struct_len =
        usize::try_from(size_struct).map_err(|_| DtbValidationError::MalformedStructure)?;
    let struct_end = struct_start
        .checked_add(struct_len)
        .ok_or(DtbValidationError::MalformedStructure)?;

    let strings_start =
        usize::try_from(off_strings).map_err(|_| DtbValidationError::MalformedStructure)?;
    let strings_len =
        usize::try_from(size_strings).map_err(|_| DtbValidationError::MalformedStructure)?;
    let strings_end = strings_start
        .checked_add(strings_len)
        .ok_or(DtbValidationError::MalformedStructure)?;

    if struct_end > bytes.len() || strings_end > bytes.len() {
        return Err(DtbValidationError::SectionOutOfBounds);
    }

    let mut cur = struct_start;
    let mut depth: usize = 0;
    let mut seen_root = false;
    let mut root_closed = false;
    let mut seen_end = false;
    let mut root_compatible_seen = false;
    let mut root_compatible_ok = false;

    while cur < struct_end {
        let token_end = cur
            .checked_add(4)
            .ok_or(DtbValidationError::MalformedStructure)?;
        if token_end > struct_end {
            return Err(DtbValidationError::MalformedStructure);
        }
        let token = read_be_u32(bytes, cur)?;
        cur = token_end;

        match token {
            FDT_NOP => {}
            FDT_BEGIN_NODE => {
                let (name, after_nul) = read_cstr(bytes, cur, struct_end)?;
                if !seen_root {
                    if depth != 0 || !name.is_empty() {
                        return Err(DtbValidationError::MalformedStructure);
                    }
                    seen_root = true;
                } else if depth == 0 || root_closed {
                    // A flattened tree has exactly one top-level root node.
                    return Err(DtbValidationError::MalformedStructure);
                }
                depth = depth
                    .checked_add(1)
                    .ok_or(DtbValidationError::MalformedStructure)?;
                cur = align4(after_nul)?;
                if cur > struct_end {
                    return Err(DtbValidationError::MalformedStructure);
                }
            }
            FDT_END_NODE => {
                depth = depth
                    .checked_sub(1)
                    .ok_or(DtbValidationError::MalformedStructure)?;
                if depth == 0 {
                    if root_closed {
                        return Err(DtbValidationError::MalformedStructure);
                    }
                    root_closed = true;
                }
            }
            FDT_PROP => {
                if depth == 0 {
                    return Err(DtbValidationError::MalformedStructure);
                }
                let meta_end = cur
                    .checked_add(8)
                    .ok_or(DtbValidationError::MalformedStructure)?;
                if meta_end > struct_end {
                    return Err(DtbValidationError::MalformedStructure);
                }
                let prop_len = usize::try_from(read_be_u32(bytes, cur)?)
                    .map_err(|_| DtbValidationError::MalformedStructure)?;
                let nameoff = usize::try_from(read_be_u32(bytes, cur + 4)?)
                    .map_err(|_| DtbValidationError::MalformedStructure)?;
                cur = meta_end;

                let val_end = cur
                    .checked_add(prop_len)
                    .ok_or(DtbValidationError::MalformedStructure)?;
                if val_end > struct_end {
                    return Err(DtbValidationError::MalformedStructure);
                }
                let prop_val = &bytes[cur..val_end];
                cur = align4(val_end)?;
                if cur > struct_end {
                    return Err(DtbValidationError::MalformedStructure);
                }

                let name_start = strings_start
                    .checked_add(nameoff)
                    .ok_or(DtbValidationError::MalformedStructure)?;
                let (prop_name, _) = read_cstr(bytes, name_start, strings_end)?;

                if depth == 1 && prop_name == "compatible" {
                    if root_compatible_seen || prop_val.is_empty() || prop_val.last() != Some(&0) {
                        return Err(DtbValidationError::MalformedStructure);
                    }
                    root_compatible_seen = true;
                    let mut start = 0usize;
                    let mut joyeuse_identity = false;
                    let mut conflicting_identity = false;
                    while start < prop_val.len() {
                        let relative_end = prop_val[start..]
                            .iter()
                            .position(|&b| b == 0)
                            .ok_or(DtbValidationError::MalformedStructure)?;
                        if relative_end == 0 {
                            return Err(DtbValidationError::MalformedStructure);
                        }
                        let end = start
                            .checked_add(relative_end)
                            .ok_or(DtbValidationError::MalformedStructure)?;
                        let compat = core::str::from_utf8(&prop_val[start..end])
                            .map_err(|_| DtbValidationError::MalformedStructure)?;
                        if is_joyeuse_board_match("", compat) {
                            joyeuse_identity = true;
                        }
                        // Only explicit board identifiers conflict. Generic SoC
                        // fallbacks such as qcom,sm7125 / qcom,atoll are allowed.
                        if matches!(
                            compat,
                            "xiaomi,alioth" | "xiaomi,gram" | "xiaomi,curtana" | "xiaomi,excalibur"
                        ) {
                            conflicting_identity = true;
                        }
                        start = end
                            .checked_add(1)
                            .ok_or(DtbValidationError::MalformedStructure)?;
                    }
                    if joyeuse_identity && conflicting_identity {
                        return Err(DtbValidationError::BoardMismatch);
                    }
                    root_compatible_ok = joyeuse_identity;
                }
            }
            FDT_END => {
                if depth != 0 || !seen_root || !root_closed {
                    return Err(DtbValidationError::MalformedStructure);
                }
                seen_end = true;
                if cur != struct_end {
                    return Err(DtbValidationError::MalformedStructure);
                }
                break;
            }
            _ => return Err(DtbValidationError::MalformedStructure),
        }
    }

    if !seen_end {
        return Err(DtbValidationError::MalformedStructure);
    }
    if !root_compatible_seen {
        return Err(DtbValidationError::MissingRootCompatible);
    }
    if !root_compatible_ok {
        return Err(DtbValidationError::BoardMismatch);
    }
    Ok(())
}

/// Validates the 40-byte big-endian FDT header, reserve-map `(0, 0)`
/// terminator, and the root node's `compatible` property extracted directly
/// from `bytes`.
///
/// No external `model` or `compatible` strings are accepted as proof of board
/// identity. Pointer safety is **not** inferred from alignment; the caller must
/// supply a valid bounded `&[u8]` view.
///
/// This function does **not** perform full FDT structural validation.
pub fn validate_dtb_header(addr: u64, bytes: &[u8]) -> Result<DtbStatus, DtbValidationError> {
    if addr == 0 {
        return Err(DtbValidationError::NullAddress);
    }
    if addr & 0x7 != 0 {
        return Err(DtbValidationError::UnalignedAddress);
    }
    if bytes.len() < FDT_HEADER_SIZE {
        return Err(DtbValidationError::BufferTooShort);
    }
    let len_u64 = u64::try_from(bytes.len()).map_err(|_| DtbValidationError::AddressOverflow)?;
    if addr.checked_add(len_u64).is_none() {
        return Err(DtbValidationError::AddressOverflow);
    }

    let magic = read_be_u32(bytes, 0)?;
    if magic != FDT_MAGIC {
        return Err(DtbValidationError::BadMagic { observed: magic });
    }

    let totalsize = read_be_u32(bytes, 4)?;
    let off_dt_struct = read_be_u32(bytes, 8)?;
    let off_dt_strings = read_be_u32(bytes, 12)?;
    let off_mem_rsvmap = read_be_u32(bytes, 16)?;
    let version = read_be_u32(bytes, 20)?;
    let last_comp_version = read_be_u32(bytes, 24)?;
    let size_dt_strings = read_be_u32(bytes, 32)?;
    let size_dt_struct = read_be_u32(bytes, 36)?;

    if !(FDT_MIN_VERSION..=FDT_MAX_VERSION).contains(&version) || last_comp_version > version {
        return Err(DtbValidationError::UnsupportedVersion {
            version,
            last_comp_version,
        });
    }

    let totalsize_usize =
        usize::try_from(totalsize).map_err(|_| DtbValidationError::InvalidTotalSize {
            totalsize,
            buffer_len: bytes.len(),
        })?;
    if totalsize_usize < FDT_HEADER_SIZE || totalsize_usize > bytes.len() {
        return Err(DtbValidationError::InvalidTotalSize {
            totalsize,
            buffer_len: bytes.len(),
        });
    }

    check_section(off_dt_struct, size_dt_struct, totalsize)?;
    check_section(off_dt_strings, size_dt_strings, totalsize)?;

    let reserve_start =
        usize::try_from(off_mem_rsvmap).map_err(|_| DtbValidationError::MalformedReserveMap)?;
    let reserve_end = validate_reserve_map(bytes, off_mem_rsvmap, totalsize)?;
    let struct_start =
        usize::try_from(off_dt_struct).map_err(|_| DtbValidationError::SectionOutOfBounds)?;
    let struct_end = struct_start
        .checked_add(
            usize::try_from(size_dt_struct).map_err(|_| DtbValidationError::SectionOutOfBounds)?,
        )
        .ok_or(DtbValidationError::SectionOutOfBounds)?;
    let strings_start =
        usize::try_from(off_dt_strings).map_err(|_| DtbValidationError::SectionOutOfBounds)?;
    let strings_end = strings_start
        .checked_add(
            usize::try_from(size_dt_strings).map_err(|_| DtbValidationError::SectionOutOfBounds)?,
        )
        .ok_or(DtbValidationError::SectionOutOfBounds)?;
    let overlaps = |a_start: usize, a_end: usize, b_start: usize, b_end: usize| {
        a_start < b_end && b_start < a_end
    };
    if overlaps(reserve_start, reserve_end, struct_start, struct_end)
        || overlaps(reserve_start, reserve_end, strings_start, strings_end)
        || overlaps(struct_start, struct_end, strings_start, strings_end)
    {
        return Err(DtbValidationError::SectionOutOfBounds);
    }
    validate_root_compatible(
        bytes,
        off_dt_struct,
        size_dt_struct,
        off_dt_strings,
        size_dt_strings,
    )?;

    Ok(DtbStatus::HeaderValidated(DtbHeaderProof {
        addr,
        buffer_len: bytes.len(),
        totalsize,
        version,
        _sealed: (),
    }))
}

/// Pure host-side snapshot of the boot entry contract.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BootEntryState {
    pub exception_level: ExceptionLevel,
    pub security_state: SecurityState,
    pub mmu: ToggleState,
    pub dcache: ToggleState,
    pub icache: ToggleState,
    pub daif: DaifState,
    pub dtb: DtbStatus,
}

/// Reasons why a [`BootEntryState`] fails closed for early bring-up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryValidationError {
    UnknownExceptionLevel,
    UnsupportedExceptionLevel(ExceptionLevel),
    UnknownSecurityState,
    UnknownMmuState,
    UnknownCacheState,
    UnknownDaifState,
    InterruptsNotMasked,
    DtbNotVerified,
    /// Bounded header/rsvmap/root-compatible validation alone is insufficient;
    /// full FDT structural parsing is not yet implemented in M3-A.
    DtbHeaderOnlyNotSufficient,
}

impl BootEntryState {
    /// Returns a fully unknown, fail-closed boot state.
    pub const fn unknown() -> Self {
        Self {
            exception_level: ExceptionLevel::Unknown,
            security_state: SecurityState::Unknown,
            mmu: ToggleState::Unknown,
            dcache: ToggleState::Unknown,
            icache: ToggleState::Unknown,
            daif: DaifState::Unknown,
            dtb: DtbStatus::Unknown,
        }
    }

    /// Fail-closed check of whether the recorded entry state satisfies the
    /// minimum contract for a future single-core bring-up.
    ///
    /// In M3-A this always returns an error for the DTB check because full
    /// structural FDT verification is not yet implemented.
    pub const fn validate_for_early_bringup(&self) -> Result<(), EntryValidationError> {
        match self.exception_level {
            ExceptionLevel::Unknown => return Err(EntryValidationError::UnknownExceptionLevel),
            ExceptionLevel::El0 | ExceptionLevel::El3 => {
                return Err(EntryValidationError::UnsupportedExceptionLevel(
                    self.exception_level,
                ));
            }
            ExceptionLevel::El1 | ExceptionLevel::El2 => {}
        }

        if matches!(self.security_state, SecurityState::Unknown) {
            return Err(EntryValidationError::UnknownSecurityState);
        }
        if matches!(self.mmu, ToggleState::Unknown) {
            return Err(EntryValidationError::UnknownMmuState);
        }
        if matches!(self.dcache, ToggleState::Unknown)
            || matches!(self.icache, ToggleState::Unknown)
        {
            return Err(EntryValidationError::UnknownCacheState);
        }
        match self.daif {
            DaifState::Unknown => return Err(EntryValidationError::UnknownDaifState),
            DaifState::Known { .. } if !self.daif.all_masked() => {
                return Err(EntryValidationError::InterruptsNotMasked);
            }
            DaifState::Known { .. } => {}
        }
        match self.dtb {
            DtbStatus::HeaderValidated(_) => Err(EntryValidationError::DtbHeaderOnlyNotSufficient),
            DtbStatus::Unknown
            | DtbStatus::Missing
            | DtbStatus::Unaligned { .. }
            | DtbStatus::MagicMismatch { .. } => Err(EntryValidationError::DtbNotVerified),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_u32(buf: &mut [u8], pos: &mut usize, val: u32) {
        buf[*pos..*pos + 4].copy_from_slice(&val.to_be_bytes());
        *pos += 4;
    }

    fn push_u64(buf: &mut [u8], pos: &mut usize, val: u64) {
        buf[*pos..*pos + 8].copy_from_slice(&val.to_be_bytes());
        *pos += 8;
    }

    fn push_aligned_bytes(buf: &mut [u8], pos: &mut usize, data: &[u8]) {
        buf[*pos..*pos + data.len()].copy_from_slice(data);
        *pos += data.len();
        while *pos & 3 != 0 {
            buf[*pos] = 0;
            *pos += 1;
        }
    }

    /// Builds a valid minimal FDT buffer with customizable reserve-map entries,
    /// root `compatible` value, and optional child `compatible` value.
    fn build_fdt(
        rsvmap: &[(u64, u64)],
        root_compat: Option<&[u8]>,
        child_compat: Option<&[u8]>,
    ) -> ([u8; 256], usize) {
        let mut buf = [0u8; 256];
        let off_rsvmap = 40usize;
        let mut pos = off_rsvmap;
        for &(addr, size) in rsvmap {
            push_u64(&mut buf, &mut pos, addr);
            push_u64(&mut buf, &mut pos, size);
        }

        let off_struct = pos;
        push_u32(&mut buf, &mut pos, FDT_BEGIN_NODE);
        push_aligned_bytes(&mut buf, &mut pos, b"\0");
        if let Some(compat) = root_compat {
            push_u32(&mut buf, &mut pos, FDT_PROP);
            push_u32(&mut buf, &mut pos, compat.len() as u32);
            push_u32(&mut buf, &mut pos, 0); // nameoff for "compatible"
            push_aligned_bytes(&mut buf, &mut pos, compat);
        }
        if let Some(compat) = child_compat {
            push_u32(&mut buf, &mut pos, FDT_BEGIN_NODE);
            push_aligned_bytes(&mut buf, &mut pos, b"child\0");
            push_u32(&mut buf, &mut pos, FDT_PROP);
            push_u32(&mut buf, &mut pos, compat.len() as u32);
            push_u32(&mut buf, &mut pos, 0);
            push_aligned_bytes(&mut buf, &mut pos, compat);
            push_u32(&mut buf, &mut pos, FDT_END_NODE);
        }
        push_u32(&mut buf, &mut pos, FDT_END_NODE);
        push_u32(&mut buf, &mut pos, FDT_END);
        let size_struct = pos - off_struct;

        let off_strings = pos;
        let strings = b"compatible\0";
        buf[pos..pos + strings.len()].copy_from_slice(strings);
        pos += strings.len();
        let size_strings = strings.len();
        let totalsize = pos;

        let mut h = 0usize;
        for word in [
            FDT_MAGIC,
            totalsize as u32,
            off_struct as u32,
            off_strings as u32,
            off_rsvmap as u32,
            17,
            16,
            0,
            size_strings as u32,
            size_struct as u32,
        ] {
            push_u32(&mut buf, &mut h, word);
        }
        (buf, totalsize)
    }

    fn base_state(dtb: DtbStatus) -> BootEntryState {
        BootEntryState {
            exception_level: ExceptionLevel::El1,
            security_state: SecurityState::NonSecure,
            mmu: ToggleState::Disabled,
            dcache: ToggleState::Disabled,
            icache: ToggleState::Disabled,
            daif: DaifState::Known {
                debug_masked: true,
                serror_masked: true,
                irq_masked: true,
                fiq_masked: true,
            },
            dtb,
        }
    }

    #[test]
    fn valid_joyeuse_dtb_passes_bounded_validation_and_binds_proof() {
        let (buf, len) = build_fdt(
            &[(0, 0)],
            Some(b"xiaomi,joyeuse\0qcom,sm7125\0"),
            Some(b"qcom,sm7125\0"),
        );
        let status = validate_dtb_header(0x8200_0000, &buf[..len])
            .expect("valid joyeuse DTB should pass bounded checks");
        let DtbStatus::HeaderValidated(proof) = status else {
            panic!("expected HeaderValidated");
        };
        assert_eq!(proof.addr(), 0x8200_0000);
        assert_eq!(proof.buffer_len(), len);
        assert_eq!(proof.totalsize(), len as u32);
        assert_eq!(proof.version(), 17);
        assert_eq!(
            base_state(status).validate_for_early_bringup(),
            Err(EntryValidationError::DtbHeaderOnlyNotSufficient)
        );
    }

    #[test]
    fn rejects_missing_non_joyeuse_and_child_only_compatible() {
        let (missing, len1) = build_fdt(&[(0, 0)], None, None);
        assert_eq!(
            validate_dtb_header(0x8200_0000, &missing[..len1]),
            Err(DtbValidationError::MissingRootCompatible)
        );

        let (wrong, len2) = build_fdt(&[(0, 0)], Some(b"xiaomi,alioth\0qcom,kona\0"), None);
        assert_eq!(
            validate_dtb_header(0x8200_0000, &wrong[..len2]),
            Err(DtbValidationError::BoardMismatch)
        );

        let (child_only, len3) = build_fdt(&[(0, 0)], None, Some(b"xiaomi,joyeuse\0"));
        assert_eq!(
            validate_dtb_header(0x8200_0000, &child_only[..len3]),
            Err(DtbValidationError::MissingRootCompatible)
        );
    }

    #[test]
    fn root_compatible_requires_unambiguous_joyeuse_identity() {
        let cases = [
            // A single explicit board identity is sufficient.
            (b"xiaomi,joyeuse\0".as_slice(), Ok(())),
            (b"joyeuse\0", Ok(())),
            // Generic SoC and family fallback identifiers are not conflicts.
            (b"xiaomi,joyeuse\0qcom,sm7125\0qcom,atoll\0", Ok(())),
            // Generic or unknown fallback identifiers alone cannot identify the board.
            (
                b"qcom,sm7125\0qcom,atoll\0qcom,unknown-soc\0",
                Err(DtbValidationError::BoardMismatch),
            ),
            // Another board identity without joyeuse remains a mismatch.
            (b"xiaomi,alioth\0", Err(DtbValidationError::BoardMismatch)),
            // Conflicting board identities are rejected in either order.
            (
                b"xiaomi,alioth\0xiaomi,joyeuse\0",
                Err(DtbValidationError::BoardMismatch),
            ),
            (
                b"xiaomi,joyeuse\0xiaomi,alioth\0",
                Err(DtbValidationError::BoardMismatch),
            ),
            // `xiaomi,gram` is also an explicit, distinct board identity.
            (
                b"xiaomi,joyeuse\0xiaomi,gram\0",
                Err(DtbValidationError::BoardMismatch),
            ),
            (
                b"xiaomi,gram\0xiaomi,joyeuse\0",
                Err(DtbValidationError::BoardMismatch),
            ),
            // Every known SM7125-family board conflict is rejected in both orders.
            (
                b"xiaomi,curtana\0xiaomi,joyeuse\0",
                Err(DtbValidationError::BoardMismatch),
            ),
            (
                b"xiaomi,joyeuse\0xiaomi,curtana\0",
                Err(DtbValidationError::BoardMismatch),
            ),
            (
                b"xiaomi,excalibur\0xiaomi,joyeuse\0",
                Err(DtbValidationError::BoardMismatch),
            ),
            (
                b"xiaomi,joyeuse\0xiaomi,excalibur\0",
                Err(DtbValidationError::BoardMismatch),
            ),
            // Duplicate Joyeuse entries are unambiguous; duplicate conflicts remain conflicts.
            (b"xiaomi,joyeuse\0xiaomi,joyeuse\0", Ok(())),
            (
                b"xiaomi,alioth\0xiaomi,alioth\0xiaomi,joyeuse\0",
                Err(DtbValidationError::BoardMismatch),
            ),
            (
                b"xiaomi,joyeuse\0xiaomi,gram\0xiaomi,gram\0",
                Err(DtbValidationError::BoardMismatch),
            ),
            (
                b"xiaomi,curtana\0xiaomi,curtana\0xiaomi,joyeuse\0",
                Err(DtbValidationError::BoardMismatch),
            ),
            (
                b"xiaomi,joyeuse\0xiaomi,excalibur\0xiaomi,excalibur\0",
                Err(DtbValidationError::BoardMismatch),
            ),
            // Empty entries and unterminated strings are malformed lists.
            (b"\0", Err(DtbValidationError::MalformedStructure)),
            (
                b"xiaomi,joyeuse\0\0qcom,sm7125\0",
                Err(DtbValidationError::MalformedStructure),
            ),
            (
                b"xiaomi,joyeuse",
                Err(DtbValidationError::MalformedStructure),
            ),
            (
                b"xiaomi,joyeuse\0\xff\0",
                Err(DtbValidationError::MalformedStructure),
            ),
        ];

        for (root_compat, expected) in cases {
            let (dtb, len) = build_fdt(&[(0, 0)], Some(root_compat), None);
            assert_eq!(
                validate_dtb_header(0x8200_0000, &dtb[..len]).map(|_| ()),
                expected,
                "root compatible list: {root_compat:?}"
            );
        }
    }

    #[test]
    fn rejects_invalid_root_lifecycle_and_duplicate_root_compatible() {
        // Build raw structures to exercise malformed top-level transitions.
        fn raw_structure(structure: &[u8]) -> ([u8; 256], usize) {
            let mut buf = [0u8; 256];
            let rsv = 40usize;
            buf[rsv..rsv + 16].fill(0);
            let off_struct = rsv + 16;
            buf[off_struct..off_struct + structure.len()].copy_from_slice(structure);
            let off_strings = off_struct + structure.len();
            buf[off_strings..off_strings + 11].copy_from_slice(b"compatible\0");
            let total = off_strings + 11;
            let fields = [
                FDT_MAGIC,
                total as u32,
                off_struct as u32,
                off_strings as u32,
                rsv as u32,
                17,
                16,
                0,
                11,
                structure.len() as u32,
            ];
            for (i, v) in fields.iter().enumerate() {
                buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_be_bytes());
            }
            (buf, total)
        }
        fn node_start(out: &mut [u8], p: &mut usize) {
            push_u32(out, p, FDT_BEGIN_NODE);
            push_aligned_bytes(out, p, b"\0");
        }
        fn joyeuse_prop(out: &mut [u8], p: &mut usize) {
            push_u32(out, p, FDT_PROP);
            push_u32(out, p, 16);
            push_u32(out, p, 0);
            push_aligned_bytes(out, p, b"xiaomi,joyeuse\0");
        }
        let mut st = [0u8; 128];
        let mut p = 0;
        // Empty root then Joyeuse top-level sibling.
        node_start(&mut st, &mut p);
        push_u32(&mut st, &mut p, FDT_END_NODE);
        node_start(&mut st, &mut p);
        joyeuse_prop(&mut st, &mut p);
        push_u32(&mut st, &mut p, FDT_END_NODE);
        push_u32(&mut st, &mut p, FDT_END);
        let (b, n) = raw_structure(&st[..p]);
        assert_eq!(
            validate_dtb_header(0x8200_0000, &b[..n]),
            Err(DtbValidationError::MalformedStructure)
        );

        // A second top-level node after a valid root is rejected too.
        p = 0;
        node_start(&mut st, &mut p);
        joyeuse_prop(&mut st, &mut p);
        push_u32(&mut st, &mut p, FDT_END_NODE);
        node_start(&mut st, &mut p);
        push_u32(&mut st, &mut p, FDT_END_NODE);
        push_u32(&mut st, &mut p, FDT_END);
        let (b, n) = raw_structure(&st[..p]);
        assert_eq!(
            validate_dtb_header(0x8200_0000, &b[..n]),
            Err(DtbValidationError::MalformedStructure)
        );

        // Root with no closing FDT_END_NODE, and premature FDT_END.
        p = 0;
        node_start(&mut st, &mut p);
        joyeuse_prop(&mut st, &mut p);
        push_u32(&mut st, &mut p, FDT_END);
        let (b, n) = raw_structure(&st[..p]);
        assert_eq!(
            validate_dtb_header(0x8200_0000, &b[..n]),
            Err(DtbValidationError::MalformedStructure)
        );

        // Duplicate compatible on the root is ambiguous and rejected.
        p = 0;
        node_start(&mut st, &mut p);
        joyeuse_prop(&mut st, &mut p);
        joyeuse_prop(&mut st, &mut p);
        push_u32(&mut st, &mut p, FDT_END_NODE);
        push_u32(&mut st, &mut p, FDT_END);
        let (b, n) = raw_structure(&st[..p]);
        assert_eq!(
            validate_dtb_header(0x8200_0000, &b[..n]),
            Err(DtbValidationError::MalformedStructure)
        );
    }

    #[test]
    fn rejects_overlapping_fdt_blocks_and_v16_header() {
        let (mut b, n) = build_fdt(&[(0, 0)], Some(b"xiaomi,joyeuse\0"), None);
        let off_struct = u32::from_be_bytes(b[8..12].try_into().unwrap());
        let off_strings = u32::from_be_bytes(b[12..16].try_into().unwrap());
        // Reservation map overlapping the header.
        b[16..20].copy_from_slice(&32u32.to_be_bytes());
        assert!(validate_dtb_header(0x8200_0000, &b[..n]).is_err());
        // Strings overlap structure.
        b[12..16].copy_from_slice(&off_struct.to_be_bytes());
        assert!(validate_dtb_header(0x8200_0000, &b[..n]).is_err());
        // Reservation map is redirected into the structure area.
        b[12..16].copy_from_slice(&off_strings.to_be_bytes());
        b[16..20].copy_from_slice(&off_struct.to_be_bytes());
        assert!(validate_dtb_header(0x8200_0000, &b[..n]).is_err());
        // Reservation map is redirected into the strings area.
        b[16..20].copy_from_slice(&off_strings.to_be_bytes());
        assert!(validate_dtb_header(0x8200_0000, &b[..n]).is_err());
        // v16 layout is not accepted by this v17-header parser.
        b[16..20].copy_from_slice(&40u32.to_be_bytes());
        b[20..24].copy_from_slice(&16u32.to_be_bytes());
        assert!(matches!(
            validate_dtb_header(0x8200_0000, &b[..n]),
            Err(DtbValidationError::UnsupportedVersion { .. })
        ));
    }

    #[test]
    fn rejects_malformed_tokens_and_oob_string_offsets() {
        let (mut buf, len) = build_fdt(&[(0, 0)], Some(b"xiaomi,joyeuse\0"), None);
        // Corrupt the first token in struct block (offset 40 + 16 = 56).
        let off_struct = 56usize;
        buf[off_struct..off_struct + 4].copy_from_slice(&0xdead_u32.to_be_bytes());
        assert_eq!(
            validate_dtb_header(0x8200_0000, &buf[..len]),
            Err(DtbValidationError::MalformedStructure)
        );

        let (mut buf2, len2) = build_fdt(&[(0, 0)], Some(b"xiaomi,joyeuse\0"), None);
        // Root BEGIN_NODE (4) + "\0" padded (4) + FDT_PROP (4) + prop_len (4) = +16 is nameoff.
        let nameoff_pos = off_struct + 16;
        buf2[nameoff_pos..nameoff_pos + 4].copy_from_slice(&999_u32.to_be_bytes());
        assert_eq!(
            validate_dtb_header(0x8200_0000, &buf2[..len2]),
            Err(DtbValidationError::MalformedStructure)
        );
    }

    #[test]
    fn validates_reserve_map_terminator_cases() {
        // Nonzero addr, zero size (no terminator) -> missing terminator.
        let (no_term1, l1) = build_fdt(&[(0x8000_0000, 0)], Some(b"xiaomi,joyeuse\0"), None);
        assert_eq!(
            validate_dtb_header(0x8200_0000, &no_term1[..l1]),
            Err(DtbValidationError::MissingReserveMapTerminator)
        );

        // Zero addr, nonzero size (no terminator) -> missing terminator.
        let (no_term2, l2) = build_fdt(&[(0, 0x1000)], Some(b"xiaomi,joyeuse\0"), None);
        assert_eq!(
            validate_dtb_header(0x8200_0000, &no_term2[..l2]),
            Err(DtbValidationError::MissingReserveMapTerminator)
        );

        // Multiple entries followed by valid terminator at final valid slot.
        let (valid_multi, l3) = build_fdt(
            &[(0x8000_0000, 0x1000), (0, 0)],
            Some(b"xiaomi,joyeuse\0"),
            None,
        );
        assert!(validate_dtb_header(0x8200_0000, &valid_multi[..l3]).is_ok());

        // Truncated reservation entry (one non-zero entry with no room for terminator).
        let mut trunc = [0u8; 64];
        let mut h = 0usize;
        for word in [FDT_MAGIC, 64, 52, 56, 40, 17, 16, 0, 4, 4] {
            push_u32(&mut trunc, &mut h, word);
        }
        trunc[40..48].copy_from_slice(&0x8000_0000_u64.to_be_bytes());
        assert_eq!(
            validate_dtb_header(0x8200_0000, &trunc),
            Err(DtbValidationError::MissingReserveMapTerminator)
        );
    }

    #[test]
    fn rejects_null_unaligned_overflowing_and_bad_magic() {
        let (mut buf, len) = build_fdt(&[(0, 0)], Some(b"xiaomi,joyeuse\0"), None);
        assert_eq!(
            validate_dtb_header(0, &buf[..len]),
            Err(DtbValidationError::NullAddress)
        );
        assert_eq!(
            validate_dtb_header(0x8200_0004, &buf[..len]),
            Err(DtbValidationError::UnalignedAddress)
        );
        assert_eq!(
            validate_dtb_header(u64::MAX - 7, &buf[..len]),
            Err(DtbValidationError::AddressOverflow)
        );
        buf[0..4].copy_from_slice(&0xdead_beef_u32.to_be_bytes());
        assert_eq!(
            validate_dtb_header(0x8200_0000, &buf[..len]),
            Err(DtbValidationError::BadMagic {
                observed: 0xdead_beef
            })
        );
    }

    #[test]
    fn unknown_and_incomplete_entry_states_fail_closed() {
        assert_eq!(
            BootEntryState::unknown().validate_for_early_bringup(),
            Err(EntryValidationError::UnknownExceptionLevel)
        );
        let mut s = base_state(DtbStatus::Unknown);
        s.daif = DaifState::Known {
            debug_masked: true,
            serror_masked: true,
            irq_masked: false,
            fiq_masked: true,
        };
        assert_eq!(
            s.validate_for_early_bringup(),
            Err(EntryValidationError::InterruptsNotMasked)
        );
        assert_eq!(
            base_state(DtbStatus::Unknown).validate_for_early_bringup(),
            Err(EntryValidationError::DtbNotVerified)
        );
    }
}
