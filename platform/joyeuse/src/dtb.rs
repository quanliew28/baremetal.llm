//! Bounded structural validation of an FDT v17 snapshot.
//!
//! This proves parser properties about the borrowed bytes only. The supplied
//! logical address is metadata; this module cannot prove a physical mapping,
//! firmware provenance, bootloader selection, or cryptographic authenticity.

use core::str;

const FDT_MAGIC: u32 = 0xd00d_feed;
const FDT_HEADER_SIZE: usize = 40;
const FDT_BEGIN_NODE: u32 = 1;
const FDT_END_NODE: u32 = 2;
const FDT_PROP: u32 = 3;
const FDT_NOP: u32 = 4;
const FDT_END: u32 = 9;
const MAX_COMPATIBLES: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ByteRange {
    start: usize,
    end: usize,
}

impl ByteRange {
    fn new(start: usize, len: usize, limit: usize) -> Result<Self, DtbError> {
        let end = start.checked_add(len).ok_or(DtbError::IntegerOverflow)?;
        if end > limit {
            return Err(DtbError::BlockOutOfBounds);
        }
        Ok(Self { start, end })
    }

    fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DtbError {
    IntegerOverflow,
    AddressUnaligned,
    BufferTooShort,
    BadMagic,
    UnsupportedVersion,
    InvalidTotalSize,
    InvalidAlignment,
    BlockOutOfBounds,
    BlockOverlap,
    MissingReservationTerminator,
    MalformedStructure,
    MalformedString,
    NonZeroPropertyPadding,
    DuplicateRootCompatible,
    MissingRootCompatible,
    TooManyCompatibleEntries,
    ConflictingBoardIdentity,
    UnsupportedBoardIdentity,
    MissingJoyeuseIdentity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BoardIdentity {
    Joyeuse,
}

/// A structurally validated, immutably borrowed FDT snapshot.
///
/// Fields are private and the proof is not `Clone` or `Copy`. The borrow keeps
/// safe Rust callers from mutating the validated input while this value exists.
/// It binds the exact input slice (pointer and length), supplied logical
/// address, `totalsize`, v17 header, block boundaries, reserve-map terminator,
/// parsed root compatibles, and structurally checked token stream.
///
/// It does not own/copy the bytes and cannot attest that `address` is a real
/// physical address or that any component was selected by firmware.
#[derive(Debug)]
pub struct DtbProof<'a> {
    bytes: &'a [u8],
    logical_address: u64,
    input_len: usize,
    total_size: u32,
    version: u32,
    structure: ByteRange,
    strings: ByteRange,
    reservation_map: ByteRange,
    compatible_values: [Option<ByteRange>; MAX_COMPATIBLES],
    compatible_count: usize,
    identity: BoardIdentity,
}

impl<'a> DtbProof<'a> {
    pub const fn logical_address(&self) -> u64 {
        self.logical_address
    }

    pub const fn input_len(&self) -> usize {
        self.input_len
    }

    pub const fn total_size(&self) -> u32 {
        self.total_size
    }

    pub const fn version(&self) -> u32 {
        self.version
    }

    pub const fn structure_bounds(&self) -> (usize, usize) {
        (self.structure.start, self.structure.end)
    }

    pub const fn strings_bounds(&self) -> (usize, usize) {
        (self.strings.start, self.strings.end)
    }

    pub const fn reservation_map_bounds(&self) -> (usize, usize) {
        (self.reservation_map.start, self.reservation_map.end)
    }

    pub const fn identifies_joyeuse(&self) -> bool {
        matches!(self.identity, BoardIdentity::Joyeuse)
    }

    pub fn compatible_count(&self) -> usize {
        self.compatible_count
    }

    pub fn compatible(&self, index: usize) -> Option<&'a str> {
        let range = self.compatible_values.get(index).copied().flatten()?;
        str::from_utf8(self.bytes.get(range.start..range.end)?).ok()
    }

    /// Returns true only for the same borrowed slice, length, and address.
    pub fn is_bound_to(&self, logical_address: u64, bytes: &[u8]) -> bool {
        self.logical_address == logical_address
            && self.input_len == bytes.len()
            && self.bytes.as_ptr() == bytes.as_ptr()
    }
}

fn read_u32(bytes: &[u8], at: usize, limit: usize) -> Result<u32, DtbError> {
    let end = at.checked_add(4).ok_or(DtbError::IntegerOverflow)?;
    if end > limit {
        return Err(DtbError::BlockOutOfBounds);
    }
    let a = *bytes.get(at).ok_or(DtbError::BlockOutOfBounds)?;
    let b = *bytes.get(at + 1).ok_or(DtbError::BlockOutOfBounds)?;
    let c = *bytes.get(at + 2).ok_or(DtbError::BlockOutOfBounds)?;
    let d = *bytes.get(at + 3).ok_or(DtbError::BlockOutOfBounds)?;
    Ok(u32::from_be_bytes([a, b, c, d]))
}

fn read_u64(bytes: &[u8], at: usize, limit: usize) -> Result<u64, DtbError> {
    let end = at.checked_add(8).ok_or(DtbError::IntegerOverflow)?;
    if end > limit {
        return Err(DtbError::BlockOutOfBounds);
    }
    let mut value = [0u8; 8];
    value.copy_from_slice(bytes.get(at..end).ok_or(DtbError::BlockOutOfBounds)?);
    Ok(u64::from_be_bytes(value))
}

fn aligned4(value: usize) -> Result<usize, DtbError> {
    value
        .checked_add(3)
        .map(|v| v & !3)
        .ok_or(DtbError::IntegerOverflow)
}

fn nul_string(bytes: &[u8], start: usize, end: usize) -> Result<(&[u8], usize), DtbError> {
    if start >= end {
        return Err(DtbError::MalformedString);
    }
    let tail = bytes.get(start..end).ok_or(DtbError::MalformedString)?;
    let nul = tail
        .iter()
        .position(|byte| *byte == 0)
        .ok_or(DtbError::MalformedString)?;
    let next = start
        .checked_add(nul)
        .and_then(|v| v.checked_add(1))
        .ok_or(DtbError::IntegerOverflow)?;
    Ok((&tail[..nul], next))
}

fn parse_compatible_list(
    bytes: &[u8],
    start: usize,
    len: usize,
    input_limit: usize,
) -> Result<([Option<ByteRange>; MAX_COMPATIBLES], usize), DtbError> {
    if len == 0 {
        return Err(DtbError::MalformedString);
    }
    let range = ByteRange::new(start, len, input_limit)?;
    let value = bytes
        .get(range.start..range.end)
        .ok_or(DtbError::MalformedString)?;
    if value.last() != Some(&0) {
        return Err(DtbError::MalformedString);
    }
    let mut values: [Option<ByteRange>; MAX_COMPATIBLES] = [None; MAX_COMPATIBLES];
    let mut count = 0usize;
    let mut offset = 0usize;
    let mut joyeuse = false;
    while offset < value.len() {
        let rest = value.get(offset..).ok_or(DtbError::MalformedString)?;
        let len = rest
            .iter()
            .position(|byte| *byte == 0)
            .ok_or(DtbError::MalformedString)?;
        if len == 0 {
            return Err(DtbError::MalformedString);
        }
        let end = offset.checked_add(len).ok_or(DtbError::IntegerOverflow)?;
        let entry = str::from_utf8(value.get(offset..end).ok_or(DtbError::MalformedString)?)
            .map_err(|_| DtbError::MalformedString)?;
        if count == MAX_COMPATIBLES {
            return Err(DtbError::TooManyCompatibleEntries);
        }
        let absolute_start = range
            .start
            .checked_add(offset)
            .ok_or(DtbError::IntegerOverflow)?;
        let absolute_end = range
            .start
            .checked_add(end)
            .ok_or(DtbError::IntegerOverflow)?;
        for previous in values.iter().take(count).flatten() {
            if bytes.get(previous.start..previous.end) == Some(entry.as_bytes()) {
                return Err(DtbError::DuplicateRootCompatible);
            }
        }
        values[count] = Some(ByteRange {
            start: absolute_start,
            end: absolute_end,
        });
        count += 1;
        match entry {
            "xiaomi,joyeuse" | "joyeuse" => joyeuse = true,
            "xiaomi,alioth" | "xiaomi,gram" | "xiaomi,curtana" | "xiaomi,excalibur" => {
                return Err(DtbError::ConflictingBoardIdentity)
            }
            // Only these source-backed generic fallbacks are accepted. Unknown
            // vendor/device-like strings are not allowed to mask an identity.
            "qcom,sm7125" | "qcom,atoll" | "qcom,idp" => {}
            other if other.starts_with("xiaomi,") || other.starts_with("qcom,atoll-") => {
                return Err(DtbError::UnsupportedBoardIdentity)
            }
            _ => return Err(DtbError::UnsupportedBoardIdentity),
        }
        offset = end.checked_add(1).ok_or(DtbError::IntegerOverflow)?;
    }
    if !joyeuse {
        return Err(DtbError::MissingJoyeuseIdentity);
    }
    Ok((values, count))
}

fn validate_structure(
    bytes: &[u8],
    structure: ByteRange,
    strings: ByteRange,
) -> Result<([Option<ByteRange>; MAX_COMPATIBLES], usize), DtbError> {
    let mut cursor = structure.start;
    let mut depth = 0usize;
    let mut root_started = false;
    let mut root_closed = false;
    let mut saw_end = false;
    let mut compatible_values = [None; MAX_COMPATIBLES];
    let mut compatible_count = 0usize;
    let mut saw_root_compatible = false;
    while cursor < structure.end {
        let token = read_u32(bytes, cursor, structure.end)?;
        cursor = cursor.checked_add(4).ok_or(DtbError::IntegerOverflow)?;
        match token {
            FDT_BEGIN_NODE => {
                if saw_end || root_closed {
                    return Err(DtbError::MalformedStructure);
                }
                let (name, next) = nul_string(bytes, cursor, structure.end)?;
                if str::from_utf8(name).is_err() {
                    return Err(DtbError::MalformedString);
                }
                if !root_started {
                    if !name.is_empty() || depth != 0 {
                        return Err(DtbError::MalformedStructure);
                    }
                    root_started = true;
                } else if name.is_empty() || depth == 0 {
                    return Err(DtbError::MalformedStructure);
                }
                let padded = aligned4(next)?;
                if padded > structure.end {
                    return Err(DtbError::BlockOutOfBounds);
                }
                if bytes
                    .get(next..padded)
                    .ok_or(DtbError::BlockOutOfBounds)?
                    .iter()
                    .any(|b| *b != 0)
                {
                    return Err(DtbError::MalformedStructure);
                }
                cursor = padded;
                depth = depth.checked_add(1).ok_or(DtbError::IntegerOverflow)?;
            }
            FDT_END_NODE => {
                if saw_end || depth == 0 || !root_started {
                    return Err(DtbError::MalformedStructure);
                }
                depth -= 1;
                if depth == 0 {
                    root_closed = true;
                }
            }
            FDT_PROP => {
                if saw_end || depth == 0 || root_closed {
                    return Err(DtbError::MalformedStructure);
                }
                let value_len = usize::try_from(read_u32(bytes, cursor, structure.end)?)
                    .map_err(|_| DtbError::IntegerOverflow)?;
                let name_offset = usize::try_from(read_u32(
                    bytes,
                    cursor.checked_add(4).ok_or(DtbError::IntegerOverflow)?,
                    structure.end,
                )?)
                .map_err(|_| DtbError::IntegerOverflow)?;
                cursor = cursor.checked_add(8).ok_or(DtbError::IntegerOverflow)?;
                let value = ByteRange::new(cursor, value_len, structure.end)?;
                let name_start = strings
                    .start
                    .checked_add(name_offset)
                    .ok_or(DtbError::IntegerOverflow)?;
                if name_start >= strings.end {
                    return Err(DtbError::MalformedString);
                }
                let (name, _) = nul_string(bytes, name_start, strings.end)?;
                if name.is_empty() || str::from_utf8(name).is_err() {
                    return Err(DtbError::MalformedString);
                }
                if depth == 1 && name == b"compatible" {
                    if saw_root_compatible {
                        return Err(DtbError::DuplicateRootCompatible);
                    }
                    saw_root_compatible = true;
                    (compatible_values, compatible_count) = parse_compatible_list(
                        bytes,
                        value.start,
                        value.end - value.start,
                        structure.end,
                    )?;
                }
                cursor = aligned4(value.end)?;
                if cursor > structure.end {
                    return Err(DtbError::BlockOutOfBounds);
                }
                if bytes
                    .get(value.end..cursor)
                    .ok_or(DtbError::BlockOutOfBounds)?
                    .iter()
                    .any(|byte| *byte != 0)
                {
                    return Err(DtbError::NonZeroPropertyPadding);
                }
            }
            FDT_NOP => {
                if saw_end || root_closed {
                    return Err(DtbError::MalformedStructure);
                }
            }
            FDT_END => {
                if !root_started || !root_closed || depth != 0 || saw_end {
                    return Err(DtbError::MalformedStructure);
                }
                saw_end = true;
                if cursor != structure.end {
                    return Err(DtbError::MalformedStructure);
                }
            }
            _ => return Err(DtbError::MalformedStructure),
        }
    }
    if !saw_end || !saw_root_compatible {
        return Err(if saw_root_compatible {
            DtbError::MalformedStructure
        } else {
            DtbError::MissingRootCompatible
        });
    }
    Ok((compatible_values, compatible_count))
}

/// Validates an actual immutable FDT v17 byte slice and Joyeuse root identity.
///
/// The returned proof remains tied to `bytes` for its lifetime. `logical_address`
/// is caller-supplied metadata and must not be treated as proof of physical
/// reachability or as a firmware-provided address.
pub fn validate_dtb<'a>(logical_address: u64, bytes: &'a [u8]) -> Result<DtbProof<'a>, DtbError> {
    if logical_address & 7 != 0 {
        return Err(DtbError::AddressUnaligned);
    }
    if bytes.len() < FDT_HEADER_SIZE {
        return Err(DtbError::BufferTooShort);
    }
    if read_u32(bytes, 0, bytes.len())? != FDT_MAGIC {
        return Err(DtbError::BadMagic);
    }
    let total_size = read_u32(bytes, 4, bytes.len())?;
    let structure_offset =
        usize::try_from(read_u32(bytes, 8, bytes.len())?).map_err(|_| DtbError::IntegerOverflow)?;
    let strings_offset = usize::try_from(read_u32(bytes, 12, bytes.len())?)
        .map_err(|_| DtbError::IntegerOverflow)?;
    let reservation_offset = usize::try_from(read_u32(bytes, 16, bytes.len())?)
        .map_err(|_| DtbError::IntegerOverflow)?;
    let version = read_u32(bytes, 20, bytes.len())?;
    let last_compatible = read_u32(bytes, 24, bytes.len())?;
    let strings_size = usize::try_from(read_u32(bytes, 32, bytes.len())?)
        .map_err(|_| DtbError::IntegerOverflow)?;
    let structure_size = usize::try_from(read_u32(bytes, 36, bytes.len())?)
        .map_err(|_| DtbError::IntegerOverflow)?;
    let total = usize::try_from(total_size).map_err(|_| DtbError::IntegerOverflow)?;
    if total < FDT_HEADER_SIZE || total > bytes.len() {
        return Err(DtbError::InvalidTotalSize);
    }
    if version != 17 || last_compatible != 16 {
        return Err(DtbError::UnsupportedVersion);
    }
    if structure_offset & 3 != 0 || reservation_offset & 7 != 0 {
        return Err(DtbError::InvalidAlignment);
    }
    let header = ByteRange {
        start: 0,
        end: FDT_HEADER_SIZE,
    };
    let structure = ByteRange::new(structure_offset, structure_size, total)?;
    let strings = ByteRange::new(strings_offset, strings_size, total)?;
    if structure_size == 0
        || structure.overlaps(strings)
        || header.overlaps(structure)
        || header.overlaps(strings)
    {
        return Err(DtbError::BlockOverlap);
    }
    if reservation_offset < FDT_HEADER_SIZE || reservation_offset >= total {
        return Err(DtbError::BlockOutOfBounds);
    }
    let mut reserve_cursor = reservation_offset;
    let reservation_map = loop {
        let next = reserve_cursor
            .checked_add(16)
            .ok_or(DtbError::IntegerOverflow)?;
        if next > total {
            return Err(DtbError::MissingReservationTerminator);
        }
        let address = read_u64(bytes, reserve_cursor, total)?;
        let size = read_u64(bytes, reserve_cursor + 8, total)?;
        reserve_cursor = next;
        if address == 0 && size == 0 {
            break ByteRange {
                start: reservation_offset,
                end: reserve_cursor,
            };
        }
        address.checked_add(size).ok_or(DtbError::IntegerOverflow)?;
    };
    if reservation_map.overlaps(header)
        || reservation_map.overlaps(structure)
        || reservation_map.overlaps(strings)
    {
        return Err(DtbError::BlockOverlap);
    }
    let (compatible_values, compatible_count) = validate_structure(bytes, structure, strings)?;
    Ok(DtbProof {
        bytes,
        logical_address,
        input_len: bytes.len(),
        total_size,
        version,
        structure,
        strings,
        reservation_map,
        compatible_values,
        compatible_count,
        identity: BoardIdentity::Joyeuse,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put32(bytes: &mut [u8], at: usize, value: u32) {
        bytes[at..at + 4].copy_from_slice(&value.to_be_bytes());
    }

    fn put64(bytes: &mut [u8], at: usize, value: u64) {
        bytes[at..at + 8].copy_from_slice(&value.to_be_bytes());
    }

    fn fixture(compat: &[u8]) -> Vec<u8> {
        let strings = b"compatible\0";
        let mut structure = Vec::new();
        structure.extend_from_slice(&FDT_BEGIN_NODE.to_be_bytes());
        structure.extend_from_slice(&[0, 0, 0, 0]);
        structure.extend_from_slice(&FDT_PROP.to_be_bytes());
        structure.extend_from_slice(&(compat.len() as u32).to_be_bytes());
        structure.extend_from_slice(&0u32.to_be_bytes());
        structure.extend_from_slice(compat);
        while structure.len() & 3 != 0 {
            structure.push(0);
        }
        structure.extend_from_slice(&FDT_END_NODE.to_be_bytes());
        structure.extend_from_slice(&FDT_END.to_be_bytes());
        let reserve_offset = FDT_HEADER_SIZE;
        let structure_offset = reserve_offset + 16;
        let strings_offset = structure_offset + structure.len();
        let total = strings_offset + strings.len();
        let mut out = vec![0u8; total];
        put32(&mut out, 0, FDT_MAGIC);
        put32(&mut out, 4, total as u32);
        put32(&mut out, 8, structure_offset as u32);
        put32(&mut out, 12, strings_offset as u32);
        put32(&mut out, 16, reserve_offset as u32);
        put32(&mut out, 20, 17);
        put32(&mut out, 24, 16);
        put32(&mut out, 32, strings.len() as u32);
        put32(&mut out, 36, structure.len() as u32);
        put64(&mut out, reserve_offset, 0);
        put64(&mut out, reserve_offset + 8, 0);
        out[structure_offset..strings_offset].copy_from_slice(&structure);
        out[strings_offset..].copy_from_slice(strings);
        out
    }

    #[test]
    fn accepts_actual_validated_joyeuse_snapshot_and_binds_slice() {
        let bytes = fixture(b"xiaomi,joyeuse\0qcom,sm7125\0qcom,atoll\0");
        let proof = validate_dtb(0x1000, &bytes).unwrap();
        assert!(proof.identifies_joyeuse());
        assert_eq!(proof.compatible_count(), 3);
        assert_eq!(proof.compatible(0), Some("xiaomi,joyeuse"));
        assert!(proof.is_bound_to(0x1000, &bytes));
        let copy = bytes.clone();
        assert!(!proof.is_bound_to(0x1000, &copy));
        assert!(!proof.is_bound_to(0x2000, &bytes));
    }

    #[test]
    fn rejects_truncated_header_bad_magic_version_and_totalsize() {
        assert_eq!(
            validate_dtb(0x1000, &[0; 39]).unwrap_err(),
            DtbError::BufferTooShort
        );
        let mut b = fixture(b"xiaomi,joyeuse\0");
        put32(&mut b, 0, 0);
        assert_eq!(validate_dtb(0x1000, &b).unwrap_err(), DtbError::BadMagic);
        let mut b = fixture(b"xiaomi,joyeuse\0");
        put32(&mut b, 20, 16);
        assert_eq!(
            validate_dtb(0x1000, &b).unwrap_err(),
            DtbError::UnsupportedVersion
        );
        let mut b = fixture(b"xiaomi,joyeuse\0");
        put32(&mut b, 24, 0);
        assert_eq!(
            validate_dtb(0x1000, &b).unwrap_err(),
            DtbError::UnsupportedVersion
        );
        let mut b = fixture(b"xiaomi,joyeuse\0");
        put32(&mut b, 4, u32::MAX);
        assert_eq!(
            validate_dtb(0x1000, &b).unwrap_err(),
            DtbError::InvalidTotalSize
        );
    }

    #[test]
    fn rejects_nonzero_property_padding_and_accepts_unaligned_strings_block() {
        let mut malformed = fixture(b"xiaomi,joyeuse\0");
        let structure = read_u32(&malformed, 8, malformed.len()).unwrap() as usize;
        // "xiaomi,joyeuse\\0" is 15 bytes; the following structure byte is
        // the one required zero byte of FDT_PROP padding.
        malformed[structure + 20 + 15] = 0xa5;
        assert_eq!(
            validate_dtb(0x1000, &malformed).unwrap_err(),
            DtbError::NonZeroPropertyPadding
        );

        let aligned = fixture(b"xiaomi,joyeuse\0");
        let old_strings = read_u32(&aligned, 12, aligned.len()).unwrap() as usize;
        let mut unaligned = vec![0u8; aligned.len() + 1];
        unaligned[..old_strings].copy_from_slice(&aligned[..old_strings]);
        unaligned[old_strings + 1..].copy_from_slice(&aligned[old_strings..]);
        let total_size = unaligned.len() as u32;
        put32(&mut unaligned, 4, total_size);
        put32(&mut unaligned, 12, (old_strings + 1) as u32);
        assert_eq!(old_strings & 3, 0);
        assert!(validate_dtb(0x1000, &unaligned)
            .unwrap()
            .identifies_joyeuse());
    }

    #[test]
    fn rejects_out_of_bounds_and_overlapping_blocks() {
        let mut b = fixture(b"xiaomi,joyeuse\0");
        put32(&mut b, 8, u32::MAX - 3);
        assert!(matches!(
            validate_dtb(0x1000, &b),
            Err(DtbError::BlockOutOfBounds)
        ));
        let mut b = fixture(b"xiaomi,joyeuse\0");
        put32(&mut b, 12, 0xffff_fffc);
        put32(&mut b, 32, 0x100);
        assert!(matches!(
            validate_dtb(0x1000, &b),
            Err(DtbError::BlockOutOfBounds)
        ));
        let mut b = fixture(b"xiaomi,joyeuse\0");
        put32(&mut b, 12, 56);
        assert_eq!(
            validate_dtb(0x1000, &b).unwrap_err(),
            DtbError::BlockOverlap
        );
        let mut b = fixture(b"xiaomi,joyeuse\0");
        put32(&mut b, 12, 64);
        assert_eq!(
            validate_dtb(0x1000, &b).unwrap_err(),
            DtbError::BlockOverlap
        );
    }

    #[test]
    fn rejects_missing_reservation_terminator() {
        let mut b = fixture(b"xiaomi,joyeuse\0");
        let total = b.len();
        put32(&mut b, 4, total as u32);
        put64(&mut b, 40, 0x1000);
        put64(&mut b, 48, 0x1000);
        assert_eq!(
            validate_dtb(0x1000, &b).unwrap_err(),
            DtbError::MissingReservationTerminator
        );
    }

    #[test]
    fn rejects_overflowing_reservation_entry_and_bad_property_name_offset() {
        let mut b = fixture(b"xiaomi,joyeuse\0");
        put64(&mut b, 40, u64::MAX - 7);
        put64(&mut b, 48, 16);
        assert_eq!(
            validate_dtb(0x1000, &b).unwrap_err(),
            DtbError::IntegerOverflow
        );

        let mut b = fixture(b"xiaomi,joyeuse\0");
        let structure = read_u32(&b, 8, b.len()).unwrap() as usize;
        put32(&mut b, structure + 16, 0xffff_fffc);
        assert_eq!(
            validate_dtb(0x1000, &b).unwrap_err(),
            DtbError::MalformedString
        );
    }

    #[test]
    fn rejects_malformed_structure_and_compatible_lists() {
        let mut b = fixture(b"xiaomi,joyeuse\0");
        let struct_start = read_u32(&b, 8, b.len()).unwrap() as usize;
        put32(&mut b, struct_start, 99);
        assert_eq!(
            validate_dtb(0x1000, &b).unwrap_err(),
            DtbError::MalformedStructure
        );
        assert_eq!(
            validate_dtb(0x1000, &fixture(b"xiaomi,joyeuse")).unwrap_err(),
            DtbError::MalformedString
        );
        assert_eq!(
            validate_dtb(0x1000, &fixture(b"xiaomi,joyeuse\0\0")).unwrap_err(),
            DtbError::MalformedString
        );
        assert_eq!(
            validate_dtb(0x1000, &fixture(b"qcom,sm7125\0qcom,atoll\0")).unwrap_err(),
            DtbError::MissingJoyeuseIdentity
        );
        assert_eq!(
            validate_dtb(0x1000, &fixture(b"")).unwrap_err(),
            DtbError::MalformedString
        );
        assert_eq!(
            validate_dtb(0x1000, &fixture(b"xiaomi,joyeuse\0xiaomi,alioth\0")).unwrap_err(),
            DtbError::ConflictingBoardIdentity
        );
        assert_eq!(
            validate_dtb(0x1000, &fixture(b"xiaomi,alioth\0xiaomi,joyeuse\0")).unwrap_err(),
            DtbError::ConflictingBoardIdentity
        );
        assert_eq!(
            validate_dtb(0x1000, &fixture(b"xiaomi,joyeuse\0xiaomi,curtana\0")).unwrap_err(),
            DtbError::ConflictingBoardIdentity
        );
        assert_eq!(
            validate_dtb(0x1000, &fixture(b"xiaomi,joyeuse\0xiaomi,joyeuse\0")).unwrap_err(),
            DtbError::DuplicateRootCompatible
        );
        assert_eq!(
            validate_dtb(
                0x1000,
                &fixture(b"xiaomi,joyeuse\0qcom,sm7125\0qcom,sm7125\0")
            )
            .unwrap_err(),
            DtbError::DuplicateRootCompatible
        );
        assert_eq!(
            validate_dtb(0x1000, &fixture(b"xiaomi,joyeuse\0xiaomi,other\0")).unwrap_err(),
            DtbError::UnsupportedBoardIdentity
        );
        assert_eq!(
            validate_dtb(0x1000, &fixture(b"xiaomi,joyeuse\0qcom,unknown\0")).unwrap_err(),
            DtbError::UnsupportedBoardIdentity
        );
        assert_eq!(
            validate_dtb(0x1000, &fixture(b"xiaomi,joyeuse\0qcom,atoll-idp\0")).unwrap_err(),
            DtbError::UnsupportedBoardIdentity
        );
    }

    #[test]
    fn rejects_duplicate_root_compatible_property_and_unaligned_address() {
        let b = fixture(b"xiaomi,joyeuse\0");
        let start = read_u32(&b, 8, b.len()).unwrap() as usize;
        let original_len = read_u32(&b, 36, b.len()).unwrap() as usize;
        // Build a second compatible property with explicit aligned value and
        // retain a well-formed END_NODE/END sequence.
        let mut structure = b[start..start + original_len].to_vec();
        structure.truncate(structure.len() - 8);
        structure.extend_from_slice(&FDT_PROP.to_be_bytes());
        structure.extend_from_slice(&12u32.to_be_bytes());
        structure.extend_from_slice(&0u32.to_be_bytes());
        structure.extend_from_slice(b"qcom,sm7125\0");
        while structure.len() & 3 != 0 {
            structure.push(0);
        }
        structure.extend_from_slice(&FDT_END_NODE.to_be_bytes());
        structure.extend_from_slice(&FDT_END.to_be_bytes());
        let mut out = vec![0u8; 40 + 16 + structure.len() + 11];
        let new_strings = 40 + 16 + structure.len();
        put32(&mut out, 0, FDT_MAGIC);
        let total = out.len() as u32;
        put32(&mut out, 4, total);
        put32(&mut out, 8, 56);
        put32(&mut out, 12, new_strings as u32);
        put32(&mut out, 16, 40);
        put32(&mut out, 20, 17);
        put32(&mut out, 24, 16);
        put32(&mut out, 32, 11);
        put32(&mut out, 36, structure.len() as u32);
        out[56..new_strings].copy_from_slice(&structure);
        out[new_strings..].copy_from_slice(b"compatible\0");
        assert_eq!(
            validate_dtb(0x1000, &out).unwrap_err(),
            DtbError::DuplicateRootCompatible
        );
        let valid = fixture(b"xiaomi,joyeuse\0");
        assert_eq!(
            validate_dtb(0x1004, &valid).unwrap_err(),
            DtbError::AddressUnaligned
        );
    }
}
