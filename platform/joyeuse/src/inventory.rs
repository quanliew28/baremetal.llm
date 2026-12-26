//! Offline inspection of an FDT v17 byte slice. No pointer dereferences and
//! no allocator. Described memory is not a map of regions safe for a payload.
use crate::facts::is_joyeuse_board_match;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Malformed,
    UnsupportedLayout,
    WrongBoard,
    BadRange,
    TooManyRanges,
    OverlappingRam,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Region {
    pub base: u64,
    pub end: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Inventory {
    banks: [Region; 16],
    count: usize,
    reserved: [Region; 128],
    reservations: usize,
    pub dynamic_reservations: usize,
}

impl Inventory {
    pub fn banks(&self) -> &[Region] {
        &self.banks[..self.count]
    }
    pub fn reservations(&self) -> &[Region] {
        &self.reserved[..self.reservations]
    }
    fn add(&mut self, base: u64, size: u64, ram: bool) -> Result<(), Error> {
        let end = base
            .checked_add(size)
            .filter(|&e| e > base)
            .ok_or(Error::BadRange)?;
        let range = Region { base, end };
        if ram {
            if self.banks().iter().any(|r| base < r.end && end > r.base) {
                return Err(Error::OverlappingRam);
            }
            *self.banks.get_mut(self.count).ok_or(Error::TooManyRanges)? = range;
            self.count += 1;
        } else {
            *self
                .reserved
                .get_mut(self.reservations)
                .ok_or(Error::TooManyRanges)? = range;
            self.reservations += 1;
        }
        Ok(())
    }
}

fn take<'a>(bytes: &mut &'a [u8], len: usize) -> Result<&'a [u8], Error> {
    let (head, tail) = bytes.split_at_checked(len).ok_or(Error::Malformed)?;
    *bytes = tail;
    Ok(head)
}
fn word(bytes: &mut &[u8]) -> Result<u32, Error> {
    Ok(u32::from_be_bytes(
        take(bytes, 4)?.try_into().map_err(|_| Error::Malformed)?,
    ))
}
fn pair(bytes: &mut &[u8]) -> Result<u64, Error> {
    Ok(u64::from(word(bytes)?) << 32 | u64::from(word(bytes)?))
}
fn string<'a>(bytes: &mut &'a [u8]) -> Result<&'a str, Error> {
    let len = bytes.iter().position(|&v| v == 0).ok_or(Error::Malformed)?;
    let raw = take(bytes, len + 1)?;
    core::str::from_utf8(&raw[..len]).map_err(|_| Error::Malformed)
}
fn pad(bytes: &mut &[u8], used: usize) -> Result<(), Error> {
    take(bytes, (4 - used % 4) % 4).map(|_| ())
}
fn block(blob: &[u8], offset: usize, len: usize) -> Result<&[u8], Error> {
    blob.get(offset..)
        .and_then(|s| s.get(..len))
        .ok_or(Error::Malformed)
}

/// Supports the 64-bit address and size cells used by the documented board.
/// Reject translations, missing reservation descriptions and ambiguous RAM.
pub fn inspect(blob: &[u8]) -> Result<Inventory, Error> {
    let mut h = blob;
    if word(&mut h)? != 0xd00dfeed {
        return Err(Error::Malformed);
    }
    let total = word(&mut h)? as usize;
    let tree = word(&mut h)? as usize;
    let strings = word(&mut h)? as usize;
    let reserve = word(&mut h)? as usize;
    if word(&mut h)? != 17 || word(&mut h)? > 17 {
        return Err(Error::UnsupportedLayout);
    }
    word(&mut h)?;
    let names_len = word(&mut h)? as usize;
    let tree_len = word(&mut h)? as usize;
    let blob = blob.get(..total).ok_or(Error::Malformed)?;
    if reserve < 40
        || !reserve.is_multiple_of(8)
        || !tree.is_multiple_of(4)
        || tree < reserve
        || strings < tree
        || tree_len > strings - tree
    {
        return Err(Error::Malformed);
    }
    let mut dt = block(blob, tree, tree_len)?;
    let names = block(blob, strings, names_len)?;
    let mut r = block(blob, reserve, tree - reserve)?;
    let mut result = Inventory {
        banks: [Region::default(); 16],
        count: 0,
        reserved: [Region::default(); 128],
        reservations: 0,
        dynamic_reservations: 0,
    };
    loop {
        let base = pair(&mut r)?;
        let len = pair(&mut r)?;
        if (base, len) == (0, 0) {
            break;
        }
        result.add(base, len, false)?;
    }
    let (mut depth, mut root) = (0usize, false);
    let (mut model, mut compat) = (None, None);
    let (mut ram, mut reserved, mut saw_reserved) = (false, false, false);
    let (mut reg, mut dynamic): (Option<&[u8]>, bool) = (None, false);
    let mut cells = [false; 4];
    let mut ranges = false;
    loop {
        match word(&mut dt)? {
            1 => {
                let name = string(&mut dt)?;
                pad(&mut dt, name.len() + 1)?;
                depth += 1;
                match depth {
                    1 => {
                        if root || !name.is_empty() {
                            return Err(Error::Malformed);
                        }
                        root = true;
                    }
                    2 => {
                        ram = name == "memory" || name.starts_with("memory@");
                        reserved = name == "reserved-memory";
                        if reserved && saw_reserved {
                            return Err(Error::Malformed);
                        }
                        saw_reserved |= reserved;
                        reg = None;
                    }
                    3 if reserved => {
                        reg = None;
                        dynamic = false;
                    }
                    3 if ram => return Err(Error::UnsupportedLayout),
                    4 if reserved => return Err(Error::UnsupportedLayout),
                    _ => {}
                }
            }
            2 => {
                let bank = depth == 2 && ram;
                if bank || (depth == 3 && reserved) {
                    if let Some(mut raw) = reg.take() {
                        if raw.is_empty() || !raw.len().is_multiple_of(16) {
                            return Err(Error::BadRange);
                        }
                        while !raw.is_empty() {
                            result.add(pair(&mut raw)?, pair(&mut raw)?, bank)?;
                        }
                    } else if !bank && dynamic {
                        result.dynamic_reservations += 1;
                    } else {
                        return Err(Error::BadRange);
                    }
                }
                depth = depth.checked_sub(1).ok_or(Error::Malformed)?;
            }
            3 => {
                if depth == 0 {
                    return Err(Error::Malformed);
                }
                let len = word(&mut dt)? as usize;
                let offset = word(&mut dt)? as usize;
                let key = string(&mut names.get(offset..).ok_or(Error::Malformed)?)?;
                let raw = take(&mut dt, len)?;
                pad(&mut dt, len)?;
                if depth == 1 || (depth == 2 && reserved) {
                    match key {
                        "#address-cells" | "#size-cells" => {
                            let index = 2 * (depth - 1) + usize::from(key == "#size-cells");
                            if cells[index] || raw != 2u32.to_be_bytes() {
                                return Err(Error::UnsupportedLayout);
                            }
                            cells[index] = true;
                        }
                        "ranges" if depth == 2 => {
                            if !raw.is_empty() || ranges {
                                return Err(Error::UnsupportedLayout);
                            }
                            ranges = true;
                        }
                        "model" | "compatible" if depth == 1 => {
                            let value = raw.strip_suffix(&[0]).ok_or(Error::Malformed)?;
                            let value =
                                core::str::from_utf8(value).map_err(|_| Error::Malformed)?;
                            let slot = if key == "model" {
                                if value.contains('\0') {
                                    return Err(Error::Malformed);
                                }
                                &mut model
                            } else {
                                &mut compat
                            };
                            if slot.replace(value).is_some() {
                                return Err(Error::Malformed);
                            }
                        }
                        _ => {}
                    }
                }
                if (depth == 2 && ram) || (depth == 3 && reserved) {
                    match key {
                        "reg" => {
                            if reg.replace(raw).is_some() {
                                return Err(Error::Malformed);
                            }
                        }
                        "size" if reserved => {
                            if raw.len() != 8 || pair(&mut &raw[..])? == 0 || dynamic {
                                return Err(Error::BadRange);
                            }
                            dynamic = true;
                        }
                        "status" if ram && raw != b"okay\0" && raw != b"ok\0" => {
                            return Err(Error::UnsupportedLayout)
                        }
                        _ => {}
                    }
                }
            }
            4 => {}
            9 if depth == 0 && root && dt.is_empty() => break,
            _ => return Err(Error::Malformed),
        }
    }
    if !is_joyeuse_board_match(model.unwrap_or(""), compat.unwrap_or("")) {
        return Err(Error::WrongBoard);
    }
    if !cells.iter().all(|&v| v) || !ranges || !saw_reserved || result.count == 0 {
        return Err(Error::UnsupportedLayout);
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    const DT: &[u8] = include_bytes!("../../../tools/phase40/synthetic.dtb");
    #[test]
    fn separates_ram_and_reservations() {
        let i = inspect(DT).unwrap();
        assert_eq!(
            i.banks(),
            [
                Region {
                    base: 0x100000,
                    end: 0x300000
                },
                Region {
                    base: 1 << 32,
                    end: (1 << 32) + 0x400000
                }
            ]
        );
        assert_eq!(
            i.reservations(),
            [
                Region {
                    base: 0x110000,
                    end: 0x111000
                },
                Region {
                    base: 0x180000,
                    end: 0x181000
                }
            ]
        );
        assert_eq!(i.dynamic_reservations, 1);
    }
    #[test]
    fn truncated_or_wrong_board() {
        for at in 0..DT.len() {
            assert!(inspect(&DT[..at]).is_err());
        }
        let mut bad = DT.to_vec();
        let at = bad.windows(7).position(|s| s == b"JOYEUSE").unwrap();
        bad[at..at + 7].copy_from_slice(b"ALIOTH!");
        assert_eq!(inspect(&bad), Err(Error::WrongBoard));
        for index in 0..DT.len() {
            let mut mutated = DT.to_vec();
            mutated[index] ^= 255;
            let _ = inspect(&mutated);
        }
    }
    #[test]
    fn invalid_memory_never_becomes_a_bank() {
        let mut data = DT.to_vec();
        let pattern = [0x100000u64.to_be_bytes(), 0x200000u64.to_be_bytes()].concat();
        let at = DT.windows(16).position(|s| s == pattern).unwrap() + 16;
        for (base, size, why) in [
            (u64::MAX, 1, Error::BadRange),
            (1, 0, Error::BadRange),
            (0x110000, 4, Error::OverlappingRam),
        ] {
            data[at..at + 8].copy_from_slice(&base.to_be_bytes());
            data[at + 8..at + 16].copy_from_slice(&u64::to_be_bytes(size));
            assert_eq!(inspect(&data), Err(why));
        }
    }
}
