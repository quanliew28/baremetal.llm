//! Board identity and observations, separate from any authority to touch hardware.
//! No address, clock rate or CPU affinity can be inferred from a name.
use crate::{CoreInfo, CpuTopology};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Board {
    Alioth,
    Joyeuse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnknownBoard,
    ConflictingIdentity,
    InvalidCpus,
    InvalidMemory,
}

impl Board {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Alioth => "alioth",
            Self::Joyeuse => "joyeuse",
        }
    }
    pub const fn device_label(self) -> &'static str {
        match self {
            Self::Alioth => "xiaomi-alioth",
            Self::Joyeuse => "xiaomi-joyeuse",
        }
    }
    pub const fn soc(self) -> &'static str {
        match self {
            Self::Alioth => "sm8250",
            Self::Joyeuse => "sm7125",
        }
    }
    pub const fn platform(self) -> &'static str {
        match self {
            Self::Alioth => "kona",
            Self::Joyeuse => "atoll",
        }
    }
    pub const fn compatible(self) -> &'static str {
        match self {
            Self::Alioth => "xiaomi,alioth",
            Self::Joyeuse => "xiaomi,joyeuse",
        }
    }
    pub const fn soc_compatible(self) -> &'static str {
        match self {
            Self::Alioth => "qcom,sm8250",
            Self::Joyeuse => "qcom,sm7125",
        }
    }

    /// Android properties must agree. A generic chipset is insufficient.
    pub fn android(product: &str, platform: &str) -> Result<Self, Error> {
        let board = match product {
            "alioth" => Self::Alioth,
            "joyeuse" => Self::Joyeuse,
            _ => return Err(Error::UnknownBoard),
        };
        if board.platform() != platform {
            return Err(Error::ConflictingIdentity);
        }
        Ok(board)
    }

    /// Root model plus NUL-separated DT compatibles, including the stock
    /// Joyeuse DT whose board name occurs only in the model.
    pub fn from_dt(model: &str, compatible: &str) -> Result<Self, Error> {
        let has = |b: Self| {
            model
                .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .any(|v| v.eq_ignore_ascii_case(b.name()))
                || compatible
                    .split('\0')
                    .any(|v| v == b.name() || v == b.compatible())
        };
        let (board, other) = match (has(Self::Alioth), has(Self::Joyeuse)) {
            (true, false) => (Self::Alioth, Self::Joyeuse),
            (false, true) => (Self::Joyeuse, Self::Alioth),
            (true, true) => return Err(Error::ConflictingIdentity),
            _ => return Err(Error::UnknownBoard),
        };
        for value in compatible.split('\0') {
            let family = value.strip_prefix("qcom,").unwrap_or("");
            if value == other.soc_compatible()
                || family == other.platform()
                || family
                    .strip_prefix(other.platform())
                    .is_some_and(|s| s.starts_with('-'))
                || (value.starts_with("xiaomi,") && value != board.compatible())
            {
                return Err(Error::ConflictingIdentity);
            }
        }
        Ok(board)
    }
}

/// Android's observed CPU IDs and Linux memory total. The latter is not a
/// freestanding allocator budget. Both supported phones have eight CPU IDs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inventory {
    pub board: Board,
    present: u8,
    online: u8,
    pub linux_bytes: u64,
}

fn mask(list: &str) -> Result<u8, Error> {
    let mut result = 0u8;
    for range in list.split(',') {
        let (lo, hi) = range.split_once('-').unwrap_or((range, range));
        let parse = |s: &str| match s.as_bytes() {
            [id @ b'0'..=b'7'] => Ok(*id - b'0'),
            _ => Err(Error::InvalidCpus),
        };
        let (lo, hi) = (parse(lo)?, parse(hi)?);
        if hi < lo {
            return Err(Error::InvalidCpus);
        }
        for n in lo..=hi {
            let bit = 1 << n;
            if result & bit != 0 {
                return Err(Error::InvalidCpus);
            }
            result |= bit;
        }
    }
    Ok(result)
}

impl Inventory {
    pub fn android(
        product: &str,
        platform: &str,
        present: &str,
        online: &str,
        kib: u64,
    ) -> Result<Self, Error> {
        let board = Board::android(product, platform)?;
        let (present, online) = (mask(present)?, mask(online)?);
        if online & !present != 0 {
            return Err(Error::InvalidCpus);
        }
        let linux_bytes = kib
            .checked_mul(1024)
            .filter(|&n| n > 0)
            .ok_or(Error::InvalidMemory)?;
        Ok(Self {
            board,
            present,
            online,
            linux_bytes,
        })
    }
    pub fn present_count(self) -> u32 {
        self.present.count_ones()
    }
    pub fn online_count(self) -> u32 {
        self.online.count_ones()
    }
}

impl CpuTopology for Inventory {
    fn cores(&self, out: &mut [CoreInfo]) -> usize {
        let mut used = 0;
        for cpu in 0..8 {
            if used == out.len() {
                break;
            }
            if self.online & (1 << cpu) != 0 {
                out[used] = CoreInfo {
                    cpu,
                    ..CoreInfo::default()
                };
                used += 1;
            }
        }
        used
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn distinct_identifiers() {
        assert_eq!(
            Board::from_dt(
                "wcd937x Audio Codec AB IDP JOYEUSE",
                "qcom,atoll-ab-idp\0qcom,atoll-ab\0qcom,idp"
            ),
            Ok(Board::Joyeuse)
        );
        assert_eq!(
            Board::from_dt("", "xiaomi,alioth\0qcom,kona"),
            Ok(Board::Alioth)
        );
        for (model, compat) in [
            ("POCO F3", "qcom,kona"),
            ("joyeuse_alt", "qcom,sm7125"),
            ("alioth", "xiaomi,joyeuse"),
            ("joyeuse", "qcom,kona"),
            ("joyeuse", "xiaomi,gram"),
        ] {
            assert!(Board::from_dt(model, compat).is_err());
        }
        assert!(Board::android("joyeuse", "kona").is_err());
        assert!(Board::android("miatoll", "atoll").is_err());
    }
    #[test]
    fn sparse_cpus_and_invalid_records() {
        let read = |list, kib| Inventory::android("joyeuse", "atoll", "0-6", list, kib);
        let i = read("0,2-3,6", 1024).unwrap();
        assert_eq!(
            (i.linux_bytes, i.online_count(), i.present_count()),
            (1048576, 4, 7)
        );
        let mut rows = [CoreInfo::default(); 3];
        assert_eq!(i.cores(&mut rows), 3);
        assert_eq!(rows.map(|c| c.cpu), [0, 2, 3]);
        assert!(rows
            .iter()
            .all(|c| c.mpidr.is_none() && c.cluster.is_none()));
        for invalid in ["", "0,0", "1-2,2", "3-2", "0-8", "0,7", "3-", "999"] {
            assert!(read(invalid, 1).is_err());
        }
        assert!(read("0", u64::MAX).is_err());
        assert!(read("0", 0).is_err());
    }
}
