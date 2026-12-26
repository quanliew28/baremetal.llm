//! Judging a model from the start of its file, while the rest is still on its
//! way: the same header inspection and refusal rule as for the model list.

use alloc::format;
use alloc::string::String;

use crate::inspect::{inspect, InspectLimits, UNSUPPORTED_ARCH, UNSUPPORTED_TYPE};
use crate::reader::ReadAt;
use crate::{shared, ModelError};

/// Real models have a few thousand tensors at most. A header with more is not
/// judged: checking the shapes of 65536 would hold the caller up too long.
const MAX_TENSORS: u64 = 4096;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Early {
    /// The header is not all there yet.
    More,
    Runs,
    /// Why this engine cannot run the file.
    Cannot(String),
    /// Not a header that can be judged. No reason to stop anything.
    Unknown,
}

/// The first `have` bytes of a file of `total`, read on demand.
struct Start<'a> {
    total: u64,
    have: u64,
    read: &'a mut dyn FnMut(u64, &mut [u8]) -> usize,
    /// Something past `have` was asked for.
    short: bool,
}

impl ReadAt for Start<'_> {
    fn size(&mut self) -> Result<u64, ModelError> {
        Ok(self.total)
    }

    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<usize, ModelError> {
        let there = self.have.saturating_sub(offset);
        let most = usize::try_from(there).map_or(buf.len(), |there| there.min(buf.len()));
        if most == 0 {
            self.short = true;
            return Ok(0);
        }
        Ok((self.read)(offset, &mut buf[..most]).min(most))
    }
}

/// Part number and count, for one file of a model in several.
pub fn part_of(name: &str) -> Option<(u16, u16)> {
    let shard = model_format::parse_shard_file_name(name)?;
    (shard.count > 1).then_some((shard.index, shard.count))
}

/// One look at the header. It starts from the beginning every time, so look
/// again only when a good deal more has come.
pub fn judge(
    name: &str,
    total: u64,
    have: u64,
    read: &mut dyn FnMut(u64, &mut [u8]) -> usize,
) -> Early {
    let limits = InspectLimits {
        max_tensors: MAX_TENSORS,
        ..InspectLimits::default()
    };
    let mut start = Start {
        total,
        have: have.min(total),
        read,
        short: false,
    };
    let info = match inspect(&mut start, &limits) {
        Ok(info) => info,
        Err(_) if start.short => return Early::More,
        Err(_) => return Early::Unknown,
    };
    // A model's own encoders: no model, and wanted all the same.
    if info.arch.as_deref() == Some("clip") {
        return Early::Unknown;
    }
    let part = part_of(name).map(|(part, _)| part);
    // One part has only some of the tensors, and only the first says what they
    // are: nothing else about it can be held against the model.
    let certain = match info.unsupported_reason {
        Some(UNSUPPORTED_TYPE) => true,
        Some(UNSUPPORTED_ARCH) => part.is_none_or(|p| p == 1),
        _ => part.is_none(),
    };
    match shared::refusal(&info) {
        Some(_) if !certain => Early::Runs,
        Some(_) if info.unsupported_reason == Some(UNSUPPORTED_TYPE) => Early::Cannot(format!(
            "This phone cannot run this file: some of its weights are of a type it does not \
             have (most of the file is {}).",
            info.quant
        )),
        Some(why) => Early::Cannot(why),
        None => Early::Runs,
    }
}
