//! `files.list`, `files.search`, `files.read` over the texts the platform
//! lends. A name reaches the platform only if it lists it.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use agent::tools::ToolError;
use agent::Value;
use storage_api::validate_path;

use super::out::{self, int, line, list as array, text};
use super::MAX_RESULT;

/// Files looked at; later ones are not there for the tools.
pub const MAX_FILES: usize = 256;
/// Longest name of a file.
pub const MAX_NAME_BYTES: usize = 96;
/// Bytes of one part of `files.read`.
const PART: usize = 768;
/// Bytes of one file, and of all, that a search reads.
const SEARCHED_FILE: usize = 32 * 1024;
const SEARCHED: usize = 256 * 1024;
const HITS: usize = 8;

/// Text files, read only. Names are relative paths of `[A-Za-z0-9._-]`
/// parts; others are left out.
pub trait TextFiles {
    fn count(&mut self) -> usize;
    /// The name and size of the file at `at`.
    fn entry(&mut self, at: usize) -> Option<(String, u64)>;
    /// Fills the start of `buf` from byte `offset` of a listed file and says
    /// how much; 0 at the end. It may give fewer bytes than fit.
    fn read(&mut self, name: &str, offset: u64, buf: &mut [u8]) -> Result<usize, String>;
}

/// For a platform that lends no files.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoFiles;

impl TextFiles for NoFiles {
    fn count(&mut self) -> usize {
        0
    }
    fn entry(&mut self, _: usize) -> Option<(String, u64)> {
        None
    }
    fn read(&mut self, _: &str, _: u64, _: &mut [u8]) -> Result<usize, String> {
        Err(String::from("there are no files"))
    }
}

fn listed(texts: &mut dyn TextFiles) -> Vec<(String, u64)> {
    (0..texts.count().min(MAX_FILES))
        .filter_map(|at| texts.entry(at))
        .filter(|(name, _)| name.len() <= MAX_NAME_BYTES && validate_path(name).is_ok())
        .collect()
}

/// Up to `most` bytes from `offset`.
fn fill(
    texts: &mut dyn TextFiles,
    name: &str,
    offset: u64,
    most: usize,
) -> Result<Vec<u8>, ToolError> {
    let mut buf = alloc::vec![0; most];
    let mut done = 0;
    while done < most {
        let at = offset.saturating_add(done as u64);
        let rest = buf.get_mut(done..).unwrap_or_default();
        let n = texts
            .read(name, at, rest)
            .map_err(|why| ToolError::Failed(line(&why, 100)))?;
        if n == 0 {
            break;
        }
        done = done.saturating_add(n).min(most);
    }
    buf.truncate(done);
    Ok(buf)
}

pub(super) fn list(texts: &mut dyn TextFiles, input: &Value) -> Result<Value, ToolError> {
    let from = usize::try_from(out::number(input, "from")).unwrap_or(usize::MAX);
    let cut = texts.count() > MAX_FILES;
    let files = listed(texts);
    let count = files.len();
    let shown = files
        .into_iter()
        .skip(from)
        .map(|(name, size)| text(format!("{name} {size}")));
    Ok(out::fit(
        [("files", array(shown)), ("count", int(count))],
        cut,
    ))
}

pub(super) fn search(texts: &mut dyn TextFiles, input: &Value) -> Result<Value, ToolError> {
    let query = out::arg(input, "query")?.to_ascii_lowercase();
    if query.is_empty() {
        return Err(ToolError::BadArgument(String::from("query: it is empty")));
    }
    let mut cut = texts.count() > MAX_FILES;
    let mut left = SEARCHED;
    let mut found: Vec<Value> = Vec::new();
    'files: for (name, size) in listed(texts) {
        let most = usize::try_from(size)
            .unwrap_or(usize::MAX)
            .min(SEARCHED_FILE);
        cut |= size > most as u64;
        if most > left {
            cut = true;
            break;
        }
        left -= most;
        // A file that cannot be read does not end the search.
        let Ok(bytes) = fill(texts, &name, 0, most) else {
            cut = true;
            continue;
        };
        for (number, row) in bytes.split(|&b| b == b'\n').enumerate() {
            let row = String::from_utf8_lossy(row);
            let Some(at) = row.to_ascii_lowercase().find(&query) else {
                continue;
            };
            if found.len() == HITS {
                cut = true;
                break 'files;
            }
            // A little before the words, so that they are shown.
            let mut start = at.saturating_sub(20);
            while !row.is_char_boundary(start) {
                start -= 1;
            }
            let shown = out::prefix(row.get(start..).unwrap_or(""), 80).to_string();
            found.push(text(format!("{name}:{}: {shown}", number + 1)));
        }
    }
    Ok(out::fit([("found", array(found))], cut))
}

pub(super) fn read(texts: &mut dyn TextFiles, input: &Value) -> Result<Value, ToolError> {
    let name = out::arg(input, "name")?;
    let files = listed(texts);
    let Some((name, size)) = files.iter().find(|f| f.0 == name) else {
        let near = agent::registry::Registry::nearest(name, files.iter().map(|f| f.0.as_str()));
        let hint = near.map_or_else(String::new, |n| format!("; nearest is {n}"));
        return Err(ToolError::NotFound(format!(
            "no file \"{}\"{hint}",
            line(name, 40)
        )));
    };
    let offset = out::number(input, "offset").min(*size);
    let bytes = fill(texts, name, offset, PART)?;
    // The offset may be inside a character.
    let skip = bytes
        .iter()
        .take(3)
        .take_while(|&&b| offset > 0 && b & 0xc0 == 0x80)
        .count();
    let bytes = bytes.get(skip..).unwrap_or_default();
    let mut part = match core::str::from_utf8(bytes) {
        Ok(part) => part,
        // Only a character cut off at the end of the part is no fault.
        Err(e) if e.error_len().is_none() && e.valid_up_to() > 0 => {
            core::str::from_utf8(bytes.get(..e.valid_up_to()).unwrap_or_default()).unwrap_or("")
        }
        Err(_) => return Err(ToolError::Failed(String::from("it is not a text file"))),
    };
    let start = offset + skip as u64;
    loop {
        let next = start + part.len() as u64;
        let more = next < *size;
        let mut members = Vec::from([
            ("name", text(name.as_str())),
            ("text", text(part)),
            ("offset", int(start)),
            ("size", int(*size)),
        ]);
        if more && !part.is_empty() {
            members.push(("next", int(next)));
        }
        members.push(("cut", Value::Bool(more)));
        // Shortened here, not by `fit`, so that `next` stays true.
        let value = Value::Object(
            members
                .into_iter()
                .map(|(n, v)| (n.to_string(), v))
                .collect(),
        );
        let over = out::rendered(&value).saturating_sub(MAX_RESULT);
        if over == 0 || part.is_empty() {
            return Ok(value);
        }
        // A byte is written as at most six, so this does not take too much.
        part = out::prefix(part, part.len().saturating_sub(over.div_ceil(6)));
    }
}
