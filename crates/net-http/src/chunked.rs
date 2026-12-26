//! The chunked coding, strictly: CRLF only, sizes checked, trailers dropped.

use crate::{Error, Protocol};

pub(crate) const MAX_CHUNK_LINE: u32 = 1024;
pub(crate) const MAX_TRAILERS: u32 = 8192;

const BAD: Error = Error::Protocol(Protocol::BadChunk);

#[derive(Clone, Copy, Debug)]
enum At {
    /// The size's digits; `seen`: at least one.
    Size {
        size: u64,
        seen: bool,
    },
    Extension {
        size: u64,
    },
    SizeLf {
        size: u64,
    },
    Data {
        left: u64,
    },
    DataCr,
    DataLf,
    /// The start of a trailer line, or of the last empty one.
    Trailer,
    TrailerLine,
    TrailerLf,
    LastLf,
    Done,
}

#[derive(Debug)]
pub(crate) struct Chunked {
    at: At,
    line: u32,
    trailers: u32,
}

impl Chunked {
    pub fn new() -> Self {
        Self {
            at: At::Size {
                size: 0,
                seen: false,
            },
            line: 0,
            trailers: 0,
        }
    }

    pub fn done(&self) -> bool {
        matches!(self.at, At::Done)
    }

    /// How many bytes were taken, and the piece of the body among them: it is
    /// the last of those taken.
    pub fn step<'a>(&mut self, input: &'a [u8]) -> Result<(usize, &'a [u8]), Error> {
        let mut used = 0;
        while let Some(&byte) = input.get(used) {
            if let At::Data { left } = self.at {
                let rest = &input[used..];
                let take = usize::try_from(left).map_or(rest.len(), |l| l.min(rest.len()));
                self.at = match left - take as u64 {
                    0 => At::DataCr,
                    left => At::Data { left },
                };
                return Ok((used + take, &rest[..take]));
            }
            if self.done() {
                break;
            }
            used += 1;
            self.byte(byte)?;
        }
        Ok((used, &[]))
    }

    fn byte(&mut self, byte: u8) -> Result<(), Error> {
        self.at = match (self.at, byte) {
            (At::Size { size, seen }, _) if byte.is_ascii_hexdigit() => {
                let digit = char::from(byte).to_digit(16).ok_or(BAD)?;
                self.line(seen)?;
                At::Size {
                    size: size
                        .checked_mul(16)
                        .and_then(|s| s.checked_add(u64::from(digit)))
                        .ok_or(BAD)?,
                    seen: true,
                }
            }
            (At::Size { size, seen: true }, b';') => At::Extension { size },
            (At::Size { size, seen: true }, b'\r') | (At::Extension { size }, b'\r') => {
                At::SizeLf { size }
            }
            (At::Extension { size }, _) if byte == b'\t' || !byte.is_ascii_control() => {
                self.line(true)?;
                At::Extension { size }
            }
            (At::SizeLf { size: 0 }, b'\n') => At::Trailer,
            (At::SizeLf { size }, b'\n') => At::Data { left: size },
            (At::DataCr, b'\r') => At::DataLf,
            (At::DataLf, b'\n') => {
                self.line = 0;
                At::Size {
                    size: 0,
                    seen: false,
                }
            }
            (At::Trailer, b'\r') => At::LastLf,
            (At::Trailer | At::TrailerLine, _) if byte == b'\t' || !byte.is_ascii_control() => {
                self.trailer()?;
                At::TrailerLine
            }
            (At::TrailerLine, b'\r') => At::TrailerLf,
            (At::TrailerLf, b'\n') => {
                self.trailer()?;
                At::Trailer
            }
            (At::LastLf, b'\n') => At::Done,
            _ => return Err(BAD),
        };
        Ok(())
    }

    fn line(&mut self, more: bool) -> Result<(), Error> {
        self.line = if more { self.line + 1 } else { 1 };
        if self.line > MAX_CHUNK_LINE {
            return Err(BAD);
        }
        Ok(())
    }

    fn trailer(&mut self) -> Result<(), Error> {
        self.trailers += 1;
        if self.trailers > MAX_TRAILERS {
            return Err(BAD);
        }
        Ok(())
    }
}
