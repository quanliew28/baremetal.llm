//! One request and its response.

use crate::chunked::Chunked;
use crate::head::{Head, MAX_HEAD};
use crate::request::{Body, Method, Request};
use crate::{Error, Protocol};
use alloc::vec::Vec;
use core::fmt;

/// What [`Exchange::supply`] holds of a streamed body.
pub const MAX_SEND_PIECE: usize = 16 * 1024;
/// Responses of status 1xx before the real one.
pub const MAX_INTERIM: u8 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event<'a> {
    /// [`Exchange::head`] has it.
    Head,
    /// The next bytes of the body, inside what was fed.
    Body(&'a [u8]),
    End,
}

enum Framing {
    Length(u64),
    Chunked(Chunked),
    UntilClose,
    Done,
}

enum Reading {
    Head,
    Body(Framing),
    Ended,
    Failed(Error),
}

pub struct Exchange {
    method: Method,
    compressed: bool,
    out: Vec<u8>,
    out_at: usize,
    body: Body,
    /// Bytes of the body handed to `to_send` and not yet sent.
    piece: Vec<u8>,
    piece_at: usize,
    /// Bytes of a whole body sent, or of a streamed one supplied.
    body_at: u64,
    raw: Vec<u8>,
    head: Option<Head>,
    reading: Reading,
    interim: u8,
}

impl fmt::Debug for Exchange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let status = self.head.as_ref().map(|h| h.status);
        write!(f, "Exchange({} {status:?})", self.method.name())
    }
}

impl Exchange {
    pub fn new(request: &Request) -> Result<Exchange, Error> {
        let body = match &request.body {
            Body::Whole(bytes) => {
                let mut copy = Vec::new();
                copy.try_reserve_exact(bytes.len())
                    .map_err(|_| Error::Memory)?;
                copy.extend_from_slice(bytes);
                Body::Whole(copy)
            }
            other => other.clone(),
        };
        Ok(Exchange {
            method: request.method,
            compressed: request.accept_compressed,
            out: request.head_bytes()?,
            out_at: 0,
            body,
            piece: Vec::new(),
            piece_at: 0,
            body_at: 0,
            raw: Vec::new(),
            head: None,
            reading: Reading::Head,
            interim: 0,
        })
    }

    pub fn head(&self) -> Option<&Head> {
        self.head.as_ref()
    }

    pub fn is_done(&self) -> bool {
        matches!(self.reading, Reading::Ended)
    }

    /// What to give the connection next; empty when there is nothing now.
    pub fn to_send(&self) -> &[u8] {
        if self.out_at < self.out.len() {
            return &self.out[self.out_at..];
        }
        // A response that refuses the request ends the sending.
        if self.head.as_ref().is_some_and(|h| h.status >= 300) {
            return &[];
        }
        match &self.body {
            Body::Whole(bytes) => bytes.get(self.body_at as usize..).unwrap_or(&[]),
            _ => &self.piece[self.piece_at..],
        }
    }

    /// The connection took `n` bytes of [`Self::to_send`].
    pub fn sent(&mut self, n: usize) {
        let head = self.out.len() - self.out_at;
        if head > 0 {
            self.out_at += n.min(head);
        } else if matches!(self.body, Body::Whole(_)) {
            self.body_at = self.body_at.saturating_add(n as u64).min(self.body.len());
        } else {
            self.piece_at += n.min(self.piece.len() - self.piece_at);
        }
    }

    /// Bytes of a streamed body that may be supplied now.
    pub fn wanted(&self) -> usize {
        let Body::Streamed(len) = self.body else {
            return 0;
        };
        if self.piece_at < self.piece.len() {
            return 0;
        }
        usize::try_from(len - self.body_at).map_or(MAX_SEND_PIECE, |l| l.min(MAX_SEND_PIECE))
    }

    /// The next bytes of a streamed body; returns how many were taken.
    pub fn supply(&mut self, data: &[u8]) -> Result<usize, Error> {
        let take = self.wanted().min(data.len());
        if take > 0 {
            self.piece.clear();
            self.piece_at = 0;
            self.piece.try_reserve(take).map_err(|_| Error::Memory)?;
            self.piece.extend_from_slice(&data[..take]);
            self.body_at += take as u64;
        }
        Ok(take)
    }

    fn fail<T>(&mut self, error: Error) -> Result<T, Error> {
        self.reading = Reading::Failed(error);
        Err(error)
    }

    /// Takes bytes from the connection: how many, and what they were. Call
    /// again with the rest until it takes nothing and tells nothing. Bytes
    /// after [`Event::End`] are not taken.
    pub fn feed<'a>(&mut self, input: &'a [u8]) -> Result<(usize, Option<Event<'a>>), Error> {
        match &mut self.reading {
            Reading::Failed(error) => Err(*error),
            Reading::Ended => Ok((0, None)),
            Reading::Head => self.feed_head(input).or_else(|e| self.fail(e)),
            Reading::Body(framing) => {
                let step = match framing {
                    Framing::Length(0) | Framing::Done => None,
                    Framing::Length(left) => {
                        let take =
                            usize::try_from(*left).map_or(input.len(), |l| l.min(input.len()));
                        *left -= take as u64;
                        Some(Ok((take, &input[..take])))
                    }
                    Framing::UntilClose => Some(Ok((input.len(), input))),
                    Framing::Chunked(chunked) => {
                        let step = chunked.step(input);
                        match step {
                            Ok((0, _)) if chunked.done() => None,
                            step => Some(step),
                        }
                    }
                };
                match step {
                    None => {
                        self.reading = Reading::Ended;
                        Ok((0, Some(Event::End)))
                    }
                    Some(Ok((used, []))) => Ok((used, None)),
                    Some(Ok((used, body))) => Ok((used, Some(Event::Body(body)))),
                    Some(Err(error)) => self.fail(error),
                }
            }
        }
    }

    /// The connection ended. `End` if that is how this response ends, or if it
    /// was whole already.
    pub fn closed(&mut self) -> Result<Option<Event<'static>>, Error> {
        let whole = match &self.reading {
            Reading::Failed(error) => return Err(*error),
            Reading::Ended => return Ok(None),
            Reading::Head => false,
            Reading::Body(Framing::Chunked(c)) => c.done(),
            Reading::Body(framing) => matches!(
                framing,
                Framing::UntilClose | Framing::Length(0) | Framing::Done
            ),
        };
        if !whole {
            return self.fail(Error::Interrupted);
        }
        self.reading = Reading::Ended;
        Ok(Some(Event::End))
    }

    fn feed_head<'a>(&mut self, input: &'a [u8]) -> Result<(usize, Option<Event<'a>>), Error> {
        for (at, &byte) in input.iter().enumerate() {
            let after_cr = self.raw.last() == Some(&b'\r');
            if byte == 0 || (byte == b'\n') != after_cr {
                return Err(Error::Protocol(Protocol::BadHead));
            }
            if self.raw.len() >= MAX_HEAD {
                return Err(Error::Protocol(Protocol::HeadTooLong));
            }
            self.raw.try_reserve(1).map_err(|_| Error::Memory)?;
            self.raw.push(byte);
            if byte == b'\n' && self.raw.ends_with(b"\r\n\r\n") {
                let head = Head::parse(&self.raw)?;
                self.raw.clear();
                let used = at + 1;
                if head.status == 101 {
                    return Err(Error::Protocol(Protocol::Upgrade));
                }
                if head.status < 200 {
                    self.interim += 1;
                    if self.interim > MAX_INTERIM {
                        return Err(Error::Protocol(Protocol::TooManyInterim));
                    }
                    return Ok((used, None));
                }
                self.reading = Reading::Body(self.framing(&head)?);
                self.head = Some(head);
                self.raw = Vec::new();
                return Ok((used, Some(Event::Head)));
            }
        }
        Ok((input.len(), None))
    }

    fn framing(&self, head: &Head) -> Result<Framing, Error> {
        let length = head.length()?;
        let mut codings = head.all("transfer-encoding");
        let coding = codings.next();
        if let Some(coding) = coding {
            if length.is_some() {
                return Err(Error::Protocol(Protocol::Framing));
            }
            let chunked = coding.eq_ignore_ascii_case("chunked");
            if !chunked || codings.next().is_some() || head.minor == 0 {
                return Err(Error::Protocol(Protocol::Coding));
            }
        }
        if !self.compressed {
            let plain = |v: &str| v.is_empty() || v.eq_ignore_ascii_case("identity");
            if !head.all("content-encoding").all(plain) {
                return Err(Error::Protocol(Protocol::Compressed));
            }
        }
        if self.method == Method::Head || matches!(head.status, 204 | 304) {
            return Ok(Framing::Done);
        }
        Ok(match (coding, length) {
            (Some(_), _) => Framing::Chunked(Chunked::new()),
            (None, Some(n)) => Framing::Length(n),
            (None, None) => Framing::UntilClose,
        })
    }
}

#[cfg(test)]
mod tests;
