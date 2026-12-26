//! What can go wrong, told apart for a person. No URL, header or secret is in
//! any of these.

use core::fmt;

/// Which wait was too long.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Connect,
    FirstByte,
    Between,
}

/// Why TLS did not come up. The TLS layer says which.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TlsFault {
    /// No time of day, so dates cannot be checked.
    NoClock,
    Expired,
    NotYetValid,
    UnknownIssuer,
    WrongName,
    Handshake,
    Other,
}

/// A response that breaks the rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protocol {
    BadHead,
    HeadTooLong,
    Version,
    /// Both `Content-Length` and `Transfer-Encoding`, or lengths that differ.
    Framing,
    BadLength,
    /// A transfer coding other than `chunked`.
    Coding,
    /// A compressed body that was not asked for.
    Compressed,
    BadChunk,
    TooManyInterim,
    /// 101, which was never asked for.
    Upgrade,
    /// A range other than the one asked for.
    BadRange,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RedirectFault {
    TooMany,
    Loop,
    /// From https to http.
    Downgrade,
    /// A POST or PUT would have been sent again.
    Replay,
    /// No usable `Location`.
    BadTarget,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadUrl,
    /// A request that may not be sent: bad header, too long.
    BadRequest,
    /// The host name could not be looked up: no answer, or the server of
    /// names failed. Worth another try.
    Name,
    /// The server of names says there is no such host.
    NoSuchName,
    Refused,
    Timeout(Phase),
    NoNetwork,
    Tls(TlsFault),
    Status(u16),
    StorageFull,
    /// The connection ended before the response did.
    Interrupted,
    /// The SHA-256 differs from the wanted one.
    Digest,
    Protocol(Protocol),
    Redirect(RedirectFault),
    /// No memory for what was needed.
    Memory,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadUrl => f.write_str("not a usable http or https address"),
            Self::BadRequest => f.write_str("the request cannot be sent"),
            Self::Name => f.write_str("the host name could not be looked up"),
            Self::NoSuchName => f.write_str("there is no host of that name"),
            Self::Refused => f.write_str("the connection was refused"),
            Self::Timeout(Phase::Connect) => f.write_str("connecting took too long"),
            Self::Timeout(Phase::FirstByte) => f.write_str("the server did not answer"),
            Self::Timeout(Phase::Between) => f.write_str("the server stopped sending"),
            Self::NoNetwork => f.write_str("there is no network"),
            Self::Tls(why) => write!(f, "the secure connection failed: {why:?}"),
            Self::Status(code) => write!(f, "the server answered {code}"),
            Self::StorageFull => f.write_str("there is no room left"),
            Self::Interrupted => f.write_str("the connection was cut"),
            Self::Digest => f.write_str("the file is not the one expected"),
            Self::Protocol(why) => write!(f, "the server's answer was wrong: {why:?}"),
            Self::Redirect(why) => write!(f, "a redirect was not followed: {why:?}"),
            Self::Memory => f.write_str("out of memory"),
        }
    }
}

impl core::error::Error for Error {}
