use alloc::borrow::ToOwned;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt;
use core::time::Duration;

use alloc::sync::Arc;
use rustls::client::{Resumption, UnbufferedClientConnection};
use rustls::pki_types::{ServerName, UnixTime};
use rustls::time_provider::TimeProvider;
use rustls::unbuffered::{ConnectionState, EncodeError, UnbufferedStatus};
use rustls::ClientConfig;
use zeroize::Zeroizing;

use crate::provider::{provider, with_pool, Pool};
use crate::{Error, Random, Roots};

/// Bytes held from the peer. Must fit the largest handshake message `rustls`
/// accepts (64 KiB) with its record headers.
pub const INCOMING_MAX: usize = 72 * 1024;
/// `feed_cipher` takes nothing while this much plaintext waits to be read. The
/// buffer can pass it by at most `INCOMING_MAX`.
pub const PLAIN_MAX: usize = 64 * 1024;
/// `feed_cipher` and `send_plain` take nothing while this much waits to be sent.
pub const OUTGOING_MAX: usize = 64 * 1024;
/// The most `send_plain` takes in one call: one TLS record.
pub const RECORD_MAX: usize = 16 * 1024;
/// Room for a record's header and authentication tag.
const RECORD_OVERHEAD: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Received {
    Data(usize),
    /// Nothing yet.
    Nothing,
    /// The peer ended the stream properly; all of it has been read.
    End,
}

#[derive(Debug)]
struct FixedTime(u64);

impl TimeProvider for FixedTime {
    fn current_time(&self) -> Option<UnixTime> {
        Some(UnixTime::since_unix_epoch(Duration::from_secs(self.0)))
    }
}

/// What a call into `rustls` is meant to add to the outgoing bytes.
enum Job<'a> {
    Nothing,
    Send(&'a [u8]),
    Close,
}

/// One client connection. Erases its buffers when dropped.
pub struct TlsClient {
    tls: UnbufferedClientConnection,
    pool: Pool,
    incoming: Zeroizing<Vec<u8>>,
    plain: Zeroizing<Vec<u8>>,
    outgoing: Zeroizing<Vec<u8>>,
    connected: bool,
    peer_closed: bool,
    closing: bool,
    error: Option<Error>,
}

impl TlsClient {
    /// Start a connection to `host`, which the certificate must name. The first
    /// bytes to send are then ready in `take_cipher`.
    ///
    /// `unix_time` is used for this connection only. `random` is read once, now.
    pub fn new(
        host: &str,
        roots: &Roots,
        unix_time: Option<u64>,
        random: &mut dyn Random,
    ) -> Result<TlsClient, Error> {
        let time = unix_time.ok_or(Error::NoTime)?;
        let name = ServerName::try_from(host.to_owned()).map_err(|_| Error::BadHost)?;
        let mut pool = Pool::draw(random).map_err(|_| Error::NoRandom)?;

        let mut config =
            ClientConfig::builder_with_details(Arc::new(provider()), Arc::new(FixedTime(time)))
                .with_safe_default_protocol_versions()?
                .with_root_certificates(roots.0.clone())
                .with_no_client_auth();
        config.alpn_protocols = vec![b"http/1.1".to_vec()];
        config.resumption = Resumption::disabled();
        config.require_ems = true;

        let tls = with_pool(&mut pool, || {
            UnbufferedClientConnection::new(Arc::new(config), name)
        })?;
        let mut client = TlsClient {
            tls,
            pool,
            incoming: Zeroizing::new(Vec::new()),
            plain: Zeroizing::new(Vec::new()),
            outgoing: Zeroizing::new(Vec::new()),
            connected: false,
            peer_closed: false,
            closing: false,
            error: None,
        };
        client.drive(Job::Nothing)?;
        Ok(client)
    }

    /// Bytes from the transport. Returns how many were taken: fewer than offered
    /// when `receive_plain` or `take_cipher` must make room first.
    pub fn feed_cipher(&mut self, bytes: &[u8]) -> Result<usize, Error> {
        self.check()?;
        let mut taken = 0;
        while taken < bytes.len() {
            // Nothing after close_notify means anything.
            if self.peer_closed {
                return Ok(bytes.len());
            }
            if self.plain.len() >= PLAIN_MAX || self.outgoing.len() >= OUTGOING_MAX {
                break;
            }
            let room = INCOMING_MAX - self.incoming.len();
            if room == 0 {
                return Err(self.fail(Error::Protocol));
            }
            let part = &bytes[taken..][..room.min(bytes.len() - taken)];
            if self.incoming.try_reserve(part.len()).is_err() {
                return Err(self.fail(Error::NoMemory));
            }
            self.incoming.extend_from_slice(part);
            taken += part.len();
            self.drive(Job::Nothing)?;
        }
        Ok(taken)
    }

    /// Move bytes for the transport into `out`. Still works after an error, to
    /// send the alert that says why.
    pub fn take_cipher(&mut self, out: &mut [u8]) -> usize {
        take_front(&mut self.outgoing, out)
    }

    /// Encrypt the start of `data`. Returns how much was taken: none during the
    /// handshake or while `take_cipher` has a backlog.
    pub fn send_plain(&mut self, data: &[u8]) -> Result<usize, Error> {
        self.check()?;
        if self.closing {
            return Err(Error::Closed);
        }
        if !self.connected || self.outgoing.len() >= OUTGOING_MAX || data.is_empty() {
            return Ok(0);
        }
        let part = &data[..data.len().min(RECORD_MAX)];
        self.drive(Job::Send(part))
    }

    /// Read decrypted bytes. What arrived before an error is given first.
    pub fn receive_plain(&mut self, out: &mut [u8]) -> Result<Received, Error> {
        if !self.plain.is_empty() {
            return Ok(Received::Data(take_front(&mut self.plain, out)));
        }
        if self.peer_closed {
            return Ok(Received::End);
        }
        self.check()?;
        Ok(Received::Nothing)
    }

    /// Queue close_notify. Reading may go on until the peer's own.
    pub fn close(&mut self) {
        if !self.closing && self.error.is_none() && self.connected {
            // A failure is kept in `self.error`.
            let _ = self.drive(Job::Close);
        }
        self.closing = true;
    }

    /// The transport has ended. Without a close_notify first, that is
    /// `Error::Truncated`.
    pub fn transport_ended(&mut self) {
        if !self.peer_closed {
            self.fail(Error::Truncated);
        }
    }

    /// The handshake is done and the certificate has been accepted.
    pub fn is_connected(&self) -> bool {
        self.connected
    }

    pub fn error(&self) -> Option<Error> {
        self.error
    }

    fn check(&self) -> Result<(), Error> {
        self.error.map_or(Ok(()), Err)
    }

    /// Keep the first error.
    fn fail(&mut self, error: Error) -> Error {
        *self.error.get_or_insert(error)
    }

    /// Let `rustls` work until it needs more from the caller. Returns how many
    /// bytes of a `Job::Send` were encrypted.
    fn drive(&mut self, job: Job<'_>) -> Result<usize, Error> {
        let mut pool = core::mem::replace(&mut self.pool, Pool::EMPTY);
        let result = with_pool(&mut pool, || self.run(job));
        self.pool = pool;
        result.map_err(|error| self.fail(error))
    }

    fn run(&mut self, job: Job<'_>) -> Result<usize, Error> {
        let mut failed = None;
        let mut sent = 0;
        // After an error `rustls` may only be asked for what it has queued: its
        // alert. Reading more input would trip an assertion inside it.
        while failed.is_none() || self.tls.wants_write() {
            let UnbufferedStatus { discard, state } =
                self.tls.process_tls_records(&mut self.incoming);
            let mut more = true;
            match state {
                Err(error) => failed = Some(Error::from(error)),
                Ok(ConnectionState::EncodeTlsData(mut data)) => {
                    append(&mut self.outgoing, 0, |out| match data.encode(out) {
                        Ok(n) => Ok(n),
                        Err(EncodeError::InsufficientSize(e)) => Err(Some(e.required_size)),
                        Err(EncodeError::AlreadyEncoded) => Err(None),
                    })?;
                }
                Ok(ConnectionState::TransmitTlsData(data)) => data.done(),
                Ok(_) if failed.is_some() => break,
                Ok(ConnectionState::ReadTraffic(mut data)) => {
                    while let Some(record) = data.next_record() {
                        let payload = record?.payload;
                        self.plain
                            .try_reserve(payload.len())
                            .map_err(|_| Error::NoMemory)?;
                        self.plain.extend_from_slice(payload);
                    }
                }
                Ok(ConnectionState::PeerClosed) => self.peer_closed = true,
                Ok(ConnectionState::WriteTraffic(mut traffic)) => {
                    self.connected = true;
                    match job {
                        Job::Nothing => {}
                        Job::Send(data) => {
                            let size = data.len() + RECORD_OVERHEAD;
                            append(&mut self.outgoing, size, |out| {
                                traffic.encrypt(data, out).map_err(|_| None)
                            })?;
                            sent = data.len();
                        }
                        Job::Close => {
                            append(&mut self.outgoing, RECORD_OVERHEAD, |out| {
                                traffic.queue_close_notify(out).map_err(|_| None)
                            })?;
                        }
                    }
                    more = false;
                }
                Ok(_) => more = false,
            }
            let done = discard.min(self.incoming.len());
            self.incoming.drain(..done);
            if !more {
                break;
            }
        }
        failed.map_or(Ok(sent), Err)
    }
}

/// Let `write` add up to `size` bytes to `buffer`. It may ask once for more.
fn append(
    buffer: &mut Vec<u8>,
    mut size: usize,
    mut write: impl FnMut(&mut [u8]) -> Result<usize, Option<usize>>,
) -> Result<(), Error> {
    let start = buffer.len();
    loop {
        buffer.try_reserve(size).map_err(|_| Error::NoMemory)?;
        buffer.resize(start + size, 0);
        match write(&mut buffer[start..]) {
            Ok(written) => {
                buffer.truncate(start + written);
                return Ok(());
            }
            Err(Some(required)) if required > size => size = required,
            Err(_) => {
                buffer.truncate(start);
                return Err(Error::Protocol);
            }
        }
    }
}

fn take_front(buffer: &mut Vec<u8>, out: &mut [u8]) -> usize {
    let n = buffer.len().min(out.len());
    out[..n].copy_from_slice(&buffer[..n]);
    buffer.drain(..n);
    n
}

impl fmt::Debug for TlsClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TlsClient")
            .field("connected", &self.connected)
            .field("peer_closed", &self.peer_closed)
            .field("error", &self.error)
            .finish_non_exhaustive()
    }
}
