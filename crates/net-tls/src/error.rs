use core::fmt;

use rustls::CertificateError as Cert;

/// Why a connection cannot be used. None carries data from the connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// No time was given, so dates cannot be checked.
    NoTime,
    NoRandom,
    /// The host is neither a DNS name nor an IP address.
    BadHost,
    /// A root certificate given by the caller cannot be used.
    BadRoot,
    Expired,
    NotYetValid,
    WrongName,
    UnknownIssuer,
    BadSignature,
    /// The certificate is unacceptable in some other way.
    BadCertificate,
    /// A record failed to decrypt: changed on the way, or keys differ.
    BadRecord,
    /// The peer broke the protocol, shares no version or cipher, or sent an alert.
    Protocol,
    /// The transport ended without the peer's close_notify.
    Truncated,
    /// The connection was closed by us.
    Closed,
    NoMemory,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::NoTime => "HTTPS needs the date and time, and none has been set",
            Error::NoRandom => "HTTPS needs a random generator, and none is available",
            Error::BadHost => "the server name is not valid",
            Error::BadRoot => "a root certificate cannot be used",
            Error::Expired => "the server's certificate has expired",
            Error::NotYetValid => "the server's certificate is not yet valid (check the date)",
            Error::WrongName => "the server's certificate is for another name",
            Error::UnknownIssuer => "the server's certificate is from an unknown issuer",
            Error::BadSignature => "the server's certificate has a bad signature",
            Error::BadCertificate => "the server's certificate is not acceptable",
            Error::BadRecord => "data from the server was damaged or altered",
            Error::Protocol => "the server did not follow the TLS protocol we accept",
            Error::Truncated => "the connection was cut before it ended properly",
            Error::Closed => "the connection is closed",
            Error::NoMemory => "there is not enough memory for the connection",
        })
    }
}

impl core::error::Error for Error {}

impl From<rustls::Error> for Error {
    fn from(error: rustls::Error) -> Self {
        use rustls::Error as Tls;
        match error {
            Tls::InvalidCertificate(cert) => match cert {
                Cert::Expired | Cert::ExpiredContext { .. } => Error::Expired,
                Cert::NotValidYet | Cert::NotValidYetContext { .. } => Error::NotYetValid,
                Cert::NotValidForName | Cert::NotValidForNameContext { .. } => Error::WrongName,
                Cert::UnknownIssuer => Error::UnknownIssuer,
                Cert::BadSignature => Error::BadSignature,
                _ => Error::BadCertificate,
            },
            Tls::DecryptError => Error::BadRecord,
            Tls::FailedToGetRandomBytes => Error::NoRandom,
            _ => Error::Protocol,
        }
    }
}
