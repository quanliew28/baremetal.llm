//! An HTTP/1.1 client without sockets: requests out, bytes in, events back.
//!
//! The caller owns the connection (plain or TLS) and the clock. A [`Request`]
//! becomes an [`Exchange`]: what [`Exchange::to_send`] gives goes to the
//! connection, what arrives goes to [`Exchange::feed`]. [`Redirects`],
//! [`Retry`] and [`Watch`] decide what happens around one exchange. No body is
//! ever kept here.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

mod chunked;
pub mod error;
pub mod exchange;
pub mod head;
pub mod redirect;
pub mod request;
pub mod retry;
pub mod url;

pub use error::{Error, Phase, Protocol, RedirectFault, TlsFault};
pub use exchange::{Event, Exchange};
pub use head::{ContentRange, Head};
pub use redirect::Redirects;
pub use request::{Body, Method, Request};
pub use retry::{Retry, Timeouts, Watch};
pub use url::{Host, Scheme, Url};
