//! TLS for the HTTP client, over `rustls`. Bytes go in and bytes come out; the
//! caller owns the socket, the clock and the random generator.
//!
//! There is no way to turn certificate checking off. A test that wants its own
//! server makes its own root and passes it in [`Roots::from_der`].
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

mod client;
mod error;
mod provider;
mod roots;

pub use client::{Received, TlsClient, INCOMING_MAX, OUTGOING_MAX, PLAIN_MAX, RECORD_MAX};
pub use error::Error;
pub use provider::{NoRandom, Random, RANDOM_POOL};
pub use roots::Roots;
