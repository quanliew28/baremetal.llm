//! The wire format of the OpenAI-compatible chat API: what the phone's server
//! reads and writes, and what its client sends to a server elsewhere. No
//! sockets and no model; see `docs/phase36/OPENAI-API.md`.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod client;
pub mod error;
pub mod json;
pub mod key;
pub mod part;
pub mod reply;
pub mod request;
pub mod route;
pub mod schedule;
pub mod tools;
