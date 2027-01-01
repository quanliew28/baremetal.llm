//! The chat's web page, served by the phone to the computer at the other end of
//! its USB cable.
//!
//! The phone is a network card with one address and gives the computer another
//! ([`dhcp`]; see [`net`]); it names no router and no name server, so the computer's other
//! connections stay as they are. That is the standalone role; [`net`] also
//! lets the phone be a client of a network, with names and connections out.
//! [`server`] answers HTTP ([`http`]) on smoltcp.
//! Everything but the page itself needs the code that is on the phone's screen.
//! Files are a [`file_share::Volume`] that the caller lends to
//! [`Server::poll_files`]; a whole file is never held here.
//!
//! No hardware and no model here: frames go through [`server::Link`], and what
//! the page asks for is an [`server::Ask`] that the caller answers.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod context;
pub mod http;
pub mod net;
pub mod server;
pub mod v1;

pub use context::Context;
pub use net::dhcp;

pub use net::{
    Conn, ConnError, ConnState, Diagnostics, DnsError, Fault, Net, Role, RoleError, State,
};
pub use server::{
    Ask, Disk, Link, Media, Order, Picture, Server, Ticket, HOST_IP, MAX_PIXELS, MAX_SAMPLES,
    PHONE_IP,
};
mod api;
mod dav;
mod exchange;
mod json;
