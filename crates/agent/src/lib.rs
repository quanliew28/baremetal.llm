//! A local model that uses tools: reads its calls, checks them, runs those it
//! is allowed, gives the results back, and always comes to an end.
//!
//! Nothing here can do anything by itself. The platform hands in a
//! [`tools::Toolbox`] and a [`run::Model`]; what the model writes is only ever
//! text that has to pass [`call`], [`schema`] and [`policy`] first.
//! See `docs/self-evolution/AGENT.md` and `TOOLS.md`.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod call;
mod context;
pub mod grammar;
pub mod history;
pub mod policy;
pub mod registry;
pub mod run;
pub mod schema;
pub mod stream;
pub mod system;
pub mod tools;

pub use openai_api::json::{self, Value};
