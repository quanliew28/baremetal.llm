//! Tap: a small language for apps that a local model writes on the phone.
//!
//! Source is compiled to a [`Program`] of checked instructions, and a
//! [`vm::Vm`] runs it within limits the app cannot change. Neither trusts the
//! source or the bytes: a program that is wrong, endless or hostile ends in a
//! [`Diagnostic`], a [`verify::Invalid`] or a [`vm::Trap`], never in a panic.
//!
//! `docs/self-evolution/LANGUAGE.md` and `BYTECODE.md` say what it means.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod ast;
pub mod builtins;
mod calc;
pub mod compile;
pub mod diagnostic;
pub mod edit;
pub mod lexer;
mod math;
pub mod parser;
pub mod print;
pub mod program;
pub mod value;
pub mod verify;
pub mod vm;
pub mod widgets;

pub use compile::compile;
pub use diagnostic::Diagnostic;
pub use program::Program;
pub use value::Value;
