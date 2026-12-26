//! Model downloads that stop, go on and are checked before use.
//!
//! One [`Download`] handles one file at a time over [`net_http`] and into a
//! [`file_share::Volume`]. It owns no connection: [`Download::wants`] names
//! the one to open, and the caller moves the bytes. The file gets its name
//! only when it is whole and checked.
#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

mod download;
mod hf;
mod rate;
mod record;

pub use download::{
    Download, Job, Notice, Origin, Progress, Reason, Report, State, Want, Why, RECORD_STEP,
    REHASH_PIECE,
};
pub use hf::{parse_sha256, resolve_url};
pub use record::{MAX_RECORD, RECORD_SUFFIX};
