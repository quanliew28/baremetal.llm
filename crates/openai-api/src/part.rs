//! An answer as it is made, for a server to send.

use alloc::vec::Vec;

/// The status line and headers of an answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ApiHead {
    pub status: u16,
    pub content_type: &'static str,
    /// For `Retry-After`, in seconds.
    pub retry_after: Option<u32>,
}

/// What is new of one answer.
#[derive(Default)]
pub struct ApiPart {
    /// Given once, before any of the body.
    pub head: Option<ApiHead>,
    pub body: Vec<u8>,
    /// Nothing more will come.
    pub end: bool,
}

impl core::fmt::Debug for ApiPart {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "ApiPart({:?}, {} bytes, {})",
            self.head,
            self.body.len(),
            self.end
        )
    }
}
