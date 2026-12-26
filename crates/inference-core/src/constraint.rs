//! Holds a reply to a form while it is written.

/// Which bytes a reply may go on with. The sampler asks about its candidates
/// from the likeliest down and takes the first that is allowed.
pub trait ByteConstraint {
    /// Changes nothing.
    fn allows(&self, bytes: &[u8]) -> bool;
    /// The reply went on with `bytes`, which were allowed.
    fn accept(&mut self, bytes: &[u8]);
    /// Whether an end token is allowed here.
    fn may_end(&self) -> bool;
    /// Whether only an end token is.
    fn must_end(&self) -> bool;
}
