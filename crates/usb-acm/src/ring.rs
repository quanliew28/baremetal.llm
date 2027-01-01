//! Fixed-capacity byte ring used by the DWC3 driver for console TX
//! (drop-oldest) and USB RX (drop-newest). Pure logic, host-testable.
//!
/// Small byte ring for console TX (drop-oldest) and USB RX (drop-newest).
#[derive(Debug)]
pub struct ByteRing<const N: usize> {
    buf: [u8; N],
    head: usize,
    len: usize,
}

impl<const N: usize> Default for ByteRing<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> ByteRing<N> {
    pub const fn new() -> Self {
        Self {
            buf: [0; N],
            head: 0,
            len: 0,
        }
    }

    pub fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Append one byte, dropping the oldest byte when the ring is full.
    /// Returns `true` when a byte was dropped.
    pub fn push_drop_oldest(&mut self, byte: u8) -> bool {
        if N == 0 {
            return true;
        }
        let mut dropped = false;
        if self.len == N {
            self.head = (self.head + 1) % N;
            self.len -= 1;
            dropped = true;
        }
        let tail = (self.head + self.len) % N;
        self.buf[tail] = byte;
        self.len += 1;
        dropped
    }

    /// Append one byte, dropping the new byte when full (returns false).
    pub fn push_drop_newest(&mut self, byte: u8) -> bool {
        if self.len == N {
            return false;
        }
        let tail = (self.head + self.len) % N;
        self.buf[tail] = byte;
        self.len += 1;
        true
    }

    pub fn pop(&mut self) -> Option<u8> {
        if self.len == 0 {
            return None;
        }
        let byte = self.buf[self.head];
        self.head = (self.head + 1) % N;
        self.len -= 1;
        Some(byte)
    }

    pub fn take_into(&mut self, n: usize, out: &mut [u8]) -> usize {
        let count = n.min(self.len).min(out.len());
        for slot in out.iter_mut().take(count) {
            if let Some(byte) = self.pop() {
                *slot = byte;
            }
        }
        count
    }
}

/// A ring for whole messages to a program, over memory the caller owns:
/// bytes arrive in an interrupt too.
#[derive(Debug)]
pub struct Inbox<'a> {
    bytes: &'a mut [u8],
    head: usize,
    len: usize,
}

impl<'a> Inbox<'a> {
    pub fn new(bytes: &'a mut [u8]) -> Self {
        Self {
            bytes,
            head: 0,
            len: 0,
        }
    }

    /// Drops the byte if there is no room (returns false); messages have a
    /// checksum.
    pub fn push(&mut self, byte: u8) -> bool {
        let size = self.bytes.len();
        if self.len == size {
            return false;
        }
        self.bytes[(self.head + self.len) % size] = byte;
        self.len += 1;
        true
    }

    /// The oldest bytes; how many.
    pub fn take(&mut self, out: &mut [u8]) -> usize {
        let n = out.len().min(self.len);
        for to in &mut out[..n] {
            *to = self.bytes[self.head];
            self.head = (self.head + 1) % self.bytes.len();
        }
        self.len -= n;
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_inbox_keeps_the_order_and_refuses_what_does_not_fit() {
        let mut memory = [0; 3];
        let mut inbox = Inbox::new(&mut memory);
        let mut out = [0; 2];
        assert!(inbox.push(1) && inbox.push(2) && inbox.push(3) && !inbox.push(4));
        assert_eq!((inbox.take(&mut out), out), (2, [1, 2]));
        assert!(inbox.push(5));
        assert_eq!((inbox.take(&mut out), out), (2, [3, 5]));
        assert_eq!(inbox.take(&mut out), 0);
        assert!(!Inbox::new(&mut []).push(1));
    }
}
