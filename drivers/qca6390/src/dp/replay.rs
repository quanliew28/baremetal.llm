//! Packet numbers of group-addressed frames, which the hardware does not
//! check. A small window, as the frames of one key may come by more than one
//! ring.

const WINDOW: u64 = 64;

#[derive(Clone, Copy, Debug)]
pub(super) struct Window {
    highest: u64,
    /// Bit `n`: `highest - n` has been seen.
    seen: u64,
}

impl Window {
    /// Nothing up to `counter`, the group key's in message 3, is new.
    pub fn new(counter: u64) -> Window {
        Window {
            highest: counter,
            seen: !0,
        }
    }

    /// Whether `pn` has not been taken before; if so it now has.
    pub fn take(&mut self, pn: u64) -> bool {
        if pn > self.highest {
            let ahead = pn - self.highest;
            self.seen = if ahead < WINDOW {
                self.seen << ahead
            } else {
                0
            } | 1;
            self.highest = pn;
            return true;
        }
        let behind = self.highest - pn;
        if behind >= WINDOW || self.seen & 1 << behind != 0 {
            return false;
        }
        self.seen |= 1 << behind;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_number_once_and_nothing_old() {
        let mut w = Window::new(10);
        assert!(!w.take(10) && !w.take(3) && !w.take(0));
        assert!(w.take(11) && !w.take(11));
        assert!(w.take(20) && w.take(15) && !w.take(15) && !w.take(11));
        assert!(w.take(1000) && w.take(937) && !w.take(936) && !w.take(20));
        assert!(w.take(u64::MAX) && !w.take(u64::MAX));
    }
}
