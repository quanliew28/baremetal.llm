//! Numbers that are hard to guess by chance, from the boot's seed. They are not
//! secrets against someone who has seen several.

/// SplitMix64.
pub(super) struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Self {
        Random(seed ^ 0x6e65_745f_706f_7274)
    }

    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    /// A source port from the range for passing use.
    pub fn port(&mut self) -> u16 {
        49152 + (self.next() % 16384) as u16
    }
}
