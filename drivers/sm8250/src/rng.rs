//! The chip's hardware random generator (`qrng@793000`, `qcom,msm-rng`).
//!
//! Facts, from mainline Linux v6.12: `drivers/crypto/qcom-rng.c` (`DATA_OUT` at
//! 0, `STATUS` at 4 with `DATA_AVAIL` in bit 0; a word of 0 is an error) and
//! `drivers/clk/qcom/gcc-sm8250.c` (`gcc_prng_ahb_clk`: vote `0x52000` bit 13,
//! halt `0x34004`, `BRANCH_HALT_VOTED`). The phone's device tree says
//! `qcom,no-qrng-config`: earlier firmware has set the generator up, and this
//! driver, like Linux, writes none of its registers.
//!
//! The words are checked as they come: one that repeats, and a bit that never
//! changes in a call, are failures. Such checks find a dead generator, not a
//! weak one. A failure gives no bytes at all; there is no other source.

/// The generator's registers on alioth.
pub const ALIOTH_RNG_BASE: usize = 0x0079_3000;

const DATA_OUT: usize = 0x0;
const STATUS: usize = 0x4;
const DATA_AVAIL: u32 = 1;

const VOTE: usize = 0x52000;
const VOTE_BIT: u32 = 1 << 13;
const HALT: usize = 0x34004;
const CLK_OFF: u32 = 1 << 31;

/// Reads of a status register before giving up.
const POLLS: u32 = 100_000;
/// Words read at least, however few bytes are asked for: the checks need them.
const LEAST_WORDS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RngError {
    /// Its clock did not start.
    Clock,
    /// No word came in time.
    Timeout,
    /// It gave a word of zero, the same word twice, or a bit that is stuck.
    Unhealthy,
}

impl RngError {
    pub fn name(self) -> &'static str {
        match self {
            Self::Clock => "clock",
            Self::Timeout => "timeout",
            Self::Unhealthy => "unhealthy",
        }
    }
}

/// The two register blocks, so that a test can stand in for them.
trait Regs {
    fn rng(&mut self, offset: usize) -> u32;
    fn gcc(&mut self, offset: usize) -> u32;
    fn set_gcc(&mut self, offset: usize, value: u32);
}

struct Mmio {
    rng: usize,
    gcc: usize,
}

impl Regs for Mmio {
    fn rng(&mut self, offset: usize) -> u32 {
        // SAFETY: `fill`'s contract: a mapped device window; the offsets are
        // the two aligned registers above.
        unsafe { crate::mmio::read32(self.rng + offset) }
    }
    fn gcc(&mut self, offset: usize) -> u32 {
        // SAFETY: as above, for the clock controller.
        unsafe { crate::mmio::read32(self.gcc + offset) }
    }
    fn set_gcc(&mut self, offset: usize, value: u32) {
        // SAFETY: as above; only the vote register is written, and only this
        // generator's bit of it differs from what was read.
        unsafe { crate::mmio::write32(self.gcc + offset, value) }
    }
}

/// Fills `out` with random bytes, or with zeros and an error.
///
/// # Safety
/// `rng_base` and `gcc_base` are the identity-mapped device windows of the
/// SM8250's generator and clock controller, and nothing else changes the clock
/// controller's vote register at `0x52000` during the call.
pub unsafe fn fill(rng_base: usize, gcc_base: usize, out: &mut [u8]) -> Result<(), RngError> {
    let mut regs = Mmio {
        rng: rng_base,
        gcc: gcc_base,
    };
    fill_from(&mut regs, out)
}

fn fill_from(regs: &mut impl Regs, out: &mut [u8]) -> Result<(), RngError> {
    let before = regs.gcc(VOTE);
    regs.set_gcc(VOTE, before | VOTE_BIT);
    let on = (0..POLLS).any(|_| regs.gcc(HALT) & CLK_OFF == 0);
    let result = if on {
        read(regs, out)
    } else {
        Err(RngError::Clock)
    };
    if before & VOTE_BIT == 0 {
        let now = regs.gcc(VOTE);
        regs.set_gcc(VOTE, now & !VOTE_BIT);
    }
    if result.is_err() {
        out.fill(0);
    }
    result
}

fn read(regs: &mut impl Regs, out: &mut [u8]) -> Result<(), RngError> {
    let (mut last, mut ones, mut zeros) = (0u32, u32::MAX, u32::MAX);
    let mut chunks = out.chunks_mut(4);
    let mut words = 0;
    loop {
        let chunk = chunks.next();
        if chunk.is_none() && words >= LEAST_WORDS {
            break;
        }
        if !(0..POLLS).any(|_| regs.rng(STATUS) & DATA_AVAIL != 0) {
            return Err(RngError::Timeout);
        }
        let word = regs.rng(DATA_OUT);
        if word == 0 || word == last {
            return Err(RngError::Unhealthy);
        }
        (last, ones, zeros) = (word, ones & word, zeros & !word);
        words += 1;
        if let Some(chunk) = chunk {
            let n = chunk.len();
            chunk.copy_from_slice(&word.to_le_bytes()[..n]);
        }
    }
    // Over 16 words a healthy bit is stuck once in 2^15: over all 32 bits that
    // would refuse one call in a thousand, so two such bits are asked for.
    if ones.count_ones() + zeros.count_ones() > 2 {
        return Err(RngError::Unhealthy);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::vec::Vec;

    struct Fake {
        vote: u32,
        votes: Vec<u32>,
        clock: bool,
        ready: bool,
        state: u64,
        word: fn(u32) -> u32,
    }

    impl Fake {
        fn new(word: fn(u32) -> u32) -> Self {
            Self {
                vote: 0x11,
                votes: Vec::new(),
                clock: true,
                ready: true,
                state: 1,
                word,
            }
        }
    }

    impl Regs for Fake {
        fn rng(&mut self, offset: usize) -> u32 {
            assert_ne!(self.vote & VOTE_BIT, 0, "read without its clock");
            if offset == STATUS {
                return self.ready as u32;
            }
            self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (self.word)((self.state >> 32) as u32)
        }
        fn gcc(&mut self, offset: usize) -> u32 {
            match offset {
                VOTE => self.vote,
                HALT if self.clock && self.vote & VOTE_BIT != 0 => 0,
                HALT => CLK_OFF,
                _ => panic!("register {offset:#x}"),
            }
        }
        fn set_gcc(&mut self, offset: usize, value: u32) {
            assert_eq!(offset, VOTE);
            assert_eq!(value & !VOTE_BIT, 0x11, "another clock's vote changed");
            self.vote = value;
            self.votes.push(value);
        }
    }

    #[test]
    fn every_length_is_filled_and_the_clock_is_given_back() {
        for len in [0, 1, 3, 4, 5, 32, 64, 65, 4096] {
            let mut fake = Fake::new(|w| w);
            let mut out = std::vec![0u8; len];
            assert_eq!(fill_from(&mut fake, &mut out), Ok(()), "{len}");
            assert_eq!(fake.vote, 0x11);
            assert_eq!(fake.votes.len(), 2);
            if len >= 32 {
                assert!(out.iter().filter(|&&b| b == 0).count() < len / 8);
            }
        }
    }

    #[test]
    fn a_vote_that_was_there_stays() {
        let mut fake = Fake::new(|w| w);
        fake.vote |= VOTE_BIT;
        assert_eq!(fill_from(&mut fake, &mut [0; 8]), Ok(()));
        assert_eq!(fake.vote, 0x11 | VOTE_BIT);
    }

    #[test]
    fn a_failure_gives_no_bytes() {
        type Case = (fn(u32) -> u32, bool, bool, RngError);
        let cases: [Case; 5] = [
            (|w| w, false, true, RngError::Clock),
            (|w| w, true, false, RngError::Timeout),
            (|_| 0, true, true, RngError::Unhealthy),
            (|_| 0xdead_beef, true, true, RngError::Unhealthy),
            (|w| w | 0xf0, true, true, RngError::Unhealthy),
        ];
        for (word, clock, ready, error) in cases {
            let mut fake = Fake::new(word);
            (fake.clock, fake.ready) = (clock, ready);
            let mut out = [7u8; 32];
            assert_eq!(fill_from(&mut fake, &mut out), Err(error));
            assert_eq!(out, [0; 32]);
            assert_eq!(fake.vote, 0x11);
        }
    }
}
