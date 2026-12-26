//! Median and spread of a few measurements, and the rule that says whether one
//! plan is really better than another.

use crate::MARGIN_PERCENT;

/// Fewest measured rounds of a comparison. With 7, two equal plans pass the
/// every-round rule below at most once in 128 comparisons; with 5 it would be
/// once in 32.
pub const MIN_REPEATS: u8 = 7;
/// Rounds unless asked otherwise.
pub const DEFAULT_REPEATS: u8 = MIN_REPEATS;
/// Most rounds of a comparison.
pub const MAX_REPEATS: u8 = 15;

/// The median and the median absolute deviation of `n` values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub n: u8,
    pub median: u64,
    pub spread: u64,
}

fn middle(sorted: &[u64]) -> u64 {
    let n = sorted.len();
    let high = sorted.get(n / 2).copied().unwrap_or(0);
    if n % 2 == 1 {
        return high;
    }
    let low = sorted.get((n / 2).wrapping_sub(1)).copied().unwrap_or(high);
    low.midpoint(high)
}

impl Stats {
    /// Of the first [`MAX_REPEATS`] values.
    #[must_use]
    pub fn of(values: &[u64]) -> Stats {
        let mut buffer = [0u64; MAX_REPEATS as usize];
        let n = values.len().min(buffer.len());
        let used = &mut buffer[..n];
        for (to, from) in used.iter_mut().zip(values) {
            *to = *from;
        }
        used.sort_unstable();
        let median = middle(used);
        for v in used.iter_mut() {
            *v = v.abs_diff(median);
        }
        used.sort_unstable();
        Stats {
            n: n as u8,
            median,
            spread: middle(used),
        }
    }
}

/// What a comparison found. `Undecided` counts as "no".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Better,
    Worse,
    Undecided(Why),
}

/// Why a candidate is not called better.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// The gain is not over [`MARGIN_PERCENT`].
    TooSmall,
    /// The gain is not over the spread of the measurements.
    WithinSpread,
    /// The candidate lost or tied in at least one round.
    NotEveryRound,
}

/// Judges `candidate` against `held`, measured in pairs: `pairs[i]` is the two
/// values of round `i`. `Better` needs a median gain over [`MARGIN_PERCENT`]
/// and over both spreads, and a win in every round.
#[must_use]
pub fn judge(pairs: &[(u64, u64)], lower_is_better: bool) -> (Stats, Stats, Verdict) {
    let mut held = [0u64; MAX_REPEATS as usize];
    let mut candidate = [0u64; MAX_REPEATS as usize];
    let n = pairs.len().min(held.len());
    let mut wins = 0;
    let mut losses = 0;
    for (i, &(a, b)) in pairs.iter().take(n).enumerate() {
        if let (Some(h), Some(c)) = (held.get_mut(i), candidate.get_mut(i)) {
            (*h, *c) = (a, b);
        }
        let (win, loss) = if lower_is_better {
            (b < a, b > a)
        } else {
            (b > a, b < a)
        };
        wins += usize::from(win);
        losses += usize::from(loss);
    }
    let a = Stats::of(held.get(..n).unwrap_or_default());
    let b = Stats::of(candidate.get(..n).unwrap_or_default());
    let (gain, loss) = if lower_is_better {
        (
            a.median.saturating_sub(b.median),
            b.median.saturating_sub(a.median),
        )
    } else {
        (
            b.median.saturating_sub(a.median),
            a.median.saturating_sub(b.median),
        )
    };
    let over_margin =
        |d: u64| u128::from(d) * 100 > u128::from(a.median) * u128::from(MARGIN_PERCENT);
    let spread = a.spread.max(b.spread);
    let verdict = if n < usize::from(MIN_REPEATS) {
        Verdict::Undecided(Why::NotEveryRound)
    } else if over_margin(loss) && loss > spread && losses == n {
        Verdict::Worse
    } else if !over_margin(gain) && !over_margin(loss) {
        Verdict::Undecided(Why::TooSmall)
    } else if !over_margin(gain) {
        // It lost by median, but not in every round or not beyond the spread.
        Verdict::Undecided(Why::NotEveryRound)
    } else if gain <= spread {
        Verdict::Undecided(Why::WithinSpread)
    } else if wins < n {
        Verdict::Undecided(Why::NotEveryRound)
    } else {
        Verdict::Better
    };
    (a, b, verdict)
}
