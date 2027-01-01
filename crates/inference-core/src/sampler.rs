//! Token sampling: greedy, temperature, top-k, top-p, with a deterministic
//! seeded PRNG (xorshift64*) so runs are reproducible on every platform.
//!
//! Logit edge-case policy (deterministic, tested): greedy uses strict `>`
//! comparisons, so a NaN at index 0 yields token 0 and other NaNs never win.
//! Stochastic sampling ignores NaN candidates; `+inf` logits share uniform
//! probability when the maximum is `+inf`; `-inf` logits have probability
//! zero unless every candidate is `-inf`, in which case the lowest-id
//! candidate is returned without advancing the PRNG. If all logits are NaN,
//! token `0` is returned.
//! OWNER: Agent D (performance/audit follow-up by Agent G).

use alloc::vec::Vec;

/// Temperatures below this are treated as greedy (`0.0`, negative, `NaN`
/// and tiny positive values that would otherwise overflow `v / T`).
pub const MIN_SAMPLING_TEMPERATURE: f32 = 1e-5;

/// The most candidates [`Sampler::sample_constrained`] asks about for one
/// token. After these it chooses among those it found allowed, if any.
pub const MAX_CONSTRAINED_TESTS: usize = 65_536;
/// How many allowed tokens are drawn from without a `top_k`, and the most
/// with one.
const CONSTRAINED_CHOICES: usize = 64;
const MAX_CONSTRAINED_CHOICES: usize = 256;
/// Allowed tokens this much less likely than the best allowed one are not
/// looked for.
const CONSTRAINED_MIN_WEIGHT: f32 = 1e-4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplerConfig {
    /// Sampling temperature. Values `< 1e-5` (including `0.0`, negative and
    /// `NaN`) decode greedily: argmax with ties to the lowest id, PRNG
    /// unchanged. Positive finite values `>= 1e-5` use shifted softmax
    /// weights `expf((v - max) / temperature)`; `+inf` makes finite logits
    /// uniform.
    pub temperature: f32,
    /// `0` or `> vocab` → disabled (no truncation beyond the candidate set).
    pub top_k: usize,
    /// Top-p nucleus threshold. `<= 0` keeps only the top token; `>= 1` or
    /// non-finite disables truncation.
    pub top_p: f32,
    pub seed: u64,
}

impl SamplerConfig {
    pub const GREEDY: Self = Self {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        seed: 0,
    };
}

#[derive(Debug)]
pub struct Sampler {
    pub config: SamplerConfig,
    state: u64,
    /// Preallocated candidate buffer (`vocab_size`).
    scratch: Vec<(f32, u32)>,
    /// Allowed candidates of a constrained draw.
    choices: Vec<(f32, u32)>,
}

/// Logits [`Sampler::gather_top`] looks at together.
const SCAN: usize = 32;
/// It keeps up to this many times `top_k` candidates before it thins them out.
const TOP_K_BUFFER: usize = 8;

/// Descending logit, ties to the lowest id.
fn best_first(a: &(f32, u32), b: &(f32, u32)) -> core::cmp::Ordering {
    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
}

impl Sampler {
    pub fn new(config: SamplerConfig, vocab_size: usize) -> Self {
        // xorshift64* has a zero fixed point; map seed 0 to a fixed non-zero
        // constant so seed 0 is still deterministic.
        let state = if config.seed == 0 {
            0x9E37_79B9_7F4A_7C15
        } else {
            config.seed
        };
        // Capacity is reserved fallibly on the first sample, not with an
        // infallible `with_capacity(vocab_size)` here (constructor cannot
        // report OOM). The scratch buffer is reused for every later token.
        let _ = vocab_size;
        Self {
            config,
            state,
            scratch: Vec::new(),
            choices: Vec::new(),
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[0, 1)` with 53 random bits.
    fn next_unit_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    fn greedy(logits: &[f32]) -> u32 {
        // Strict `>`: ties keep the lowest id; NaN never compares greater
        // (a NaN at index 0 therefore yields token 0).
        let mut best_id = 0usize;
        let mut best = logits[0];
        for (i, &v) in logits.iter().enumerate().skip(1) {
            if v > best {
                best = v;
                best_id = i;
            }
        }
        best_id as u32
    }

    /// Collects at least the `k` best logits in `scratch`, without most of the
    /// others: once `k` are known, what is below the lowest of them cannot be
    /// among the best, and a long vocabulary is almost all below it. The caller
    /// has reserved `TOP_K_BUFFER * k + SCAN`.
    fn gather_top(&mut self, logits: &[f32], k: usize) {
        let mut floor = f32::NEG_INFINITY;
        for (c, chunk) in logits.chunks(SCAN).enumerate() {
            // No early exit, so that this becomes vector code. A NaN counts as
            // not below and is dropped one by one.
            if chunk.iter().fold(true, |below, &v| below & (v < floor)) {
                continue;
            }
            for (i, &v) in chunk.iter().enumerate() {
                if !v.is_nan() && v >= floor {
                    self.scratch.push((v, (c * SCAN + i) as u32));
                }
            }
            if self.scratch.len() >= TOP_K_BUFFER * k {
                self.scratch.select_nth_unstable_by(k - 1, best_first);
                self.scratch.truncate(k);
                floor = self.scratch[k - 1].0;
            }
        }
    }

    /// Picks the next token from `logits` (not modified).
    ///
    /// `temperature < MIN_SAMPLING_TEMPERATURE` (including `<= 0` and `NaN`)
    /// is greedy. Otherwise candidates are sorted by logit descending (ties
    /// to lowest id), the maximum is subtracted before dividing by
    /// temperature (so tiny positive temperatures cannot overflow), top-k
    /// limits the candidate set, and top-p keeps the shortest prefix whose
    /// cumulative probability is `>= top_p` (at least one token). Returning
    /// a single candidate (top-k=1, top-p<=0, all-zero weights) does not
    /// advance the PRNG.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        let n = logits.len();
        if n == 0 {
            return 0;
        }
        let temp = self.config.temperature;
        if temp.is_nan() || temp < MIN_SAMPLING_TEMPERATURE {
            return Self::greedy(logits);
        }

        let top_k = self.config.top_k;
        let few = top_k > 0 && top_k < logits.len() / (2 * TOP_K_BUFFER);
        let room = if few {
            TOP_K_BUFFER * top_k + SCAN
        } else {
            logits.len()
        };
        self.scratch.clear();
        if self.scratch.try_reserve(room).is_err() {
            // Out of memory: deterministic greedy fallback, no panic/abort.
            return Self::greedy(logits);
        }
        if few {
            self.gather_top(logits, top_k);
        } else {
            for (i, &v) in logits.iter().enumerate() {
                if v.is_nan() {
                    continue;
                }
                self.scratch.push((v, i as u32));
            }
        }
        if self.scratch.is_empty() {
            return 0;
        }
        // Descending logit, ties to the lowest id: a strict total order, so
        // partitioning out the top k and sorting only those yields exactly
        // the prefix a full sort would (49k-entry vocabularies made the full
        // sort the dominant per-token cost).
        let order = best_first;
        let mut limit = self.scratch.len();
        if self.config.top_k > 0 && self.config.top_k < limit {
            limit = self.config.top_k;
            self.scratch.select_nth_unstable_by(limit - 1, order);
            self.scratch[..limit].sort_unstable_by(order);
        } else {
            self.scratch.sort_unstable_by(order);
        }
        let max = self.scratch[0].0;
        let max_is_inf = max == f32::INFINITY;
        let mut total = 0f64;
        for slot in self.scratch.iter_mut().take(limit) {
            let w = if max_is_inf {
                if slot.0 == f32::INFINITY {
                    1.0f32
                } else {
                    0.0f32
                }
            } else if slot.0 == f32::NEG_INFINITY {
                0.0f32
            } else {
                // Max is subtracted before dividing: the argument is <= 0
                // (or -inf), so a tiny positive temperature cannot overflow
                // to NaN and `-inf` underflows to zero via expf's threshold.
                compute::math::expf((slot.0 - max) / temp)
            };
            slot.0 = w;
            total += f64::from(w);
        }
        if total <= 0.0 {
            // All candidate weights are zero (e.g. all logits -inf): best by
            // sort order, deterministic and without advancing the PRNG.
            return self.scratch[0].1;
        }
        let mut cutoff = limit;
        let top_p = self.config.top_p;
        if top_p.is_finite() && top_p < 1.0 {
            if top_p <= 0.0 {
                cutoff = 1;
            } else {
                let mut cum = 0f64;
                for (i, slot) in self.scratch.iter().take(limit).enumerate() {
                    cum += f64::from(slot.0);
                    if cum / total >= f64::from(top_p) {
                        cutoff = i + 1;
                        break;
                    }
                }
            }
        }
        if cutoff <= 1 {
            return self.scratch[0].1;
        }
        let mut kept = 0f64;
        for slot in self.scratch.iter().take(cutoff) {
            kept += f64::from(slot.0);
        }
        if kept <= 0.0 {
            return self.scratch[0].1;
        }
        let target = self.next_unit_f64() * kept;
        let mut cum = 0f64;
        for slot in self.scratch.iter().take(cutoff) {
            cum += f64::from(slot.0);
            if target < cum {
                return slot.1;
            }
        }
        self.scratch[cutoff - 1].1
    }

    /// Like [`Self::sample`], among the tokens `allows` accepts. `allows` is
    /// asked from the likeliest token down, only as far as needed, and about
    /// [`MAX_CONSTRAINED_TESTS`] tokens at most.
    ///
    /// Greedy takes the first allowed token. Otherwise `top_k` (64 if
    /// disabled, 256 at most), temperature and `top_p` apply to the allowed
    /// tokens, and ones less than 1/10000 as likely as the best of them are
    /// left out. NaN logits are never chosen. The PRNG advances only when
    /// there is more than one choice.
    ///
    /// `None` if no token asked about is allowed, or without memory.
    pub fn sample_constrained(
        &mut self,
        logits: &[f32],
        allows: &mut dyn FnMut(u32) -> bool,
    ) -> Option<u32> {
        let temp = self.config.temperature;
        let greedy = temp.is_nan() || temp < MIN_SAMPLING_TEMPERATURE;
        let wanted = if greedy {
            1
        } else if self.config.top_k > 0 {
            self.config.top_k.min(MAX_CONSTRAINED_CHOICES)
        } else {
            CONSTRAINED_CHOICES
        };
        self.scratch.clear();
        self.choices.clear();
        self.scratch.try_reserve(logits.len()).ok()?;
        self.choices.try_reserve(wanted).ok()?;
        for (i, &v) in logits.iter().enumerate() {
            if !v.is_nan() {
                // Adding zero makes -0.0 tie with 0.0.
                self.scratch.push((v + 0.0, i as u32));
            }
        }
        let order = best_first;
        let weight = |v: f32, max: f32| {
            if max == f32::INFINITY {
                f32::from(u8::from(v == f32::INFINITY))
            } else if v == f32::NEG_INFINITY {
                0.0
            } else {
                compute::math::expf((v - max) / temp)
            }
        };
        let count = self.scratch.len();
        let end = count.min(MAX_CONSTRAINED_TESTS);
        let (mut low, mut batch) = (0usize, 16usize);
        'search: while low < end {
            let high = end.min(low.saturating_add(batch));
            if high < count {
                self.scratch[low..].select_nth_unstable_by(high - low - 1, order);
            }
            self.scratch[low..high].sort_unstable_by(order);
            for &(v, id) in &self.scratch[low..high] {
                if let Some(&(max, _)) = self.choices.first() {
                    if weight(v, max) < CONSTRAINED_MIN_WEIGHT {
                        break 'search;
                    }
                }
                if allows(id) {
                    self.choices.push((v, id));
                    if self.choices.len() >= wanted {
                        break 'search;
                    }
                }
            }
            low = high;
            batch = batch.saturating_mul(4);
        }
        let &(max, best) = self.choices.first()?;
        if self.choices.len() == 1 {
            return Some(best);
        }
        let mut total = 0f64;
        for slot in &mut self.choices {
            slot.0 = weight(slot.0, max);
            total += f64::from(slot.0);
        }
        let top_p = self.config.top_p;
        let mut cutoff = self.choices.len();
        if top_p.is_finite() && top_p < 1.0 {
            let mut sum = 0f64;
            for (i, slot) in self.choices.iter().enumerate() {
                sum += f64::from(slot.0);
                if top_p <= 0.0 || sum / total >= f64::from(top_p) {
                    cutoff = i + 1;
                    break;
                }
            }
        }
        let kept: f64 = self
            .choices
            .iter()
            .take(cutoff)
            .map(|s| f64::from(s.0))
            .sum();
        if cutoff <= 1 || kept.is_nan() || kept <= 0.0 {
            return Some(best);
        }
        let target = self.next_unit_f64() * kept;
        let mut sum = 0f64;
        for slot in self.choices.iter().take(cutoff) {
            sum += f64::from(slot.0);
            if target < sum {
                return Some(slot.1);
            }
        }
        self.choices.get(cutoff - 1).map(|s| s.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_argmax_and_ties() {
        let mut s = Sampler::new(SamplerConfig::GREEDY, 4);
        assert_eq!(s.sample(&[0.1, 0.9, 0.2, 0.5]), 1);
        // ties -> lowest id
        assert_eq!(s.sample(&[1.0, 1.0, 0.5, 1.0]), 0);
        assert_eq!(s.sample(&[-5.0, -1.0, -1.0, -2.0]), 1);
        // greedy does not advance PRNG state
        let before = s.state;
        let _ = s.sample(&[0.0, 1.0]);
        assert_eq!(s.state, before);
    }

    #[test]
    fn temperature_top_k_top_p() {
        // top_k = 1 picks the max regardless of seed
        let cfg = SamplerConfig {
            temperature: 1.0,
            top_k: 1,
            top_p: 1.0,
            seed: 7,
        };
        let mut s = Sampler::new(cfg, 4);
        for _ in 0..10 {
            assert_eq!(s.sample(&[0.1, 0.9, 0.2, 0.5]), 1);
        }
        // top_p very small keeps only the top token
        let cfg = SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1e-6,
            seed: 7,
        };
        let mut s = Sampler::new(cfg, 4);
        assert_eq!(s.sample(&[0.1, 0.9, 0.2, 0.5]), 1);
        // top_p excludes the tail: only top 2 candidates possible
        let cfg = SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.75,
            seed: 11,
        };
        let logits = [0.0, 0.0, 0.0, -20.0];
        let mut s = Sampler::new(cfg, 4);
        for _ in 0..100 {
            assert!(s.sample(&logits) < 3);
        }
        // high temperature flattens; low temperature sharpens
        let logits = [0.5f32, 1.0, 0.0];
        let mut sharp = Sampler::new(
            SamplerConfig {
                temperature: 0.01,
                top_k: 0,
                top_p: 1.0,
                seed: 3,
            },
            3,
        );
        for _ in 0..100 {
            assert_eq!(sharp.sample(&logits), 1);
        }
        let mut flat = Sampler::new(
            SamplerConfig {
                temperature: 100.0,
                top_k: 0,
                top_p: 1.0,
                seed: 3,
            },
            3,
        );
        let mut seen = [0usize; 3];
        for _ in 0..3000 {
            seen[flat.sample(&logits) as usize] += 1;
        }
        for c in seen {
            assert!(c > 500, "flat counts {seen:?}");
        }
    }

    #[test]
    fn distribution_with_fixed_seed() {
        let cfg = SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            seed: 42,
        };
        let logits = [0.0f32, 0.0];
        let mut s = Sampler::new(cfg, 2);
        let mut counts = [0usize; 2];
        for _ in 0..20_000 {
            counts[s.sample(&logits) as usize] += 1;
        }
        let d = (counts[0] as f64 - counts[1] as f64).abs() / 20_000.0;
        assert!(d < 0.03, "counts {counts:?}");
        // same seed reproduces the exact sequence
        let mut a = Sampler::new(cfg, 2);
        let mut b = Sampler::new(cfg, 2);
        for _ in 0..64 {
            assert_eq!(a.sample(&logits), b.sample(&logits));
        }
        // weighted distribution: p(0):p(1) should be e^0 : e^-1
        let logits = [0.0f32, -1.0];
        let mut s = Sampler::new(cfg, 2);
        let mut c0 = 0usize;
        let total = 20_000;
        for _ in 0..total {
            if s.sample(&logits) == 0 {
                c0 += 1;
            }
        }
        let expected = 1.0 / (1.0 + (-1.0f64).exp());
        let got = c0 as f64 / total as f64;
        assert!(
            (got - expected).abs() < 0.02,
            "got {got} expected {expected}"
        );
    }

    #[test]
    fn deterministic_prng_sequence() {
        let mut s = Sampler::new(
            SamplerConfig {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                seed: 1,
            },
            1,
        );
        let a: Vec<u64> = (0..4).map(|_| s.next_u64()).collect();
        let mut s2 = Sampler::new(
            SamplerConfig {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                seed: 1,
            },
            1,
        );
        let b: Vec<u64> = (0..4).map(|_| s2.next_u64()).collect();
        assert_eq!(a, b);
        assert!(a.iter().any(|&x| x != 0));
        // seed 0 is mapped to a deterministic non-degenerate stream too
        let mut z = Sampler::new(SamplerConfig::GREEDY, 1);
        let v1 = z.next_u64();
        let v2 = z.next_u64();
        assert_ne!(v1, v2);
    }

    #[test]
    fn tiny_or_negative_temperature_is_greedy() {
        for &temp in &[
            1e-39f32,
            1e-30,
            f32::MIN_POSITIVE,
            1e-6,
            5e-6,
            0.0,
            -0.0,
            -1.0,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            let mut s = Sampler::new(
                SamplerConfig {
                    temperature: temp,
                    top_k: 0,
                    top_p: 1.0,
                    seed: 9,
                },
                2,
            );
            let before = s.state;
            assert_eq!(s.sample(&[1.0, 0.0]), 0, "temp={temp}");
            assert_eq!(s.sample(&[0.0, 1.0]), 1, "temp={temp}");
            assert_eq!(s.state, before, "greedy advanced PRNG for temp={temp}");
        }
        // At the minimum sampling temperature the shifted softmax is finite
        // and still selects the maximum for clearly separated logits.
        let mut s = Sampler::new(
            SamplerConfig {
                temperature: MIN_SAMPLING_TEMPERATURE,
                top_k: 0,
                top_p: 1.0,
                seed: 9,
            },
            2,
        );
        assert_eq!(s.sample(&[1.0, 0.0]), 0);
    }

    #[test]
    fn nan_and_inf_logits_are_deterministic() {
        let mut greedy = Sampler::new(SamplerConfig::GREEDY, 4);
        // A NaN at index 0 poisons the strict comparisons -> token 0.
        assert_eq!(greedy.sample(&[f32::NAN, 1.0, 2.0, 0.0]), 0);
        // Later NaNs never compare greater than the current best.
        assert_eq!(greedy.sample(&[1.0, f32::NAN, 2.0, 0.0]), 2);
        assert_eq!(greedy.sample(&[f32::INFINITY, 1.0, f32::INFINITY]), 0);
        assert_eq!(greedy.sample(&[0.0, f32::INFINITY, f32::INFINITY]), 1);
        assert_eq!(greedy.sample(&[f32::NAN; 4]), 0);
        assert_eq!(greedy.sample(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), 0);

        // NaN logits are excluded from stochastic candidates.
        let cfg = SamplerConfig {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            seed: 5,
        };
        let mut s = Sampler::new(cfg, 3);
        for _ in 0..200 {
            let id = s.sample(&[f32::NAN, 0.0, 0.0]);
            assert!(id == 1 || id == 2, "selected NaN candidate {id}");
        }
        // +inf logits share uniform probability; finite logits get 0.
        let mut s = Sampler::new(cfg, 4);
        let mut seen = [0usize; 4];
        for _ in 0..400 {
            seen[s.sample(&[0.0, f32::INFINITY, f32::INFINITY, -1.0]) as usize] += 1;
        }
        assert_eq!(seen[0], 0);
        assert_eq!(seen[3], 0);
        assert!(seen[1] > 100 && seen[2] > 100, "inf counts {seen:?}");
        // All -inf returns the lowest-id candidate without advancing PRNG.
        let mut s = Sampler::new(cfg, 2);
        let before = s.state;
        assert_eq!(s.sample(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), 0);
        assert_eq!(s.state, before);
        assert_eq!(s.sample(&[f32::NAN, f32::NEG_INFINITY]), 1);
        assert_eq!(s.sample(&[f32::NAN, f32::NAN]), 0);
    }

    #[test]
    fn top_p_zero_and_large_top_k() {
        // top_p = 0 keeps only the top candidate and leaves PRNG untouched.
        let mut s = Sampler::new(
            SamplerConfig {
                temperature: 1.0,
                top_k: 0,
                top_p: 0.0,
                seed: 3,
            },
            4,
        );
        let before = s.state;
        for _ in 0..10 {
            assert_eq!(s.sample(&[0.1, 0.9, 0.2, 0.5]), 1);
        }
        assert_eq!(s.state, before);

        // top_k > vocab is clamped by the candidate count.
        let mut s = Sampler::new(
            SamplerConfig {
                temperature: 1.0,
                top_k: 1000,
                top_p: 1.0,
                seed: 3,
            },
            2,
        );
        let mut seen = [0usize; 2];
        for _ in 0..200 {
            seen[s.sample(&[0.0, 0.0]) as usize] += 1;
        }
        assert!(seen[0] > 50 && seen[1] > 50, "top_k>vocab counts {seen:?}");

        // Non-finite / >=1 top_p disables truncation too.
        for &top_p in &[f32::NAN, f32::INFINITY, 2.0] {
            let mut s = Sampler::new(
                SamplerConfig {
                    temperature: 1.0,
                    top_k: 0,
                    top_p,
                    seed: 3,
                },
                2,
            );
            let mut seen = [0usize; 2];
            for _ in 0..200 {
                seen[s.sample(&[0.0, 0.0]) as usize] += 1;
            }
            assert!(
                seen[0] > 50 && seen[1] > 50,
                "top_p={top_p} counts {seen:?}"
            );
        }
    }

    /// The short way to the `top_k` best takes the same tokens as a full sort,
    /// with ties, both zeros, infinities and NaN among the logits.
    #[test]
    fn gathering_the_top_k_is_a_full_sort() {
        let mut seed = 7u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as u32
        };
        for case in 0..60 {
            let n = 1000 + (next() % 5000) as usize;
            let logits: Vec<f32> = (0..n)
                .map(|i| match (case % 6, next() % 50) {
                    (1, _) => (next() % 9) as f32 - 4.0,
                    (2, 0) => f32::NAN,
                    (2, 1) => f32::NEG_INFINITY,
                    (3, _) => i as f32,
                    (4, _) => -(i as f32),
                    (5, x) if x < 25 => -0.0,
                    (5, _) => 0.0,
                    _ => (next() % 100_000) as f32 / 1e4,
                })
                .collect();
            for k in [1usize, 5, 40] {
                let mut sampler = Sampler::new(
                    SamplerConfig {
                        temperature: 1.0,
                        top_k: k,
                        ..SamplerConfig::GREEDY
                    },
                    n,
                );
                sampler.scratch.clear();
                sampler.scratch.reserve(TOP_K_BUFFER * k + SCAN);
                let room = sampler.scratch.capacity();
                sampler.gather_top(&logits, k);
                assert_eq!(sampler.scratch.capacity(), room, "grew");
                sampler.scratch.sort_unstable_by(best_first);
                let mut all: Vec<(f32, u32)> = logits
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| !v.is_nan())
                    .map(|(i, &v)| (v, i as u32))
                    .collect();
                all.sort_unstable_by(best_first);
                let ids = |s: &[(f32, u32)]| s[..k].iter().map(|x| x.1).collect::<Vec<_>>();
                assert_eq!(ids(&sampler.scratch), ids(&all), "case {case} k {k}");
            }
        }
    }
}
