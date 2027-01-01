//! The page index: a sound bound, deterministic choices, bounded size.

use context_memory::config::RetrievalPolicy as P;
use context_memory::index::PageIndex;
use context_memory::ContextError;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// In `-1..1`, times a power of two in `2^-span..2^span`.
    fn value(&mut self, span: i32) -> f32 {
        let unit = (self.next() % 2_000_001) as f32 / 1_000_000.0 - 1.0;
        let exp = (self.next() % (2 * span as u64 + 1)) as i32 - span;
        unit * (exp as f32).exp2()
    }
    fn vec(&mut self, n: usize, span: i32) -> Vec<f32> {
        (0..n).map(|_| self.value(span)).collect()
    }
}

/// `dot` in `f32` in the orders a kernel may use.
fn dots(q: &[f32], k: &[f32]) -> [f32; 4] {
    let p: Vec<f32> = q.iter().zip(k).map(|(a, b)| a * b).collect();
    let forward = p.iter().fold(0f32, |s, v| s + v);
    let back = p.iter().rev().fold(0f32, |s, v| s + v);
    let mut lanes = [0f32; 4];
    for (i, v) in p.iter().enumerate() {
        lanes[i % 4] += v;
    }
    let fused = q.iter().zip(k).fold(0f32, |s, (a, b)| a.mul_add(*b, s));
    [forward, back, lanes.iter().sum(), fused]
}

fn soundness(rounds: usize, seed: u64) {
    let mut r = Rng(seed);
    for round in 0..rounds {
        let d = [1, 3, 8, 64, 129][round % 5];
        let kv = 1 + round % 2;
        let entries = 1 + round % 4;
        // Wide magnitudes, down to subnormal products, in some rounds.
        let span = [0, 2, 12, 20][round / 5 % 4];
        let shift = if round % 11 == 10 { -130 } else { 0 };
        let scale = (shift as f32).exp2();
        let mut idx = PageIndex::new(1, kv, d, entries).unwrap();
        let mut all = Vec::new();
        for page in 0..7u64 {
            let rows = 1 + (r.next() % 5) as usize;
            let keys: Vec<f32> = r
                .vec(kv * rows * d, span)
                .iter()
                .map(|v| v * scale)
                .collect();
            idx.insert(0, page, rows, &keys).unwrap();
            all.push(keys);
        }
        for _ in 0..4 {
            let q = r.vec(d, span);
            for (page, keys) in all.iter().enumerate() {
                for (h, head) in keys.chunks_exact(keys.len() / kv).enumerate() {
                    let ub = idx.upper_bound(0, page as u64, h, &q).unwrap();
                    for k in head.chunks_exact(d) {
                        for got in dots(&q, k) {
                            assert!(ub >= got, "round {round}: {ub} < {got}");
                        }
                    }
                    // A query along the key is the tightest case.
                    for k in head.chunks_exact(d).take(2) {
                        let ub = idx.upper_bound(0, page as u64, h, k).unwrap();
                        assert!(dots(k, k).iter().all(|&got| ub >= got), "round {round}");
                    }
                }
            }
        }
    }
}

#[test]
fn the_bound_is_never_below_a_dot_product() {
    soundness(600, 1);
}

#[test]
#[ignore = "long sweep"]
fn the_bound_is_never_below_a_dot_product_long() {
    soundness(200_000, 0x1234_5678);
}

#[test]
fn the_bound_is_close_for_a_page_of_one_key() {
    let mut r = Rng(5);
    let mut idx = PageIndex::new(1, 1, 64, 4).unwrap();
    let k = r.vec(64, 0);
    idx.insert(0, 0, 1, &k).unwrap();
    let q = r.vec(64, 0);
    let dot: f32 = q.iter().zip(&k).map(|(a, b)| a * b).sum();
    let ub = idx.upper_bound(0, 0, 0, &q).unwrap();
    // One step of 1/127 per dimension at most.
    let slack: f32 = q.iter().map(|v| v.abs() / 100.0).sum();
    assert!(ub >= dot && ub - dot <= slack, "{ub} {dot}");
}

#[test]
fn keys_that_are_not_finite_count_as_zero_and_huge_ones_are_refused() {
    let mut idx = PageIndex::new(1, 1, 2, 2).unwrap();
    idx.insert(0, 0, 1, &[f32::NAN, f32::INFINITY]).unwrap();
    assert!(idx.upper_bound(0, 0, 0, &[1.0, 1.0]).unwrap() < 1e-30);
    assert_eq!(
        idx.insert(0, 1, 1, &[1e7, 0.0]),
        Err(ContextError::Invalid("key too large to bound"))
    );
    idx.insert(0, 1, 1, &[8e6, -8e6]).unwrap();
    assert!(idx.upper_bound(0, 1, 0, &[1.0, -1.0]).unwrap() >= 1.6e7);
    let q = [f32::INFINITY, 0.0];
    assert_eq!(idx.upper_bound(0, 0, 0, &q), Some(f32::INFINITY));
    let mut out = [0; 2];
    // A query that is not finite still selects only real pages.
    let n = idx.select(0, &q, 1, P::TopK, 2, &mut out);
    assert!(n >= 1 && out[..n].iter().all(|&p| p < 2));
}

#[test]
fn shapes_and_order_are_checked() {
    let mut idx = PageIndex::new(2, 2, 4, 3).unwrap();
    let keys = [0.5; 8];
    assert!(idx.insert(2, 0, 1, &keys).is_err());
    assert!(idx.insert(0, 0, 0, &[]).is_err());
    assert!(idx.insert(0, 0, 2, &keys).is_err());
    assert!(idx.insert(0, 0, usize::MAX, &keys).is_err());
    idx.insert(0, 5, 1, &keys).unwrap();
    assert!(idx.insert(0, 5, 1, &keys).is_err());
    assert!(idx.insert(0, 7, 1, &keys).is_err());
    idx.insert(0, 6, 1, &keys).unwrap();
    idx.insert(1, 0, 1, &keys).unwrap();
    let q = [1.0; 16];
    let mut out = [0; 4];
    let mut sel = |idx: &mut PageIndex, q: &[f32], heads, policy, before| {
        idx.select(0, q, heads, policy, before, &mut out)
    };
    assert_eq!(sel(&mut idx, &q, 4, P::Disabled, 99), 0);
    assert_eq!(sel(&mut idx, &q, 3, P::TopK, 99), 0);
    assert_eq!(sel(&mut idx, &q, 0, P::TopK, 99), 0);
    assert_eq!(sel(&mut idx, &q[..7], 2, P::TopK, 99), 0);
    assert_eq!(sel(&mut idx, &[], 2, P::TopK, 99), 0);
    assert_eq!(sel(&mut idx, &q, 4, P::TopK, 5), 0);
    assert_eq!(sel(&mut idx, &q, 4, P::TopK, 6), 1);
    assert_eq!(idx.select(9, &q, 4, P::TopK, 99, &mut out), 0);
    assert_eq!(idx.select(0, &q, 4, P::TopK, 99, &mut []), 0);
    assert!(PageIndex::new(0, 1, 1, 1).is_err());
    assert!(PageIndex::plan_bytes(usize::MAX, 2, 2, 2).is_err());
}

#[test]
fn bytes_are_planned_exactly_and_never_grow() {
    let plan = PageIndex::plan_bytes(3, 2, 16, 10).unwrap();
    let mut idx = PageIndex::new(3, 2, 16, 10).unwrap();
    assert_eq!(idx.bytes(), plan);
    // The representative costs head_dim bytes per entry and KV head.
    let wider = PageIndex::plan_bytes(3, 2, 17, 10).unwrap();
    assert_eq!(wider - plan, 3 * 11 * 2 * 3 + 3 * 4);
    let mut r = Rng(9);
    for page in 0..500 {
        idx.insert(page as usize % 3, page / 3, 2, &r.vec(64, 1))
            .unwrap();
        assert!(idx.entries(0) <= 10);
    }
    assert_eq!(idx.bytes(), plan);
}

/// `entries` one-hot pages: page `p` holds `strength * e_p`.
fn one_hot(entries: usize, strengths: &[f32]) -> PageIndex {
    let d = strengths.len();
    let mut idx = PageIndex::new(1, 1, d, entries).unwrap();
    for (p, &s) in strengths.iter().enumerate() {
        let mut k = vec![0.0; d];
        k[p] = s;
        idx.insert(0, p as u64, 1, &k).unwrap();
    }
    idx
}

fn chosen(
    idx: &mut PageIndex,
    q: &[f32],
    heads: usize,
    policy: P,
    before: u64,
    k: usize,
) -> Vec<u64> {
    let mut out = vec![u64::MAX; k];
    let n = idx.select(0, q, heads, policy, before, &mut out);
    out.truncate(n);
    out
}

const POLICIES: [P; 7] = [
    P::All,
    P::Recency,
    P::Similarity,
    P::BlockRelevance,
    P::Representative,
    P::TopK,
    P::Adaptive,
];

#[test]
fn scoring_policies_find_the_matching_page() {
    let mut idx = one_hot(16, &[1.0; 8]);
    let mut q = [0.0; 8];
    q[2] = 4.0;
    for policy in &POLICIES[2..] {
        let got = chosen(&mut idx, &q, 1, *policy, 8, 1);
        assert_eq!(got, [2], "{policy:?}");
    }
    assert_eq!(
        chosen(&mut idx, &q, 1, P::All, 8, 8),
        [0, 1, 2, 3, 4, 5, 6, 7]
    );
    assert_eq!(chosen(&mut idx, &q, 1, P::Recency, 6, 2), [4, 5]);
}

#[test]
fn equal_scores_prefer_the_newer_page() {
    let mut idx = one_hot(16, &[1.0; 8]);
    let q = [0.0; 8];
    for policy in POLICIES {
        let got = chosen(&mut idx, &q, 1, policy, 7, 2);
        assert!(
            got.contains(&6) && got.iter().all(|&p| p < 7),
            "{policy:?} {got:?}"
        );
    }
}

#[test]
fn each_query_counts_from_its_own_best() {
    // The second query is weak in absolute terms but has a clear best page.
    let mut idx = one_hot(16, &[1.0, 0.8, 1.0, 1.0]);
    let q = [100.0, 90.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01];
    let got = chosen(&mut idx, &q, 1, P::BlockRelevance, 4, 2);
    assert_eq!(got, [0, 3]);
    // Two KV heads, two attention heads each.
    let mut idx = PageIndex::new(1, 2, 2, 8).unwrap();
    idx.insert(0, 0, 1, &[1.0, 0.0, 0.0, 0.0]).unwrap();
    idx.insert(0, 1, 1, &[0.0, 0.0, 0.0, 1.0]).unwrap();
    idx.insert(0, 2, 1, &[0.0, 0.0, 0.0, 0.0]).unwrap();
    // A head with a zero query would tie every page.
    let q = [9.0, 0.0, 9.0, 0.0, 0.0, 9.0, 0.0, 9.0];
    let got = chosen(&mut idx, &q, 4, P::BlockRelevance, 3, 2);
    assert_eq!(got, [0, 1]);
}

#[test]
fn top_k_takes_both_channels_and_adaptive_drops_the_far_ones() {
    // Page 0 has a wide box: high bound, middle zero. Page 1 is narrow and
    // high in the middle.
    let mut idx = PageIndex::new(1, 1, 1, 8).unwrap();
    idx.insert(0, 0, 2, &[10.0, -10.0]).unwrap();
    idx.insert(0, 1, 1, &[6.0]).unwrap();
    for p in 2..6 {
        idx.insert(0, p, 1, &[-50.0]).unwrap();
    }
    let q = [1.0];
    assert_eq!(chosen(&mut idx, &q, 1, P::BlockRelevance, 6, 1), [0]);
    assert_eq!(chosen(&mut idx, &q, 1, P::Similarity, 6, 1), [1]);
    assert_eq!(chosen(&mut idx, &q, 1, P::TopK, 6, 2), [0, 1]);
    // Three places each; the channels share two pages.
    assert_eq!(chosen(&mut idx, &q, 1, P::TopK, 6, 6), [0, 1, 5]);
    // head_dim 1: the margin is 8, so the pages at -50 are dropped.
    assert_eq!(chosen(&mut idx, &q, 1, P::Adaptive, 6, 6), [0, 1]);
}

#[test]
fn representative_is_a_key_of_the_page() {
    // The middle of the box of page 0 is 5; its keys are mostly 0.
    let mut idx = PageIndex::new(1, 1, 1, 8).unwrap();
    idx.insert(0, 0, 4, &[0.0, 0.0, 0.0, 10.0]).unwrap();
    idx.insert(0, 1, 1, &[3.0]).unwrap();
    assert_eq!(chosen(&mut idx, &[1.0], 1, P::Similarity, 2, 1), [0]);
    assert_eq!(chosen(&mut idx, &[1.0], 1, P::Representative, 2, 1), [1]);
}

#[test]
fn merged_runs_keep_bounds_and_return_their_pages() {
    let mut r = Rng(77);
    let mut idx = PageIndex::new(1, 1, 8, 4).unwrap();
    let mut keys = Vec::new();
    for page in 0..100u64 {
        let k = r.vec(8, 6);
        idx.insert(0, page, 1, &k).unwrap();
        keys.push(k);
        assert_eq!(idx.entries(0), (page as usize + 1).min(4));
        let q = r.vec(8, 2);
        for (p, k) in keys.iter().enumerate() {
            let ub = idx.upper_bound(0, p as u64, 0, &q).unwrap();
            assert!(dots(&q, k).iter().all(|&v| ub >= v), "page {p} of {page}");
        }
    }
    assert_eq!(
        chosen(&mut idx, &[], 1, P::All, 100, 100),
        (0..100).collect::<Vec<_>>()
    );
    let q = r.vec(8, 0);
    for policy in POLICIES {
        for (before, k) in [(100, 5), (37, 9), (1, 3), (0, 3)] {
            let got = chosen(&mut idx, &q, 1, policy, before, k);
            assert!(got.len() <= k, "{policy:?}");
            assert!(got.windows(2).all(|w| w[0] < w[1]), "{policy:?}");
            assert!(got.iter().all(|&p| p < before), "{policy:?}");
            assert_eq!(got.is_empty(), before == 0, "{policy:?}");
            assert_eq!(got, chosen(&mut idx, &q, 1, policy, before, k));
        }
    }
}

#[test]
fn removed_pages_are_not_returned_again() {
    let mut idx = one_hot(3, &[1.0; 12]);
    for cut in [0, 1, 5, 6, 11] {
        idx.remove_before(cut);
        assert_eq!(
            chosen(&mut idx, &[], 1, P::All, 99, 99),
            (cut..12).collect::<Vec<_>>()
        );
    }
    idx.remove_before(50);
    assert_eq!(idx.entries(0), 0);
    idx.insert(0, 90, 1, &[1.0; 12]).unwrap();
}

#[test]
fn a_full_index_of_one_entry_still_takes_pages() {
    let mut idx = one_hot(1, &[1.0; 5]);
    assert_eq!(idx.entries(0), 1);
    assert_eq!(chosen(&mut idx, &[], 1, P::All, 5, 3), [2, 3, 4]);
    // Both channels start at the newest page of the one run.
    assert_eq!(chosen(&mut idx, &[1.0; 5], 1, P::TopK, 5, 3), [3, 4]);
}
