//! `Sampler::sample_constrained`.

use inference_core::sampler::{Sampler, SamplerConfig, MAX_CONSTRAINED_TESTS};

fn drawn(temperature: f32, top_k: usize, top_p: f32, seed: u64) -> SamplerConfig {
    SamplerConfig {
        temperature,
        top_k,
        top_p,
        seed,
    }
}

/// Logits without order, none far from the others.
fn logits(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i * 7919) % 1009) as f32 / 500.0).collect()
}

/// Allowed ids by falling logit, ties to the lowest id.
fn ranked(logits: &[f32], allowed: impl Fn(u32) -> bool) -> Vec<u32> {
    let mut ids: Vec<u32> = (0..logits.len() as u32).filter(|&i| allowed(i)).collect();
    ids.sort_by(|&a, &b| {
        logits[b as usize]
            .total_cmp(&logits[a as usize])
            .then(a.cmp(&b))
    });
    ids
}

#[test]
fn greedy_takes_the_likeliest_allowed_and_looks_no_further() {
    let logits = logits(5000);
    let mut sampler = Sampler::new(SamplerConfig::GREEDY, 5000);
    for step in [1u32, 3, 7, 97, 1000, 4999] {
        let allowed = |id: u32| id % step == step - 1;
        let order = ranked(&logits, |_| true);
        let mut asked = Vec::new();
        let got = sampler.sample_constrained(&logits, &mut |id| {
            asked.push(id);
            allowed(id)
        });
        assert_eq!(got, ranked(&logits, allowed).first().copied(), "{step}");
        let rank = order.iter().position(|&i| Some(i) == got).unwrap();
        assert_eq!(asked, order[..=rank], "{step}");
    }
}

#[test]
fn nothing_allowed_is_none_after_a_bounded_search() {
    let logits = logits(MAX_CONSTRAINED_TESTS + 5000);
    for config in [SamplerConfig::GREEDY, drawn(1.0, 0, 1.0, 1)] {
        let mut sampler = Sampler::new(config, logits.len());
        let mut asked = 0;
        let got = sampler.sample_constrained(&logits, &mut |_| {
            asked += 1;
            false
        });
        assert_eq!((got, asked), (None, MAX_CONSTRAINED_TESTS));
    }
    let mut sampler = Sampler::new(SamplerConfig::GREEDY, 4);
    assert_eq!(sampler.sample_constrained(&[], &mut |_| true), None);
    let nan = [f32::NAN; 4];
    assert_eq!(sampler.sample_constrained(&nan, &mut |_| true), None);
}

#[test]
fn with_everything_allowed_it_draws_as_sample_does() {
    // Close logits: nothing is under the least weight looked for.
    let logits = logits(500);
    for (top_k, top_p, seed) in [(40, 1.0, 1), (40, 0.9, 2), (5, 0.5, 3), (1, 1.0, 4)] {
        let config = drawn(0.8, top_k, top_p, seed);
        let mut plain = Sampler::new(config, 500);
        let mut held = Sampler::new(config, 500);
        for _ in 0..200 {
            let want = plain.sample(&logits);
            assert_eq!(
                held.sample_constrained(&logits, &mut |_| true),
                Some(want),
                "{config:?}"
            );
        }
    }
}

#[test]
fn drawn_tokens_are_allowed_and_more_than_one() {
    let logits = logits(3000);
    for seed in 1..6 {
        let mut sampler = Sampler::new(drawn(1.5, 0, 1.0, seed), 3000);
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..100 {
            let id = sampler
                .sample_constrained(&logits, &mut |id| id % 11 == 0)
                .unwrap();
            assert_eq!(id % 11, 0);
            seen.insert(id);
        }
        assert!(seen.len() > 1, "{seen:?}");
    }
}

#[test]
fn unlikely_tokens_and_infinities() {
    let mut sampler = Sampler::new(drawn(1.0, 0, 1.0, 9), 5);
    // Far below the best allowed one: never drawn.
    let logits = [30.0, 0.0, 0.0, -50.0, f32::NEG_INFINITY];
    for _ in 0..50 {
        assert_eq!(sampler.sample_constrained(&logits, &mut |_| true), Some(0));
        let got = sampler.sample_constrained(&logits, &mut |id| id == 4);
        assert_eq!(got, Some(4));
    }
    let logits = [0.0, f32::INFINITY, f32::INFINITY, 1.0, 2.0];
    for _ in 0..50 {
        let got = sampler.sample_constrained(&logits, &mut |_| true);
        assert!(matches!(got, Some(1 | 2)), "{got:?}");
    }
}
