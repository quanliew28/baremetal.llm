mod policy_common;
use compute::kv::KvCodec;
use context_memory::caps::{validate, HostFacts};
use context_memory::config::*;
use context_memory::estimate::*;
use context_memory::policy::*;
use context_memory::switch::HistoryFacts;
use context_memory::ContextError;
use policy_common::*;

#[test]
fn full_cache_formula_and_budget() {
    let c = config(ContextPreset::FullKv, 4096);
    let e = estimate(&c, &geometry(), KvCodec::F16).unwrap();
    assert_eq!(e.window, 2 * 4 * 4096 * 2 * 128);
    assert_eq!(e.resident, e.window);
    assert_eq!(e.remaining(e.resident + 5), Ok(5));
    assert!(e.remaining(e.resident - 1).is_err());
    let mut small = c;
    small.params.resident_budget = e.resident - 1;
    assert_eq!(
        estimate(&small, &geometry(), KvCodec::F16),
        Err(ContextError::Budget {
            needed: e.resident,
            allowed: e.resident - 1
        })
    );
}

#[test]
fn overflow_is_an_error() {
    for &p in ContextPreset::ALL {
        let g = ModelGeometry {
            attn_layers: u32::MAX,
            kv_heads: u32::MAX,
            head_dim: u32::MAX,
            ..geometry()
        };
        assert!(
            estimate(&config(p, u64::MAX), &g, KvCodec::F32).is_err(),
            "{p:?}"
        );
    }
}

#[test]
fn estimate_and_fit_stay_in_budget_and_report_their_choice() {
    for budget in BudgetProfile::ALL {
        for preset in [
            ContextPreset::PagedKv,
            ContextPreset::HorizonKv,
            ContextPreset::Hybrid,
        ] {
            let mut c = config(preset, 1 << 20);
            c.params.resident_budget = budget.bytes();
            let e = estimate(&c, &geometry(), KvCodec::F16).unwrap();
            let f = fit(&c, &geometry(), KvCodec::F16).unwrap();
            assert!(e.resident <= budget.bytes() && f.estimate.resident <= budget.bytes());
            assert_eq!(f.config, c);
            assert!(f.page_frames >= u64::from(c.params.top_k_pages));
            assert!(f.history_tokens <= c.params.requested_tokens);
            assert_eq!(f.estimate.storage, 0, "RAM is not storage");
        }
    }
    let mut c = config(ContextPreset::HorizonKv, 1 << 20);
    c.storage = StorageBackend::File;
    let f = fit(&c, &geometry(), KvCodec::F16).unwrap();
    assert_eq!(f.ram_cold_bytes, 0);
    assert!(f.estimate.storage > 0 && f.estimate.storage <= c.params.cold_budget);
}

#[test]
fn profiles_round_trip_and_refuse_damage() {
    let digest = [7; 32];
    for named in NamedProfile::ALL {
        let mut config = named.config();
        config.params.checkpoint_interval = 77;
        config.params.write_budget_per_mtok = u64::MAX;
        let p = Profile::new(named.name(), digest, config).unwrap();
        let bytes = p.encode();
        assert_eq!(Profile::decode(&bytes), Ok(p));
        assert_eq!(p.name(), named.name());
        for i in 0..bytes.len() {
            let mut bad = bytes;
            bad[i] ^= 1;
            assert!(Profile::decode(&bad).is_err(), "byte {i}");
            assert!(Profile::decode(&bytes[..i]).is_err());
        }
    }
    let mut p = Profile::new("x", digest, NamedProfile::Balanced.config()).unwrap();
    p.version = 1;
    assert_eq!(
        Profile::decode(&p.encode()),
        Err(ContextError::Unsupported("profile version"))
    );
    assert!(Profile::new("", digest, p.config).is_err());
    assert!(Profile::new(&"a".repeat(33), digest, p.config).is_err());
}

#[test]
fn balanced_is_quantized_and_fits_the_measured_models() {
    let c = NamedProfile::Balanced.config();
    assert_eq!(c.preset, ContextPreset::QuantizedKv);
    // SmolLM2-135M, Qwen3.5-0.8B and Granite 3.1 1B A400M.
    for (attn_layers, kv_heads, head_dim, native_context, recurrent_bytes) in [
        (30, 3, 64, 8192, 0),
        (6, 2, 256, 262_144, 20_000_000),
        (24, 8, 64, 131_072, 0),
    ] {
        let g = ModelGeometry {
            attn_layers,
            kv_heads,
            head_dim,
            rope_dims: head_dim,
            native_context,
            recurrent_bytes,
            ..geometry()
        };
        let roomy = HostFacts {
            free_ram: 1 << 30,
            ..host()
        };
        assert_eq!(validate(&c, &g, &roomy), Ok(()));
        // The same mode at the length of the profiles with pages does not fit.
        let mut long = c;
        long.params.requested_tokens = 131_072;
        assert!(validate(&long, &g, &roomy).is_err());
    }
}

#[test]
fn decoding_arbitrary_bytes_does_not_panic() {
    let good = Profile::new("n", [0; 32], NamedProfile::Custom.config())
        .unwrap()
        .encode();
    let mut x = 0x9e37_79b9u32;
    for round in 0..4000 {
        let mut buf = good.to_vec();
        for _ in 0..1 + round % 40 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let at = x as usize % buf.len();
            buf[at] = (x >> 8) as u8;
        }
        buf.truncate(x as usize % (PROFILE_BYTES + 1));
        let _ = Profile::decode(&buf);
        let _ = Profile::decode(&good[..PROFILE_BYTES - 1]);
    }
}

#[test]
fn a_profile_is_checked_again_on_another_model() {
    let p = Profile::new("long", [1; 32], NamedProfile::MaximumFidelity.config()).unwrap();
    let small = ModelGeometry {
        native_context: 100_000,
        ..geometry()
    };
    let a = p.apply(&[2; 32], &small, &host()).unwrap();
    assert!(a.other_model);
    let short = ModelGeometry {
        native_context: 16,
        ..geometry()
    };
    assert_eq!(
        p.apply(&[1; 32], &short, &host()).unwrap_err().axis,
        "attention"
    );
}

fn facts(free_ram: u64, tokens: u64, hot: bool) -> AutoFacts {
    AutoFacts {
        host: HostFacts { free_ram, ..host() },
        history: HistoryFacts {
            tokens,
            replayable: true,
            pages_complete: true,
            ..HistoryFacts::default()
        },
        hot,
        session_native: KvCodec::F16,
    }
}

fn start() -> AutoState {
    AutoState {
        current: config(ContextPreset::Auto, 4096),
        switched_at: 0,
    }
}

#[test]
fn auto_is_stable_and_has_two_thresholds() {
    let g = geometry();
    let full = minimum(&config(ContextPreset::FullKv, 4096), &g, KvCodec::F16)
        .unwrap()
        .resident;
    let first = choose(&start(), &facts(full * 2, 0, false), &g);
    assert_eq!(
        (first.config.preset, first.changed),
        (ContextPreset::FullKv, true)
    );
    assert_eq!(first, choose(&start(), &facts(full * 2, 0, false), &g));

    // Short of memory: a cheaper mode, at once.
    let state = AutoState {
        current: first.config,
        switched_at: 0,
    };
    let down = choose(&state, &facts(full * 9 / 10, 10, false), &g);
    assert!(down.changed && down.config.preset != ContextPreset::FullKv);
    assert_eq!(down.config.persistence, Persistence::Disabled);
    assert!(down.reason.contains("loses"), "{}", down.reason);

    // Between the thresholds nothing changes, and soon after a switch neither.
    let state = AutoState {
        current: down.config,
        switched_at: 10,
    };
    let between = full * 100 / 80;
    assert!(!choose(&state, &facts(between, 2000, false), &g).changed);
    assert!(!choose(&state, &facts(full * 4, 20, false), &g).changed);
    // Much room: back up, unless hot.
    assert!(!choose(&state, &facts(full * 4, 2000, true), &g).changed);
    let up = choose(&state, &facts(full * 4, 2000, false), &g);
    assert!(up.changed, "{up:?}");
    assert_eq!(up.config.preset, ContextPreset::FullKv);
}

#[test]
fn auto_never_picks_experiments_or_turns_persistence_on() {
    let g = geometry();
    for free in [0, 1 << 16, 1 << 20, 1 << 23, 1 << 26, 1 << 32] {
        for tokens in [0, 100, 5000] {
            for hot in [false, true] {
                for &p in &[
                    ContextPreset::Auto,
                    ContextPreset::FullKv,
                    ContextPreset::HorizonKv,
                    ContextPreset::SlidingWindow,
                ] {
                    let state = AutoState {
                        current: config(p, 4096),
                        switched_at: 0,
                    };
                    let c = choose(&state, &facts(free, tokens, hot), &g);
                    assert!(!c.reason.is_empty());
                    assert_eq!(c.config.persistence, Persistence::Disabled);
                    assert_ne!(c.config.preset, ContextPreset::Hybrid);
                    assert_eq!(c.changed, c.config != state.current);
                    if hot && c.changed && p != ContextPreset::Auto {
                        let size = |c| minimum(c, &g, KvCodec::F16).unwrap().resident;
                        assert!(size(&c.config) <= size(&state.current));
                    }
                }
            }
        }
    }
}
