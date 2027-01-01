mod policy_common;
use context_memory::caps::*;
use context_memory::config::*;
use policy_common::*;

fn axes(c: &ContextConfig, g: &ModelGeometry, h: &HostFacts) -> Vec<&'static str> {
    check_all(c, g, h).iter().map(|r| r.axis).collect()
}

#[test]
fn registry_has_one_entry_per_preset() {
    for (p, e) in ContextPreset::ALL.iter().zip(&REGISTRY) {
        assert_eq!(*p, e.preset);
        assert!(!e.explanation.is_empty() && !e.trade_off.is_empty());
        assert_eq!(e.experimental, *p == ContextPreset::Hybrid);
    }
}

#[test]
fn every_preset_runs_on_a_capable_host() {
    for &p in ContextPreset::ALL {
        assert_eq!(
            validate(&config(p, 4096), &geometry(), &host()),
            Ok(()),
            "{p:?}"
        );
    }
}

#[test]
fn each_rule_names_its_axis() {
    let (g, h) = (geometry(), host());
    let horizon = config(ContextPreset::HorizonKv, 32_768);
    let has = |c: &ContextConfig, g: &ModelGeometry, h: &HostFacts, axis: &str| {
        assert!(axes(c, g, h).contains(&axis), "{axis}: {:?}", axes(c, g, h));
    };
    let mut c = horizon;
    c.params.page_tokens = 48;
    has(&c, &g, &h, "params.page_tokens");
    let mut c = horizon;
    c.params.window = 128 + c.params.page_tokens - 1;
    has(&c, &g, &h, "params.window");
    c.params.window += 1;
    assert_eq!(validate(&c, &g, &h), Ok(()));

    let paged = ModelGeometry {
        paged_weights: true,
        ..g
    };
    has(&horizon, &paged, &h, "preset");
    assert_eq!(
        validate(&config(ContextPreset::FullKv, 4096), &paged, &h),
        Ok(())
    );

    has(&config(ContextPreset::FullKv, 8193), &g, &h, "attention");

    let mut c = horizon;
    c.storage = StorageBackend::Native;
    has(
        &c,
        &g,
        &HostFacts {
            storage_verified: false,
            ..h
        },
        "storage",
    );
    for s in [StorageBackend::File, StorageBackend::Tiered] {
        c.storage = s;
        has(
            &c,
            &g,
            &HostFacts {
                file_store: false,
                ..h
            },
            "storage",
        );
    }
    let mut c = horizon;
    c.persistence = Persistence::Manual;
    has(
        &c,
        &g,
        &HostFacts {
            persistence_consent: false,
            ..h
        },
        "persistence",
    );
    has(
        &c,
        &g,
        &HostFacts {
            file_store: false,
            ..h
        },
        "persistence",
    );

    let stable = HostFacts {
        experimental: false,
        ..h
    };
    has(
        &config(ContextPreset::Hybrid, 4096),
        &g,
        &stable,
        "experimental",
    );
    let mut c = horizon;
    c.key = KvPrecision::Q4;
    has(&c, &g, &stable, "experimental");

    has(
        &horizon,
        &ModelGeometry { head_dim: 63, ..g },
        &h,
        "precision",
    );
    let mut c = config(ContextPreset::SlidingWindow, 4096);
    c.retrieval = RetrievalPolicy::TopK;
    has(&c, &g, &h, "retrieval");
    has(&horizon, &g, &HostFacts { free_ram: 1, ..h }, "memory");
}

#[test]
fn own_window_and_recurrent_state_run_but_cannot_truncate() {
    let c = config(ContextPreset::HorizonKv, 4096);
    for g in [
        ModelGeometry {
            arch: ArchKind::Lfm3,
            sliding_window: Some(512),
            ..geometry()
        },
        ModelGeometry {
            arch: ArchKind::Qwen35,
            recurrent_bytes: 4096,
            ..geometry()
        },
    ] {
        assert_eq!(validate(&c, &g, &host()), Ok(()));
        assert!(!truncation_possible(&c, &g));
        assert!(truncation_possible(
            &config(ContextPreset::FullKv, 4096),
            &g
        ));
    }
}

/// Every combination of the enum axes: no panic, and no empty text.
#[test]
fn all_combinations() {
    let bare = HostFacts {
        free_ram: 0,
        free_storage: Some(0),
        ..HostFacts::default()
    };
    let hostile = ModelGeometry {
        attn_layers: u32::MAX,
        heads: u32::MAX,
        kv_heads: u32::MAX,
        head_dim: u32::MAX,
        paged_weights: true,
        rope_dims: 0,
        ..geometry()
    };
    let mut c = config(ContextPreset::Custom, u64::MAX);
    let mut n = 0u32;
    for &preset in ContextPreset::ALL {
        for &key in KvPrecision::ALL {
            for &value in KvPrecision::ALL {
                for &attention in AttentionPolicy::ALL {
                    for &storage in StorageBackend::ALL {
                        for &factual in FactualMemory::ALL {
                            for &persistence in Persistence::ALL {
                                for &retrieval in RetrievalPolicy::ALL {
                                    c = ContextConfig {
                                        preset,
                                        key,
                                        value,
                                        attention,
                                        storage,
                                        factual,
                                        persistence,
                                        retrieval,
                                        params: c.params,
                                    };
                                    // One hostile and one ordinary case, in turn.
                                    let (g, h) = if n.is_multiple_of(2) {
                                        (geometry(), bare)
                                    } else {
                                        (hostile, host())
                                    };
                                    n += 1;
                                    let all = check_all(&c, &g, &h);
                                    assert!(all.len() < MAX_REFUSALS);
                                    assert_eq!(validate(&c, &g, &h).err(), all.first());
                                    for r in all.iter() {
                                        assert!(
                                            !r.axis.is_empty()
                                                && !r.reason.is_empty()
                                                && !r.remedy.is_empty()
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert_eq!(n, 129_600);
}
