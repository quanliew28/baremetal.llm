use exec_planner::*;

const ID: Identity<'static> = Identity {
    device: "hosted-android",
    cpu: "0:378,4:871,7:1024 neon dotprod",
    model: "547308096-0123456789abcdef",
    quantization: "q4_k,q6_k",
    kernels: "1",
    runtime: "0.1.0 abc1234",
};
const PLAN: Plan = Plan {
    prefill_workers: 6,
    decode_workers: 3,
    batch: 128,
    fast_kquant: true,
};

fn stored() -> Vec<u8> {
    let mut out = [0u8; MAX_PROFILE_BYTES];
    let n = encode(&ID, PLAN, &mut out).unwrap();
    out[..n].to_vec()
}

#[test]
fn a_profile_comes_back_as_stored() {
    assert_eq!(decode(&stored(), &ID), Ok(PLAN));
}

#[test]
fn any_changed_identity_discards_the_profile() {
    let file = stored();
    let changes: [(&str, Identity<'_>); 6] = [
        ("device", Identity { device: "x", ..ID }),
        ("cpu", Identity { cpu: "x", ..ID }),
        ("model", Identity { model: "x", ..ID }),
        (
            "quantization",
            Identity {
                quantization: "q4_0",
                ..ID
            },
        ),
        ("kernels", Identity { kernels: "2", ..ID }),
        ("runtime", Identity { runtime: "x", ..ID }),
    ];
    for (field, now) in changes {
        assert_eq!(decode(&file, &now), Err(Reject::Stale(field)));
    }
}

#[test]
fn a_damaged_profile_is_never_used() {
    let file = stored();
    for n in 0..file.len() {
        assert_eq!(decode(&file[..n], &ID), Err(Reject::Damaged), "cut at {n}");
    }
    for at in 0..file.len() {
        for bit in 0..8 {
            let mut bad = file.clone();
            bad[at] ^= 1 << bit;
            // A changed case in the checksum's own digits means the same value.
            assert!(
                decode(&bad, &ID).is_err() || decode(&bad, &ID) == Ok(PLAN),
                "byte {at} bit {bit}"
            );
        }
    }
    let mut long = file.clone();
    long.extend_from_slice(b"x\n");
    assert_eq!(decode(&long, &ID), Err(Reject::Damaged));
    assert_eq!(decode(&[0xff; 64], &ID), Err(Reject::Damaged));
    assert_eq!(
        decode(&vec![b'a'; MAX_PROFILE_BYTES + 1], &ID),
        Err(Reject::Damaged)
    );
}

#[test]
fn values_out_of_range_are_neither_stored_nor_read() {
    let mut out = [0u8; MAX_PROFILE_BYTES];
    for bad in [
        Plan { batch: 48, ..PLAN },
        Plan {
            prefill_workers: 0,
            ..PLAN
        },
        Plan {
            decode_workers: MAX_WORKERS + 1,
            ..PLAN
        },
    ] {
        assert_eq!(encode(&ID, bad, &mut out), None);
    }
    let broken = Identity {
        model: "a\nb",
        ..ID
    };
    assert_eq!(encode(&broken, PLAN, &mut out), None);
    assert_eq!(encode(&ID, PLAN, &mut out[..40]), None);
    // A whole file with a correct checksum and a bad value.
    let text = String::from_utf8(stored()).unwrap();
    let body = &text[..text.find("check=").unwrap()].replace("batch=128", "batch=999");
    let file = format!("{body}check={:016x}\n", fnv1a(FNV_SEED, body.as_bytes()));
    assert_eq!(decode(file.as_bytes(), &ID), Err(Reject::Damaged));
}

#[test]
fn manual_choices_win() {
    let manual = Manual {
        decode_workers: Some(1),
        batch: Some(16),
        ..Manual::default()
    };
    assert_eq!(
        PLAN.overridden(manual),
        Plan {
            decode_workers: 1,
            batch: 16,
            ..PLAN
        }
    );
    assert_eq!(PLAN.overridden(Manual::default()), PLAN);
}

const START: Plan = Plan {
    prefill_workers: 4,
    decode_workers: 4,
    batch: 64,
    fast_kquant: false,
};
const ALL: Candidates<'static> = Candidates {
    workers: &[1, 3, 4, 6, 8],
    batches: &BATCHES,
    kquant: true,
};

/// Speeds that favour 6 workers and chunk 128 to read, 3 to write.
fn model_speed(plan: Plan, what: Measure) -> u64 {
    match what {
        Measure::Prefill => {
            1000 - 50 * u64::from(plan.prefill_workers.abs_diff(6))
                + u64::from(plan.batch)
                + u64::from(plan.fast_kquant)
        }
        Measure::Decode => 500 - 50 * u64::from(plan.decode_workers.abs_diff(3)),
    }
}

#[test]
fn tuning_takes_only_clear_gains() {
    let got = tune(START, &ALL, 1_000_000, &mut || 0, &mut |p, m| {
        Some(model_speed(p, m))
    });
    assert!(got.complete);
    // The other kernels are 0.1 % faster here: not enough to switch.
    assert_eq!(
        got.plan,
        Plan {
            prefill_workers: 6,
            decode_workers: 3,
            batch: 128,
            fast_kquant: false
        }
    );
}

#[test]
fn tuning_stops_within_its_budget() {
    use std::cell::Cell;
    let clock = Cell::new(0u64);
    for budget in [0, 50, 100, 450, 1000] {
        clock.set(0);
        let got = tune(START, &ALL, budget, &mut || clock.get(), &mut |p, m| {
            clock.set(clock.get() + 100);
            Some(model_speed(p, m))
        });
        assert!(!got.complete);
        assert!(clock.get() <= budget.next_multiple_of(100), "{budget}");
        assert_eq!(u64::from(got.measured) * 100, clock.get());
        if budget == 0 {
            assert_eq!(got.plan, START);
        }
    }
}

#[test]
fn failed_measurements_leave_the_default() {
    let got = tune(START, &ALL, 1000, &mut || 0, &mut |_, _| None);
    assert_eq!(got.plan, START);
    let got = tune(START, &ALL, 1000, &mut || 0, &mut |p, m| {
        (p == START).then(|| model_speed(p, m))
    });
    assert_eq!(got.plan, START);
}
