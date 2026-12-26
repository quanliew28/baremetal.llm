//! The stepping tuner, the stores and the idle runner on a simulated device
//! with seeded noise.

use exec_planner::*;

const ID: Identity<'static> = Identity {
    device: "sim",
    cpu: "8 cores",
    model: "m-1",
    quantization: "q4_0",
    kernels: "1",
    runtime: "test",
};
const START: Plan = Plan {
    prefill_workers: 4,
    decode_workers: 4,
    batch: 64,
    fast_kquant: false,
};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    /// In 0..1.
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Rates depend on the plan; every run has noise, some a long stall, and the
/// device may slow down as it goes on.
struct Device {
    rng: Rng,
    noise: f64,
    /// Chance that a run is slowed to 0.7.
    stalls: f64,
    /// Fraction of speed lost with each run, up to 40 %.
    heating: f64,
    runs: u32,
    temp_mc: Option<i32>,
    /// Speed of a plan, per thousand seconds.
    speed: fn(Plan, Probe) -> f64,
    /// A plan whose tokens come out different.
    wrong: fn(Plan) -> bool,
    now_ms: u64,
}

fn six_write(plan: Plan, what: Probe) -> f64 {
    let writing = 50_000.0 - 8_000.0 * f64::from(plan.decode_workers.abs_diff(6));
    let reading = 90_000.0
        + 300.0 * f64::from(plan.batch)
        + 20_000.0 * f64::from(u8::from(plan.prefill_workers == 6));
    match what {
        Probe::FirstToken => 1e11 / reading,
        Probe::Energy => 1e9 / writing,
        Probe::Prefill | Probe::LongPrefill => reading,
        _ => writing,
    }
}

fn flat(_: Plan, _: Probe) -> f64 {
    40_000.0
}

impl Device {
    fn new(seed: u64, speed: fn(Plan, Probe) -> f64) -> Device {
        Device {
            rng: Rng::new(seed),
            noise: 0.05,
            stalls: 0.03,
            heating: 0.0,
            runs: 0,
            temp_mc: Some(40_000),
            speed,
            wrong: |_| false,
            now_ms: 0,
        }
    }

    fn sample(&mut self, plan: Plan, what: Probe) -> Sample {
        self.runs += 1;
        self.now_ms += 100;
        let slowed = (f64::from(self.runs) * self.heating).min(0.4);
        let mut factor = 1.0 + self.noise * (self.rng.next() + self.rng.next() - 1.0);
        if self.rng.next() < self.stalls {
            factor *= 0.7;
        }
        let mut value = (self.speed)(plan, what) * factor;
        if what.lower_is_better() {
            value /= 1.0 - slowed;
        } else {
            value *= 1.0 - slowed;
        }
        Sample {
            value: value as u64,
            temp_mc: self.temp_mc,
        }
    }

    /// Does one step; the result if there is nothing more.
    fn serve(&mut self, t: &mut Tuner, step: Do) -> Option<Finished> {
        match step {
            Do::Measure { plan, what, .. } => {
                let s = self.sample(plan, what);
                t.measured(Some(s), self.now_ms);
            }
            Do::Check { plan } => {
                self.now_ms += 100;
                t.checked(!(self.wrong)(plan), self.now_ms);
            }
            Do::Finished(done) => return Some(done),
        }
        None
    }

    fn drive(&mut self, t: &mut Tuner) -> Finished {
        for _ in 0..100_000 {
            let step = t.next(self.now_ms);
            if let Some(done) = self.serve(t, step) {
                return done;
            }
        }
        panic!("the tuner does not stop");
    }
}

fn setup<'a>(goal: Goal, workers: &'a [u16]) -> Setup<'a> {
    Setup {
        goal,
        context: ContextClass::Short,
        start: START,
        manual: Manual::default(),
        candidates: Candidates {
            workers,
            batches: &BATCHES,
            kquant: false,
        },
        refused: &[],
        power_reading: false,
        limits: Limits::default(),
    }
}

const WORKERS: &[u16] = &[1, 3, 4, 6, 8];

#[test]
fn the_better_plan_is_found_and_recorded() {
    let mut found = 0;
    for seed in 0..100 {
        let mut t = Tuner::new(&setup(Goal::Throughput, WORKERS)).unwrap();
        let done = Device::new(seed, six_write).drive(&mut t);
        assert_eq!(done.end, End::Done);
        // A stall in one round may hide a gain, never invent one.
        assert!([4, 6].contains(&done.tuned.plan.decode_workers), "{seed}");
        found += u32::from(done.tuned.plan.decode_workers == 6);
        for r in t.records() {
            assert!(r.before_stats.n >= MIN_REPEATS, "{r:?}");
            assert_eq!(r.before_stats.n, r.after_stats.n);
        }
    }
    println!("a 16 % gain found in {found} of 100 tunings");
    assert!(found >= 75, "{found} of 100");
}

#[test]
fn lower_is_better_for_the_first_token() {
    let mut device = Device::new(1, six_write);
    (device.noise, device.stalls) = (0.01, 0.0);
    let mut t = Tuner::new(&setup(Goal::LowLatency, &[4, 6])).unwrap();
    let plan = device.drive(&mut t).tuned.plan;
    assert_eq!((plan.prefill_workers, plan.batch), (6, 128));
    assert_eq!(plan.decode_workers, START.decode_workers);
}

/// How often one comparison of two equal plans promotes the second.
fn false_promotions(repeats: u8, noise: f64, heating: f64) -> u32 {
    let mut promoted = 0;
    for seed in 0..1000 {
        let mut s = setup(Goal::Throughput, &[6]);
        s.limits.repeats = repeats;
        let mut t = Tuner::new(&s).unwrap();
        let mut device = Device::new(seed, flat);
        (device.noise, device.heating) = (noise, heating);
        promoted += u32::from(device.drive(&mut t).tuned.plan != START);
        assert_eq!(t.records().len(), 1);
    }
    promoted
}

#[test]
fn noise_is_not_promoted() {
    for noise in [0.02, 0.10, 0.40] {
        let n = false_promotions(DEFAULT_REPEATS, noise, 0.0);
        println!("noise {noise}: {n} of 1000 equal plans promoted");
        assert!(n <= 10, "noise {noise}: {n}");
    }
}

#[test]
fn a_device_that_heats_up_promotes_nothing_and_still_finds_the_gain() {
    let n = false_promotions(DEFAULT_REPEATS, 0.05, 0.02);
    println!("heating: {n} of 1000 equal plans promoted");
    assert!(n <= 10, "{n}");
    let mut device = Device::new(3, six_write);
    (device.noise, device.heating) = (0.01, 0.005);
    let mut t = Tuner::new(&setup(Goal::Sustained, &[4, 6])).unwrap();
    assert_eq!(device.drive(&mut t).tuned.plan.decode_workers, 6);
}

#[test]
fn goals_refuse_what_they_cannot_measure() {
    assert_eq!(
        Tuner::new(&setup(Goal::Energy, WORKERS)).err(),
        Some(Refused::NotMeasured)
    );
    let mut s = setup(Goal::Energy, &[4, 6]);
    s.power_reading = true;
    let mut t = Tuner::new(&s).unwrap();
    assert_eq!(
        Device::new(1, six_write)
            .drive(&mut t)
            .tuned
            .plan
            .decode_workers,
        6
    );

    for (goal, temp, reason) in [
        (Goal::HotDevice, Some(30_000), Reason::NotHot),
        (Goal::HotDevice, None, Reason::NotHot),
        (Goal::Sustained, None, Reason::NoTemperature),
    ] {
        let mut device = Device::new(1, six_write);
        device.temp_mc = temp;
        let mut t = Tuner::new(&setup(goal, &[4, 6])).unwrap();
        assert_eq!(device.drive(&mut t).tuned.plan, START);
        assert_eq!(t.records()[0].reason, reason);
    }
    let mut device = Device::new(1, six_write);
    device.temp_mc = Some(55_000);
    let mut t = Tuner::new(&setup(Goal::HotDevice, &[4, 6])).unwrap();
    assert_eq!(device.drive(&mut t).tuned.plan.decode_workers, 6);
}

#[test]
fn a_plan_with_other_tokens_is_refused_for_good() {
    let bad = Plan {
        decode_workers: 6,
        ..START
    };
    let mut device = Device::new(2, six_write);
    device.noise = 0.01;
    device.wrong = |p| p.decode_workers == 6;
    let mut t = Tuner::new(&setup(Goal::Throughput, &[4, 6])).unwrap();
    assert_eq!(device.drive(&mut t).tuned.plan, START);
    assert_eq!(t.refused(), [bad]);
    assert_eq!(t.records()[0].decision, Decision::Refused);

    let mut file = [0u8; MAX_REFUSED_BYTES];
    let n = encode_refused(&ID, t.refused(), &mut file).unwrap();
    let stored = decode_refused(&file[..n], &ID).unwrap();
    assert_eq!(stored, [bad]);
    let mut s = setup(Goal::Throughput, &[4, 6]);
    s.refused = &stored;
    let mut t = Tuner::new(&s).unwrap();
    let mut device = Device::new(2, six_write);
    assert_eq!(device.drive(&mut t).tuned.plan, START);
    assert_eq!(device.runs, 0, "a refused plan is not even measured");
}

#[test]
fn what_was_set_by_hand_is_in_every_plan() {
    let manual = Manual {
        decode_workers: Some(2),
        batch: Some(16),
        ..Manual::default()
    };
    for goal in [Goal::Throughput, Goal::LongContext] {
        let mut s = setup(goal, WORKERS);
        s.manual = manual;
        s.candidates.kquant = true;
        let mut t = Tuner::new(&s).unwrap();
        let mut device = Device::new(4, six_write);
        loop {
            let step = t.next(device.now_ms);
            if let Do::Measure { plan, .. } | Do::Check { plan } = step {
                assert_eq!(plan.overridden(manual), plan);
            }
            if let Some(done) = device.serve(&mut t, step) {
                assert_eq!(done.tuned.plan.overridden(manual), done.tuned.plan);
                break;
            }
        }
    }
}

#[test]
fn rounds_go_a_b_b_a_after_a_warm_up_each() {
    let mut t = Tuner::new(&setup(Goal::Throughput, &[6])).unwrap();
    let mut order = String::new();
    let mut device = Device::new(1, flat);
    loop {
        let step = t.next(device.now_ms);
        assert_eq!(t.next(device.now_ms), step, "asking again changes nothing");
        if let Do::Measure { plan, left, .. } = step {
            order.push(if plan == START { 'a' } else { 'b' });
            assert_eq!(left == 0, order.len() <= 2, "{order}");
        }
        if device.serve(&mut t, step).is_some() {
            break;
        }
    }
    assert_eq!(order, "ababbaabbaabbaab");
}

#[test]
fn time_and_measurements_are_bounded() {
    for (budget_ms, max_measurements) in [(0, 600), (1000, 600), (u64::MAX, 7)] {
        let mut s = setup(Goal::Throughput, WORKERS);
        s.limits.budget_ms = budget_ms;
        s.limits.max_measurements = max_measurements;
        let mut t = Tuner::new(&s).unwrap();
        let mut device = Device::new(1, six_write);
        let done = device.drive(&mut t);
        assert_eq!(done.end, End::Budget);
        assert!(!done.tuned.complete);
        assert!(device.now_ms <= budget_ms);
        assert!(done.tuned.measured <= max_measurements);
        assert_eq!(done.tuned.plan, START);
    }
}

#[test]
fn an_interruption_or_cancel_at_any_step_is_safe() {
    let run = |interrupt_at: usize, cancel_at: usize| {
        let mut t = Tuner::new(&setup(Goal::Throughput, &[4, 6])).unwrap();
        let mut device = Device::new(5, six_write);
        device.noise = 0.01;
        for i in 0..200 {
            let step = t.next(device.now_ms);
            if i == cancel_at {
                t.cancel();
                // A late report is ignored.
                t.measured(None, device.now_ms);
                t.checked(true, device.now_ms);
                return (device.drive(&mut t), t);
            }
            if i == interrupt_at {
                t.interrupted();
                t.measured(None, device.now_ms);
                continue;
            }
            if let Some(done) = device.serve(&mut t, step) {
                return (done, t);
            }
        }
        panic!("does not stop");
    };
    // 16 measurements and one check.
    for at in 0..17 {
        let (done, t) = run(at, usize::MAX);
        assert_eq!(done.end, End::Done, "{at}");
        assert_eq!(done.tuned.plan.decode_workers, 6, "{at}");
        assert_eq!(t.records()[0].after_stats.n, DEFAULT_REPEATS);

        let (done, _) = run(usize::MAX, at);
        assert_eq!(done.end, End::Cancelled, "{at}");
        assert_eq!(done.tuned.plan, START, "{at}");
    }
}

#[test]
fn profiles_are_kept_apart_by_goal_and_context() {
    let plan = Plan {
        decode_workers: 6,
        ..START
    };
    let mut file = [0u8; MAX_PROFILE_BYTES];
    let n = encode_goal(&ID, Goal::Sustained, ContextClass::Long, plan, &mut file).unwrap();
    let file = &file[..n];
    let read = |goal, context| decode_goal(file, &ID, goal, context);
    assert_eq!(read(Goal::Sustained, ContextClass::Long), Ok(plan));
    assert_eq!(
        read(Goal::Throughput, ContextClass::Long),
        Err(Reject::Stale("goal"))
    );
    assert_eq!(
        read(Goal::Sustained, ContextClass::Short),
        Err(Reject::Stale("context"))
    );
    let other = Identity { model: "m-2", ..ID };
    assert_eq!(
        decode_goal(file, &other, Goal::Sustained, ContextClass::Long),
        Err(Reject::Stale("model"))
    );

    // The older format.
    let mut old = [0u8; MAX_PROFILE_BYTES];
    let n = encode(&ID, plan, &mut old).unwrap();
    let old = &old[..n];
    for goal in Goal::ALL {
        let got = decode_goal(old, &ID, goal, ContextClass::Medium);
        if matches!(goal, Goal::Throughput | Goal::LowLatency) {
            assert_eq!(got, Ok(plan));
        } else {
            assert_eq!(got, Err(Reject::Stale("goal")));
        }
    }
}

/// Every cut and every flipped bit is damage, or reads as the same thing.
fn strict<T: PartialEq + std::fmt::Debug>(file: &[u8], read: impl Fn(&[u8]) -> Result<T, Reject>) {
    let good = read(file).unwrap();
    for n in 0..file.len() {
        assert_eq!(read(&file[..n]), Err(Reject::Damaged), "cut at {n}");
    }
    for at in 0..file.len() {
        for bit in 0..8 {
            let mut bad = file.to_vec();
            bad[at] ^= 1 << bit;
            let got = read(&bad);
            assert!(
                got == Err(Reject::Damaged) || got.as_ref() == Ok(&good),
                "byte {at} bit {bit}: {got:?}"
            );
        }
    }
    assert_eq!(read(&[0xff; 64]), Err(Reject::Damaged));
    assert_eq!(read(&vec![b'a'; 1 << 16]), Err(Reject::Damaged));
}

#[test]
fn damaged_records_and_stores_are_never_used() {
    let mut device = Device::new(6, six_write);
    let mut t = Tuner::new(&setup(Goal::Throughput, WORKERS)).unwrap();
    device.drive(&mut t);
    assert!(t.records().len() > 2);
    let mut file = vec![0u8; MAX_LOG_BYTES];
    let n = encode_log(&ID, t.records(), &mut file).unwrap();
    assert_eq!(decode_log(&file[..n], &ID).unwrap(), t.records());
    strict(&file[..n], |b| decode_log(b, &ID));
    assert_eq!(
        decode_log(&file[..n], &Identity { device: "x", ..ID }),
        Err(Reject::Stale("device"))
    );
    let shown = t.records()[0].to_string();
    assert!(
        shown.starts_with("throughput (short): read 4 write 4"),
        "{shown}"
    );

    let mut full = vec![0u8; MAX_LOG_BYTES];
    let mut many = vec![t.records()[0]; MAX_EXPERIMENTS + 3];
    for r in &mut many {
        r.before_stats.median = u64::MAX;
        r.after_stats.median = u64::MAX;
    }
    let n = encode_log(&ID, &many, &mut full).unwrap();
    assert_eq!(decode_log(&full[..n], &ID).unwrap().len(), MAX_EXPERIMENTS);

    let mut file = [0u8; MAX_PROFILE_BYTES];
    let n = encode_goal(&ID, Goal::Throughput, ContextClass::Short, START, &mut file).unwrap();
    strict(&file[..n], |b| {
        decode_goal(b, &ID, Goal::Throughput, ContextClass::Short)
    });
    let mut file = [0u8; MAX_REFUSED_BYTES];
    let n = encode_refused(&ID, &[START; MAX_REFUSED], &mut file).unwrap();
    strict(&file[..n], |b| decode_refused(b, &ID));
}

const SAFE: Readings = Readings {
    quiet_ms: Some(3_600_000),
    replying: Some(false),
    downloading: Some(false),
    temp_mc: Some(40_000),
    stop_mc: Some(70_000),
    cooling: Some(false),
    battery: Battery::Present {
        percent: 80,
        charging: Some(false),
    },
    free_bytes: Some(1 << 30),
    watchdog_late: Some(false),
};

#[test]
fn every_unknown_or_unsafe_reading_waits() {
    let policy = Policy::default();
    assert_eq!(policy.gate(&SAFE), Gate::Go);
    let battery = |percent, charging| Readings {
        battery: Battery::Present { percent, charging },
        ..SAFE
    };
    let unsafe_ones = [
        Readings {
            quiet_ms: None,
            ..SAFE
        },
        Readings {
            quiet_ms: Some(1000),
            ..SAFE
        },
        Readings {
            replying: None,
            ..SAFE
        },
        Readings {
            replying: Some(true),
            ..SAFE
        },
        Readings {
            downloading: None,
            ..SAFE
        },
        Readings {
            downloading: Some(true),
            ..SAFE
        },
        Readings {
            temp_mc: None,
            ..SAFE
        },
        Readings {
            temp_mc: Some(55_000),
            ..SAFE
        },
        Readings {
            stop_mc: None,
            ..SAFE
        },
        Readings {
            cooling: None,
            ..SAFE
        },
        Readings {
            cooling: Some(true),
            ..SAFE
        },
        Readings {
            battery: Battery::Unknown,
            ..SAFE
        },
        battery(80, None),
        battery(49, Some(false)),
        battery(19, Some(true)),
        battery(200, Some(true)),
        Readings {
            free_bytes: None,
            ..SAFE
        },
        Readings {
            free_bytes: Some(1),
            ..SAFE
        },
        Readings {
            watchdog_late: None,
            ..SAFE
        },
        Readings {
            watchdog_late: Some(true),
            ..SAFE
        },
        Readings::default(),
    ];
    for r in unsafe_ones {
        assert!(
            matches!(policy.gate(&r), Gate::Wait(why) if !why.is_empty()),
            "{r:?}"
        );
    }
    assert_eq!(policy.gate(&battery(20, Some(true))), Gate::Go);
    let none = Readings {
        battery: Battery::Absent,
        ..SAFE
    };
    assert_eq!(policy.gate(&none), Gate::Go);
}

#[test]
fn a_touch_stops_the_work_at_once_and_it_goes_on_later() {
    let touched = Readings {
        quiet_ms: Some(0),
        ..SAFE
    };
    for touch_at in 0..17 {
        let tuner = Tuner::new(&setup(Goal::Throughput, &[4, 6])).unwrap();
        let mut runner = IdleRunner::new(Policy::default(), tuner);
        let mut device = Device::new(7, six_write);
        device.noise = 0.01;
        let mut given = 0;
        loop {
            let IdleStep::Do(step) = runner.step(&SAFE, device.now_ms) else {
                panic!("waits although safe");
            };
            if given == touch_at {
                // The touch arrives while this step runs.
                assert!(!runner.go_on(&touched));
                for _ in 0..3 {
                    assert!(matches!(
                        runner.step(&touched, device.now_ms),
                        IdleStep::Wait(_)
                    ));
                }
                runner.measured(Some(device.sample(START, Probe::Decode)), device.now_ms);
                given += 1;
                continue;
            }
            given += 1;
            match step {
                Do::Measure { plan, what, .. } => {
                    let s = device.sample(plan, what);
                    runner.measured(Some(s), device.now_ms);
                }
                Do::Check { .. } => runner.checked(true, device.now_ms),
                Do::Finished(_) => break,
            }
        }
        assert_eq!(runner.best().decode_workers, 6, "{touch_at}");
        assert_eq!(runner.records().len(), 1);
    }
}

#[test]
fn a_day_holds_only_so_many_experiments() {
    let policy = Policy {
        experiments_per_day: 2,
        ..Policy::default()
    };
    let tuner = Tuner::new(&setup(Goal::Throughput, WORKERS)).unwrap();
    let mut runner = IdleRunner::new(policy, tuner);
    let mut device = Device::new(8, flat);
    let mut drive = |runner: &mut IdleRunner, uptime: u64| loop {
        match runner.step(&SAFE, uptime) {
            IdleStep::Wait(why) => return Some(why),
            IdleStep::Do(Do::Measure { plan, what, .. }) => {
                let s = device.sample(plan, what);
                runner.measured(Some(s), uptime);
            }
            IdleStep::Do(Do::Check { .. }) => runner.checked(true, uptime),
            IdleStep::Do(Do::Finished(_)) => return None,
        }
    };
    let why = Some("enough experiments for today");
    assert_eq!(drive(&mut runner, 1), why);
    assert_eq!(runner.records().len(), 2);
    assert_eq!(drive(&mut runner, 1000), why);
    assert_eq!(runner.records().len(), 2);
    assert_eq!(drive(&mut runner, 24 * 3_600_000), None);
    assert_eq!(runner.records().len(), 4);
}

#[test]
fn a_whole_sweep_over_equal_plans_seldom_moves() {
    for noise in [0.02, 0.10, 0.40] {
        let mut moved = 0;
        for seed in 0..1000 {
            let mut t = Tuner::new(&setup(Goal::Throughput, WORKERS)).unwrap();
            let mut device = Device::new(seed, flat);
            device.noise = noise;
            moved += u32::from(device.drive(&mut t).tuned.plan != START);
        }
        println!("four comparisons, noise {noise}: {moved} of 1000 left the start plan");
        assert!(moved <= 40, "{moved}");
    }
}

#[test]
fn fewer_rounds_than_the_minimum_are_not_used() {
    let mut s = setup(Goal::Throughput, &[6]);
    s.limits.repeats = 1;
    let mut t = Tuner::new(&s).unwrap();
    Device::new(1, six_write).drive(&mut t);
    assert_eq!(t.records()[0].before_stats.n, MIN_REPEATS);
    assert_eq!(
        judge(&[(100, 200); 6], false).2,
        Verdict::Undecided(Why::NotEveryRound)
    );
    assert_eq!(judge(&[(100, 200); 7], false).2, Verdict::Better);
    assert_eq!(
        judge(&[(100, 102); 7], false).2,
        Verdict::Undecided(Why::TooSmall)
    );
    assert_eq!(judge(&[(200, 100); 7], false).2, Verdict::Worse);
    assert_eq!(judge(&[(200, 100); 7], true).2, Verdict::Better);
}
