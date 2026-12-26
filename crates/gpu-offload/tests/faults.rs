//! Loading that costs nothing when it fails, and faults after which no token
//! is made from missing rows, on the simulated GPU. HOST TESTED only.

#[path = "support/split.rs"]
#[allow(dead_code)]
mod helpers;
#[path = "support/models.rs"]
mod models;
#[path = "support/sim.rs"]
#[allow(dead_code)]
mod sim;
#[path = "../../inference-core/tests/support/tq1_fixture.rs"]
#[allow(dead_code)]
mod tq1_fixture;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::{Arc, Mutex, OnceLock};

use compute::Backend;
use gpu_offload::{
    load_split_planned, Config, Fault as Lost, Gate, GpuBackend, Lent, Life, Loading, Loads, Parts,
    Profile, Source, Ternary,
};
use inference_core::conversation::Conversation;
use inference_core::{
    InferenceError, KvType, Model, NoHook, Sampler, SamplerConfig, Session, SessionOptions,
    StepHook, BACKEND_LOST,
};
use model_format::{Gguf, Limits};
use model_store::load::IntegrityPolicy;
use model_store::reader::{ReadAt, SliceRead};
use model_store::ModelError;
use platform_api::WorkerPool;
use platform_hosted::ThreadPool;

use helpers::{config, matrices, spec, PROMPT};
use sim::{Fault, Sim};

/// Tokens after the prompt: the prompt's prefill and both kinds of step.
const STEPS: usize = 2;

/// Live heap bytes of each thread, to see that a failed load keeps none.
struct Counting;

thread_local! {
    static LIVE: Cell<isize> = const { Cell::new(0) };
}

fn count(n: isize) {
    let _ = LIVE.try_with(|l| l.set(l.get() + n));
}

// SAFETY: every call is passed on to `System`; only a counter is added.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        count(l.size() as isize);
        // SAFETY: the caller's contract.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        count(-(l.size() as isize));
        // SAFETY: the caller's contract.
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static HEAP: Counting = Counting;

/// One for the process: a backend leaked at every load would be counted.
fn cpu() -> &'static dyn Backend {
    static CPU: OnceLock<&'static backend_aarch64::Aarch64> = OnceLock::new();
    *CPU.get_or_init(|| {
        Box::leak(Box::new(backend_aarch64::Aarch64::new(
            platform_hosted::detect_cpu_features(),
        )))
    })
}

/// Name, file and the share of its `Q3_K` head (the others have none).
fn models_under_test() -> Vec<(&'static str, Vec<u8>, u8)> {
    let ternary = tq1_fixture::Tq1Fixture {
        rotated: true,
        split: true,
        f32_output: false,
    };
    vec![
        ("llama", models::mixed_llama(), 0),
        ("qwen35", ternary.build(), 0),
        // As Loyal: the head shared with the CPU, and whole on the GPU.
        ("qwen35", ternary.build_q3_k_head(), 60),
        ("qwen35", ternary.build_q3_k_head(), 100),
    ]
}

fn digest(bytes: &[u8]) -> String {
    let mut h = benchmark::sha256::Sha256::new();
    h.update(bytes);
    benchmark::sha256::hex(&h.finalize())
}

/// What goes wrong in one load. Counts are from 1; 0 never fails.
#[derive(Clone, Debug, Default)]
struct Break {
    /// Load with the pipeline, not the serial loader.
    pipeline: bool,
    read: usize,
    heap: usize,
    arena: u64,
    warm: bool,
    sidecar: Option<Option<&'static [u8]>>,
    /// The model does not build, or its matrices are never handed over.
    model: bool,
    no_matrices: bool,
    after_adopt: bool,
    /// The share of a `Q3_K` head.
    head: u8,
    /// `Loading::plan`, and the bytes of the arena.
    plan: Option<usize>,
    room: Option<u64>,
}

/// How many reads and heap pieces a load asked for.
#[derive(Default)]
struct Asked {
    reads: usize,
    pieces: usize,
}

struct File<'a> {
    bytes: &'a [u8],
    fail: usize,
    reads: usize,
}

impl ReadAt for File<'_> {
    fn size(&mut self) -> Result<u64, ModelError> {
        Ok(self.bytes.len() as u64)
    }
    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<usize, ModelError> {
        self.reads += 1;
        if self.reads == self.fail {
            return Err(ModelError::BadTensor("injected read failure"));
        }
        SliceRead(self.bytes).read_at(offset, buf)
    }
}

type Stops = Arc<Mutex<Vec<Lost>>>;

type LoadedParts = Parts<Sim>;

struct Loaded {
    /// Each tensor's name and bytes, as a profile wants them.
    tensors: Vec<(&'static str, &'static [u8])>,
    model: Model<'static>,
    gpu: GpuBackend<'static, Lent<Sim>>,
    stops: Stops,
}

/// What `kernel/src/gpu_mode.rs` does, over the simulated GPU.
fn parts(
    gate: &mut Gate<Sim>,
    bytes: &[u8],
    broken: &Break,
) -> (Result<LoadedParts, String>, Asked, Stops) {
    let mut asked = Asked::default();
    let device = gate.begin(|| Ok(Sim::new(Fault::None)));
    let mut device = match device {
        Ok(d) => d,
        Err(e) => return (Err(e), asked, Stops::default()),
    };
    let sim = device.device();
    sim.room = broken.room;
    sim.fault = if broken.warm {
        Fault::Warm
    } else if broken.arena > 0 {
        Fault::Alloc(sim.allocs + broken.arena)
    } else {
        Fault::None
    };
    let c = Config {
        head_percent: broken.head,
        ..config(60, Ternary::T2, Loads::TexelBatches)
    };
    let sidecar = digest(bytes);
    let mut file = File {
        bytes,
        fail: broken.read,
        reads: 0,
    };
    let stops = Stops::default();
    let stop = stops.clone();
    let mut pieces = 0;
    let mut alloc = |n: usize| {
        pieces += 1;
        if pieces == broken.heap {
            return Err(format!("no memory for {n} bytes"));
        }
        Ok(vec![0; n])
    };
    // One worker, so that every allocation stays on the thread that is
    // counted; `split-load` tests the pipeline on several.
    static WORKERS: OnceLock<ThreadPool> = OnceLock::new();
    let workers = WORKERS.get_or_init(|| ThreadPool::new(1));
    let parts = load_split_planned(
        cpu(),
        device,
        Source {
            file: &mut file,
            sidecar: broken.sidecar.unwrap_or(Some(sidecar.as_bytes())),
            policy: IntegrityPolicy::RequireSidecar,
        },
        Loading {
            spec: spec(&c),
            config: c,
            limits: Limits::default(),
            header_room: 1 << 20,
            scratch: 4096 + bytes.len() / 64,
            words: 4096 + bytes.len() / 64,
            pool: broken.pipeline.then_some(workers as &dyn WorkerPool),
            alloc: &mut alloc,
            stop: Box::new(move |f| stop.lock().unwrap().push(f.clone())),
        },
        &mut |gguf, adopt| {
            let model = Model::load(gguf).map_err(|e| format!("{e:?}"))?;
            if broken.model {
                return Err("injected model failure".into());
            }
            if broken.no_matrices {
                return Ok(());
            }
            adopt(&matrices(&model).iter().collect::<Vec<_>>())?;
            if broken.after_adopt {
                return Err("injected failure after the matrices".into());
            }
            Ok(())
        },
        broken.plan,
    );
    asked.reads = file.reads;
    asked.pieces = pieces;
    (parts, asked, stops)
}

fn load(gate: &mut Gate<Sim>, bytes: &[u8], broken: &Break) -> (Result<Loaded, String>, Asked) {
    let (parts, asked, stops) = parts(gate, bytes, broken);
    let loaded = parts.and_then(|p| p.commit()).map(|(gguf, gpu, sha)| {
        assert_eq!(sha, digest(bytes));
        let gguf: &'static Gguf<'static> = Box::leak(Box::new(gguf));
        let model = Model::load(gguf).unwrap();
        gpu.with_device(|d| d.device().fault = Fault::None);
        let tensors = gguf.tensors().iter().map(|t| (t.name, t.data)).collect();
        Loaded {
            tensors,
            model,
            gpu,
            stops,
        }
    });
    gate.finish(loaded.as_ref().map(drop).map_err(String::as_str));
    (loaded, asked)
}

fn good(bytes: &[u8], head: u8) -> Loaded {
    let how = Break {
        head,
        ..Break::default()
    };
    load(&mut Gate::new(true), bytes, &how).0.unwrap()
}

fn session<'a, 'w>(model: &'a Model<'w>) -> Session<'a, 'w> {
    let opts = SessionOptions {
        kv_type: KvType::F32,
        context_len: model.config.max_seq_len.min(64),
        max_bytes: u64::MAX,
    };
    Session::new_with_prefill_batch(model, opts, platform_hosted::HOSTED_PREFILL_BATCH).unwrap()
}

fn greedy(l: &[f32]) -> u32 {
    (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as u32
}

/// Step `k` of a generation: the prompt, then one token each, chosen from the
/// logits of the step before. Its logits.
fn step(
    s: &mut Session<'_, '_>,
    gpu: &dyn Backend,
    pool: &dyn WorkerPool,
    k: usize,
    done: &[Vec<u32>],
) -> Result<Vec<u32>, inference_core::InferenceError> {
    // As a caller does: the token was taken from a step that succeeded.
    match done[..k].last() {
        None => s.prefill(&PROMPT, gpu, pool, &mut NoHook)?,
        Some(bits) => {
            let l: Vec<f32> = bits.iter().map(|&b| f32::from_bits(b)).collect();
            s.decode(greedy(&l), gpu, pool, &mut NoHook)?;
        }
    }
    Ok(s.logits().iter().map(|x| x.to_bits()).collect())
}

/// What the CPU alone gives, step by step.
fn reference(bytes: &[u8]) -> Vec<Vec<u32>> {
    let gguf = Gguf::parse(bytes, &Limits::default()).unwrap();
    let model = Model::load(&gguf).unwrap();
    let (cpu, pool) = (helpers::cpu(), ThreadPool::new(2));
    let mut s = session(&model);
    let mut done = Vec::new();
    for k in 0..=STEPS {
        done.push(step(&mut s, &*cpu, &pool, k, &done).unwrap());
    }
    done
}

#[test]
fn a_load_that_fails_anywhere_gives_everything_back_and_the_next_one_works() {
    // Also with the arena planned, whose takes are steps of their own.
    for ((name, bytes, head), (pipeline, plan)) in models_under_test().iter().flat_map(|m| {
        [
            (m, (false, None)),
            (m, (true, None)),
            (m, (false, Some(64))),
        ]
    }) {
        let how = Break {
            pipeline,
            plan,
            head: *head,
            ..Break::default()
        };
        let want = reference(bytes);
        // A clean load says how many places there are to fail at.
        let mut gate = Gate::new(true);
        let (clean, asked) = load(&mut gate, bytes, &how);
        let arena = clean.unwrap().gpu.with_device(|d| d.device().allocs);
        assert_eq!(gate.life(), Life::Loaded);

        let mut breaks: Vec<Break> = Vec::new();
        breaks.extend((1..=asked.reads).map(|read| Break {
            read,
            ..how.clone()
        }));
        breaks.extend((1..=asked.pieces).map(|heap| Break {
            heap,
            ..how.clone()
        }));
        breaks.extend((1..=arena).map(|arena| Break {
            arena,
            ..how.clone()
        }));
        for sidecar in [None, Some(&b"nonsense"[..]), Some(&[b'0'; 64][..])] {
            breaks.push(Break {
                sidecar: Some(sidecar),
                ..how.clone()
            });
        }
        let one = || how.clone();
        breaks.push(Break {
            warm: true,
            ..one()
        });
        breaks.push(Break {
            model: true,
            ..one()
        });
        breaks.push(Break {
            no_matrices: true,
            ..one()
        });
        breaks.push(Break {
            after_adopt: true,
            ..one()
        });

        // One gate, as one boot: every failure, then the same GPU again.
        let mut gate = Gate::new(true);
        // Whatever is set up once in a process is set up now.
        assert!(load(&mut gate, bytes, &breaks[breaks.len() - 1]).0.is_err());
        for broken in &breaks {
            let live = LIVE.get();
            {
                let (got, _) = load(&mut gate, bytes, broken);
                assert!(got.is_err(), "{name} {broken:?} loaded");
            }
            assert_eq!(gate.life(), Life::Running, "{name} {broken:?}");
            assert_eq!(
                gate.idle(|d| d.contents().len()),
                Some(0),
                "{name} {broken:?}: arena kept"
            );
            // The gate keeps the last reason, and nothing else grows.
            let kept = gate.reason().map_or(0, str::len) as isize;
            assert!(
                LIVE.get() - live <= kept + 64,
                "{name} {broken:?}: {} heap bytes kept",
                LIVE.get() - live
            );
        }
        let loaded = load(&mut gate, bytes, &how).0.unwrap();
        assert_eq!(gate.life(), Life::Loaded);
        assert!(load(&mut gate, bytes, &how).0.is_err());
        assert_eq!(gate.life(), Life::Loaded, "a second load is only refused");
        let pool = ThreadPool::new(2);
        let mut s = session(&loaded.model);
        let want_all = want.clone();
        for (k, want) in want.iter().enumerate() {
            assert_eq!(
                &step(&mut s, &loaded.gpu, &pool, k, &want_all).unwrap(),
                want,
                "{name}"
            );
        }
        assert!(loaded.stops.lock().unwrap().is_empty());
    }
}

/// A model that is given up leaves the heap and the GPU as they were, and the
/// next load on the same GPU answers the same.
#[test]
fn a_model_that_was_unloaded_leaves_nothing_and_loads_again() {
    for (name, bytes, head) in models_under_test() {
        let want = reference(&bytes);
        let pool = ThreadPool::new(2);
        let mut gate = Gate::new(true);
        let how = Break {
            head,
            pipeline: true,
            ..Break::default()
        };
        let mut live = 0;
        for round in 0..4 {
            {
                let (loaded, _, stops) = parts(&mut gate, &bytes, &how);
                // SAFETY: `_kept` is bound first, so it is dropped last.
                let mut pin = |b: &[u8]| unsafe { std::slice::from_raw_parts(b.as_ptr(), b.len()) };
                let (_kept, gguf, gpu, sha) = loaded.unwrap().keep(&mut pin).unwrap();
                gate.finish(Ok(()));
                assert_eq!(sha, digest(&bytes));
                let model = Model::load(&gguf).unwrap();
                let mut s = session(&model);
                for k in 0..=STEPS {
                    let got = step(&mut s, &gpu, &pool, k, &want).unwrap();
                    assert_eq!(got, want[k], "{name} round {round} step {k}");
                }
                assert!(stops.lock().unwrap().is_empty());
            }
            gate.unloaded();
            assert_eq!(gate.life(), Life::Running, "{name}");
            assert_eq!(gate.idle(|d| d.contents().len()), Some(0), "{name}");
            if round == 1 {
                live = LIVE.get();
            }
            if round > 1 {
                assert!(
                    LIVE.get() - live <= 64,
                    "{name}: {} kept",
                    LIVE.get() - live
                );
            }
        }
        // One that keeps its memory is not used again.
        let loaded = parts(&mut gate, &bytes, &how).0.unwrap();
        gate.finish(Ok(()));
        gate.unloaded();
        assert_eq!(
            gate.life(),
            Life::Failed,
            "{name}: the model is still there"
        );
        drop(loaded);
    }
}

#[test]
fn only_a_start_that_cannot_be_asked_again_is_final() {
    let mut gate: Gate<Sim> = Gate::new(true);
    assert!(gate.begin(|| Err(("too warm".into(), true))).is_err());
    assert_eq!(
        (gate.life(), gate.reason()),
        (Life::Ready, Some("too warm"))
    );
    assert!(gate
        .begin(|| Err(("it did not start".into(), false)))
        .is_err());
    assert_eq!(gate.life(), Life::Failed);
    let again = gate.begin(|| panic!("started twice"));
    assert_eq!(again.err().as_deref(), Some("it did not start"));
    let mut none: Gate<Sim> = Gate::new(false);
    assert!(none.begin(|| panic!("no GPU")).is_err());
    assert_eq!(none.life(), Life::NotAsked);

    // A device that may still be running does not come back.
    let mut gate = Gate::new(true);
    let mut lent = gate.begin(|| Ok(Sim::new(Fault::Timeout(1)))).unwrap();
    {
        use gpu_runner::gpu::Device;
        let ib = lent.alloc(4096).unwrap();
        lent.begin(ib, 0).unwrap();
        assert!(lent.end().is_err());
    }
    drop(lent);
    gate.finish(Err("it hung"));
    assert_eq!(gate.life(), Life::Failed);
}

/// A fault at the `n`-th submission of a generation.
fn at(kind: &str, n: u64) -> Fault {
    match kind {
        "heat" => Fault::Hot(n),
        "vote" => Fault::Refused(n),
        "sensor" => Fault::Unreadable(n),
        "timeout" => Fault::Timeout(n),
        "fence" => Fault::NoFence(n),
        "hot fence" => Fault::HotNoFence(n),
        "marker" => Fault::NoMarker(n),
        "reset" => Fault::Reset(n),
        _ => unreachable!(),
    }
}

#[test]
fn a_fault_at_any_submission_gives_no_token_from_missing_rows() {
    for (name, bytes, head) in models_under_test() {
        let want = reference(&bytes);
        let pool = ThreadPool::new(2);
        let count = {
            let l = good(&bytes, head);
            let before = l.gpu.with_device(|d| d.device().submissions);
            let mut s = session(&l.model);
            for k in 0..=STEPS {
                step(&mut s, &l.gpu, &pool, k, &want).unwrap();
            }
            l.gpu.with_device(|d| d.device().submissions) - before
        };
        assert!(count > 10, "{name}: {count} submissions");
        eprintln!("{name}: {count} submissions");
        for n in 1..=count {
            // Every submission with a fault of each class; the other ways into
            // the two classes at the ends and at every 17th.
            let sampled = n == 1 || n == count || n % 17 == 0;
            let rest = ["vote", "sensor", "fence", "hot fence", "marker", "reset"];
            let kinds = ["heat", "timeout"]
                .into_iter()
                .chain(rest.into_iter().filter(|_| sampled));
            for kind in kinds {
                let hung = matches!(kind, "timeout" | "fence" | "hot fence" | "marker" | "reset");
                let what = format!("{name} {kind} at {n}");
                let l = good(&bytes, head);
                l.gpu.with_device(|d| {
                    let d = d.device();
                    d.fault = at(kind, d.submissions + n);
                });
                let mut s = session(&l.model);
                let mut failed = None;
                for (k, expected) in want.iter().enumerate() {
                    let pos = s.position();
                    match step(&mut s, &l.gpu, &pool, k, &want) {
                        Ok(got) => assert_eq!(&got, expected, "{what}, step {k}"),
                        Err(e) => {
                            assert_eq!(e, BACKEND_LOST, "{what}");
                            // Kept for a llama, cleared with its state for a
                            // recurrent model.
                            let kept = if name == "llama" { pos } else { 0 };
                            assert_eq!(s.position(), kept, "{what}");
                            assert!(s.logits().is_empty(), "{what}");
                            failed = Some(k);
                            break;
                        }
                    }
                }
                let failed = failed.unwrap_or_else(|| panic!("{what}: no step failed"));
                {
                    let stops = l.stops.lock().unwrap();
                    assert_eq!(stops.len(), 1, "{what}");
                    assert_eq!((stops[0].hung, stops[0].gone), (hung, false), "{what}");
                }

                // Still broken: nothing is submitted and no step succeeds. The
                // simulator panics if a hung GPU's memory is touched.
                let sent = l.gpu.with_device(|d| d.device().submissions);
                if hung {
                    let arena = l.gpu.with_device(|d| d.device().contents().to_vec());
                    assert!(l.gpu.recover().is_err(), "{what}");
                    let mut s = session(&l.model);
                    assert_eq!(
                        step(&mut s, &l.gpu, &pool, 0, &want),
                        Err(BACKEND_LOST),
                        "{what}"
                    );
                    l.gpu.with_device(|d| {
                        assert_eq!(d.device().submissions, sent, "{what}");
                        assert!(d.device().contents() == arena, "{what}: arena changed");
                        assert_eq!(d.device().freed, 0, "{what}");
                    });
                    continue;
                }
                if kind != "vote" {
                    assert!(l.gpu.recover().is_err(), "{what}: recovered while bad");
                    let again = if name == "llama" { failed } else { 0 };
                    let mut other = session(&l.model);
                    assert_eq!(step(&mut other, &l.gpu, &pool, 0, &want), Err(BACKEND_LOST));
                    assert_eq!(
                        l.gpu.with_device(|d| d.device().submissions),
                        sent,
                        "{what}"
                    );
                    l.gpu.with_device(|d| d.device().fault = Fault::None);
                    l.gpu.recover().unwrap();
                    // The same session goes on from its last good state.
                    for (k, expected) in want.iter().enumerate().skip(again) {
                        let got = step(&mut s, &l.gpu, &pool, k, &want).unwrap();
                        assert_eq!(&got, expected, "{what}, step {k} again");
                    }
                }
                // A new session, on the same loaded model: its prefill
                // recovers by itself.
                l.gpu.with_device(|d| d.device().fault = Fault::None);
                let mut s = session(&l.model);
                for (k, expected) in want.iter().enumerate() {
                    let got = step(&mut s, &l.gpu, &pool, k, &want).unwrap();
                    assert_eq!(&got, expected, "{what}, new session step {k}");
                }
                assert!(!l.gpu.lost() && !l.gpu.is_off(), "{what}");
            }
        }
    }
}

/// Two turns as the chat runs them. `None` where a step failed.
fn turn(c: &mut Conversation<'_, '_, '_, '_>, ids: &[u32]) -> Option<Vec<u32>> {
    c.begin_user_turn(ids).unwrap();
    loop {
        match c.prefill_step(usize::MAX) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => {
                assert_eq!(e, BACKEND_LOST);
                return None;
            }
        }
    }
    let mut out = Vec::new();
    for _ in 0..4 {
        match c.decode_step() {
            Ok(t) => out.push(t),
            Err(e) => {
                assert_eq!(e, BACKEND_LOST);
                return None;
            }
        }
    }
    c.finish_turn().ok().map(|()| out)
}

#[test]
fn a_conversation_drops_the_failed_turn_and_answers_it_again_as_the_cpu_does() {
    for (name, bytes, head) in models_under_test() {
        let pool = ThreadPool::new(2);
        let second = [3, 8, 5];
        let l = good(&bytes, head);
        let talk = |model: &Model<'_>, gpu: &dyn Backend, fault: &dyn Fn()| {
            let sampler = Sampler::new(SamplerConfig::GREEDY, model.config.vocab_size);
            let mut c = Conversation::new(session(model), gpu, &pool, sampler, None);
            let first = turn(&mut c, &PROMPT).unwrap();
            fault();
            let failed = turn(&mut c, &second);
            (first, failed, turn(&mut c, &second))
        };
        let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let whole = Model::load(&gguf).unwrap();
        let cpu = helpers::cpu();
        let (first, want, _) = talk(&whole, &*cpu, &|| {});
        let want = want.unwrap();
        for n in 1..=8 {
            let (got, failed, again) = talk(&l.model, &l.gpu, &|| {
                l.gpu.with_device(|d| {
                    let d = d.device();
                    d.fault = Fault::Refused(d.submissions + n);
                });
            });
            assert_eq!(got, first, "{name} at {n}");
            assert!(failed.is_none(), "{name} at {n}: no step failed");
            // The next prefill recovered. A recurrent model without a
            // checkpoint starts over, so only a llama still has turn one.
            let again = again.unwrap();
            if name == "llama" {
                assert_eq!(again, want, "{name} at {n}");
            }
            l.gpu.with_device(|d| d.device().fault = Fault::None);
        }
    }
}

#[test]
fn a_profiled_run_ends_at_a_fault_as_a_plain_one_does() {
    for (name, bytes, head) in models_under_test() {
        let want = reference(&bytes);
        for n in [1, 7] {
            let l = good(&bytes, head);
            let now = || 0;
            let profile = Profile::new(&l.gpu, &now, None, l.tensors.iter().copied());
            let threads = ThreadPool::new(2);
            let pool = profile.pool(&threads);
            l.gpu.with_device(|d| {
                let d = d.device();
                d.fault = Fault::Hot(d.submissions + n);
            });
            let mut s = session(&l.model);
            let failed =
                (0..want.len()).find_map(|k| match step(&mut s, &profile, &pool, k, &want) {
                    Ok(got) => {
                        assert_eq!(got, want[k], "{name} at {n}, step {k}");
                        None
                    }
                    Err(e) => Some(e),
                });
            assert_eq!(failed, Some(BACKEND_LOST), "{name} at {n}");
            assert!(s.logits().is_empty(), "{name} at {n}");
        }
    }
}

/// The plan is what the load and every step then take: nothing more is
/// allocated after it, and an arena one page short is refused with the
/// numbers before any weight is read.
#[test]
fn the_memory_plan_is_what_the_model_takes() {
    let bytes = models::mixed_llama();
    let planned = |room, plan| {
        let how = Break {
            room: Some(room),
            plan: Some(plan),
            ..Break::default()
        };
        let mut gate = Gate::new(true);
        let (parts, asked, _) = parts(&mut gate, &bytes, &how);
        (parts.map(|p| p.plan.unwrap()), asked)
    };
    let roomy = planned(1 << 40, 16).0.unwrap();
    assert!(roomy.fits() && roomy.chunk == 16);
    let used_before = (1u64 << 40) - roomy.free;
    let exact = used_before + roomy.need();
    let (fits, full_load) = planned(exact, 16);
    assert_eq!(fits.unwrap().free, roomy.need());
    let (short, refused) = planned(exact - 4096, 16);
    let why = short.unwrap_err();
    assert!(
        why.contains("too small") && why.contains("short=4096"),
        "{why}"
    );
    assert!(refused.reads < full_load.reads, "weights were read");
    // A larger chunk that does not fit gives way to the default.
    let wide = planned(1 << 40, 64).0.unwrap();
    assert_eq!(wide.chunk, 64);
    assert!(wide.scratch > roomy.scratch);
    assert_eq!(planned(exact, 64).0.unwrap().chunk, 16);
}

#[test]
fn after_a_planned_load_no_step_allocates() {
    let bytes = models::mixed_llama();
    let how = Break {
        plan: Some(32),
        ..Break::default()
    };
    let loaded = load(&mut Gate::new(true), &bytes, &how).0.unwrap();
    let before = loaded.gpu.with_device(|d| d.device().allocs);
    let mut s = session(&loaded.model);
    let pool = ThreadPool::new(2);
    let mut done = Vec::new();
    for k in 0..4 {
        done.push(step(&mut s, &loaded.gpu, &pool, k, &done).unwrap());
    }
    assert_eq!(loaded.gpu.with_device(|d| d.device().allocs), before);
}

/// A larger prompt chunk changes no bit of the logits, on the CPU's words:
/// a plain model, and Loyal's kind with its head shared and whole.
#[test]
fn a_larger_planned_chunk_gives_the_same_logits() {
    let prompt: Vec<u32> = (0..40).map(|i| PROMPT[i % PROMPT.len()]).collect();
    let ternary = tq1_fixture::Tq1Fixture {
        rotated: true,
        split: true,
        f32_output: false,
    };
    let models = [
        (models::mixed_llama(), 0),
        (ternary.build(), 0),
        (ternary.build_q3_k_head(), 60),
        (ternary.build_q3_k_head(), 100),
    ];
    for (bytes, head) in models {
        let run = |backend: &dyn Backend, model: &Model<'_>, chunk| {
            let opts = SessionOptions {
                kv_type: KvType::F32,
                context_len: model.config.max_seq_len.min(64),
                max_bytes: u64::MAX,
            };
            let mut s = Session::new_with_prefill_batch(model, opts, chunk).unwrap();
            let pool = ThreadPool::new(2);
            let bits = |s: &Session<'_, '_>| -> Vec<u32> {
                s.logits().iter().map(|x| x.to_bits()).collect()
            };
            s.prefill(&prompt, backend, &pool, &mut NoHook).unwrap();
            let mut out = vec![bits(&s)];
            for _ in 0..2 {
                let token = greedy(s.logits());
                s.decode(token, backend, &pool, &mut NoHook).unwrap();
                out.push(bits(&s));
            }
            out
        };
        let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
        let model = Model::load(&gguf).unwrap();
        let want = run(cpu(), &model, 16);
        for chunk in [16, 32, 64] {
            let how = Break {
                head,
                plan: Some(chunk),
                ..Break::default()
            };
            let loaded = load(&mut Gate::new(true), &bytes, &how).0.unwrap();
            let got = run(&loaded.gpu, &loaded.model, chunk);
            assert_eq!(got, want, "chunk {chunk}, head {head}");
            // What the device paces by: 1 for every submission at 16, as
            // before there was a weight, and more for a longer chunk.
            let weights = loaded.gpu.with_device(|d| d.device().weights);
            let most = weights.iter().rposition(|&n| n > 0).unwrap();
            assert_eq!(most, 40usize.min(chunk).div_ceil(16), "chunk {chunk}");
            assert!(weights[1] > 0, "a token written");
        }
    }
}

/// Without a plan the buffers for activations, outputs and code are taken as
/// steps need them. Whichever of those takes fails, during the prompt or
/// while writing, no token is made, and the model answers right afterwards.
#[test]
fn an_allocation_that_fails_during_a_step_gives_no_token() {
    for (name, bytes, head) in models_under_test() {
        let want = reference(&bytes);
        let pool = ThreadPool::new(2);
        let takes = {
            let l = good(&bytes, head);
            let before = l.gpu.with_device(|d| d.device().allocs);
            let mut s = session(&l.model);
            for k in 0..=STEPS {
                step(&mut s, &l.gpu, &pool, k, &want).unwrap();
            }
            l.gpu.with_device(|d| d.device().allocs) - before
        };
        assert!(takes > 0, "{name}");
        for n in 1..=takes {
            let what = format!("{name} take {n}");
            let l = good(&bytes, head);
            l.gpu.with_device(|d| {
                let d = d.device();
                d.fault = Fault::Alloc(d.allocs + n);
            });
            let mut s = session(&l.model);
            let mut failed = false;
            for (k, expected) in want.iter().enumerate() {
                match step(&mut s, &l.gpu, &pool, k, &want) {
                    Ok(got) => assert_eq!(&got, expected, "{what}, step {k}"),
                    Err(e) => {
                        assert_eq!(e, BACKEND_LOST, "{what}");
                        failed = true;
                        break;
                    }
                }
            }
            assert!(failed, "{what}: no step failed");
            assert!(!l.gpu.fault_now().unwrap().hung, "{what}");
            // The next prompt recovers by itself.
            let mut s = session(&l.model);
            for (k, expected) in want.iter().enumerate() {
                let got = step(&mut s, &l.gpu, &pool, k, &want).unwrap();
                assert_eq!(&got, expected, "{what}, new session step {k}");
            }
        }
    }
}

/// Stops at the `left`-th layer it is asked about.
struct StopAt {
    left: u32,
}

impl StepHook for StopAt {
    fn between_layers(&mut self, _: usize) -> bool {
        self.left = self.left.saturating_sub(1);
        self.left != 0
    }
}

/// A step given up in the middle leaves nothing open on the GPU: the same
/// prompt and token then give the CPU's logits.
#[test]
fn a_cancelled_prompt_or_token_leaves_a_split_model_usable() {
    for (name, bytes, head) in models_under_test() {
        let want = reference(&bytes);
        let pool = ThreadPool::new(2);
        let l = good(&bytes, head);
        for layer in [1, 2] {
            // In the prompt.
            let mut s = session(&l.model);
            let stopped = s.prefill(&PROMPT, &l.gpu, &pool, &mut StopAt { left: layer });
            assert_eq!(stopped, Err(InferenceError::Cancelled), "{name}");
            for k in 0..2 {
                assert_eq!(step(&mut s, &l.gpu, &pool, k, &want).unwrap(), want[k]);
            }
            // While writing.
            let token = greedy(
                &want[1]
                    .iter()
                    .map(|&b| f32::from_bits(b))
                    .collect::<Vec<_>>(),
            );
            let stopped = s.decode(token, &l.gpu, &pool, &mut StopAt { left: layer });
            assert_eq!(stopped, Err(InferenceError::Cancelled), "{name}");
            // A llama keeps its place; a recurrent model starts over.
            let from = if name == "llama" { 2 } else { 0 };
            for k in from..=STEPS {
                let got = step(&mut s, &l.gpu, &pool, k, &want).unwrap();
                assert_eq!(got, want[k], "{name} step {k} after layer {layer}");
            }
        }
        assert!(!l.gpu.lost() && !l.gpu.is_off(), "{name}");
    }
}

/// 200 loads and unloads on one GPU: the arena is empty after each, the heap
/// does not grow, and the first and last answer the same.
#[test]
fn two_hundred_loads_leave_the_arena_empty() {
    let (_, bytes, head) = models_under_test().swap_remove(0);
    let want = reference(&bytes);
    let pool = ThreadPool::new(1);
    let mut gate = Gate::new(true);
    let how = Break {
        head,
        plan: Some(32),
        ..Break::default()
    };
    let mut live = 0;
    for round in 0..200 {
        {
            let (loaded, _, stops) = parts(&mut gate, &bytes, &how);
            // SAFETY: `_kept` is bound first, so it is dropped last.
            let mut pin = |b: &[u8]| unsafe { std::slice::from_raw_parts(b.as_ptr(), b.len()) };
            let (_kept, gguf, gpu, _) = loaded.unwrap().keep(&mut pin).unwrap();
            gate.finish(Ok(()));
            if round == 0 || round == 199 {
                let model = Model::load(&gguf).unwrap();
                let mut s = session(&model);
                for (k, expected) in want.iter().enumerate() {
                    let got = step(&mut s, &gpu, &pool, k, &want).unwrap();
                    assert_eq!(&got, expected, "round {round} step {k}");
                }
            }
            assert!(stops.lock().unwrap().is_empty());
        }
        gate.unloaded();
        assert_eq!(gate.life(), Life::Running, "round {round}");
        assert_eq!(gate.idle(|d| d.contents().len()), Some(0), "round {round}");
        if round == 1 {
            live = LIVE.get();
        }
    }
    assert!(
        LIVE.get() - live <= 64,
        "{} heap bytes kept",
        LIVE.get() - live
    );
}
