//! A split load (`split-load`) against the whole-file load: the GPU buffers,
//! the tokens, faults and integrity, on the simulated GPU. HOST TESTED only.

#[path = "support/split.rs"]
mod helpers;
#[path = "support/models.rs"]
mod models;
#[path = "support/sim.rs"]
#[allow(dead_code)]
mod sim;
#[path = "../../inference-core/tests/support/tq1_fixture.rs"]
#[allow(dead_code)]
mod tq1_fixture;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use compute::{Backend, Phase};
use gpu_offload::{Config, GpuBackend, Loads, PhaseTrace, Ternary, TraceLevel};
use inference_core::Model;
use model_format::{Gguf, Limits};
use model_store::load::IntegrityPolicy;
use model_store::reader::{ReadAt, SliceRead};
use model_store::ModelError;

use helpers::{config, cpu, generate, matrices, spec, split, Buffers, ANY};
use sim::{Fault, Sim};
use split_load::load::{self, Error, Verify};

fn whole_tokens(bytes: &[u8]) -> Vec<u32> {
    let gguf = Gguf::parse(bytes, &Limits::default()).unwrap();
    generate(&Model::load(&gguf).unwrap(), &*cpu())
}

/// What the storage does when the rows are read again.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Again {
    Good,
    Fails,
    Changed,
}

struct Damaged<'a> {
    bytes: &'a [u8],
    how: Again,
}

impl ReadAt for Damaged<'_> {
    fn size(&mut self) -> Result<u64, ModelError> {
        Ok(self.bytes.len() as u64)
    }
    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<usize, ModelError> {
        if self.how == Again::Fails {
            return Err(ModelError::BadTensor("injected read failure"));
        }
        let n = SliceRead(self.bytes).read_at(offset, buf)?;
        if self.how == Again::Changed {
            buf[0] ^= 1;
        }
        Ok(n)
    }
}

struct Run {
    tokens: Vec<u32>,
    off: bool,
    stopped: Vec<String>,
    lost_bytes: usize,
}

/// Split load, run, compare the buffers with `upload`'s and the tokens later.
fn run(bytes: &[u8], fault: Fault, c: fn() -> Config, again: Again) -> Run {
    let cpu = cpu();
    let limits = Limits::default();
    let mut header_buffer = vec![0; bytes.len().min(1 << 20)];
    let header = load::read_header(
        &mut SliceRead(bytes),
        &mut header_buffer,
        &limits,
        &spec(&c()),
    )
    .unwrap();
    // Rows read back fit the matrix's own GPU memory.
    for t in &header.tensors {
        if let Some((_, first, row)) = t.gpu {
            assert!((first * row) as u64 <= t.gpu_bytes(), "{}", t.name);
        }
    }
    let mut buffers = Buffers::new(&header);
    // Where the rows go when they are read again.
    let mut back: Vec<&mut [u8]> = Vec::new();
    let lost_room: Vec<usize> = header
        .tensors
        .iter()
        .filter_map(|t| t.gpu.map(|(_, first, row)| first * row))
        .filter(|&n| n > 0)
        .collect();
    let mut room: Vec<Vec<u8>> = lost_room.iter().map(|&n| vec![0; n]).collect();
    back.extend(room.iter_mut().map(|v| &mut v[..]));
    let stopped = Arc::new(Mutex::new(Vec::new()));
    let gpu = GpuBackend::new(&*cpu, Sim::new(fault), c()).unwrap();
    let (loaded, made) = split(
        &mut SliceRead(bytes),
        &header,
        &mut buffers,
        &gpu,
        4096 + bytes.len() / 64,
        ANY,
    )
    .unwrap();

    // The GPU buffers are those `upload` makes of the whole file.
    let whole = Gguf::parse(bytes, &limits).unwrap();
    let reference = GpuBackend::new(&*cpu, Sim::new(Fault::None), c()).unwrap();
    for t in &header.tensors {
        if t.gpu.is_some() {
            let w = whole.tensor(t.name).unwrap().as_matrix().unwrap();
            assert!(reference.upload(&w), "{}", t.name);
        }
    }
    let want = reference.with_device(|d| d.contents().to_vec());
    let got = gpu.with_device(|d| d.contents().to_vec());
    assert_eq!(got.len(), want.len());
    for (i, (got, want)) in got.iter().zip(&want).enumerate() {
        // The first buffers are the runner's own, written when it submits.
        assert!(got == want, "buffer {i} differs");
    }

    let gguf = loaded.gguf(&header, &limits).unwrap();
    let model = Model::load(&gguf).unwrap();
    let matrices = matrices(&model);
    let lost_bytes = loaded.lost.iter().map(|l| l.len).sum();
    let at: HashMap<u64, usize> = loaded
        .held
        .iter()
        .map(|h| (h.start, h.data.as_ptr() as usize))
        .collect();
    let lost = loaded.lost.clone();
    let stop = stopped.clone();
    gpu.adopt(
        &matrices.iter().collect::<Vec<_>>(),
        made,
        &loaded,
        Some(Box::new(move || {
            let mut room = back.into_iter();
            let mut src = Damaged { bytes, how: again };
            load::reread(&mut src, &lost, &mut |_| room.next())
                .map(|rows| rows.into_iter().map(|(s, r)| (at[&s], r)).collect())
                .map_err(|e| e.to_string())
        })),
        Box::new(move |f| stop.lock().unwrap().push(f.why.clone())),
    )
    .unwrap();
    model.for_each_shared_input(&mut |mats| gpu.share_input(mats));
    let tokens = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| generate(&model, &gpu)))
        .unwrap_or_default();
    let off = gpu.is_off();
    gpu.release();
    let stopped = stopped.lock().unwrap().clone();
    Run {
        tokens,
        off,
        stopped,
        lost_bytes,
    }
}

/// The loop's configuration with the output head's share set.
fn head(percent: u8, c: Config) -> Config {
    Config {
        head_percent: percent,
        ..c
    }
}

#[test]
fn a_q3_k_head_loads_split_and_gives_the_same_tokens() {
    let bytes = tq1_fixture::Tq1Fixture {
        rotated: true,
        split: true,
        f32_output: false,
    }
    .build_q3_k_head();
    let want = whole_tokens(&bytes);
    // The head's share, above, below and equal to the others'.
    let configs: [fn() -> Config; 4] = [
        || head(1, config(60, Ternary::T2, Loads::TexelBatches)),
        || head(60, config(60, Ternary::T2, Loads::TexelBatches)),
        || head(100, config(50, Ternary::T2, Loads::TexelBatches)),
        || head(80, config(100, Ternary::Tq1, Loads::Global)),
    ];
    for c in configs {
        let at = c().head_percent;
        let got = run(&bytes, Fault::None, c, Again::Good);
        assert_eq!(got.tokens, want, "head at {at}");
        assert!(!got.off && got.stopped.is_empty(), "head at {at}");
        for fault in [Fault::Timeout(3), Fault::Hot(9)] {
            let got = run(&bytes, fault, c, Again::Good);
            assert!(got.off, "head at {at}, {fault:?}");
            assert_eq!(got.tokens, want, "head at {at}, {fault:?}");
        }
    }
}

fn models_under_test() -> Vec<(&'static str, Vec<u8>)> {
    let ternary = tq1_fixture::Tq1Fixture {
        rotated: true,
        split: true,
        f32_output: false,
    }
    .build();
    vec![("llama", models::mixed_llama()), ("qwen35", ternary)]
}

#[test]
fn split_buffers_and_tokens_are_the_whole_loads() {
    let configs: [fn() -> Config; 4] = [
        || config(60, Ternary::T2, Loads::TexelBatches),
        || config(50, Ternary::Tq1, Loads::Texel),
        || config(65, Ternary::T2, Loads::Global),
        || config(100, Ternary::T2, Loads::TexelBatches),
    ];
    for (name, bytes) in models_under_test() {
        let want = whole_tokens(&bytes);
        for c in configs {
            let got = run(&bytes, Fault::None, c, Again::Good);
            let percent = c().prefill_percent;
            assert_eq!(got.tokens, want, "{name} at {percent}");
            assert!(!got.off && got.stopped.is_empty(), "{name} at {percent}");
            assert!(got.lost_bytes > 0, "{name}");
        }
    }
}

#[test]
fn after_a_gpu_fault_the_rows_are_read_again_and_the_tokens_are_the_same() {
    let c: fn() -> Config = || config(60, Ternary::T2, Loads::TexelBatches);
    for (name, bytes) in models_under_test() {
        let want = whole_tokens(&bytes);
        for n in [1, 2, 5, 20] {
            for fault in [Fault::Timeout(n), Fault::NoFence(n), Fault::Hot(n)] {
                let got = run(&bytes, fault, c, Again::Good);
                assert!(got.off, "{name} {fault:?}");
                assert_eq!(got.tokens, want, "{name} {fault:?}");
                assert!(got.stopped.is_empty(), "{name} {fault:?}");
            }
        }
    }
}

#[test]
fn rows_that_cannot_be_read_again_stop_the_run_with_the_reason() {
    let c: fn() -> Config = || config(60, Ternary::T2, Loads::TexelBatches);
    let (name, bytes) = models_under_test().remove(0);
    for (again, why) in [
        (Again::Fails, "reading the model failed"),
        (Again::Changed, "differ from those first loaded"),
    ] {
        let got = run(&bytes, Fault::Timeout(3), c, again);
        assert!(got.tokens.is_empty(), "{name}: it went on");
        assert!(
            got.stopped.len() == 1 && got.stopped[0].contains(why),
            "{:?}",
            got.stopped
        );
    }
}

#[test]
fn integrity_bounds_and_allocation_are_refused_with_their_reason() {
    let cpu = cpu();
    let bytes = models::mixed_llama();
    let c = config(60, Ternary::T2, Loads::TexelBatches);
    let limits = Limits::default();
    let s = spec(&c);
    let mut small = [0; 64];
    let short = load::read_header(&mut SliceRead(&bytes), &mut small, &limits, &s);
    assert_eq!(short.unwrap_err(), Error::HeaderTooLong);
    let cut = &bytes[..bytes.len() - 100];
    let mut buffer = vec![0; 1 << 20];
    assert!(matches!(
        load::read_header(&mut SliceRead(cut), &mut buffer, &limits, &s),
        Err(Error::Header(_))
    ));

    let header = load::read_header(&mut SliceRead(&bytes), &mut buffer, &limits, &s).unwrap();
    let digest = benchmark::sha256::hex(&{
        let mut h = benchmark::sha256::Sha256::new();
        h.update(&bytes);
        h.finalize()
    });
    let attempt = |sidecar: Option<&[u8]>, scratch: usize, fault: Fault| {
        let mut buffers = Buffers::new(&header);
        let gpu = GpuBackend::new(
            &*cpu,
            Sim::new(fault),
            config(60, Ternary::T2, Loads::Texel),
        )
        .unwrap();
        split(
            &mut SliceRead(&bytes),
            &header,
            &mut buffers,
            &gpu,
            scratch,
            Verify {
                sidecar,
                policy: IntegrityPolicy::RequireSidecar,
            },
        )
        .map(|(l, _)| (l.sha256.clone(), l.verified))
    };
    assert_eq!(
        attempt(Some(digest.as_bytes()), 1 << 16, Fault::None),
        Ok((digest.clone(), true))
    );
    assert_eq!(attempt(None, 1 << 16, Fault::None), Err(Error::Unverified));
    let wrong = "0".repeat(64);
    assert!(matches!(
        attempt(Some(wrong.as_bytes()), 1 << 16, Fault::None),
        Err(Error::Checksum { .. })
    ));
    assert_eq!(
        attempt(Some(b"nonsense"), 1 << 16, Fault::None),
        Err(Error::Sidecar)
    );
    assert!(matches!(
        attempt(Some(digest.as_bytes()), 8, Fault::None),
        Err(Error::Scratch(_))
    ));
    // The third allocation of the load, after the runner's own.
    assert!(matches!(
        attempt(Some(digest.as_bytes()), 1 << 16, Fault::Alloc(5)),
        Err(Error::Gpu(_))
    ));
}

/// The trace is off unless asked for, counts every submission, and changes no
/// token.
#[test]
fn a_trace_counts_the_submissions_and_leaves_the_tokens_alone() {
    let bytes = models::mixed_llama();
    let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
    let model = Model::load(&gguf).unwrap();
    let cpu = cpu();
    let traced = |level| {
        let c = config(60, Ternary::T2, Loads::Texel);
        let backend = GpuBackend::new(cpu.as_ref(), Sim::new(Fault::None), c).unwrap();
        model
            .for_each_offload_matrix(&mut |w| {
                backend.upload(w);
                Ok(())
            })
            .unwrap();
        backend.set_trace(level);
        backend.begin_phase(Phase::Prefill);
        let tokens = generate(&model, &backend);
        (tokens, backend.trace(), backend.stats())
    };
    let (off, none, _) = traced(TraceLevel::Off);
    let (on, [read, write], stats) = traced(TraceLevel::Summary);
    assert_eq!(off, on);
    assert_eq!(none, [PhaseTrace::default(); 2]);
    assert!(stats.submissions > 0);
    assert_eq!(read.submissions + write.submissions, stats.submissions);
    assert!(read.total() >= read.wait + read.readback);
}
