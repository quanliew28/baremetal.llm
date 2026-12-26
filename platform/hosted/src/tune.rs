//! `bmllm tune`, and the stored profile that `run` and `bench` may use
//! (`exec_planner`). Tuning happens only when asked for.

use backend_aarch64::Aarch64;
use backend_scalar::Scalar;
use compute::Backend;
use exec_planner::{Candidates, Identity, Manual, Measure, Plan};
use inference_core::mtp::greedy_argmax;
use inference_core::{Model, NoHook, Session, SessionOptions};
use model_format::{Gguf, Limits};
use platform_api::{Clock, ModelStore};
use platform_hosted::affinity::{self, Affinity, Cpu};
use platform_hosted::gpu::GpuOptions;
use platform_hosted::placement::{Placement, Resolved};
use platform_hosted::{detect_cpu_features, platform_info, FileModelStore, HostClock, ThreadPool};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Raise when the kernels' speed changes without the version changing.
const KERNEL_REVISION: u32 = 1;
const HEAD_BYTES: u64 = 1 << 20;
const TAIL_BYTES: u64 = 64 << 10;
const PROMPT_TOKENS: usize = 128;
const DECODE_TOKENS: usize = 16;
/// Read before writing is timed; short, to leave the budget to measuring.
const DECODE_PROMPT: usize = 16;

const USAGE: &str = "\
usage: bmllm tune --model M [--budget SECONDS] [--out FILE] [--backend scalar|aarch64]
  Measures worker counts, prefill chunks and kernels for this model on this
  device for at most about SECONDS (default 15, at most 120) after loading it,
  and writes FILE (default M.bmtune). `run` uses that file while the device,
  cores, model and program are unchanged (--no-tuned: not); `bench` only with
  --tuned FILE. --workers, --prefill-workers, --decode-workers, --batch and
  BMLLM_KQUANT always win over it.";

/// The default place of a model's profile.
pub fn profile_path(model: &str) -> PathBuf {
    PathBuf::from(format!("{model}.bmtune"))
}

struct Facts {
    device: String,
    cpu: String,
    model: String,
    quantization: String,
    kernels: String,
    runtime: String,
}

impl Facts {
    fn gather(model: &str, quantization: &str, backend: &str) -> Result<Facts, String> {
        let cpus: Vec<String> = affinity::topology()
            .iter()
            .map(|c: &Cpu| format!("{}:{}:{}", c.id, c.capacity, c.max_khz))
            .collect();
        let info = platform_info();
        Ok(Facts {
            device: info.device.to_string(),
            cpu: format!(
                "{} [{}] {:?}",
                info.cpu_count,
                cpus.join(" "),
                detect_cpu_features()
            ),
            model: fingerprint(Path::new(model))
                .map_err(|e| format!("cannot read {model}: {e}"))?,
            quantization: quantization.to_string(),
            kernels: format!("{backend} {KERNEL_REVISION}"),
            runtime: crate::version_line(),
        })
    }

    fn identity(&self) -> Identity<'_> {
        Identity {
            device: &self.device,
            cpu: &self.cpu,
            model: &self.model,
            quantization: &self.quantization,
            kernels: &self.kernels,
            runtime: &self.runtime,
        }
    }
}

/// The file's length and a hash of its first and last parts: cheap at every
/// start, and it tells apart any two models that matter for speed.
fn fingerprint(path: &Path) -> std::io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let len = file.metadata()?.len();
    let mut bytes = Vec::new();
    (&mut file).take(HEAD_BYTES).read_to_end(&mut bytes)?;
    file.seek(SeekFrom::Start(len.saturating_sub(TAIL_BYTES)))?;
    file.take(TAIL_BYTES).read_to_end(&mut bytes)?;
    let hash = exec_planner::fnv1a(exec_planner::FNV_SEED, &bytes);
    Ok(format!("{len}-{hash:016x}"))
}

/// What the command line asked for of the things a profile can choose.
#[derive(Debug, Default)]
pub struct Asked {
    pub placement: Placement,
    pub workers: Option<usize>,
    pub batch: Option<usize>,
    /// `--tuned FILE`.
    pub tuned: Option<String>,
}

/// Where to run and the chunk to use.
#[derive(Debug)]
pub struct Settled {
    /// The placement flags, with the profile's counts where none were given.
    pub placement: Placement,
    pub workers: Option<usize>,
    pub batch: usize,
}

impl Settled {
    /// The counts and CPUs, after setting this thread's cores as `--affinity`
    /// does, unless `--cpus` or `--pin` choose them. Call before the pool
    /// starts.
    pub fn place(&self, gpu: &mut GpuOptions, on_gpu: bool) -> Result<Resolved, String> {
        let p = &self.placement;
        let fallback = if p.chooses_cpus() {
            gpu.affinity = Some(Affinity::None);
            affinity::usual_workers()
        } else {
            let phases = p.prefill_workers.max(p.decode_workers);
            let placed = gpu.place(on_gpu, phases.max(self.workers));
            match phases {
                // A phase without its own count does not follow the other's.
                Some(_) => affinity::usual_workers(),
                None => placed,
            }
        };
        p.resolve(&affinity::topology(), self.workers, fallback)
    }
}

/// Manual flags, then a matching profile, then today's defaults. `profile`:
/// the file to look for, if any. Sets the K-quant kernels if the profile does.
pub fn settle(
    asked: &Asked,
    profile: Option<&Path>,
    model: &str,
    quantization: &str,
    backend: &str,
) -> Result<Settled, String> {
    let mut placement = asked.placement.clone();
    let default_batch = platform_hosted::HOSTED_PREFILL_BATCH;
    let mut batch = asked.batch;
    if let Some(path) = profile {
        match load(path, model, quantization, backend)? {
            Ok(plan) => {
                // `--workers` or a choice of CPUs is a manual worker count.
                let free = asked.workers.is_none() && placement.cpus.is_none() && !placement.pin;
                let kquant_env = std::env::var_os("BMLLM_KQUANT").is_some();
                let plan = plan.overridden(Manual {
                    prefill_workers: placement.prefill_workers.map(|n| n as u16),
                    decode_workers: placement.decode_workers.map(|n| n as u16),
                    batch: batch.map(|n| n as u16),
                    fast_kquant: kquant_env.then(backend_aarch64::fast_kquant),
                });
                if free || placement.prefill_workers.is_some() {
                    placement.prefill_workers = Some(plan.prefill_workers.into());
                }
                if free || placement.decode_workers.is_some() {
                    placement.decode_workers = Some(plan.decode_workers.into());
                }
                batch = Some(plan.batch.into());
                backend_aarch64::set_fast_kquant(plan.fast_kquant);
                eprintln!("tuned: using {}", path.display());
            }
            Err(why) => eprintln!("tuned: {} not used: {why}", path.display()),
        }
    }
    Ok(Settled {
        placement,
        workers: asked.workers,
        batch: batch.unwrap_or(default_batch),
    })
}

/// The outer error: the path or model cannot be read at all. The inner one:
/// the profile is there and is not to be used.
fn load(
    path: &Path,
    model: &str,
    quantization: &str,
    backend: &str,
) -> Result<Result<Plan, String>, String> {
    let mut bytes = Vec::new();
    let read = std::fs::File::open(path).and_then(|f| {
        f.take(exec_planner::MAX_PROFILE_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
    });
    if let Err(e) = read {
        return Ok(Err(format!("cannot be read: {e}")));
    }
    let facts = Facts::gather(model, quantization, backend)?;
    Ok(exec_planner::decode(&bytes, &facts.identity()).map_err(|e| format!("{e:?}")))
}

/// Bind the thread as `run` would for a pool of `workers`: the fast cores
/// while they are enough, else every core.
fn bind(topology: &[Cpu], workers: usize) {
    let Ok(fast) = affinity::select(topology, "auto") else {
        return;
    };
    let spec = if workers <= fast.len() { "auto" } else { "all" };
    if let Ok(cpus) = affinity::select(topology, spec) {
        // Where binding is not possible the measurement is of what `run` gets.
        let _ = affinity::set_mask(&cpus);
    }
}

/// What `run` does without a profile, where tuning starts.
fn start_plan(workers: usize) -> Plan {
    Plan {
        prefill_workers: workers as u16,
        decode_workers: workers as u16,
        batch: platform_hosted::HOSTED_PREFILL_BATCH as u16,
        fast_kquant: backend_aarch64::fast_kquant(),
    }
}

/// Whether the other `Q4_K` / `Q6_K` kernels are worth a trial: only plain
/// rows have two; the repacked ones have one, whatever the switch says.
fn tries_kquant(backend: &str, quantization: &str, repacked: bool) -> bool {
    backend == "aarch64" && !repacked && quantization.split(',').any(|t| t == "q4_k" || t == "q6_k")
}

pub fn run(args: &[String]) -> Result<(), String> {
    let (mut model_path, mut out, mut backend_name, mut budget) = (None, None, None, 15u64);
    let mut args = args.iter();
    while let Some(a) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("missing value for {a}"));
        match a.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            "--model" | "-m" => model_path = Some(value()?.clone()),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--backend" => backend_name = Some(value()?.clone()),
            "--budget" => {
                budget = value()?
                    .parse()
                    .ok()
                    .filter(|&s| (1..=120).contains(&s))
                    .ok_or("invalid --budget: 1 to 120 seconds")?;
            }
            other => return Err(format!("unknown tune option: {other}\n{USAGE}")),
        }
    }
    let model_path = model_path.ok_or_else(|| format!("missing --model M\n{USAGE}"))?;
    let out = out.unwrap_or_else(|| profile_path(&model_path));
    let store = FileModelStore::from_file(&model_path)
        .map_err(|e| format!("cannot read {model_path}: {e}"))?;
    let mut bytes = store.bytes(0).ok_or("model store is empty")?.to_vec();
    drop(store);
    let scalar = Scalar;
    let aarch64 = Aarch64::new(detect_cpu_features());
    let name = backend_name
        .as_deref()
        .unwrap_or(if cfg!(target_arch = "aarch64") {
            "aarch64"
        } else {
            "scalar"
        });
    let backend: &dyn Backend = match name {
        "scalar" => &scalar,
        "aarch64" => &aarch64,
        other => return Err(format!("unknown backend: {other} (use scalar|aarch64)")),
    };
    // As `run` loads it.
    let proofs = if name == "aarch64" && detect_cpu_features().dotprod {
        let mut shards = [&mut bytes[..]];
        let q4 = inference_core::repack_q4_0x4(&mut shards, &Limits::default(), &mut || true)
            .map_err(|e| format!("repack error: {e:?}"))?;
        let q8 = inference_core::repack_q8_0x4(&mut shards, &Limits::default(), &mut || true)
            .map_err(|e| format!("repack error: {e:?}"))?;
        let k = if platform_hosted::krepack_enabled() {
            let k = inference_core::repack_kx4(&mut shards, &Limits::default(), &mut || true)
                .map_err(|e| format!("repack error: {e:?}"))?;
            Some(k)
        } else {
            None
        };
        Some((q4, q8, k))
    } else {
        None
    };
    let gguf =
        Gguf::parse(&bytes, &Limits::default()).map_err(|e| format!("gguf parse error: {e:?}"))?;
    let quantization = crate::bench::detect_quantization(&gguf);
    let k_repacked = proofs
        .as_ref()
        .and_then(|(_, _, k)| k.as_ref())
        .is_some_and(|k| k.tensors() > 0);
    let kquant = tries_kquant(name, &quantization, k_repacked);
    let tokenizer =
        tokenizer::Tokenizer::from_gguf(&gguf).map_err(|e| format!("tokenizer error: {e:?}"))?;
    let mut model = Model::load(&gguf).map_err(|e| format!("model error: {e:?}"))?;
    if let Some((q4, q8, k)) = &proofs {
        model
            .adopt_q4_0x4(q4)
            .and_then(|()| model.adopt_q8_0x4(q8))
            .and_then(|()| k.as_ref().map_or(Ok(()), |k| model.adopt_kx4(k)))
            .map_err(|e| format!("repack adopt error: {e:?}"))?;
    }
    let prompt = crate::bench::corpus_prompt(&tokenizer, PROMPT_TOKENS)?;
    let context_len = (PROMPT_TOKENS + DECODE_TOKENS + 1).min(model.config.max_seq_len);
    if context_len <= DECODE_TOKENS + 16 {
        return Err("the model's context is too short to tune".into());
    }
    let prompt = &prompt[..prompt.len().min(context_len - DECODE_TOKENS - 1)];
    let topology = affinity::topology();
    let cpu_count = platform_info().cpu_count;
    let fast = affinity::usual_workers();
    let mut workers: Vec<u16> = [1, fast.saturating_sub(1), fast, fast + 2, cpu_count]
        .into_iter()
        .filter(|&n| (1..=cpu_count).contains(&n))
        .map(|n| n.min(usize::from(exec_planner::MAX_WORKERS)) as u16)
        .collect();
    workers.sort_unstable();
    workers.dedup();
    let start = start_plan(fast);
    // The reply under a plan: its prompt read and written as `run` would.
    let tokens = |plan: Plan| -> Option<Vec<u32>> {
        backend_aarch64::set_fast_kquant(plan.fast_kquant);
        bind(
            &topology,
            plan.prefill_workers.max(plan.decode_workers).into(),
        );
        let read = ThreadPool::new(plan.prefill_workers.into());
        let write = ThreadPool::new(plan.decode_workers.into());
        let options = SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len,
            max_bytes: u64::MAX,
        };
        let mut session =
            Session::new_with_prefill_batch(&model, options, plan.batch.into()).ok()?;
        session.prefill(prompt, backend, &read, &mut NoHook).ok()?;
        let mut reply = Vec::with_capacity(DECODE_TOKENS);
        for _ in 0..DECODE_TOKENS {
            let next = greedy_argmax(session.logits());
            reply.push(next);
            session.decode(next, backend, &write, &mut NoHook).ok()?;
        }
        Some(reply)
    };
    let clock = HostClock::new();
    let now_ms = || clock.now_ns() / 1_000_000;
    let mut speed = |plan: Plan, what: Measure| -> Option<u64> {
        backend_aarch64::set_fast_kquant(plan.fast_kquant);
        let most = plan.prefill_workers.max(plan.decode_workers);
        bind(&topology, most.into());
        let workers = match what {
            Measure::Prefill => plan.prefill_workers,
            Measure::Decode => plan.decode_workers,
        };
        let pool = ThreadPool::new(workers.into());
        let options = SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len,
            max_bytes: u64::MAX,
        };
        let mut session =
            Session::new_with_prefill_batch(&model, options, plan.batch.into()).ok()?;
        let prompt = match what {
            Measure::Prefill => prompt,
            Measure::Decode => &prompt[..prompt.len().min(DECODE_PROMPT)],
        };
        let t0 = clock.now_ns();
        session.prefill(prompt, backend, &pool, &mut NoHook).ok()?;
        let (count, ns) = match what {
            Measure::Prefill => (prompt.len(), clock.now_ns() - t0),
            Measure::Decode => {
                let t0 = clock.now_ns();
                // The same token each time: only the time counts.
                for _ in 0..DECODE_TOKENS {
                    session
                        .decode(prompt[0], backend, &pool, &mut NoHook)
                        .ok()?;
                }
                (DECODE_TOKENS, clock.now_ns() - t0)
            }
        };
        let rate = count as u64 * 1_000_000_000_000 / ns.max(1);
        eprintln!(
            "tune: {what:?} workers={workers} batch={} fast_kquant={} {:.1} tok/s",
            plan.batch,
            plan.fast_kquant,
            rate as f64 / 1e3
        );
        Some(rate)
    };
    // Once unmeasured, so that the first candidate does not pay for cold memory.
    let _ = speed(start, Measure::Prefill);
    let candidates = Candidates {
        workers: &workers,
        batches: &exec_planner::BATCHES,
        kquant,
    };
    let tuned = exec_planner::tune(
        start,
        &candidates,
        budget * 1000,
        &mut || now_ms(),
        &mut speed,
    );
    if tuned.measured == 0 {
        return Err("nothing was measured".into());
    }
    let mut plan = tuned.plan;
    if plan != start && tokens(start).is_none_or(|want| tokens(plan) != Some(want)) {
        eprintln!("tune: the measured plan does not give the same tokens: keeping the defaults");
        plan = start;
    }
    let facts = Facts::gather(&model_path, &quantization, backend.name())?;
    let mut text = [0u8; exec_planner::MAX_PROFILE_BYTES];
    let n = exec_planner::encode(&facts.identity(), plan, &mut text)
        .ok_or("the profile cannot be written down")?;
    // Whole or not at all.
    let part = out.with_extension("bmtune.part");
    std::fs::write(&part, &text[..n])
        .and_then(|()| std::fs::rename(&part, &out))
        .map_err(|e| format!("cannot write {}: {e}", out.display()))?;
    println!(
        "tune: prefill_workers={} decode_workers={} batch={} fast_kquant={} ({} measurements{}) -> {}",
        plan.prefill_workers,
        plan.decode_workers,
        plan.batch,
        plan.fast_kquant,
        tuned.measured,
        if tuned.complete {
            ""
        } else {
            ", cut short by the budget"
        },
        out.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tuning_starts_from_the_defaults_and_tries_only_kernels_that_differ() {
        assert_eq!(start_plan(4).fast_kquant, backend_aarch64::fast_kquant());
        assert!(tries_kquant("aarch64", "f32,q4_k", false));
        assert!(!tries_kquant("aarch64", "f32,q4_k", true));
        assert!(!tries_kquant("aarch64", "q4_0", false));
        assert!(!tries_kquant("scalar", "q4_k", false));
    }

    #[test]
    fn a_profile_fills_only_what_was_not_asked_for() {
        let dir = std::env::temp_dir().join(format!("bmtune-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let model = dir.join("m.gguf");
        std::fs::write(&model, b"model bytes").unwrap();
        let model = model.to_str().unwrap();
        let file = profile_path(model);
        let facts = Facts::gather(model, "q8_0", "scalar").unwrap();
        let plan = Plan {
            prefill_workers: 3,
            decode_workers: 2,
            batch: 32,
            fast_kquant: false,
        };
        let mut text = [0u8; exec_planner::MAX_PROFILE_BYTES];
        let n = exec_planner::encode(&facts.identity(), plan, &mut text).unwrap();
        std::fs::write(&file, &text[..n]).unwrap();
        let settled = |asked: &Asked| {
            let s = settle(asked, Some(&file), model, "q8_0", "scalar").unwrap();
            let c = s
                .placement
                .resolve(&[], s.workers, affinity::usual_workers())
                .unwrap();
            (c.prefill, c.decode, s.batch)
        };
        assert_eq!(settled(&Asked::default()), (3, 2, 32));
        let asked = Asked {
            workers: Some(5),
            batch: Some(128),
            ..Asked::default()
        };
        assert_eq!(settled(&asked), (5, 5, 128));
        let mut asked = Asked::default();
        asked.placement.decode_workers = Some(7);
        assert_eq!(settled(&asked), (3, 7, 32));
        // Another model in the same place: the profile is stale.
        let usual = affinity::usual_workers();
        let batch = platform_hosted::HOSTED_PREFILL_BATCH;
        std::fs::write(model, b"other bytes").unwrap();
        assert_eq!(settled(&Asked::default()), (usual, usual, batch));
        // Damaged, and then missing.
        std::fs::write(&file, b"garbage").unwrap();
        assert_eq!(settled(&Asked::default()), (usual, usual, batch));
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(settle(&Asked::default(), Some(&file), model, "q8_0", "scalar").is_ok());
    }
}
