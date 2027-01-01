//! `bmllm` — hosted command-line front end: `info`, `tokenize`, `run`.
//!
//! Agent F adds `bmllm bench` in a separate file `platform/hosted/src/bench.rs`:
//! declare `mod bench;` at the top of this file and dispatch `"bench"` from
//! `run_cli` below.
//! OWNER: Agent D.

#[cfg(feature = "apps")]
mod agent_cli;
#[cfg(feature = "apps")]
mod apps_cli;
mod bench;
mod context_lab;
mod data;
#[cfg(feature = "apps")]
mod demo_cli;
mod info_json;
mod models;
mod profile_mem;
#[cfg(feature = "apps")]
mod propose_cli;
mod session_cli;
mod tune;

use backend_aarch64::Aarch64;
use backend_scalar::Scalar;
use compute::Backend;
use inference_core::checkpoint::SpeculativeSnapshot;
use inference_core::conversation::Conversation;
use inference_core::mtp::{MtpPlan, MTP_MAX_BATCH};
use inference_core::{Model, NoHook, Sampler, SamplerConfig, Session, SessionOptions};
use model_format::{Gguf, Limits, MetaValue};
use platform_api::{Clock, Console, ModelStore, WorkerPool};
use platform_hosted::placement::PhaseWorkers;
use platform_hosted::{
    detect_cpu_features, platform_info, FileModelStore, HostClock, StdoutConsole,
};
use std::process::ExitCode;
use tokenizer::{Tokenizer, Utf8Stream};

/// Release version from the repository `VERSION` file, captured at build time.
const RELEASE_VERSION: &str = env!("BMLLM_VERSION");
/// Short git commit at build time (`unknown` when git is unavailable).
const GIT_COMMIT_SHORT: &str = env!("BMLLM_GIT_COMMIT_SHORT");

fn version_line() -> String {
    format!("bmllm {RELEASE_VERSION} ({GIT_COMMIT_SHORT})")
}

const USAGE: &str = "\
usage:
  bmllm --version
  bmllm info [--model M] [--json]  (--json: machine-readable manifest)
  bmllm models list|inspect|verify <dir>
  bmllm paged-bench --model M [--budget-mib N] [--frame-kib N] [--verify none|sha256]
  bmllm paged-bench run --model M [--budget-mib N | --ram-budget-mib N] [--frame-kib N]
          [--prompt-ids CSV] [--gen N] [--context N] [--workers N]
          [--backend scalar|aarch64]
  bmllm tokenize --model M --text T [--ids] [--no-bos]
  bmllm run --model M --prompt P [-n N] [--temp F] [--top-k N] [--top-p F]
          [--seed N] [--workers N] [--backend scalar|aarch64] [--context N]
          [--kv f32|f16|q8_0] [--max-bytes N] [--print-token-ids] [--stop-at-eos]
          [--no-repack] [--mtp N] [--ram-budget-mib N]
          [--gpu] [--gpu-all] [--gpu-check] [--gpu-max-clock]
          [--gpu-share PERCENT] [--gpu-head-share PERCENT] [--gpu-spin MS]
          [--prefill-backend cpu|gpu|share|auto] [--decode-backend ...]
          [--prefill-gpu-share PERCENT] [--decode-gpu-share PERCENT]
          [--gpu-stats FILE] (JSON: time and GPU counters by phase)
          [--profile FILE] (bmprof lines: time by layer and operation)
          [--gpu-balance] (move each matrix's share so neither side waits)
          [--gpu-ternary tq1|t2|auto] (TQ1_0's layout on the GPU: t2 is
          faster and 21 % larger; auto, the default, takes it when it fits)
          [--gpu-loads texel|global|texel-batches|q4-texel] (weight loads)
          [--affinity auto|fast|none] (fast: the fastest cores, one worker
          each; auto, the default on Android: the same where there are slower
          cores too and these may be used)
          [--soak SECONDS] (after the run, repeat it until SECONDS have
          passed, comparing the tokens; decode tok/s every 30 s; stops if the
          GPU turns off; greedy only)
          [--worker-spin US] (idle workers spin this long; default 500)
          [--prefill-workers N] [--decode-workers N] [--batch 16..128]
          [context flags, listed by `bmllm context-lab --help`]
          [--cpus auto|all|topN|LIST] [--pin] (CPUs by rank, fastest first;
          --pin: one per worker) [--tuned FILE] [--no-tuned] (the profile of
          `bmllm tune`; M.bmtune is used by itself while it matches)
          (--gpu runs the TQ1_0 matmuls on an Adreno 650 through KGSL, Android
          only, with the same tokens; --gpu-all also Q4_0 and Q8_0, which is
          slower than the CPU; --gpu-check also computes them on the CPU and
          stops at the first difference; --gpu-max-clock holds the GPU clock; --gpu-share gives the
          GPU that percent of each matrix, the workers the rest; --gpu-head-share
          the same for a Q3_K output head, 0 by default.)
          (--ram-budget-mib refuses a resident run that does not fit, before
          the file is read; it never switches to paging. --max-bytes bounds
          the session only)
  bmllm generate ...                    (the same as run)
  bmllm chat --model M [-n N] [run options]  (one message per line of
          standard input; -n: most tokens of a reply, 128 by default)
          [--session-dir DIR --session NAME [--save-session] [--resume]]
          (for generate and chat; needs a context mode other than full.
          Nothing is written without --save-session; the files are not
          encrypted. --resume takes the same context flags as the save.)
  bmllm session list|delete --session-dir DIR [--session NAME]
  bmllm bench --model M [options]       (bmllm bench --help for options)
  bmllm context-lab --model M [options] (long-context workloads by mode)
  bmllm propose MODEL|none REPORT       (a proposal to review; needs --features apps)
  bmllm tune --model M [--budget S]     (measure and store a profile)
  bmllm profile-mem [--workers N] [--affinity auto|fast|none] [--gpu-max-clock]
          (memory bandwidth of CPU, GPU and both, and synchronisation costs)
  bmllm data <dir> list|show [TARGET]|gc";

#[derive(Debug, Default)]
struct Opts {
    model: Option<String>,
    text: Option<String>,
    prompt: Option<String>,
    n: Option<usize>,
    temp: Option<f32>,
    top_k: Option<usize>,
    top_p: Option<f32>,
    seed: Option<u64>,
    workers: Option<usize>,
    backend: Option<String>,
    context: Option<usize>,
    kv: Option<String>,
    max_bytes: Option<u64>,
    ram_budget_mib: Option<u64>,
    ids: bool,
    no_bos: bool,
    json: bool,
    print_token_ids: bool,
    stop_at_eos: bool,
    no_repack: bool,
    mtp: Option<usize>,
    op_profile: bool,
    gpu: platform_hosted::gpu::GpuOptions,
    gpu_stats: Option<String>,
    profile: Option<String>,
    /// `--soak`: seconds to repeat the run for.
    soak: Option<usize>,
    asked: tune::Asked,
    no_tuned: bool,
    context_flags: context_lab::Flags,
    session_flags: session_cli::Flags,
    /// `bmllm chat`.
    chat: bool,
    help: bool,
    positional: Option<String>,
}

fn parse_usize(name: &str, v: &str) -> Result<usize, String> {
    v.parse::<usize>()
        .map_err(|_| format!("invalid value for {name}: {v}"))
}

fn parse_opts(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts::default();
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        let mut take_value = |flag: &str| -> Result<String, String> {
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match a {
            "-h" | "--help" => o.help = true,
            "--model" | "-m" => o.model = Some(take_value(a)?),
            "--text" => o.text = Some(take_value(a)?),
            "--prompt" | "-p" => o.prompt = Some(take_value(a)?),
            "-n" | "--n" | "--n-predict" => {
                o.n = Some(parse_usize(a, &take_value(a)?)?);
            }
            "--temp" | "--temperature" => {
                let v = take_value(a)?;
                o.temp = Some(v.parse::<f32>().map_err(|_| format!("invalid {a}: {v}"))?);
            }
            "--top-k" => o.top_k = Some(parse_usize(a, &take_value(a)?)?),
            "--top-p" => {
                let v = take_value(a)?;
                o.top_p = Some(v.parse::<f32>().map_err(|_| format!("invalid {a}: {v}"))?);
            }
            "--seed" => {
                let v = take_value(a)?;
                o.seed = Some(v.parse::<u64>().map_err(|_| format!("invalid {a}: {v}"))?);
            }
            "--workers" | "-t" => {
                o.workers = Some(parse_usize(a, &take_value(a)?)?);
            }
            "--backend" => o.backend = Some(take_value(a)?),
            "--op-profile" => o.op_profile = true,
            "--context" | "-c" => {
                o.context = Some(parse_usize(a, &take_value(a)?)?);
            }
            "--kv" => {
                o.kv = Some(take_value(a)?);
            }
            "--max-bytes" => {
                let v = take_value(a)?;
                o.max_bytes = Some(v.parse::<u64>().map_err(|_| format!("invalid {a}: {v}"))?);
            }
            "--ram-budget-mib" => {
                let v = take_value(a)?;
                o.ram_budget_mib = Some(v.parse::<u64>().map_err(|_| format!("invalid {a}: {v}"))?);
            }
            "--ids" => o.ids = true,
            "--no-bos" => o.no_bos = true,
            "--json" => o.json = true,
            "--print-token-ids" => o.print_token_ids = true,
            "--stop-at-eos" => o.stop_at_eos = true,
            "--no-repack" => o.no_repack = true,
            "--gpu-stats" => o.gpu_stats = Some(take_value(a)?),
            "--profile" => o.profile = Some(take_value(a)?),
            "--soak" => o.soak = Some(parse_usize(a, &take_value(a)?)?),
            "--session-dir" => o.session_flags.dir = Some(take_value(a)?.into()),
            "--session" => o.session_flags.name = Some(take_value(a)?),
            "--save-session" => o.session_flags.save = true,
            "--resume" => o.session_flags.resume = true,
            "--batch" => o.asked.batch = Some(parse_usize(a, &take_value(a)?)?),
            "--tuned" => o.asked.tuned = Some(take_value(a)?),
            "--no-tuned" => o.no_tuned = true,
            flag if o.gpu.flag(flag, &mut || take_value(flag))? => {}
            flag if o.asked.placement.flag(flag, &mut || take_value(flag))? => {}
            "--mtp" => {
                o.mtp = Some(parse_usize(a, &take_value(a)?)?);
            }
            flag if o.context_flags.flag(flag, &mut || take_value(flag))? => {}
            other if other.starts_with('-') => {
                return Err(format!("unknown option: {other}"));
            }
            other => {
                if o.positional.is_some() {
                    return Err(format!("unexpected argument: {other}"));
                }
                o.positional = Some(other.to_string());
            }
        }
        i += 1;
    }
    Ok(o)
}

fn load_store(path: &str) -> Result<FileModelStore, String> {
    FileModelStore::from_file(path).map_err(|e| format!("cannot read {path}: {e}"))
}

fn model_path(o: &Opts) -> Result<&str, String> {
    o.model
        .as_deref()
        .or(o.positional.as_deref())
        .ok_or_else(|| "missing --model M".to_string())
}

fn cmd_info(o: &Opts) -> Result<(), String> {
    if o.json {
        return info_json::print(o.model.as_deref().or(o.positional.as_deref()));
    }
    let info = platform_info();
    println!("device: {}", info.device);
    println!("boot_env: {}", info.boot_env.as_str());
    println!("cpu_count: {}", info.cpu_count);
    println!("cpu_features: {:?}", info.cpu_features);
    println!("ram_total_bytes: N/A");
    if let Some(path) = o.model.as_deref().or(o.positional.as_deref()) {
        let store = load_store(path)?;
        let bytes = store
            .bytes(0)
            .ok_or_else(|| "model store is empty".to_string())?;
        let gguf = Gguf::parse(bytes, &Limits::default())
            .map_err(|e| format!("gguf parse error: {e:?}"))?;
        let tok = Tokenizer::from_gguf(&gguf).map_err(|e| format!("tokenizer error: {e:?}"))?;
        let model = Model::load(&gguf).map_err(|e| format!("model error: {e:?}"))?;
        let cfg = model.config;
        println!("model: {path}");
        println!("gguf_version: {}", gguf.version);
        println!("gguf_alignment: {}", gguf.alignment);
        println!("metadata_entries: {}", gguf.metadata().len());
        println!("tensors: {}", gguf.tensors().len());
        println!(
            "architecture: {}",
            gguf.metadata()
                .iter()
                .find(|(k, _)| *k == "general.architecture")
                .and_then(|(_, v)| match v {
                    MetaValue::Str(s) => Some(*s),
                    _ => None,
                })
                .unwrap_or("unknown")
        );
        println!(
            "config: vocab={} dim={} hidden={} layers={} heads={} kv_heads={} head_dim={} ctx={} rope_theta={} rms_eps={} tied={}",
            cfg.vocab_size,
            cfg.dim,
            cfg.hidden_dim,
            cfg.n_layers,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.max_seq_len,
            cfg.rope_theta,
            cfg.rms_eps,
            cfg.tied_embeddings
        );
        let tok_model = match gguf.get("tokenizer.ggml.model") {
            Some(MetaValue::Str(s)) => s,
            _ => "unknown",
        };
        println!(
            "tokenizer: model={} vocab={} bos={:?} eos={:?} unk={:?} add_bos={}",
            tok_model,
            tok.vocab_size(),
            tok.bos,
            tok.eos,
            tok.unk,
            tok.add_bos
        );
        println!("weight_bytes: {}", model.weight_bytes());
    }
    Ok(())
}

fn cmd_tokenize(o: &Opts) -> Result<(), String> {
    let path = model_path(o)?;
    let text = o
        .text
        .as_deref()
        .ok_or_else(|| "missing --text T".to_string())?;
    let store = load_store(path)?;
    let bytes = store
        .bytes(0)
        .ok_or_else(|| "model store is empty".to_string())?;
    let gguf =
        Gguf::parse(bytes, &Limits::default()).map_err(|e| format!("gguf parse error: {e:?}"))?;
    let tok = Tokenizer::from_gguf(&gguf).map_err(|e| format!("tokenizer error: {e:?}"))?;
    let mut ids = Vec::new();
    let add_bos = tok.add_bos && !o.no_bos;
    let max_tokens = text.len().saturating_mul(8).saturating_add(16);
    tok.encode(text, add_bos, max_tokens, &mut ids)
        .map_err(|e| format!("tokenize error: {e:?}"))?;
    if o.ids {
        println!("{ids:?}");
    } else {
        let mut pieces = Vec::new();
        for &id in &ids {
            pieces.clear();
            tok.piece_bytes(id, &mut pieces);
            let s = String::from_utf8_lossy(&pieces);
            let escaped: String = s
                .chars()
                .flat_map(|c| match c {
                    '\n' => "\\n".chars().collect::<Vec<_>>(),
                    '\r' => "\\r".chars().collect(),
                    '\t' => "\\t".chars().collect(),
                    '\'' => "\\'".chars().collect(),
                    '\\' => "\\\\".chars().collect(),
                    c => vec![c],
                })
                .collect();
            println!("{id:>6} -> '{escaped}'");
        }
    }
    Ok(())
}

fn cmd_run(o: &Opts) -> Result<(), String> {
    let path = model_path(o)?;
    let request = o.session_flags.request(o.context_flags.active())?;
    if o.chat {
        if o.prompt.is_some() {
            return Err("chat reads its messages from standard input".to_string());
        }
        if o.mtp.is_some() || o.soak.is_some() || o.profile.is_some() || o.gpu_stats.is_some() {
            return Err("chat does not take --mtp, --soak, --profile or --gpu-stats".to_string());
        }
    }
    if let Some(request) = &request {
        if o.soak.is_some() {
            return Err("--soak starts over and cannot be used with a session".to_string());
        }
        session_cli::Stored::check(request)?;
    }
    // A resumed session needs no new text.
    let prompt = match &o.prompt {
        Some(p) => Some(p.as_str()),
        None if o.chat || request.as_ref().is_some_and(|r| r.resume) => None,
        None => return Err("missing --prompt P".to_string()),
    };
    let n = o.n.unwrap_or(if o.chat { 128 } else { 32 });
    let backend_name = o
        .backend
        .as_deref()
        .unwrap_or(if cfg!(target_arch = "aarch64") {
            "aarch64"
        } else {
            "scalar"
        });
    let temp = o.temp.unwrap_or(0.0);
    let top_k = o.top_k.unwrap_or(0);
    let top_p = o.top_p.unwrap_or(1.0);
    let seed = o.seed.unwrap_or(0);
    let kv_type = parse_kv_type(o.kv.as_deref().unwrap_or("f32"))?;
    // Whole-process gate from the header, before the file is read.
    if let Some(mib) = o.ram_budget_mib {
        platform_hosted::admission::resident(
            std::path::Path::new(path),
            o.context,
            DEFAULT_MAX_CONTEXT,
            kv_type,
            platform_hosted::HOSTED_PREFILL_BATCH,
            mib.saturating_mul(1024 * 1024),
        )
        .map_err(|e| {
            format!(
                "resident run {e}. Paged inference is separate and never automatic: \
                 `bmllm paged-bench run --model {path} --ram-budget-mib {mib}`"
            )
        })?;
    }

    let mut bytes =
        platform_hosted::gpu::FileBytes::open(std::path::Path::new(path), o.gpu.enabled())
            .map_err(|e| format!("cannot read {path}: {e}"))?;
    // Phase 20 B1 / G4: interleave Q4_0 and Q8_0 weights in place when the
    // DotProd kernels will run (bit-identical results; see
    // inference_core::repack). `--no-repack` keeps both plain GGUF layouts.
    // `--gpu-all` needs the file's Q4_0 and Q8_0 layout for the GPU, so then
    // only the rows the CPU computes are interleaved, in a copy of their own.
    let interleave = backend_name == "aarch64" && detect_cpu_features().dotprod && !o.no_repack;
    let repack = interleave && !o.gpu.all;
    let proofs = if repack {
        let mut shards = [&mut bytes[..]];
        let t0 = std::time::Instant::now();
        let p4 = inference_core::repack_q4_0x4(&mut shards, &Limits::default(), &mut || true)
            .map_err(|e| format!("repack error: {e:?}"))?;
        let t4 = t0.elapsed().as_millis();
        let t1 = std::time::Instant::now();
        let p8 = inference_core::repack_q8_0x4(&mut shards, &Limits::default(), &mut || true)
            .map_err(|e| format!("repack error: {e:?}"))?;
        eprintln!(
            "repack: q4_0x4 {} tensors, {} bytes, {} ms; q8_0x4 {} tensors, {} bytes, {} ms",
            p4.tensors(),
            p4.bytes,
            t4,
            p8.tensors(),
            p8.bytes,
            t1.elapsed().as_millis()
        );
        Some((p4, p8))
    } else {
        None
    };
    // Q4_K and Q6_K are interleaved too unless `BMLLM_KREPACK=0`. Never with
    // the GPU, which reads the file's layout.
    let k_proof = if interleave && !o.gpu.enabled() && platform_hosted::krepack_enabled() {
        let t0 = std::time::Instant::now();
        let p = inference_core::repack_kx4(&mut [&mut bytes[..]], &Limits::default(), &mut || true)
            .map_err(|e| format!("repack error: {e:?}"))?;
        eprintln!(
            "repack: kx4 {} tensors, {} bytes, {} ms",
            p.tensors(),
            p.bytes,
            t0.elapsed().as_millis()
        );
        Some(p)
    } else {
        None
    };
    let gguf =
        Gguf::parse(&bytes, &Limits::default()).map_err(|e| format!("gguf parse error: {e:?}"))?;
    let tok = Tokenizer::from_gguf(&gguf).map_err(|e| format!("tokenizer error: {e:?}"))?;
    let mut model = Model::load(&gguf).map_err(|e| format!("model error: {e:?}"))?;
    if let Some((p4, p8)) = &proofs {
        model
            .adopt_q4_0x4(p4)
            .map_err(|e| format!("repack adopt error: {e:?}"))?;
        model
            .adopt_q8_0x4(p8)
            .map_err(|e| format!("repack adopt error: {e:?}"))?;
    }
    if let Some(p) = &k_proof {
        model
            .adopt_kx4(p)
            .map_err(|e| format!("repack adopt error: {e:?}"))?;
    }
    // Phase 20 D: capture model-weight categories while `model` is still
    // mutably borrowable (before `Session` borrows it).
    let mut ledger_bytes = [0u64; inference_core::memory::LEDGER_LEN];
    inference_core::memory::fill_model_weights(&mut model, &mut ledger_bytes);
    inference_core::memory::fill_model_metadata(&model, &mut ledger_bytes);
    inference_core::memory::fill_tokenizer_bytes(&tok, &mut ledger_bytes);
    // Default context: the model's limit, capped (Qwen3.5 declares 262144
    // tokens, which would reserve ~6.5 GB of KV cache); --context overrides.
    let mut context_len = o
        .context
        .unwrap_or(model.config.max_seq_len.min(DEFAULT_MAX_CONTEXT));
    let managed = o.context_flags.active();
    if managed && (o.mtp.is_some() || o.ram_budget_mib.is_some()) {
        return Err("--mtp and --ram-budget-mib do not take context flags".to_string());
    }
    let max_bytes = o.max_bytes.unwrap_or(u64::MAX);
    // Settled before the session, whose size depends on the chunk.
    let asked = tune::Asked {
        placement: o.asked.placement.clone(),
        workers: o.workers,
        batch: o.asked.batch,
        tuned: o.asked.tuned.clone(),
    };
    let default_profile = tune::profile_path(path);
    let profile_file = asked
        .tuned
        .as_deref()
        .map(std::path::Path::new)
        .or_else(|| default_profile.exists().then_some(&default_profile))
        .filter(|_| !o.no_tuned);
    let aarch64 = Aarch64::new(detect_cpu_features());
    let kernels = if backend_name == "aarch64" {
        aarch64.name()
    } else {
        "scalar"
    };
    let settled = tune::settle(
        &asked,
        profile_file,
        path,
        &bench::detect_quantization(&gguf),
        kernels,
    )?;
    let batch = settled.batch;
    let session_opts = SessionOptions {
        kv_type,
        context_len,
        max_bytes,
    };
    // Contract-8 gate when --max-bytes supplies an explicit budget. Without
    // it the hosted CLI has no configured budget and the host layer measures
    // no contiguous free extent, so do not invent either: keep relying on
    // Session::new's fallible allocation.
    if o.max_bytes.is_some() && !managed {
        let plan = Session::plan_with_prefill_batch(&model, &session_opts, batch)
        .map_err(|e| {
            format!(
                "session plan error: {e:?} (context_len={context_len}, max_bytes={max_bytes}, kv={})",
                kv_type.name()
            )
        })?;
        if let Err(refusal) =
            inference_core::memory::admit_session_plan(&plan, Some(max_bytes), None)
        {
            return Err(format!(
                "session admission refused: {} (context_len={context_len}, max_bytes={max_bytes}, kv={})",
                refusal.message(),
                kv_type.name()
            ));
        }
    }
    let template = match gguf.get("tokenizer.chat_template") {
        Some(MetaValue::Str(s)) => Some(s),
        _ => None,
    };
    let mut stored = match request {
        Some(request) => Some(session_cli::Stored::new(
            request,
            session_cli::model_digest(path)?,
            session_cli::tokenizer_digest(&tok, template),
        )?),
        None => None,
    };
    let mut opened = None;
    let mut session = if managed {
        let want = context_lab::Want {
            preset: o
                .context_flags
                .mode
                .unwrap_or(context_memory::config::ContextPreset::FullKv),
            requested: context_len as u64,
            kv: kv_type,
            max_bytes,
            batch,
            weights_bytes: bytes.len() as u64,
            // Pages are read back by this process only, so the size will do.
            model_digest: bytes.len() as u64,
        };
        let (session, made) =
            context_lab::open_with(&model, &o.context_flags, &want, stored.as_mut())?;
        context_lab::print_plan(&model, &made, kv_type);
        context_len = usize::try_from(made.config.params.requested_tokens)
            .map_err(|_| "context length too large".to_string())?;
        opened = Some(made);
        session
    } else {
        Session::new_with_prefill_batch(&model, session_opts, batch).map_err(|e| {
            format!(
            "session init error: {e:?} (context_len={context_len}, max_bytes={max_bytes}, kv={})",
            kv_type.name()
        )
        })?
    };

    if let (Some(stored), Some(made)) = (&mut stored, &opened) {
        session_cli::Stored::accepts(&session)?;
        stored.resume(&mut session, &made.config)?;
    }
    let resumed = session.position() > 0;

    let mut prompt_tokens = Vec::new();
    if let Some(prompt) = prompt {
        let add_bos = tok.add_bos && !o.no_bos && !resumed;
        tok.encode(prompt, add_bos, context_len, &mut prompt_tokens)
            .map_err(|e| format!("tokenize error: {e:?} (context_len={context_len})"))?;
        if prompt_tokens.is_empty() {
            return Err("prompt produced no tokens".to_string());
        }
    }

    let scalar = Scalar;
    let inner: &dyn Backend = match backend_name {
        "scalar" => &scalar,
        "aarch64" => &aarch64,
        other => return Err(format!("unknown backend: {other} (use scalar|aarch64)")),
    };
    let mut gpu_options = o.gpu.for_model(&model);
    gpu_options.record = o.gpu_stats.is_some();
    gpu_options.interleave = interleave && o.gpu.all;
    if let Some(note) = gpu_options.auto_note() {
        eprintln!("{note}");
    }
    let gpu = o
        .gpu
        .enabled()
        .then(|| platform_hosted::gpu::Gpu::start(inner, &model, gpu_options, Some(&bytes)))
        .flatten();
    let inner: &dyn Backend = gpu.as_ref().map_or(inner, |g| g.backend());
    let op_clock = HostClock::new();
    let op_now = || op_clock.now_ns();
    let gpu_now = gpu.as_ref().map(|g| move || g.stats());
    let profile = o.profile.as_ref().map(|_| {
        gpu_offload::Profile::new(
            inner,
            &op_now,
            gpu_now.as_ref().map(|f| f as &(dyn Fn() -> _ + Sync)),
            gguf.tensors().iter().map(|t| (t.name, t.data)),
        )
    });
    let inner: &dyn Backend = profile.as_ref().map_or(inner, |p| p);
    let timing = compute::timing::TimingBackend::new(inner, &op_now);
    let timed = o.op_profile || o.gpu_stats.is_some();
    let backend: &dyn Backend = if timed { &timing } else { inner };
    let chosen = settled.place(&mut gpu_options, gpu.is_some())?;
    let pool = settled.placement.start_pool(&chosen)?;
    if let Some(us) = gpu_options.worker_spin_us {
        pool.set_worker_spin(std::time::Duration::from_micros(u64::from(us)));
    }
    let phased = PhaseWorkers {
        inner: backend,
        pool: &pool,
        prefill: chosen.prefill,
        decode: chosen.decode,
    };
    let backend: &dyn Backend = if chosen.prefill == chosen.decode {
        backend
    } else {
        &phased
    };
    let rounds = profile.as_ref().map(|p| p.pool(&pool));
    let run_pool: &dyn WorkerPool = rounds.as_ref().map_or(&pool, |r| r);
    let mut sampler = Sampler::new(
        SamplerConfig {
            temperature: temp,
            top_k,
            top_p,
            seed,
        },
        model.config.vocab_size,
    );
    if resumed && temp > 0.0 {
        eprintln!("session: random sampling starts again from --seed");
    }
    if o.chat {
        let chat = session_cli::Chat {
            session: &mut session,
            model: &model,
            tokenizer: &tok,
            template,
            sampler: &mut sampler,
            backend,
            pool: run_pool,
            reply: n,
            print_ids: o.print_token_ids,
            config: opened.as_ref().map(|m| &m.config),
        };
        session_cli::chat(chat, stored.as_mut())?;
        if let Some(opened) = &opened {
            context_lab::print_metrics(&model, &session, opened.file);
        }
        return platform_hosted::gpu::check_outcome(&gpu_options, gpu.as_ref());
    }
    if o.profile.is_some() && o.mtp.is_some() {
        return Err("--profile does not run with --mtp".to_string());
    }
    if o.soak.is_some() && o.mtp.is_some() {
        return Err("--soak does not run with --mtp".to_string());
    }
    if let Some(n_max) = o.mtp {
        let mut conv = Conversation::new(session, backend, &pool, sampler, tok.eos);
        if let Err(refusal) = conv.enable_mtp_with_bounds(n_max, Some(max_bytes), None) {
            return Err(format!("mtp refused: MtpRefusal::{refusal:?}"));
        }
        let clock = HostClock::new();
        let t0 = clock.now_ns();
        conv.begin_user_turn(&prompt_tokens)
            .map_err(|e| format!("prefill error: {e:?}"))?;
        while conv.has_pending_prefill() {
            conv.prefill_step(prompt_tokens.len())
                .map_err(|e| format!("prefill error: {e:?}"))?;
        }
        let prefill_ns = clock.now_ns().saturating_sub(t0);
        let prefill_ops = timing.totals();
        let prefill_memory = platform_hosted::gpu_stats::Resident::now();
        timing.reset();
        if o.op_profile {
            print_op_profile("prefill", prefill_ops, prefill_ns);
            print_scheduler_profile(
                "prefill",
                conv.session().schedule_stats(),
                &conv.session().fallback_counts(),
            );
        }

        let mut generated: Vec<u32> = Vec::with_capacity(n);
        let mut decode_ns = 0u64;
        let mut decode_steps = 0usize;
        let mut ttft_ns = 0u64;
        let mut text_stream = Utf8Stream::default();
        let mut piece_buf: Vec<u8> = Vec::new();
        let mut console = StdoutConsole;

        if n > 0 {
            let mut next = conv
                .decode_step()
                .map_err(|e| format!("decode error: {e:?}"))?;
            ttft_ns = clock.now_ns().saturating_sub(t0);
            for k in 0..n {
                if o.stop_at_eos && Some(next) == tok.eos {
                    break;
                }
                generated.push(next);
                if !o.print_token_ids {
                    piece_buf.clear();
                    tok.piece_bytes(next, &mut piece_buf);
                    let pieces = piece_buf.clone();
                    text_stream.push(&pieces, &mut |s| console.write_str(s));
                }
                if k + 1 < n {
                    let d0 = clock.now_ns();
                    next = conv
                        .decode_step()
                        .map_err(|e| format!("decode error: {e:?}"))?;
                    decode_ns = decode_ns.saturating_add(clock.now_ns().saturating_sub(d0));
                    decode_steps += 1;
                }
            }
        }
        if o.print_token_ids {
            println!("{generated:?}");
        } else if !generated.is_empty() {
            println!();
        }

        if o.op_profile {
            print_op_profile("decode", timing.totals(), decode_ns);
            print_scheduler_profile(
                "decode",
                conv.session().schedule_stats(),
                &conv.session().fallback_counts(),
            );
        }
        let prefill_tps = rate_tps(prompt_tokens.len(), prefill_ns);
        let decode_tps = rate_tps(decode_steps, decode_ns);
        let mem = conv.session().memory();
        let session_total = mem.kv_cache_bytes.saturating_add(mem.scratch_bytes);
        let stats = conv.mtp_stats();
        let acceptance = if stats.drafted == 0 {
            0.0
        } else {
            100.0 * stats.accepted as f64 / stats.drafted as f64
        };
        eprintln!("backend: {}", backend.name());
        eprintln!("workers: {}", workers_text(&chosen));
        eprintln!("kv_type: {}", kv_type.name());
        eprintln!("mtp_n_max: {n_max}");
        eprintln!(
            "prefill: {} tok/s ({} tokens in {:.3} ms)",
            rate_text(prefill_tps),
            prompt_tokens.len(),
            prefill_ns as f64 / 1e6
        );
        eprintln!(
            "decode: {} tok/s ({} tokens in {:.3} ms)",
            rate_text(decode_tps),
            decode_steps,
            decode_ns as f64 / 1e6
        );
        eprintln!(
            "ttft: {} ms",
            if ttft_ns == 0 {
                "N/A".to_string()
            } else {
                format!("{:.3}", ttft_ns as f64 / 1e6)
            }
        );
        eprintln!(
            "memory: kv_cache={} B scratch={} B session_total={} B weights={} B",
            mem.kv_cache_bytes,
            mem.scratch_bytes,
            session_total,
            model.weight_bytes()
        );
        if let Some(weights) = model.mtp_weights() {
            let dim = weights.config().dim;
            let loop_bytes = (36u64)
                .checked_mul(dim as u64)
                .and_then(|v| v.checked_mul(4))
                .and_then(|v| v.checked_add((MTP_MAX_BATCH as u64) * 4))
                .ok_or_else(|| "mtp plan overflow".to_string())?;
            let plan = MtpPlan::compute_with_snapshot(
                weights.config(),
                context_len,
                SpeculativeSnapshot::plan(&model),
            )
            .and_then(|p| p.with_extra_scratch("speculative_loop.scratch", loop_bytes))
            .map_err(|e| format!("mtp plan error: {e:?}"))?;
            eprintln!(
                "mtp_memory: kv_cache={} B recurrent={} B conv={} B scratch={} B total={} B",
                plan.kv_cache_bytes(),
                plan.recurrent_state_bytes(),
                plan.conv_history_bytes(),
                plan.scratch_bytes(),
                plan.total_bytes()
            );
        }
        eprintln!(
            "mtp: drafted={} accepted={} acceptance={:.2}% verify_batches={} replays={}",
            stats.drafted, stats.accepted, acceptance, stats.verify_batches, stats.replays
        );
        inference_core::memory::fill_session_memory(conv.session(), &mut ledger_bytes);
        print_memory_ledger(&ledger_bytes);
        eprintln!("generated_tokens: {}", generated.len());
        if let Some(gpu) = &gpu {
            gpu.report();
        }
        if let Some(path) = &o.gpu_stats {
            let phases = [
                (
                    compute::Phase::Prefill,
                    prefill_ns,
                    prompt_tokens.len(),
                    prefill_ops,
                    prefill_memory,
                ),
                (
                    compute::Phase::Decode,
                    decode_ns,
                    decode_steps,
                    timing.totals(),
                    platform_hosted::gpu_stats::Resident::now(),
                ),
            ];
            write_gpu_stats(path, &gpu_options, gpu.as_ref(), phases)?;
        }
        return platform_hosted::gpu::check_outcome(&gpu_options, gpu.as_ref());
    }

    let clock = HostClock::new();
    let t0 = clock.now_ns();
    if !prompt_tokens.is_empty() {
        session
            .prefill(&prompt_tokens, backend, run_pool, &mut NoHook)
            .map_err(|e| format!("prefill error: {}", context_lab::explain(&mut session, e)))?;
    }
    let prefill_ns = clock.now_ns().saturating_sub(t0);
    let prefill_ops = timing.totals();
    let prefill_memory = platform_hosted::gpu_stats::Resident::now();
    timing.reset();
    if o.op_profile {
        print_op_profile("prefill", prefill_ops, prefill_ns);
        print_scheduler_profile(
            "prefill",
            session.schedule_stats(),
            &session.fallback_counts(),
        );
        session.reset_scheduler_counters();
    }

    let mut generated: Vec<u32> = Vec::with_capacity(n);
    let mut decode_ns = 0u64;
    let mut decode_steps = 0usize;
    let mut ttft_ns = 0u64;
    let mut text_stream = Utf8Stream::default();
    let mut piece_buf: Vec<u8> = Vec::new();
    let mut console = StdoutConsole;

    if n > 0 {
        let mut next = sampler.sample(session.logits());
        ttft_ns = clock.now_ns().saturating_sub(t0);
        for k in 0..n {
            if o.stop_at_eos && Some(next) == tok.eos {
                break;
            }
            generated.push(next);
            if !o.print_token_ids {
                piece_buf.clear();
                tok.piece_bytes(next, &mut piece_buf);
                let pieces = piece_buf.clone();
                text_stream.push(&pieces, &mut |s| console.write_str(s));
            }
            // A saved session holds every token that was printed, and
            // continues with the one after.
            if k + 1 < n || stored.as_ref().is_some_and(|s| s.request.save) {
                let d0 = clock.now_ns();
                session
                    .decode(next, backend, run_pool, &mut NoHook)
                    .map_err(|e| {
                        format!("decode error: {}", context_lab::explain(&mut session, e))
                    })?;
                decode_ns = decode_ns.saturating_add(clock.now_ns().saturating_sub(d0));
                decode_steps += 1;
                next = sampler.sample(session.logits());
            }
        }
    }
    if o.print_token_ids {
        println!("{generated:?}");
    } else if !generated.is_empty() {
        println!();
    }
    if let (Some(stored), Some(made)) = (&mut stored, &opened) {
        stored.history.extend_from_slice(&prompt_tokens);
        stored.history.extend_from_slice(&generated);
        stored.save(&mut session, &made.config)?;
    }

    if o.op_profile {
        print_op_profile("decode", timing.totals(), decode_ns);
        print_scheduler_profile(
            "decode",
            session.schedule_stats(),
            &session.fallback_counts(),
        );
    }
    let prefill_tps = rate_tps(prompt_tokens.len(), prefill_ns);
    let decode_tps = rate_tps(decode_steps, decode_ns);
    let mem = session.memory();
    let session_total = mem.kv_cache_bytes.saturating_add(mem.scratch_bytes);
    eprintln!("backend: {}", backend.name());
    eprintln!("workers: {}", workers_text(&chosen));
    eprintln!("kv_type: {}", kv_type.name());
    eprintln!(
        "prefill: {} tok/s ({} tokens in {:.3} ms)",
        rate_text(prefill_tps),
        prompt_tokens.len(),
        prefill_ns as f64 / 1e6
    );
    eprintln!(
        "decode: {} tok/s ({} tokens in {:.3} ms)",
        rate_text(decode_tps),
        decode_steps,
        decode_ns as f64 / 1e6
    );
    eprintln!(
        "ttft: {} ms",
        if ttft_ns == 0 {
            "N/A".to_string()
        } else {
            format!("{:.3}", ttft_ns as f64 / 1e6)
        }
    );
    eprintln!(
        "memory: kv_cache={} B scratch={} B session_total={} B weights={} B",
        mem.kv_cache_bytes,
        mem.scratch_bytes,
        session_total,
        model.weight_bytes()
    );
    inference_core::memory::fill_session_memory(&session, &mut ledger_bytes);
    print_memory_ledger(&ledger_bytes);
    eprintln!("generated_tokens: {}", generated.len());
    if let Some(opened) = &opened {
        context_lab::print_metrics(&model, &session, opened.file);
    }
    if let Some(gpu) = &gpu {
        gpu.report();
    }
    if let Some(path) = &o.gpu_stats {
        let phases = [
            (
                compute::Phase::Prefill,
                prefill_ns,
                prompt_tokens.len(),
                prefill_ops,
                prefill_memory,
            ),
            (
                compute::Phase::Decode,
                decode_ns,
                decode_steps,
                timing.totals(),
                platform_hosted::gpu_stats::Resident::now(),
            ),
        ];
        write_gpu_stats(path, &gpu_options, gpu.as_ref(), phases)?;
    }
    // Before a soak, whose repeats would be counted too.
    if let (Some(path), Some(profile)) = (&o.profile, &profile) {
        let phases = [
            (compute::Phase::Prefill, prompt_tokens.len(), prefill_ns),
            (compute::Phase::Decode, decode_steps, decode_ns),
        ];
        let mut text = format!(
            "bmprof run system={} backend={} workers={}\n",
            std::env::consts::OS,
            backend.name(),
            chosen.threads()
        );
        profile.report(&phases, &mut |line| {
            text.push_str(&line.to_string());
            text.push('\n');
        });
        std::fs::write(path, text).map_err(|e| format!("cannot write {path}: {e}"))?;
    }
    if let Some(seconds) = o.soak {
        if temp > 0.0 || n < 2 {
            return Err("--soak needs greedy sampling (--temp 0) and -n 2 or more".to_string());
        }
        let clock = HostClock::new();
        let start = clock.now_ns();
        let (mut window, mut tokens, mut decode_ns) = (start, 0usize, 0u64);
        loop {
            session.reset();
            session
                .prefill(&prompt_tokens, backend, run_pool, &mut NoHook)
                .map_err(|e| format!("prefill error: {e:?}"))?;
            let mut next = sampler.sample(session.logits());
            for (k, &want) in generated.iter().enumerate() {
                if next != want {
                    return Err(format!("soak: tokens differ at {k}"));
                }
                if k + 1 < generated.len() {
                    let d0 = clock.now_ns();
                    session
                        .decode(next, backend, run_pool, &mut NoHook)
                        .map_err(|e| format!("decode error: {e:?}"))?;
                    decode_ns += clock.now_ns().saturating_sub(d0);
                    tokens += 1;
                    next = sampler.sample(session.logits());
                }
            }
            let now = clock.now_ns();
            let done = now.saturating_sub(start) >= seconds as u64 * 1_000_000_000;
            let off = gpu.as_ref().is_some_and(platform_hosted::gpu::Gpu::off);
            if done || off || now.saturating_sub(window) >= 30_000_000_000 {
                eprintln!(
                    "soak: t={} s decode={} tok/s ({tokens} tokens) gpu={}",
                    now.saturating_sub(start) / 1_000_000_000,
                    rate_text(rate_tps(tokens, decode_ns)),
                    match (&gpu, off) {
                        (None, _) => "none",
                        (Some(_), false) => "on",
                        (Some(_), true) => "off",
                    }
                );
                (window, tokens, decode_ns) = (now, 0, 0);
            }
            if done || off {
                break;
            }
        }
    }
    platform_hosted::gpu::check_outcome(&gpu_options, gpu.as_ref())
}

/// The count, or both where the phases differ.
fn workers_text(chosen: &platform_hosted::placement::Resolved) -> String {
    if chosen.prefill == chosen.decode {
        chosen.prefill.to_string()
    } else {
        format!("prefill {}, decode {}", chosen.prefill, chosen.decode)
    }
}

/// Prints one `memory_ledger:` line with every non-zero category plus the
/// ledger live and peak totals (same shared definitions as the UI).
fn print_memory_ledger(bytes: &[u64; inference_core::memory::LEDGER_LEN]) {
    let mut breakdown = telemetry::MemoryBreakdown::default();
    breakdown.populate_ledger(bytes, None, None, None, None, 0);
    let Some(ledger) = breakdown.ledger else {
        return;
    };
    let mut line = String::from("memory_ledger:");
    for cat in telemetry::memory::MemCategory::ALL {
        let value = ledger.category(cat);
        if value != 0 {
            line.push_str(&format!(" {}={} B", cat.name(), value));
        }
    }
    line.push_str(&format!(
        " live={} B peak={} B",
        ledger.live(),
        ledger.peak_live
    ));
    eprintln!("{line}");
}

fn rate_tps(count: usize, ns: u64) -> Option<f64> {
    if count == 0 || ns == 0 {
        None
    } else {
        Some(count as f64 / (ns as f64 / 1e9))
    }
}

fn rate_text(rate: Option<f64>) -> String {
    match rate {
        Some(v) => format!("{v:.2}"),
        None => "N/A".to_string(),
    }
}

fn run_cli() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first().map(String::as_str) else {
        return Err(USAGE.to_string());
    };
    if cmd == "--version" || cmd == "-V" {
        if args.len() > 1 {
            return Err(format!("unexpected argument after {cmd}: {}", args[1]));
        }
        println!("{}", version_line());
        return Ok(());
    }
    #[cfg(feature = "apps")]
    if cmd == "agent" {
        return agent_cli::run(&args[1..]);
    }
    #[cfg(feature = "apps")]
    if cmd == "app-trial" {
        return apps_cli::trial(&args[1..]);
    }
    #[cfg(feature = "apps")]
    if cmd == "app-demo" {
        return demo_cli::run(&args[1..]);
    }
    #[cfg(feature = "apps")]
    if cmd == "propose" {
        return propose_cli::run(&args[1..]);
    }
    if cmd == "tune" {
        return tune::run(&args[1..]);
    }
    if cmd == "session" {
        return session_cli::run_command(&args[1..]);
    }
    if cmd == "context-lab" {
        return context_lab::run(&args[1..]);
    }
    if cmd == "bench" {
        return bench::run(&args[1..]);
    }
    if cmd == "models" {
        return models::run(&args[1..]);
    }
    if cmd == "paged-bench" {
        return platform_hosted::paged::run_cli(&args[1..]);
    }
    if cmd == "data" {
        return data::run(&args[1..]);
    }
    let mut opts = parse_opts(&args[1..])?;
    opts.chat = cmd == "chat";
    if opts.session_flags.given() && !matches!(cmd, "run" | "generate" | "chat") {
        return Err("only generate and chat keep sessions".to_string());
    }
    if opts.help {
        println!("{USAGE}");
        return Ok(());
    }
    match cmd {
        "info" => cmd_info(&opts),
        "tokenize" => cmd_tokenize(&opts),
        "run" | "generate" | "chat" => cmd_run(&opts),
        "kbench" => cmd_kbench(&opts),
        "profile-mem" => profile_mem::run(&opts.gpu, opts.workers),
        #[cfg(target_arch = "aarch64")]
        "membench" => cmd_membench(&opts),
        other => {
            if other.starts_with('-') {
                return Err(USAGE.to_string());
            }
            Err(format!("unknown command: {other}\n{USAGE}"))
        }
    }
}

/// Upper bound for the default `--context` when none is given.
const DEFAULT_MAX_CONTEXT: usize = 4096;

fn parse_kv_type(name: &str) -> Result<inference_core::KvType, String> {
    match name {
        "f32" => Ok(inference_core::KvType::F32),
        "f16" => Ok(inference_core::KvType::F16),
        "q8_0" => Ok(inference_core::KvType::Q8_0),
        other => Err(format!("unknown kv type: {other} (use f32|f16|q8_0)")),
    }
}

fn main() -> ExitCode {
    // A/B switch back to the older Q4_K / Q6_K prompt kernels, for every
    // command; results are the same bits either way.
    if std::env::var_os("BMLLM_GEMM4X4").is_some_and(|v| v == "0") {
        backend_aarch64::set_x4_interleaved(false);
        eprintln!("gemm4x4: off, 8-token Q4_0/Q8_0 prompt kernels");
    }
    // `gemm`, the register kernel, is the default.
    if let Some(name) = std::env::var_os("BMLLM_ATTN") {
        if name == "old" || name == "shared" {
            backend_aarch64::set_gemm_attention(false);
            backend_aarch64::set_shared_attention(name == "shared");
        }
        eprintln!("attention: BMLLM_ATTN={}", name.to_string_lossy());
    }
    if std::env::var_os("BMLLM_FASTEXP").is_some_and(|v| v == "0") {
        backend_aarch64::set_fast_exp(false);
        eprintln!("fastexp: off, two-step exp scaling");
    }
    if std::env::var_os("BMLLM_KQUANT").is_some_and(|v| v == "old") {
        backend_aarch64::set_fast_kquant(false);
        eprintln!("kquant: old prompt kernels");
    }
    match run_cli() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("bmllm: {e}");
            ExitCode::from(2)
        }
    }
}

/// `op-profile <phase> <op> ms=<total> calls=<n>` per backend operation, plus
/// the phase wall time and the remainder outside the backend (single worker:
/// remainder = wall - sum; with several workers the op sums are core-time).
/// `--gpu-stats`: wall time, tokens and time per operation of each phase, and
/// what the GPU did.
fn write_gpu_stats(
    path: &str,
    options: &platform_hosted::gpu::GpuOptions,
    gpu: Option<&platform_hosted::gpu::Gpu<'_>>,
    phases: [(
        compute::Phase,
        u64,
        usize,
        compute::timing::OpTotals,
        Option<platform_hosted::gpu_stats::Resident>,
    ); 2],
) -> Result<(), String> {
    let phases =
        phases.map(
            |(phase, wall_ns, tokens, ops, memory)| platform_hosted::gpu_stats::PhaseRun {
                phase,
                wall_ns,
                tokens,
                ops,
                memory,
            },
        );
    let json = platform_hosted::gpu_stats::json(options, gpu, &phases);
    std::fs::write(path, json).map_err(|e| format!("cannot write {path}: {e}"))
}

fn print_op_profile(phase: &str, totals: compute::timing::OpTotals, wall_ns: u64) {
    let mut sum = 0u64;
    for (name, ns, calls) in totals {
        if calls > 0 {
            eprintln!(
                "op-profile {phase} {name} ms={:.3} calls={calls}",
                ns as f64 / 1e6
            );
            sum += ns;
        }
    }
    eprintln!(
        "op-profile {phase} wall ms={:.3} ops_sum ms={:.3} other ms={:.3}",
        wall_ns as f64 / 1e6,
        sum as f64 / 1e6,
        wall_ns.saturating_sub(sum) as f64 / 1e6
    );
}

/// Scheduler counters reported through the existing `--op-profile` output:
/// node placements/fallbacks, bounded waits/timeouts/poison events, and any
/// explicit fallback reason counts (contract 12).
fn print_scheduler_profile(
    phase: &str,
    stats: inference_core::ScheduleStatsSnapshot,
    fallback: &inference_core::FallbackCounts,
) {
    eprintln!(
        "op-profile {phase} scheduler executed={} placed={} fallback={} waits={} timeouts={} poison={}",
        stats.executed_nodes,
        stats.placed_nodes,
        stats.fallback_nodes,
        stats.bounded_waits,
        stats.timeouts,
        stats.poison_events
    );
    for reason in inference_core::FallbackReason::ALL {
        let count = fallback.reason_total(reason);
        if count > 0 {
            eprintln!(
                "op-profile {phase} fallback reason={} count={count}",
                reason.name()
            );
        }
    }
}

/// `bmllm membench [--workers N]`: memory bandwidth and latency with the same
/// code as the bare-metal `bmllm.mode=memprobe`. Pin cores with `taskset`.
#[cfg(target_arch = "aarch64")]
fn cmd_membench(o: &Opts) -> Result<(), String> {
    let pool = platform_hosted::ThreadPool::new(o.workers.unwrap_or(4));
    let clock = HostClock::new();
    let mut buf = vec![1u64; (256 << 20) / 8];
    backend_aarch64::probe::mem_probe(
        &mut buf,
        &pool,
        &|| clock.now_ns(),
        &mut || true,
        &mut |name, v| println!("membench {name}={v:.2}"),
    );
    Ok(())
}

/// `bmllm kbench --model M`: single-core matmul/matvec microbenchmark
/// (`inference_core::kbench`, the same code as the bare-metal perfprobe).
fn cmd_kbench(o: &Opts) -> Result<(), String> {
    let path = model_path(o)?;
    let mut bytes = std::fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    // Same repack decision as `bmllm run` (B2/G4), so both layouts are timed
    // with identical code; `--no-repack` keeps plain Q4_0/Q8_0.
    let proofs = if detect_cpu_features().dotprod && !o.no_repack {
        let mut shards = [&mut bytes[..]];
        let p4 = inference_core::repack_q4_0x4(&mut shards, &Limits::default(), &mut || true)
            .map_err(|e| format!("repack error: {e:?}"))?;
        let p8 = inference_core::repack_q8_0x4(&mut shards, &Limits::default(), &mut || true)
            .map_err(|e| format!("repack error: {e:?}"))?;
        Some((p4, p8))
    } else {
        None
    };
    let k_proof = if proofs.is_some() && platform_hosted::krepack_enabled() {
        let p = inference_core::repack_kx4(&mut [&mut bytes[..]], &Limits::default(), &mut || true)
            .map_err(|e| format!("repack error: {e:?}"))?;
        Some(p)
    } else {
        None
    };
    println!("kbench repacked={}", proofs.is_some());
    let gguf =
        Gguf::parse(&bytes, &Limits::default()).map_err(|e| format!("gguf parse error: {e:?}"))?;
    let mut model = Model::load(&gguf).map_err(|e| format!("model error: {e:?}"))?;
    if let Some((p4, p8)) = &proofs {
        model
            .adopt_q4_0x4(p4)
            .map_err(|e| format!("repack adopt error: {e:?}"))?;
        model
            .adopt_q8_0x4(p8)
            .map_err(|e| format!("repack adopt error: {e:?}"))?;
    }
    if let Some(p) = &k_proof {
        model
            .adopt_kx4(p)
            .map_err(|e| format!("repack adopt error: {e:?}"))?;
    }
    let backend = Aarch64::new(detect_cpu_features());
    let clock = HostClock::new();
    let now = || clock.now_ns();
    if let Some(reps) = o.n {
        let t0 = now();
        let macs = inference_core::kbench::hot_matmul(&model, &backend, reps);
        let ms = now().saturating_sub(t0) as f64 / 1e6;
        println!(
            "kbench hot_matmul reps={reps} ms={ms:.3} gmac_s={:.2}",
            macs as f64 / ms / 1e6
        );
        return Ok(());
    }
    #[cfg(target_arch = "aarch64")]
    println!("kbench fpcr={:#x}", backend_aarch64::probe::fpcr());
    #[cfg(target_arch = "aarch64")]
    for (name, f, per) in [
        (
            "spill_chain",
            backend_aarch64::probe::spill_chain as fn(u64) -> u64,
            2u64,
        ),
        ("l1_loads", backend_aarch64::probe::l1_loads, 8),
        ("l1_store_load", backend_aarch64::probe::l1_store_load, 8),
        ("fp_fmla", backend_aarch64::probe::fp_fmla, 8),
        ("fp_cvt_mul", backend_aarch64::probe::fp_cvt_mul, 8),
    ] {
        let iters = 50_000_000;
        f(iters / 10);
        let t0 = now();
        f(iters);
        let ns = now().saturating_sub(t0) as f64;
        println!(
            "kbench core {name} ns_per_iter={:.4} ops_per_ns={:.3}",
            ns / iters as f64,
            (iters * per) as f64 / ns
        );
    }
    for c in inference_core::kbench::run(&model, &backend, &now) {
        println!(
            "kbench {} ms={:.3} gmac_s={:.2}",
            c.name,
            c.ms,
            c.macs as f64 / c.ms / 1e6
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_line_uses_repo_version_and_git_sha() {
        let expected_file = concat!(env!("CARGO_MANIFEST_DIR"), "/../../VERSION");
        let expected = std::fs::read_to_string(expected_file)
            .expect("read repo VERSION")
            .trim()
            .to_string();
        assert_eq!(RELEASE_VERSION, expected);
        assert_eq!(
            version_line(),
            format!("bmllm {expected} ({GIT_COMMIT_SHORT})")
        );
        assert!(
            GIT_COMMIT_SHORT == "unknown"
                || (GIT_COMMIT_SHORT.len() >= 7
                    && GIT_COMMIT_SHORT.chars().all(|c| c.is_ascii_hexdigit())),
            "unexpected commit short sha: {GIT_COMMIT_SHORT}"
        );
    }

    #[test]
    fn zero_ns_rate_is_not_advertised() {
        assert_eq!(rate_tps(0, 0), None);
        assert_eq!(rate_tps(5, 0), None);
        assert_eq!(rate_tps(0, 10), None);
        assert!(rate_tps(100, 1_000_000_000).unwrap() > 99.9);
        assert_eq!(rate_text(None), "N/A");
    }
}
