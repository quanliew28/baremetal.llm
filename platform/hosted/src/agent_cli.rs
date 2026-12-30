//! `bmllm agent`: a task done by the local model with tools, on this computer.

use std::cell::RefCell;
use std::rc::Rc;
use std::time::Instant;

use agent::policy::{Budget, Caps};
use agent::registry::Registry;
use agent::run::{Agent, Check, Event, Outcome, State, Turn};
use agent::system::{Facts, Memory, Model as ModelFacts, System};
use agent::tools::basic::Calculator;
use backend_aarch64::Aarch64;
use compute::Backend;
use context_memory::config::{ContextPreset, FactualMemory, StorageBackend};
use inference_core::{KvType, Model, SamplerConfig, SessionOptions};
use model_format::{Gguf, Limits, MetaValue};
use platform_api::CpuFeatures;
use platform_hosted::{HostClock, ThreadPool};
use tokenizer::Tokenizer;
use tui::apps::Talk;
use tui::engine::{CoreEngine, Engine};

use crate::context_lab::Flags;

const USAGE: &str = "usage: bmllm agent MODEL.gguf \"TASK\" [--context N] [--workers N] [--quiet]
          [--context-mode M] and the other context memory flags of `bmllm chat`

Pages and factual memory stay as they are in the chat: pages in RAM, no records.

Offline. The model may read this computer's figures and calculate; nothing else.";

/// The engine of the phone's chat, on this computer.
pub fn engine(path: &str, context: usize, workers: usize) -> Result<CoreEngine<HostClock>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
    // The engine borrows the model for good.
    let bytes: &'static [u8] = Box::leak(bytes.into_boxed_slice());
    let gguf = Gguf::parse(bytes, &Limits::default()).map_err(|e| format!("{path}: {e:?}"))?;
    let gguf: &'static Gguf<'static> = Box::leak(Box::new(gguf));
    let model = Model::load(gguf).map_err(|e| format!("{path}: {e:?}"))?;
    let model: &'static Model<'static> = Box::leak(Box::new(model));
    let neon = cfg!(target_arch = "aarch64");
    let backend: &'static Aarch64 = Box::leak(Box::new(Aarch64::new(CpuFeatures {
        neon,
        fp16: neon,
        dotprod: neon,
        i8mm: false,
        sve: false,
    })));
    let backends: [&'static dyn Backend; 1] = [backend];
    let pool: &'static ThreadPool = Box::leak(Box::new(ThreadPool::new(workers)));
    let template = match gguf.get("tokenizer.chat_template") {
        Some(MetaValue::Str(s)) => Some(s),
        _ => None,
    };
    CoreEngine::new(
        model,
        Tokenizer::from_gguf(gguf).map_err(|e| format!("{e:?}"))?,
        &backends,
        0,
        pool,
        SessionOptions {
            kv_type: KvType::F16,
            context_len: context,
            max_bytes: u64::MAX,
        },
        SamplerConfig::GREEDY,
        template,
        context / 2,
        HostClock::new(),
    )
    .map_err(|e| e.message().to_string())
}

/// The run's conversation on bounded context memory: `--context` is then how
/// long it may get, not what is allocated.
fn set_memory(engine: &mut dyn Engine, flags: &Flags, context: usize) -> Result<(), String> {
    if !flags.active() {
        return Ok(());
    }
    let mode = flags.mode.unwrap_or(ContextPreset::FullKv);
    let config = flags.config(mode, context as u64)?;
    if flags.dir.is_some() || config.storage != StorageBackend::Ram {
        return Err("the agent keeps its pages in RAM; leave out --context-dir".into());
    }
    if config.factual != FactualMemory::Disabled {
        return Err("the agent has no factual memory; use --factual off".into());
    }
    engine
        .set_context(&config, flags.experimental)
        .map(|_| ())
        .map_err(|e| e.to_string())
}

/// What this computer says of itself without another program's help.
fn facts(path: &str, engine: &CoreEngine<HostClock>) -> Facts {
    let stats = engine.stats();
    let name = std::path::Path::new(path).file_stem();
    Facts {
        device: format!("{} {}", std::env::consts::OS, std::env::consts::ARCH),
        cores: std::thread::available_parallelism()
            .ok()
            .and_then(|n| u32::try_from(n.get()).ok()),
        memory: Memory {
            weights: stats.weight_bytes,
            context: stats.kv_cache_bytes,
            ..Memory::default()
        },
        model: Some(ModelFacts {
            name: name.and_then(|n| n.to_str()).unwrap_or("model").into(),
            architecture: engine.chat_template().into(),
            context_limit: u32::try_from(stats.context_limit).unwrap_or(u32::MAX),
            ..ModelFacts::default()
        }),
        can: vec!["calculate".into(), "chat offline".into()],
        ..Facts::default()
    }
}

/// Runs one task to its end and tells `show` what happens.
pub fn run_task(
    engine: &mut dyn Engine,
    tools: &mut Registry,
    task: &str,
    caps: Caps,
    facts: &RefCell<Facts>,
    show: &mut dyn FnMut(&Event),
) -> Result<(Outcome, Agent), String> {
    let mut agent = Agent::new();
    agent
        .start(
            task,
            caps,
            Budget {
                recheck: true,
                ..Budget::default()
            },
            None,
        )
        .map_err(|e| format!("{e:?}"))?;
    let mut talk = Talk::default();
    let begun = Instant::now();
    loop {
        let now = u64::try_from(begun.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if let Some(model) = &mut facts.borrow_mut().model {
            let used = engine.stats().context_used;
            model.context_used = u32::try_from(used).unwrap_or(u32::MAX);
        }
        let turn = agent.turn(now, &mut talk.with(engine), tools);
        agent.take_events().iter().for_each(&mut *show);
        if turn == Turn::Ended {
            break;
        }
    }
    let outcome = agent.outcome().cloned().ok_or("no outcome")?;
    Ok((outcome, agent))
}

pub fn run(args: &[String]) -> Result<(), String> {
    let mut plain = Vec::new();
    let (mut context, mut workers, mut quiet) = (4096, 4, false);
    let mut flags = Flags::default();
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let mut value = || rest.next().cloned().ok_or(format!("{arg} needs a value"));
        if flags.flag(arg, &mut value)? {
            continue;
        }
        let mut number = |what: &str| -> Result<usize, String> {
            let value = rest.next().and_then(|v| v.parse().ok());
            value
                .filter(|n| *n > 0)
                .ok_or(format!("{what} needs a number"))
        };
        match arg.as_str() {
            "--context" => context = number("--context")?,
            "--workers" => workers = number("--workers")?,
            "--quiet" => quiet = true,
            "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            other if other.starts_with("--") => return Err(format!("{other}?\n{USAGE}")),
            _ => plain.push(arg.as_str()),
        }
    }
    let [path, task] = plain[..] else {
        return Err(USAGE.into());
    };
    let mut engine = engine(path, context, workers)?;
    set_memory(&mut engine, &flags, context)?;
    let begun = Instant::now();
    let facts = Rc::new(RefCell::new(facts(path, &engine)));
    let mut tools = Registry::new(vec![
        Box::new(System(Rc::clone(&facts))),
        Box::new(Calculator),
    ])
    .map_err(|e| format!("{e:?}"))?;
    let caps = Caps::READ_SYSTEM;
    let (outcome, agent) = run_task(&mut engine, &mut tools, task, caps, &facts, &mut |event| {
        if !quiet && !matches!(event, Event::State(_)) {
            println!("  {event:?}");
        }
    })?;
    if !quiet {
        for r in agent.records().iter().filter(|r| !r.call.is_empty()) {
            println!("  {}. {} -> {}", r.step, r.call, r.result);
        }
        let p = agent.progress();
        println!(
            "  {} steps, {} tokens, {:.1} s",
            p.step,
            p.tokens,
            begun.elapsed().as_secs_f32()
        );
        let stats = engine.stats();
        println!(
            "  context memory: {} tokens, {} KiB",
            stats.context_used,
            stats.kv_cache_bytes.unwrap_or(0) / 1024
        );
    }
    match outcome.state {
        State::Completed => {
            println!("{}", outcome.answer.unwrap_or_default());
            println!(
                "[{}]",
                match outcome.check {
                    Check::Verified => "every number comes from a tool",
                    Check::Unverified => "NOT VERIFIED: a number came from no tool",
                    Check::NoTools => "no tool was used",
                }
            );
            Ok(())
        }
        _ => Err(outcome.reason.unwrap_or_else(|| "it failed".into())),
    }
}
