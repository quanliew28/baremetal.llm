//! Interactive chat over the console (`bmllm.mode=chat`): lines typed on the
//! serial port (alioth USB CDC-ACM, QEMU PL011) become user turns of a
//! multi-turn [`Conversation`] using the model's chat template; the reply is
//! streamed token by token to the console (serial + on-screen on alioth).
//!
//! Bootargs: `bmllm.ctx=<tokens>` (KV context, default 2048, clamped to the
//! model), `bmllm.temp=<f>` (default 0.2; 0 = greedy), `bmllm.reply=<tokens>`
//! (max reply length, default 256). Commands: `/reset` clears the
//! conversation; on alioth `reboot` / `reboot bootloader` work as in the hold
//! loop.

use alloc::string::String;
use alloc::vec::Vec;

use crate::board::KernelPlatform;
use crate::infer::{
    emit_profile, profiling_enabled, rate_text, time_model_select, ttft_text, ProfileGuard,
};
use crate::ALLOC;
use backend_aarch64::Aarch64;
use compute::kv::KvCodec;
use compute::Backend;
use inference_core::chat::{
    detect_qwen35, end_turn_suffix, qwen35_close_reasoning_tokens, qwen35_end_turn_suffix,
    qwen35_history_turn_tokens, qwen35_is_stop_token, qwen35_turn_tokens, user_turn_tokens,
    ChatTemplate, ThinkPart, ThinkSplit, ThinkingHistory,
};
use inference_core::conversation::{Conversation, Recovery};
use inference_core::managed::{ContextHost, OpenError};
use inference_core::{InferenceError, KvType, Model, SamplerConfig, Session, SessionOptions};
use model_format::{Gguf, Limits, MetaValue, ModelArch};
use platform_api::{Clock, Console, WorkerPool};
use telemetry::Profiler;
use tokenizer::{Tokenizer, Utf8Stream};
use tui::context_memory::caps::HostFacts;
use tui::context_memory::config::{ContextConfig, ContextPreset};
use tui::context_memory::page::PageIdentity;
use tui::context_memory::policy::{self, AutoFacts, AutoState};
use tui::context_memory::switch::HistoryFacts;

const MAX_LINE: usize = 512;

fn bootarg<'a>(platform: &'a KernelPlatform, key: &str) -> Option<&'a str> {
    platform
        .bootargs()?
        .split_whitespace()
        .find_map(|t| t.strip_prefix(key))
}

/// Reports the outcome of the conversation rollback/discard that just ran:
/// a checkpoint-recovered boundary keeps the committed history (discarded
/// turn dropped), while only `Recovery::Reset` prints the branch's existing
/// reset notice.
fn report_recovery(conv: &mut Conversation<'_, '_, '_, '_>, reset_line: &str) {
    if conv.take_recovery() == Some(Recovery::Reset) {
        println!("{}", reset_line);
    } else {
        println!("BMLLM: CHAT recovered");
    }
}

/// Blocks until one non-empty line of console input arrives, echoing it
/// (with backspace editing). ASCII and UTF-8 multibyte sequences are decoded;
/// incomplete or invalid sequences are dropped without entering the line.
fn read_line(platform: &KernelPlatform, out: &mut String) {
    let mut console = platform.console;
    out.clear();
    let mut pending = [0u8; 4];
    let mut pending_len = 0usize;
    let mut pending_need = 0usize;
    loop {
        let Some(b) = platform.read_byte() else {
            #[cfg(feature = "ipad-mini4")]
            platform.rest();
            #[cfg(not(feature = "ipad-mini4"))]
            core::hint::spin_loop();
            continue;
        };
        loop {
            if pending_len > 0 {
                if b & 0xC0 != 0x80 {
                    // Invalid continuation: discard the partial sequence and
                    // reprocess this byte as a fresh start.
                    pending_len = 0;
                    pending_need = 0;
                    continue;
                }
                pending[pending_len] = b;
                pending_len += 1;
                if pending_len < pending_need {
                    break;
                }
                if let Ok(s) = core::str::from_utf8(&pending[..pending_need]) {
                    let ch = s.chars().next().unwrap_or('\u{fffd}');
                    if !ch.is_control() && out.len() + ch.len_utf8() <= MAX_LINE {
                        out.push(ch);
                        console.write_str(s);
                    }
                }
                pending_len = 0;
                pending_need = 0;
                break;
            }
            if b >= 0x80 {
                pending_need = match b {
                    0xC2..=0xDF => 2,
                    0xE0..=0xEF => 3,
                    0xF0..=0xF4 => 4,
                    _ => break,
                };
                pending[0] = b;
                pending_len = 1;
                break;
            }
            match b {
                b'\r' | b'\n' => {
                    if out.is_empty() {
                        break;
                    }
                    console.write_str("\n");
                    return;
                }
                0x08 | 0x7f => {
                    if out.pop().is_some() {
                        console.write_str("\x08 \x08");
                    }
                }
                0x20..=0x7e if out.len() < MAX_LINE => {
                    out.push(b as char);
                    let ch = [b];
                    console.write_str(core::str::from_utf8(&ch).unwrap_or("?"));
                }
                _ => {}
            }
            break;
        }
    }
}

/// Runs the chat loop; returns false only if the model cannot be loaded.
pub fn run(platform: &mut KernelPlatform) -> bool {
    let clock = &platform.clock;
    let mut prof = Profiler::new(profiling_enabled(platform));
    prof.record_boot_ns(clock.now_ns());
    let load_t0 = clock.now_ns();
    let loading = crate::thermal::loading();
    let (_, backing) = time_model_select(platform, &mut prof);
    let Some(mut backing) = backing else {
        println!("BMLLM: CHAT FAIL: no model available");
        emit_profile(platform, &prof, "chat");
        return false;
    };
    // Phase 20 B2 / G4b: interleave Q4_0 and Q8_0 weights in place before
    // parsing (bit-identical results; disk models only, `bmllm.repack=off`
    // opts out).
    let proofs = match backing.repack(platform) {
        Ok(p) => p,
        Err(e) => {
            println!("BMLLM: CHAT FAIL: {}", e);
            return false;
        }
    };
    let bytes = backing.bytes();
    let gguf = match Gguf::parse(bytes, &Limits::default()) {
        Ok(g) => g,
        Err(e) => {
            println!("BMLLM: CHAT FAIL: gguf parse {:?}", e);
            return false;
        }
    };
    // `Model::load` dispatches on `general.architecture` (llama or qwen35)
    // and exposes the llama-shaped geometry view in `model.config`.
    let mut model = match Model::load(&gguf) {
        Ok(m) => m,
        Err(e) => {
            println!("BMLLM: CHAT FAIL: model load {:?}", e);
            return false;
        }
    };
    if let Some(proofs) = &proofs {
        if let Some(p) = &proofs.q4_0x4 {
            if let Err(e) = model.adopt_q4_0x4(p) {
                println!("BMLLM: CHAT FAIL: repack adopt {:?}", e);
                return false;
            }
        }
        if let Some(p) = &proofs.q8_0x4 {
            if let Err(e) = model.adopt_q8_0x4(p) {
                println!("BMLLM: CHAT FAIL: repack adopt {:?}", e);
                return false;
            }
        }
        if let Some(p) = &proofs.kx4 {
            if let Err(e) = model.adopt_kx4(p) {
                println!("BMLLM: CHAT FAIL: repack adopt {:?}", e);
                return false;
            }
        }
    }
    drop(loading);
    prof.record_model_load(bytes.len() as u64, clock.now_ns().saturating_sub(load_t0));
    let backend = Aarch64::new(platform.info.cpu_features);
    #[cfg(feature = "ipad-mini4")]
    let backend = crate::board::gpu::share::WithGpu::new(backend);
    #[cfg(any(feature = "alioth", feature = "ipad-mini4"))]
    if crate::bootarg_mode(platform.bootargs()) == Some("work") {
        return crate::work_mode::run(platform, &gguf, &model, &backend);
    }
    converse(platform, prof, &gguf, &model, &backend, false)
}

/// The context mode `bmllm.ctxmem=` asks for. Naming an experimental one here is
/// turning it on.
pub(crate) fn boot_context(bootargs: Option<&str>) -> ContextPreset {
    let name = crate::boot_options::context_mode(bootargs.unwrap_or(""));
    ContextPreset::parse(name).unwrap_or_else(|| {
        println!("BMLLM: bad bmllm.ctxmem={}: full", name);
        ContextPreset::FullKv
    })
}

/// A session in the context mode `preset`, holding `context_len` tokens. Cold
/// pages stay in memory: nothing is written anywhere.
fn context_session<'m, 'a>(
    model: &'m Model<'a>,
    opts: SessionOptions,
    batch: usize,
    preset: ContextPreset,
    largest_free_block: u64,
) -> Result<Session<'m, 'a>, OpenError> {
    let mut config = ContextConfig::preset(preset);
    config.params.requested_tokens = opts.context_len as u64;
    config.params.resident_budget = opts.max_bytes;
    let facts = HostFacts {
        free_ram: largest_free_block,
        experimental: true,
        ..HostFacts::default()
    };
    if preset == ContextPreset::Auto {
        let geometry = model.context_geometry(model.weight_bytes());
        let state = AutoState {
            current: config,
            switched_at: 0,
        };
        let seen = AutoFacts {
            host: facts,
            history: HistoryFacts::default(),
            hot: false,
            session_native: match opts.kv_type {
                KvType::F32 => KvCodec::F32,
                KvType::F16 => KvCodec::F16,
                KvType::Q8_0 => KvCodec::Q8 { group: 32 },
            },
        };
        let choice = policy::choose(&state, &seen, &geometry);
        println!(
            "BMLLM: CHAT ctxmem auto chose {}: {}",
            choice.config.preset.name(),
            choice.reason
        );
        config = choice.config;
    }
    let host = ContextHost {
        facts,
        identity: PageIdentity {
            session: 1,
            model: model.weight_bytes(),
            sequence: 0,
            rope: 0,
        },
        store: None,
        weights_bytes: model.weight_bytes(),
    };
    let (session, _) = Session::open_context(model, opts, batch, &config, host)?;
    Ok(session)
}

/// The chat loop over a loaded model; returns false only if it cannot start.
pub(crate) fn converse(
    platform: &KernelPlatform,
    mut prof: Profiler,
    gguf: &Gguf<'_>,
    model: &Model<'_>,
    backend: &dyn Backend,
    accelerated: bool,
) -> bool {
    let clock = &platform.clock;
    let tokenizer = match Tokenizer::from_gguf(gguf) {
        Ok(t) => t,
        Err(e) => {
            println!("BMLLM: CHAT FAIL: tokenizer {:?}", e);
            return false;
        }
    };
    let config = model.config;
    let template_str = match gguf.get("tokenizer.chat_template") {
        Some(MetaValue::Str(s)) => Some(s),
        _ => None,
    };
    let arch_qwen35 = matches!(ModelArch::detect(gguf), Ok(ModelArch::Qwen35));
    let qwen35 = detect_qwen35(arch_qwen35, template_str);
    // Qwen3.5 uses ChatML headers with an empty non-thinking block; the
    // Conversation end-of-turn token is still `<|im_end|>`.
    let template = if qwen35 {
        ChatTemplate::ChatMl
    } else {
        ChatTemplate::detect(template_str)
    };
    let template_name = if qwen35 { "qwen35" } else { template.name() };
    let model_name = match gguf.get("general.name") {
        Some(MetaValue::Str(s)) => String::from(s),
        _ => String::from("model"),
    };
    let context_len = bootarg(platform, "bmllm.ctx=")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(2048)
        .clamp(64, config.max_seq_len.max(64));
    let max_reply = bootarg(platform, "bmllm.reply=")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(256)
        .clamp(1, context_len / 2);
    // Qwen3.5 thinking mode (`bmllm.think=on`, or `/think on` at the
    // prompt): reasoning + answer get their own, longer budget
    // (`bmllm.think_reply=`, default 1024 tokens).
    let max_reply_think = bootarg(platform, "bmllm.think_reply=")
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(1024)
        .clamp(1, context_len / 2);
    let mut thinking =
        qwen35 && matches!(bootarg(platform, "bmllm.think="), Some("on") | Some("1"));
    let temperature = bootarg(platform, "bmllm.temp=")
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(0.2);
    let session_opts = SessionOptions {
        kv_type: crate::kv_type(config.head_dim),
        context_len,
        max_bytes: 512 * 1024 * 1024,
    };
    // Contract-8 contiguous admission gate: plan every session buffer, then
    // admit the sequence against the configured budget and the kernel heap's
    // largest free extent before Session::new allocates any state.
    let heap = crate::board::heap::stats();
    let planned = if accelerated {
        // The GPU takes the chunk its arena was planned for (16 by default).
        #[cfg(feature = "alioth-gpu-infer")]
        let planned = crate::gpu_mode::session_plan(model, &session_opts);
        #[cfg(not(feature = "alioth-gpu-infer"))]
        let planned = Session::plan(model, &session_opts).map(|plan| (16, plan));
        planned
    } else {
        crate::session_plan(
            model,
            &session_opts,
            model.weight_bytes(),
            platform.workers.workers(),
            heap.largest_free_block,
        )
    };
    let (batch, plan) = match planned {
        Ok(planned) => planned,
        Err(e) => {
            println!("BMLLM: CHAT FAIL: session plan {:?}", e);
            return false;
        }
    };
    if let Err(refusal) = inference_core::memory::admit_session_plan(
        &plan,
        Some(session_opts.max_bytes),
        Some(heap.largest_free_block),
    ) {
        println!(
            "BMLLM: CHAT FAIL: session admission refused: {}",
            refusal.message()
        );
        return false;
    }
    let mut preset = boot_context(platform.bootargs());
    if accelerated && preset != ContextPreset::FullKv {
        println!("BMLLM: CHAT ctxmem needs the CPU: full");
        preset = ContextPreset::FullKv;
    }
    let session = if preset == ContextPreset::FullKv {
        Session::new_with_prefill_batch(model, session_opts, batch).map_err(OpenError::Session)
    } else {
        context_session(model, session_opts, batch, preset, heap.largest_free_block)
    };
    let session = match session {
        Ok(s) => s,
        Err(e) => {
            println!(
                "BMLLM: CHAT FAIL: session bmllm.ctxmem={}: {}",
                preset.name(),
                e
            );
            return false;
        }
    };
    if let Some(m) = session.context_metrics() {
        println!(
            "BMLLM: CHAT bmllm.ctxmem={} resident_bytes={}",
            preset.name(),
            m.resident_bytes()
        );
    }
    let pool: &dyn WorkerPool = &platform.workers;
    #[cfg(feature = "op-profile")]
    let now = || clock.now_ns();
    #[cfg(feature = "op-profile")]
    let ops = platform
        .bootargs()
        .is_some_and(|a| a.split_whitespace().any(|t| t == "bmllm.ops=on"))
        .then(|| {
            let tensors = gguf.tensors().iter().map(|t| (t.name, t.data));
            gpu_offload::Profile::new(backend, &now, None, tensors)
        });
    #[cfg(feature = "op-profile")]
    let rounds = ops.as_ref().map(|p| p.pool(pool));
    #[cfg(feature = "op-profile")]
    let pool: &dyn WorkerPool = rounds.as_ref().map_or(pool, |r| r);
    #[cfg(feature = "op-profile")]
    let backend: &dyn Backend = ops.as_ref().map_or(backend, |p| p);
    let sampler = SamplerConfig {
        temperature,
        top_k: 40,
        top_p: 0.9,
        seed: platform.clock.now_ns() | 1,
    };
    let mut conv =
        Conversation::with_template(session, backend, pool, sampler, template, &tokenizer);
    let eos = tokenizer.eos;
    let end_turn = inference_core::chat::end_of_turn_token(template, &tokenizer);
    let think_close = qwen35_close_reasoning_tokens(&tokenizer);
    conv.set_end_turn_suffix(&if qwen35 {
        qwen35_end_turn_suffix(&tokenizer)
    } else {
        end_turn_suffix(template, &tokenizer)
    });
    // A dropped turn may have cost the conversation: say so.
    let recurrent = model.is_qwen35() || model.is_lfm3();
    // Phase 20 D3 history policy (`bmllm.history=template`, or `/history
    // template|generated` at the prompt); Qwen3.5 only.
    let mut template_history =
        qwen35 && matches!(bootarg(platform, "bmllm.history="), Some("template"));
    let policy = |template: bool| {
        if template {
            ThinkingHistory::TemplateCompatible
        } else {
            ThinkingHistory::RetainGenerated
        }
    };
    conv.set_thinking_history(policy(template_history));

    #[cfg(feature = "alioth")]
    crate::board::failsafe::mark_done();

    let mut console = platform.console;
    println!(
        "BMLLM: CHAT ready model=\"{}\" template={} ctx={} temp={} workers={} think={} history={} batch={}",
        model_name,
        template_name,
        context_len,
        temperature,
        pool.workers(),
        if thinking { "on" } else { "off" },
        if template_history { "template" } else { "generated" },
        batch
    );
    println!("== baremetal.llm chat ==");
    if qwen35 {
        println!(
            "type a message; /reset clears; /think on|off toggles reasoning; /history template|generated"
        );
    } else {
        println!("type a message; /reset clears");
    }
    let mut line = String::new();
    let mut piece: Vec<u8> = Vec::new();
    let mut guard = crate::thermal::new_chat_guard(platform);
    loop {
        #[cfg(feature = "alioth-gpu-infer")]
        if crate::gpu_mode::hung() {
            println!("(the GPU hung; the phone is resetting)");
            return false;
        }
        console.write_str("you> ");
        read_line(platform, &mut line);
        let text = line.trim();
        #[cfg(feature = "alioth")]
        if platform.serial_command(text) {
            continue;
        }
        if text == "/reset" {
            conv.reset();
            println!("BMLLM: CHAT reset");
            continue;
        }
        if text == "/think on" || text == "/think off" {
            if qwen35 {
                thinking = text == "/think on";
                println!("BMLLM: CHAT think={}", if thinking { "on" } else { "off" });
            } else {
                println!("BMLLM: CHAT think: not supported by this model");
            }
            continue;
        }
        if text == "/history template" || text == "/history generated" {
            if qwen35 {
                template_history = text == "/history template";
                conv.set_thinking_history(policy(template_history));
                println!(
                    "BMLLM: CHAT history={}",
                    if template_history {
                        "template"
                    } else {
                        "generated"
                    }
                );
            } else {
                println!("BMLLM: CHAT history: not supported by this model");
            }
            continue;
        }
        let reply_limit = if thinking { max_reply_think } else { max_reply };
        if !crate::thermal::admit(&mut guard, "chat", reply_limit, 0) {
            println!("BMLLM: CHAT refused: thermal admission failed; no generation");
            println!("{}", crate::thermal::refused_line(&guard, clock));
            continue;
        }
        let tok_t0 = clock.now_ns();
        let ids = if qwen35 {
            qwen35_turn_tokens(&tokenizer, text, thinking)
        } else {
            user_turn_tokens(template, &tokenizer, text, conv.position() == 0)
        };
        prof.record_tokenization(ids.len() as u32, clock.now_ns().saturating_sub(tok_t0));
        let mut prefill_err = conv.begin_user_turn(&ids).err();
        let t0 = clock.now_ns();
        if prefill_err.is_none() {
            loop {
                let step = {
                    let mut hook = ProfileGuard::new(&mut guard, &mut prof, clock);
                    let r = conv.prefill_step_with_hook(usize::MAX, &mut hook);
                    hook.finish_timing();
                    r
                };
                match step {
                    Ok(0) => break,
                    Ok(_) => {}
                    Err(e) => {
                        prefill_err = Some(e);
                        break;
                    }
                }
            }
        }
        if prefill_err.is_some() {
            if prefill_err == Some(InferenceError::ContextExhausted) {
                // Conversation::prefill_step already rolled back the
                // uncommitted turn to the last committed boundary (checkpoint
                // restore, or full reset only when no checkpoint is admitted).
                conv.discard_turn();
                println!(
                    "BMLLM: CHAT context full ctx={}/{} message_tokens={}; not sent, /reset starts a new conversation",
                    conv.position(),
                    context_len,
                    ids.len()
                );
                report_recovery(&mut conv, "BMLLM: CHAT context full; conversation reset");
            } else {
                println!("BMLLM: CHAT FAIL: prefill {:?}", prefill_err);
                // Mid-token cancellation can leave partial recurrent state
                // unless the conversation's rollback/discard path restores
                // the committed boundary.
                if recurrent {
                    conv.discard_turn();
                    report_recovery(
                        &mut conv,
                        "BMLLM: CHAT conversation reset (recurrent state cannot drop the turn)",
                    );
                }
            }
            crate::thermal::finish(&mut guard, "chat");
            continue;
        }
        crate::thermal::phase(crate::thermal::Phase::Decode);
        let prefill_ns = clock.now_ns().saturating_sub(t0);
        // A template-history replay is prefilled with the turn: count it.
        let replay = conv.last_replay_tokens();
        let prefilled = ids.len() + replay;
        prof.add_prefill(prefilled as u32, prefill_ns);
        let mut split = ThinkSplit::new(&tokenizer, qwen35 && thinking);
        let mut think_tokens = 0usize;
        console.write_str(if split.in_reasoning() {
            "think> "
        } else {
            "bot> "
        });
        let mut stream = Utf8Stream::default();
        let mut answer = String::new();
        let mut generated = 0usize;
        let mut ttft_ns = 0u64;
        let d0 = clock.now_ns();
        let mut stop = "limit";
        while generated < reply_limit {
            if !guard.check_now() {
                stop = "thermal";
                break;
            }
            let decoded = {
                let mut hook = ProfileGuard::new(&mut guard, &mut prof, clock);
                let r = conv.decode_step_with_hook(&mut hook);
                hook.finish_timing();
                r
            };
            let tok = match decoded {
                Ok(t) => t,
                Err(InferenceError::Cancelled) => {
                    stop = "thermal";
                    break;
                }
                Err(InferenceError::ContextExhausted) => {
                    stop = "context";
                    break;
                }
                Err(e) => {
                    println!();
                    println!("BMLLM: CHAT FAIL: decode {:?}", e);
                    stop = "error";
                    break;
                }
            };
            if generated == 0 {
                ttft_ns = clock.now_ns().saturating_sub(t0);
                prof.record_ttft_ns(ttft_ns);
            }
            if !guard.check_now() || !guard.note_token() {
                stop = "thermal";
                break;
            }
            generated += 1;
            if Some(tok) == end_turn
                || Some(tok) == eos
                || (qwen35 && qwen35_is_stop_token(&tokenizer, tok))
            {
                stop = "eot";
                break;
            }
            match split.push(tok) {
                ThinkPart::EndOfReasoning => {
                    // `generated` already counts the `</think>` marker.
                    think_tokens = generated - 1;
                    console.write_str("\nbot> ");
                    continue;
                }
                ThinkPart::Reasoning => think_tokens = generated,
                ThinkPart::Answer => {}
            }
            piece.clear();
            tokenizer.piece_bytes(tok, &mut piece);
            let in_answer = !split.in_reasoning();
            stream.push(&piece, &mut |s| {
                console.write_str(s);
                if in_answer {
                    answer.push_str(s);
                }
            });
        }
        let decode_ns = clock.now_ns().saturating_sub(d0);
        prof.add_decode(generated.saturating_sub(1) as u32, decode_ns);
        #[cfg(feature = "op-profile")]
        if let Some(ops) = &ops {
            println!("BMLLM: bmprof run system=metal workers={}", pool.workers());
            let phases = [
                (compute::Phase::Prefill, prefilled, prefill_ns),
                (
                    compute::Phase::Decode,
                    generated.saturating_sub(1),
                    decode_ns,
                ),
            ];
            ops.report(&phases, &mut |line| println!("BMLLM: {}", line));
        }
        println!();
        // A reply cut inside its reasoning is committed with the think block
        // closed, as the template would have it (discard/reset clear this).
        if split.in_reasoning() {
            conv.set_turn_close(&think_close);
        }
        match stop {
            "context" => {
                // Conversation::decode_step already rolled back on context
                // exhaustion; discard is idempotent and preserves the
                // recovery outcome for reporting.
                conv.discard_turn();
                report_recovery(&mut conv, "BMLLM: CHAT context full; conversation reset");
            }
            "thermal" => {
                // Thermal-stop semantics stay: the turn is stopped and not
                // committed. Roll back via the conversation's discard path
                // (checkpoint restore, or reset fallback) before reporting.
                conv.discard_turn();
                if recurrent {
                    report_recovery(
                        &mut conv,
                        "BMLLM: CHAT conversation reset (thermal stop mid-turn)",
                    );
                }
            }
            "error" => {
                conv.discard_turn();
                report_recovery(&mut conv, "BMLLM: CHAT conversation reset");
            }
            _ => match conv.finish_turn_with_hook(&mut guard) {
                Ok(()) => {
                    if qwen35 {
                        // Recorded under both policies so a later switch to
                        // template history has the whole conversation.
                        let rendered = qwen35_history_turn_tokens(&tokenizer, text, &answer);
                        if conv.record_template_turn(&rendered).is_err() {
                            println!("BMLLM: CHAT history record failed (out of memory)");
                        }
                    }
                }
                Err(InferenceError::Cancelled) => {
                    stop = "thermal";
                    conv.discard_turn();
                    if recurrent {
                        report_recovery(
                            &mut conv,
                            "BMLLM: CHAT conversation reset (thermal stop mid-turn)",
                        );
                    }
                }
                Err(e) if e.is_accelerator_failure() => {
                    stop = "error";
                    conv.discard_turn();
                    report_recovery(&mut conv, "BMLLM: CHAT conversation reset");
                }
                Err(_) => {
                    stop = "context";
                    conv.discard_turn();
                    report_recovery(&mut conv, "BMLLM: CHAT context full; conversation reset");
                }
            },
        }
        let ended_by = guard.stop_reason();
        crate::thermal::finish(&mut guard, "chat");
        #[cfg(feature = "alioth-gpu-infer")]
        if accelerated {
            crate::gpu_mode::print_trace();
        }
        match (stop, ended_by) {
            ("limit", _) => println!("(reply limit reached)"),
            ("context", _) => println!(
                "(reply stopped: the context is full at {}/{}; /reset starts a new conversation)",
                conv.position(),
                context_len
            ),
            ("thermal", Some(reason)) => println!("{}", crate::thermal::stopped_line(reason)),
            ("error", _) => println!("(reply stopped: an error; see the line above)"),
            _ => {}
        }
        println!(
            "BMLLM: CHAT turn prompt={} reply={} stop={} prefill_tok_s={} decode_tok_s={} ttft_ms={} ctx={}/{} think={} replay={}",
            ids.len(),
            generated,
            stop,
            rate_text(prefilled, prefill_ns),
            rate_text(generated.saturating_sub(1), decode_ns),
            ttft_text(ttft_ns),
            conv.position(),
            context_len,
            think_tokens,
            replay
        );
        prof.record_kv_cache(
            conv.session().memory().kv_cache_bytes,
            conv.position() as u32,
            context_len as u32,
        );
        prof.record_peak_heap(ALLOC.peak_bytes());
        prof.record_alloc_failures(ALLOC.alloc_failures());
        emit_profile(platform, &prof, "chat");
    }
}
