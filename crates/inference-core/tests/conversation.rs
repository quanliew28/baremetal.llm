//! Conversation state tests on the deterministic synthetic model:
//! 3-turn equivalence with a fresh full-sequence session, cancellation,
//! context exhaustion and idempotent finish_turn.

use backend_scalar::Scalar;
use inference_core::chat::ThinkingHistory;
use inference_core::conversation::{CancelOutcome, Conversation};
use inference_core::{
    InferenceError, Model, NoHook, Sampler, SamplerConfig, Session, SessionOptions, StepHook,
};
use model_format::{Gguf, Limits};
use platform_api::InlinePool;

// ------------------------------------------------------------ synthetic model

fn push_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}
fn kv_str(out: &mut Vec<u8>, key: &str, val: &str) {
    push_str(out, key);
    out.extend_from_slice(&8u32.to_le_bytes());
    push_str(out, val);
}
fn kv_u32(out: &mut Vec<u8>, key: &str, val: u32) {
    push_str(out, key);
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&val.to_le_bytes());
}
fn kv_f32(out: &mut Vec<u8>, key: &str, val: f32) {
    push_str(out, key);
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(&val.to_le_bytes());
}
fn kv_str_array(out: &mut Vec<u8>, key: &str, vals: &[String]) {
    push_str(out, key);
    out.extend_from_slice(&9u32.to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    out.extend_from_slice(&(vals.len() as u64).to_le_bytes());
    for v in vals {
        push_str(out, v);
    }
}

fn gen(seed: u64, n: usize, scale: f32, bias: f32) -> Vec<f32> {
    let mut x = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((x >> 33) as u32) as f32 / (u32::MAX as f32 * 0.5) - 1.0;
        out.push(bias + u * scale);
    }
    out
}

const VOCAB: usize = 16;
const DIM: usize = 8;
const HIDDEN: usize = 12;
const N_LAYERS: usize = 2;
const N_HEADS: usize = 2;
const N_KV_HEADS: usize = 1;
const HEAD_DIM: usize = DIM / N_HEADS;
const MAX_SEQ: usize = 32;
const KV_DIM: usize = N_KV_HEADS * HEAD_DIM;

struct LayerW {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    attn_q: Vec<f32>,
    attn_k: Vec<f32>,
    attn_v: Vec<f32>,
    attn_output: Vec<f32>,
    ffn_gate: Vec<f32>,
    ffn_up: Vec<f32>,
    ffn_down: Vec<f32>,
}

fn build_gguf() -> Vec<u8> {
    let mut seed = 10u64;
    let mut next = |n: usize, scale: f32, bias: f32| {
        seed += 1;
        gen(seed, n, scale, bias)
    };
    let token_embd = next(VOCAB * DIM, 0.4, 0.0);
    let output = next(VOCAB * DIM, 0.4, 0.0);
    let output_norm = next(DIM, 0.2, 1.0);
    let mut layers = Vec::new();
    for _ in 0..N_LAYERS {
        layers.push(LayerW {
            attn_norm: next(DIM, 0.2, 1.0),
            ffn_norm: next(DIM, 0.2, 1.0),
            attn_q: next(DIM * DIM, 0.25, 0.0),
            attn_k: next(KV_DIM * DIM, 0.25, 0.0),
            attn_v: next(KV_DIM * DIM, 0.25, 0.0),
            attn_output: next(DIM * DIM, 0.25, 0.0),
            ffn_gate: next(HIDDEN * DIM, 0.25, 0.0),
            ffn_up: next(HIDDEN * DIM, 0.25, 0.0),
            ffn_down: next(DIM * HIDDEN, 0.25, 0.0),
        });
    }
    let mut names: Vec<String> = Vec::new();
    for i in 0..N_LAYERS {
        for s in [
            "attn_norm.weight",
            "ffn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ] {
            names.push(format!("blk.{i}.{s}"));
        }
    }
    let mut entries: Vec<(&str, Vec<u64>, &[f32])> = Vec::new();
    entries.push((
        "token_embd.weight",
        vec![DIM as u64, VOCAB as u64],
        &token_embd,
    ));
    entries.push(("output_norm.weight", vec![DIM as u64], &output_norm));
    entries.push(("output.weight", vec![DIM as u64, VOCAB as u64], &output));
    let mut k = 0;
    for l in &layers {
        entries.push((&names[k], vec![DIM as u64], &l.attn_norm));
        k += 1;
        entries.push((&names[k], vec![DIM as u64], &l.ffn_norm));
        k += 1;
        entries.push((&names[k], vec![DIM as u64, DIM as u64], &l.attn_q));
        k += 1;
        entries.push((&names[k], vec![DIM as u64, KV_DIM as u64], &l.attn_k));
        k += 1;
        entries.push((&names[k], vec![DIM as u64, KV_DIM as u64], &l.attn_v));
        k += 1;
        entries.push((&names[k], vec![DIM as u64, DIM as u64], &l.attn_output));
        k += 1;
        entries.push((&names[k], vec![DIM as u64, HIDDEN as u64], &l.ffn_gate));
        k += 1;
        entries.push((&names[k], vec![DIM as u64, HIDDEN as u64], &l.ffn_up));
        k += 1;
        entries.push((&names[k], vec![HIDDEN as u64, DIM as u64], &l.ffn_down));
        k += 1;
    }
    let mut offsets = Vec::with_capacity(entries.len());
    let mut off = 0u64;
    for (_, _, data) in &entries {
        offsets.push(off);
        off += (data.len() * 4) as u64;
        off = off.div_ceil(32) * 32;
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    out.extend_from_slice(&11u64.to_le_bytes());
    let mut kv = Vec::new();
    kv_str(&mut kv, "general.architecture", "llama");
    let tokens: Vec<String> = (0..VOCAB).map(|i| format!("t{i}")).collect();
    kv_str_array(&mut kv, "tokenizer.ggml.tokens", &tokens);
    kv_u32(&mut kv, "llama.embedding_length", DIM as u32);
    kv_u32(&mut kv, "llama.feed_forward_length", HIDDEN as u32);
    kv_u32(&mut kv, "llama.block_count", N_LAYERS as u32);
    kv_u32(&mut kv, "llama.attention.head_count", N_HEADS as u32);
    kv_u32(&mut kv, "llama.attention.head_count_kv", N_KV_HEADS as u32);
    kv_u32(&mut kv, "llama.context_length", MAX_SEQ as u32);
    kv_f32(&mut kv, "llama.rope.freq_base", 10_000.0);
    kv_f32(&mut kv, "llama.attention.layer_norm_rms_epsilon", 1e-5);
    kv_u32(&mut kv, "llama.rope.dimension_count", HEAD_DIM as u32);
    out.extend_from_slice(&kv);
    for ((name, dims, _), offset) in entries.iter().zip(offsets.iter()) {
        push_str(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&offset.to_le_bytes());
    }
    while !out.len().is_multiple_of(32) {
        out.push(0);
    }
    let data_start = out.len();
    for ((_, _, data), offset) in entries.iter().zip(offsets.iter()) {
        let want = data_start + *offset as usize;
        assert_eq!(out.len(), want);
        for &v in data.iter() {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

fn with_model(f: impl FnOnce(&Model<'_>)) {
    let bytes = build_gguf();
    let g = Gguf::parse(&bytes, &Limits::default()).unwrap();
    let model = Model::load(&g).unwrap();
    f(&model);
}

fn session<'m, 'a>(model: &'m Model<'a>, context_len: usize) -> Session<'m, 'a> {
    Session::new(
        model,
        SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len,
            max_bytes: u64::MAX,
        },
    )
    .unwrap()
}

fn assert_logits_eq(s: &Session<'_, '_>, fresh: &Session<'_, '_>) {
    assert_eq!(s.position(), fresh.position());
    for (i, (a, b)) in s.logits().iter().zip(fresh.logits()).enumerate() {
        assert!((a - b).abs() <= 1e-5, "logit[{i}]: {a} vs {b}");
    }
}

fn greedy(logits: &[f32]) -> u32 {
    let mut best = 0;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    best as u32
}

#[test]
fn three_turn_conversation_matches_fresh_full_sequence() {
    with_model(|model| {
        let backend = Scalar;
        let pool = InlinePool;
        let end = 15u32;
        let sampler = || Sampler::new(SamplerConfig::GREEDY, VOCAB);
        // Context is large enough for all turns (max_seq = 32).
        let mut conv = Conversation::new(
            session(model, MAX_SEQ),
            &backend,
            &pool,
            sampler(),
            Some(end),
        );
        let users: [&[u32]; 3] = [&[1, 2, 3], &[4, 5], &[6, 7, 8]];
        let mut transcript: Vec<u32> = Vec::new();
        for user in users {
            conv.begin_user_turn(user).unwrap();
            // Bounded prefill chunks of 2 tokens.
            let mut prefilled = 0;
            while conv.has_pending_prefill() {
                let before = conv.pending_prefill_len();
                let n = conv.prefill_step(2).unwrap();
                assert_eq!(n, before.min(2));
                prefilled += n;
                // Fresh session over transcript + prefilled user prefix.
                let mut fresh = session(model, MAX_SEQ);
                let mut prefix = transcript.clone();
                prefix.extend_from_slice(&user[..prefilled]);
                fresh
                    .prefill(&prefix, &backend, &pool, &mut NoHook)
                    .unwrap();
                // The scores are only worked out at the end of a prompt.
                if conv.has_pending_prefill() {
                    assert_eq!(conv.session().position(), fresh.position());
                } else {
                    assert_logits_eq(conv.session(), &fresh);
                }
            }
            assert_eq!(prefilled, user.len());
            assert_eq!(conv.prefill_step(4).unwrap(), 0);
            // Greedy decode 3 tokens; every token must equal argmax of a
            // fresh session prefilled with the full prefix.
            let mut generated = Vec::new();
            for _ in 0..3 {
                let tok = conv.decode_step().unwrap();
                let mut reference_prefix = transcript.clone();
                reference_prefix.extend_from_slice(user);
                reference_prefix.extend_from_slice(&generated);
                let mut fresh = session(model, MAX_SEQ);
                fresh
                    .prefill(&reference_prefix, &backend, &pool, &mut NoHook)
                    .unwrap();
                assert_eq!(tok, greedy(fresh.logits()));
                generated.push(tok);
            }
            conv.finish_turn().unwrap();
            transcript.extend_from_slice(user);
            transcript.extend_from_slice(&generated);
            transcript.push(end);
            assert_eq!(conv.position(), transcript.len());
            let mut fresh = session(model, MAX_SEQ);
            fresh
                .prefill(&transcript, &backend, &pool, &mut NoHook)
                .unwrap();
            assert_logits_eq(conv.session(), &fresh);
        }
        // Final full concatenated sequence prefilled into a fresh session
        // has exactly the same logits, and continued greedy decoding yields
        // identical token ids from both.
        let mut fresh = session(model, MAX_SEQ);
        fresh
            .prefill(&transcript, &backend, &pool, &mut NoHook)
            .unwrap();
        assert_logits_eq(conv.session(), &fresh);
        let mut fresh_sampler = Sampler::new(SamplerConfig::GREEDY, VOCAB);
        for _ in 0..4 {
            let tok = fresh_sampler.sample(fresh.logits());
            fresh.decode(tok, &backend, &pool, &mut NoHook).unwrap();
            // Build independent full-sequence session with tok appended.
            transcript.push(tok);
            let mut check = session(model, MAX_SEQ);
            check
                .prefill(&transcript, &backend, &pool, &mut NoHook)
                .unwrap();
            assert_logits_eq(&fresh, &check);
        }
    });
}

#[test]
fn cancel_mid_prefill_rolls_back_whole_turn() {
    with_model(|model| {
        let backend = Scalar;
        let pool = InlinePool;
        let mut conv = Conversation::new(
            session(model, MAX_SEQ),
            &backend,
            &pool,
            Sampler::new(SamplerConfig::GREEDY, VOCAB),
            Some(15),
        );
        conv.begin_user_turn(&[1, 2, 3, 4]).unwrap();
        assert_eq!(conv.prefill_step(2).unwrap(), 2);
        assert_eq!(conv.cancel(), CancelOutcome::RolledBack);
        assert_eq!(conv.position(), 0);
        assert_eq!(conv.boundary(), 0);
        assert!(!conv.in_turn());
        // The next turn starts from the previous committed boundary and
        // matches a fresh session over exactly those tokens.
        conv.begin_user_turn(&[5, 6]).unwrap();
        conv.prefill_step(4).unwrap();
        let mut fresh = session(model, MAX_SEQ);
        fresh
            .prefill(&[5, 6], &backend, &pool, &mut NoHook)
            .unwrap();
        assert_logits_eq(conv.session(), &fresh);
    });
}

#[test]
fn cancel_mid_decode_commits_partial_turn_and_next_turn_matches_fresh() {
    with_model(|model| {
        let backend = Scalar;
        let pool = InlinePool;
        let end = 15u32;
        let mut conv = Conversation::new(
            session(model, MAX_SEQ),
            &backend,
            &pool,
            Sampler::new(SamplerConfig::GREEDY, VOCAB),
            Some(end),
        );
        conv.begin_user_turn(&[1, 2, 3]).unwrap();
        while conv.has_pending_prefill() {
            conv.prefill_step(2).unwrap();
        }
        let g1 = conv.decode_step().unwrap();
        let g2 = conv.decode_step().unwrap();
        // Two assistant tokens have been generated (g2 sampled but not yet
        // decoded). Cancel must keep them, append EOT, and commit.
        assert_eq!(
            conv.cancel(),
            CancelOutcome::CommittedPartial {
                assistant_tokens: 2
            }
        );
        let committed = vec![1, 2, 3, g1, g2, end];
        assert_eq!(conv.position(), committed.len());
        assert_eq!(conv.boundary(), committed.len());
        assert!(!conv.in_turn());
        let mut fresh = session(model, MAX_SEQ);
        fresh
            .prefill(&committed, &backend, &pool, &mut NoHook)
            .unwrap();
        assert_logits_eq(conv.session(), &fresh);

        // The next turn is exactly fresh full-context inference over
        // [turn1 user + partial assistant + EOT + turn2 user ...].
        conv.begin_user_turn(&[4, 5]).unwrap();
        conv.prefill_step(4).unwrap();
        let mut second_prefix = committed.clone();
        second_prefix.extend_from_slice(&[4, 5]);
        let mut fresh2 = session(model, MAX_SEQ);
        fresh2
            .prefill(&second_prefix, &backend, &pool, &mut NoHook)
            .unwrap();
        assert_logits_eq(conv.session(), &fresh2);
        let n1 = conv.decode_step().unwrap();
        assert_eq!(n1, greedy(fresh2.logits()));
        // One more assistant token after feeding n1 also matches the fresh
        // sequence with that partial turn appended.
        let n2 = conv.decode_step().unwrap();
        second_prefix.push(n1);
        let mut fresh3 = session(model, MAX_SEQ);
        fresh3
            .prefill(&second_prefix, &backend, &pool, &mut NoHook)
            .unwrap();
        assert_eq!(n2, greedy(fresh3.logits()));
    });
}

#[test]
fn cancel_mid_decode_rolls_back_when_end_token_does_not_fit() {
    with_model(|model| {
        let backend = Scalar;
        let pool = InlinePool;
        // 3-token user turn + 1 generated assistant token fills the context;
        // the required end-of-turn token cannot fit, so the whole turn is
        // rolled back instead of committing a delimiter-less partial turn.
        let mut conv = Conversation::new(
            session(model, 4),
            &backend,
            &pool,
            Sampler::new(SamplerConfig::GREEDY, VOCAB),
            Some(15),
        );
        conv.begin_user_turn(&[1, 2, 3]).unwrap();
        conv.prefill_step(4).unwrap();
        let _g = conv.decode_step().unwrap();
        assert_eq!(conv.cancel(), CancelOutcome::RolledBack);
        assert_eq!(conv.position(), 0);
        assert_eq!(conv.boundary(), 0);
        assert!(!conv.in_turn());
    });
}

#[test]
fn rollback_never_samples_stale_logits() {
    with_model(|model| {
        let backend = Scalar;
        let pool = InlinePool;
        let mut conv = Conversation::new(
            session(model, MAX_SEQ),
            &backend,
            &pool,
            Sampler::new(SamplerConfig::GREEDY, VOCAB),
            Some(15),
        );
        conv.begin_user_turn(&[1, 2, 3]).unwrap();
        while conv.has_pending_prefill() {
            conv.prefill_step(2).unwrap();
        }
        let _ = conv.decode_step().unwrap();
        conv.discard_turn();
        // The KV was truncated; logits from before the rollback are stale
        // and decode_step must refuse until a fresh prefill happens.
        assert_eq!(conv.decode_step().unwrap_err(), InferenceError::EmptyInput);
        conv.begin_user_turn(&[4, 5]).unwrap();
        assert_eq!(conv.decode_step().unwrap_err(), InferenceError::EmptyInput);
        conv.prefill_step(2).unwrap();
        assert!(conv.decode_step().is_ok());
        // Same guard after context-exhaustion rollback.
        conv.cancel();
        conv.begin_user_turn(&[1]).unwrap();
        conv.prefill_step(1).unwrap();
        conv.decode_step().unwrap();
        // Force rollback through the explicit discard path.
        conv.discard_turn();
        assert_eq!(conv.decode_step().unwrap_err(), InferenceError::EmptyInput);
        conv.begin_user_turn(&[1]).unwrap();
        conv.prefill_step(4).unwrap();
        assert!(conv.decode_step().is_ok());
    });
}

#[test]
fn layer_hook_cancels_chat_prefill_decode_and_turn_commit() {
    struct Stop;
    impl StepHook for Stop {
        fn between_layers(&mut self, _layer: usize) -> bool {
            false
        }
    }

    with_model(|model| {
        let mut conv = Conversation::new(
            session(model, MAX_SEQ),
            &Scalar,
            &InlinePool,
            Sampler::new(SamplerConfig::GREEDY, VOCAB),
            Some(15),
        );
        conv.begin_user_turn(&[1, 2]).unwrap();
        conv.prefill_step(2).unwrap();
        conv.decode_step().unwrap();
        conv.finish_turn().unwrap();
        let boundary = conv.boundary();

        conv.begin_user_turn(&[3, 4]).unwrap();
        assert_eq!(
            conv.prefill_step_with_hook(2, &mut Stop),
            Err(InferenceError::Cancelled)
        );
        assert_eq!(conv.position(), boundary);
        assert!(!conv.in_turn());

        conv.begin_user_turn(&[3, 4]).unwrap();
        conv.prefill_step(2).unwrap();
        conv.decode_step().unwrap();
        assert_eq!(
            conv.decode_step_with_hook(&mut Stop),
            Err(InferenceError::Cancelled)
        );
        assert_eq!(conv.position(), boundary);
        assert!(!conv.in_turn());

        conv.begin_user_turn(&[3, 4]).unwrap();
        conv.prefill_step(2).unwrap();
        conv.decode_step().unwrap();
        assert_eq!(
            conv.finish_turn_with_hook(&mut Stop),
            Err(InferenceError::Cancelled)
        );
        assert_eq!(conv.position(), boundary);
        assert!(!conv.in_turn());
    });
}

/// Q19-R-07/R-08: a committed turn is `sampled... + close + end + suffix`
/// in KV order, for finish and for a partial cancel, and the close tokens
/// apply to one turn only.
#[test]
fn turn_close_and_suffix_are_committed_in_order() {
    with_model(|model| {
        let backend = Scalar;
        let pool = InlinePool;
        let end = 15u32;
        let (close_a, close_b, nl) = (13u32, 12u32, 11u32);
        let mut conv = Conversation::new(
            session(model, MAX_SEQ),
            &backend,
            &pool,
            Sampler::new(SamplerConfig::GREEDY, VOCAB),
            Some(end),
        );
        conv.set_end_turn_suffix(&[nl]);

        // Turn 1: finish with a pending close (reasoning cut by the limit).
        conv.begin_user_turn(&[1, 2, 3]).unwrap();
        conv.prefill_step(8).unwrap();
        let g1 = conv.decode_step().unwrap();
        conv.set_turn_close(&[close_a, close_b]);
        let tail = conv.commit_tail();
        let mut want_tail = Vec::new();
        if g1 != end {
            want_tail.push(g1);
        }
        want_tail.extend_from_slice(&[close_a, close_b, end, nl]);
        assert_eq!(tail, want_tail);
        conv.finish_turn().unwrap();
        let mut committed = vec![1, 2, 3];
        committed.extend_from_slice(&want_tail);
        let mut fresh = session(model, MAX_SEQ);
        fresh
            .prefill(&committed, &backend, &pool, &mut NoHook)
            .unwrap();
        assert_logits_eq(conv.session(), &fresh);

        // Turn 2: the close does not carry over; a partial cancel appends
        // only end + suffix.
        conv.begin_user_turn(&[4, 5]).unwrap();
        conv.prefill_step(8).unwrap();
        let h1 = conv.decode_step().unwrap();
        let h2 = conv.decode_step().unwrap();
        assert!(matches!(
            conv.cancel(),
            CancelOutcome::CommittedPartial { .. }
        ));
        committed.extend_from_slice(&[4, 5, h1]);
        if h2 != end {
            committed.push(h2);
        }
        committed.extend_from_slice(&[end, nl]);
        let mut fresh2 = session(model, MAX_SEQ);
        fresh2
            .prefill(&committed, &backend, &pool, &mut NoHook)
            .unwrap();
        assert_logits_eq(conv.session(), &fresh2);
        assert_eq!(conv.boundary(), committed.len());
    });
}

// ------------------------------------------------- thinking history (20 D3)

/// Runs one turn: prefill `user` fully, greedy-decode `n` tokens, commit.
fn run_turn(conv: &mut Conversation<'_, '_, '_, '_>, user: &[u32], n: usize) -> Vec<u32> {
    conv.begin_user_turn(user).unwrap();
    while conv.has_pending_prefill() {
        conv.prefill_step(4).unwrap();
    }
    let mut out = Vec::new();
    for _ in 0..n {
        out.push(conv.decode_step().unwrap());
    }
    conv.finish_turn().unwrap();
    out
}

fn fresh_prefilled<'m, 'a>(model: &'m Model<'a>, ids: &[u32]) -> Session<'m, 'a> {
    let mut s = session(model, MAX_SEQ);
    s.prefill(ids, &Scalar, &InlinePool, &mut NoHook).unwrap();
    s
}

#[test]
fn template_compatible_replays_recorded_history() {
    with_model(|model| {
        let (backend, pool, end) = (Scalar, InlinePool, 15u32);
        let sampler = Sampler::new(SamplerConfig::GREEDY, VOCAB);
        let mut conv =
            Conversation::new(session(model, MAX_SEQ), &backend, &pool, sampler, Some(end));
        assert_eq!(conv.thinking_history(), ThinkingHistory::RetainGenerated);
        let answer = run_turn(&mut conv, &[1, 2, 3], 3);
        // The template rendering drops the first generated token ("reasoning").
        let mut rendered = vec![1, 2, 3];
        rendered.extend_from_slice(&answer[1..]);
        rendered.push(end);
        conv.record_template_turn(&rendered).unwrap();
        assert_eq!(conv.template_history(), &rendered[..]);

        conv.set_thinking_history(ThinkingHistory::TemplateCompatible);
        conv.begin_user_turn(&[4, 5]).unwrap();
        assert_eq!(conv.last_replay_tokens(), rendered.len());
        while conv.has_pending_prefill() {
            conv.prefill_step(4).unwrap();
        }
        let mut expect = rendered.clone();
        expect.extend_from_slice(&[4, 5]);
        assert_logits_eq(conv.session(), &fresh_prefilled(model, &expect));
    });
}

#[test]
fn retain_generated_ignores_recorded_history() {
    with_model(|model| {
        let (backend, pool, end) = (Scalar, InlinePool, 15u32);
        let sampler = Sampler::new(SamplerConfig::GREEDY, VOCAB);
        let mut conv =
            Conversation::new(session(model, MAX_SEQ), &backend, &pool, sampler, Some(end));
        let answer = run_turn(&mut conv, &[1, 2, 3], 2);
        conv.record_template_turn(&[1, 2, 3, end]).unwrap();
        conv.begin_user_turn(&[4, 5]).unwrap();
        assert_eq!(conv.last_replay_tokens(), 0);
        while conv.has_pending_prefill() {
            conv.prefill_step(4).unwrap();
        }
        let mut expect = vec![1, 2, 3];
        expect.extend_from_slice(&answer);
        expect.push(end);
        expect.extend_from_slice(&[4, 5]);
        assert_logits_eq(conv.session(), &fresh_prefilled(model, &expect));
    });
}

#[test]
fn cancelled_replay_is_replayed_again() {
    with_model(|model| {
        let (backend, pool, end) = (Scalar, InlinePool, 15u32);
        let sampler = Sampler::new(SamplerConfig::GREEDY, VOCAB);
        let mut conv =
            Conversation::new(session(model, MAX_SEQ), &backend, &pool, sampler, Some(end));
        conv.set_thinking_history(ThinkingHistory::TemplateCompatible);
        run_turn(&mut conv, &[1, 2, 3], 2);
        let rendered = [1u32, 2, 3, 9, end];
        conv.record_template_turn(&rendered).unwrap();
        // Cancel in the middle of the replayed prefill.
        conv.begin_user_turn(&[4, 5]).unwrap();
        assert_eq!(conv.last_replay_tokens(), rendered.len());
        conv.prefill_step(2).unwrap();
        assert_eq!(conv.cancel(), CancelOutcome::RolledBack);
        assert!(!conv.take_history_dropped());
        assert_eq!(conv.template_history(), &rendered[..]);
        // The next turn replays the whole history again.
        conv.begin_user_turn(&[6]).unwrap();
        assert_eq!(conv.last_replay_tokens(), rendered.len());
        while conv.has_pending_prefill() {
            conv.prefill_step(4).unwrap();
        }
        let mut expect = rendered.to_vec();
        expect.push(6);
        assert_logits_eq(conv.session(), &fresh_prefilled(model, &expect));
        // reset() clears the recorded history.
        conv.reset();
        assert!(conv.template_history().is_empty());
    });
}

/// A conversation whose earlier turns were never recorded (e.g. restored
/// from disk) must not replay a partial template history.
#[test]
fn restored_history_without_template_copy_is_never_replayed() {
    with_model(|model| {
        let (backend, pool, end) = (Scalar, InlinePool, 15u32);
        let sampler = Sampler::new(SamplerConfig::GREEDY, VOCAB);
        let mut conv =
            Conversation::new(session(model, MAX_SEQ), &backend, &pool, sampler, Some(end));
        conv.set_thinking_history(ThinkingHistory::TemplateCompatible);
        // Turn 1 committed but not recorded (stands in for a restored chat).
        run_turn(&mut conv, &[1, 2, 3], 2);
        assert!(conv.position() > 0);
        // Turn 2 is recorded while earlier history has no template copy.
        let answer = run_turn(&mut conv, &[4], 2);
        let mut rendered = vec![4];
        rendered.extend_from_slice(&answer);
        conv.record_template_turn(&rendered).unwrap();
        assert!(!conv.template_history_complete());
        assert!(conv.template_history().is_empty());
        let before = conv.boundary();
        conv.begin_user_turn(&[5]).unwrap();
        assert_eq!(conv.last_replay_tokens(), 0);
        assert_eq!(conv.boundary(), before, "generated history kept");
        conv.reset();
        assert!(conv.template_history_complete());
    });
}

/// A Llama session made smaller in place behaves as one made at that size.
#[test]
fn a_shrunk_llama_session_is_a_fresh_one_of_that_size() {
    let bytes = build_gguf();
    let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
    let model = Model::load(&gguf).unwrap();
    let make = |context_len| {
        let opts = SessionOptions {
            kv_type: inference_core::KvType::F32,
            context_len,
            max_bytes: u64::MAX,
        };
        Session::new(&model, opts).unwrap()
    };
    let (mut shrunk, mut fresh) = (make(MAX_SEQ), make(8));
    shrunk
        .prefill(&[4, 5, 6], &Scalar, &InlinePool, &mut NoHook)
        .unwrap();
    assert!(
        shrunk.resize_context(8, u64::MAX).is_err(),
        "it holds tokens"
    );
    shrunk.reset();
    shrunk.resize_context(8, u64::MAX).unwrap();
    assert_eq!(shrunk.context_len(), 8);
    let (a, b) = (shrunk.memory(), fresh.memory());
    assert_eq!(
        (a.kv_cache_bytes, a.scratch_bytes),
        (b.kv_cache_bytes, b.scratch_bytes)
    );
    for session in [&mut shrunk, &mut fresh] {
        session
            .prefill(&[1, 2], &Scalar, &InlinePool, &mut NoHook)
            .unwrap();
    }
    for token in [3u32, 4, 5, 6, 7, 1] {
        for session in [&mut shrunk, &mut fresh] {
            session
                .decode(token, &Scalar, &InlinePool, &mut NoHook)
                .unwrap();
        }
        assert!(shrunk
            .logits()
            .iter()
            .zip(fresh.logits())
            .all(|(x, y)| x.to_bits() == y.to_bits()));
    }
    assert!(matches!(
        shrunk.decode(1, &Scalar, &InlinePool, &mut NoHook),
        Err(InferenceError::ContextExhausted)
    ));
}
