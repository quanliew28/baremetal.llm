//! Judging a model from the start of its file.

mod support;

use std::time::Instant;

use model_store::early::{judge, part_of, Early};
use support::{push_key, push_str, push_str_kv, push_u32_kv, synthetic_model};

fn look(name: &str, file: &[u8], have: usize) -> Early {
    let mut read = |at: u64, buf: &mut [u8]| {
        let at = at as usize;
        assert!(at + buf.len() <= have, "read past what is there");
        buf.copy_from_slice(&file[at..at + buf.len()]);
        buf.len()
    };
    judge(name, file.len() as u64, have as u64, &mut read)
}

/// `synthetic_model` with one tensor's type set to Q5_0, which nothing here reads.
fn with_q5_0() -> Vec<u8> {
    let mut file = synthetic_model();
    let name = b"blk.1.ffn_down.weight";
    let at = file.windows(name.len()).position(|w| w == name).unwrap();
    // The name, the number of dimensions, two dimensions, then the type.
    let ty = at + name.len() + 4 + 16;
    file[ty..ty + 4].copy_from_slice(&6u32.to_le_bytes());
    file
}

#[test]
fn a_header_cut_anywhere_is_waited_for() {
    for (file, cannot) in [(synthetic_model(), false), (with_q5_0(), true)] {
        let mut whole = None;
        for have in 0..=file.len() {
            match look("m.gguf", &file, have) {
                Early::More => assert_eq!(whole, None, "{have}"),
                said => {
                    assert_eq!(matches!(said, Early::Cannot(_)), cannot, "{have} {said:?}");
                    assert!(said == Early::Runs || cannot);
                    whole.get_or_insert(have);
                }
            }
        }
        assert!(whole.unwrap() < file.len());
    }
    let why = look("m.gguf", &with_q5_0(), synthetic_model().len());
    let Early::Cannot(why) = why else { panic!() };
    assert!(
        why.contains("type it does not have") && why.contains("F32"),
        "{why}"
    );
}

/// A header with these counts, the metadata and nothing after.
fn header(tensors: u64, kv_count: u64, meta: &[u8]) -> Vec<u8> {
    let mut out = b"GGUF\x03\0\0\0".to_vec();
    out.extend_from_slice(&tensors.to_le_bytes());
    out.extend_from_slice(&kv_count.to_le_bytes());
    out.extend_from_slice(meta);
    out.resize(out.len() + 4096, 0);
    out
}

#[test]
fn a_hostile_header_stops_nothing() {
    let mut array = Vec::new();
    push_key(&mut array, "tokenizer.ggml.tokens", 9);
    array.extend_from_slice(&8u32.to_le_bytes());
    array.extend_from_slice(&u64::MAX.to_le_bytes());
    let mut long = Vec::new();
    long.extend_from_slice(&u64::MAX.to_le_bytes());
    let mut kv = Vec::new();
    push_str_kv(&mut kv, "general.architecture", "llama");
    for file in [
        header(u64::MAX, 0, &[]),
        header(5000, 0, &[]),
        header(0, u64::MAX, &[]),
        header(0, 1, &array),
        header(0, 1, &long),
        header(1, 1, &kv),
        b"<html>not a model</html>".to_vec(),
    ] {
        assert_eq!(look("m.gguf", &file, file.len()), Early::Unknown);
    }
    // Any byte of a header changed, at any cut: an answer, no panic.
    let file = synthetic_model();
    for at in 0..1500 {
        let mut bad = file.clone();
        bad[at] ^= 0xff;
        for have in [at, at + 1, 1500, bad.len()] {
            look("m.gguf", &bad, have);
        }
    }
}

#[test]
fn a_part_is_only_judged_by_what_it_shows() {
    assert_eq!(part_of("a-00002-of-00003.gguf"), Some((2, 3)));
    assert_eq!(part_of("a-00001-of-00001.gguf"), None);
    assert_eq!(part_of("a.gguf"), None);
    // A later part says nothing about the model.
    let mut meta = Vec::new();
    push_u32_kv(&mut meta, "split.no", 1);
    let file = header(0, 1, &meta);
    let second = "a-00002-of-00002.gguf";
    assert_eq!(look(second, &file, file.len()), Early::Runs);
    assert!(matches!(
        look("a.gguf", &file, file.len()),
        Early::Cannot(_)
    ));
    // Its types do.
    let mut one = header(1, 0, &[]);
    one.truncate(24);
    push_str(&mut one, "blk.0.x.weight");
    one.extend_from_slice(&1u32.to_le_bytes());
    one.extend_from_slice(&32u64.to_le_bytes());
    one.extend_from_slice(&6u32.to_le_bytes());
    one.extend_from_slice(&0u64.to_le_bytes());
    one.resize(4096, 0);
    assert!(matches!(look(second, &one, one.len()), Early::Cannot(_)));
}

/// A llama header of the size of a large one: 150 000 words, as many merges
/// and their kinds, over 2000 tensors.
#[test]
#[ignore = "prints a cost"]
fn cost_of_one_look_at_a_large_header() {
    let mut meta = Vec::new();
    push_str_kv(&mut meta, "general.architecture", "llama");
    push_str_kv(&mut meta, "tokenizer.ggml.model", "gpt2");
    for (key, ty, n) in [
        ("tokenizer.ggml.tokens", 8u32, 150_000u64),
        ("tokenizer.ggml.merges", 8, 150_000),
        ("tokenizer.ggml.token_type", 5, 150_000),
    ] {
        push_key(&mut meta, key, 9);
        meta.extend_from_slice(&ty.to_le_bytes());
        meta.extend_from_slice(&n.to_le_bytes());
        for i in 0..n {
            if ty == 8 {
                push_str(&mut meta, &format!("word{i}"));
            } else {
                meta.extend_from_slice(&1u32.to_le_bytes());
            }
        }
    }
    let mut file = header(2000, 5, &meta);
    file.truncate(file.len() - 4096);
    for i in 0..2000 {
        push_str(&mut file, &format!("blk.{}.tensor_{i}.weight", i / 25));
        file.extend_from_slice(&1u32.to_le_bytes());
        file.extend_from_slice(&32u64.to_le_bytes());
        file.extend_from_slice(&0u32.to_le_bytes());
        file.extend_from_slice(&0u64.to_le_bytes());
    }
    file.resize(file.len() + 4096, 0);
    let fastest = (0..20)
        .map(|_| {
            let start = Instant::now();
            assert_ne!(look("m.gguf", &file, file.len()), Early::More);
            start.elapsed()
        })
        .min()
        .unwrap();
    println!("header {} bytes, one look {fastest:?}", file.len());
}

/// `BMLLM_SMOLLM2`: SmolLM2-135M-Instruct-Q4_0.gguf of bartowski.
#[test]
#[ignore = "needs the real file"]
fn the_real_file_with_q4_1_tensors_is_known_to_run() {
    let path = std::env::var("BMLLM_SMOLLM2").expect("BMLLM_SMOLLM2");
    let file = std::fs::read(path).unwrap();
    let mut have = 64 << 10;
    let said = loop {
        match look(
            "SmolLM2-135M-Instruct-Q4_0.gguf",
            &file,
            have.min(file.len()),
        ) {
            Early::More => have += (have / 2).max(64 << 10),
            said => break said,
        }
    };
    println!("after {have} of {} bytes: {said:?}", file.len());
    assert_eq!(said, Early::Runs);
    assert!(have < file.len() / 10);
}

/// Pictures and speech need this file beside the model.
#[test]
fn the_encoders_of_a_model_are_no_reason_to_stop() {
    let mut meta = Vec::new();
    push_str_kv(&mut meta, "general.architecture", "clip");
    let file = header(0, 1, &meta);
    let said = look("mmproj-m.gguf", &file, file.len());
    assert!(!matches!(said, Early::Cannot(_)), "{said:?}");
}
