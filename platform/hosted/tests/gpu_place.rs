//! Where the model files of this repository run, from their headers.

use gpu_offload::{place, Place};
use model_store::host::DirStore;
use model_store::inspect::{inspect_bytes, inspect_file, InspectLimits};
use std::path::Path;

#[test]
fn small_and_four_bit_models_stay_on_the_cpu() {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let required = std::env::var_os("BMLLM_REQUIRE_MODELS").is_some_and(|v| v == "1");
    for name in [
        "stories15M-q4_0.gguf",
        "smollm2-135m-instruct-q4_0.gguf",
        "smollm2-135m-instruct-q8_0.gguf",
        "tinyllama-1.1b-q4_0.gguf",
        "qwen3.5-0.8b-q4_0.gguf",
        "qwen3.5-0.8b-q4_k_m.gguf",
    ] {
        let Ok(bytes) = std::fs::read(models.join(name)) else {
            assert!(!required, "{name} is missing");
            println!("SKIP {name}");
            continue;
        };
        let info = inspect_bytes(&bytes, &InspectLimits::default()).unwrap();
        let at = place(&info.quant, info.embedding);
        println!("{name}: {} {:?} {at:?}", info.quant, info.embedding);
        assert!(matches!(at, Place::Cpu(_)), "{name}");
    }
}

/// The whole file of the 27B ternary model; only its header is read. A copy cut
/// to a few layers will not do: there the output head is the larger part.
#[test]
fn the_large_ternary_model_is_split() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/models/.cache/loyal");
    if !dir.join("loyal-6gb.gguf").exists() {
        println!("SKIP loyal-6gb.gguf");
        return;
    }
    let mut store = DirStore::new(&dir);
    let info = inspect_file(&mut store, "loyal-6gb.gguf", &InspectLimits::default()).unwrap();
    println!("loyal: {} {:?}", info.quant, info.embedding);
    assert_eq!(place(&info.quant, info.embedding), Place::Split);
}
