//! Every GGUF under `models/` is accepted, by `inspect`, the loader and the
//! tokenizer alike. Reads whole files: run it by hand with `--ignored`.

use inference_core::Model;
use model_format::{Gguf, Limits, MetaValue};
use model_store::{inspect_bytes, InspectLimits};
use tokenizer::Tokenizer;

#[test]
#[ignore = "needs the model files"]
fn real_model_files_still_load() {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let mut files = Vec::new();
    for dir in [root.clone(), root.join("lfm3"), root.join("loyal")] {
        let Ok(entries) = std::fs::read_dir(dir) else {
            continue;
        };
        files.extend(
            entries
                .map(|e| e.unwrap().path())
                .filter(|p| p.extension().is_some_and(|x| x == "gguf")),
        );
    }
    files.sort();
    assert!(!files.is_empty(), "no model files under {root:?}");
    for path in files {
        let bytes = std::fs::read(&path).unwrap();
        let gguf = Gguf::parse(&bytes, &Limits::default()).unwrap();
        if matches!(
            gguf.get("general.architecture"),
            Some(MetaValue::Str("clip"))
        ) {
            continue;
        }
        let info = inspect_bytes(&bytes, &InspectLimits::default()).unwrap();
        assert_eq!(info.unsupported_reason, None, "{path:?}");
        Model::load(&gguf).unwrap_or_else(|e| panic!("{path:?}: {e:?}"));
        Tokenizer::from_gguf(&gguf).unwrap_or_else(|e| panic!("{path:?}: {e:?}"));
        println!("loads: {}", path.display());
    }
}
