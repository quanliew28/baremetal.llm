//! One persistent stage of the Phase 43 pipeline over ordered binary stdio.
use backend_scalar::Scalar;
use inference_core::{KvType, Model, NoHook, Session, SessionOptions, ShardInput};
use model_format::{Gguf, Limits, LlamaConfig};
use platform_hosted::ThreadPool;
use std::io::{self, Read, Write};

fn main() -> io::Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let [_, mode, path] = args.as_slice() else {
        panic!("shard first|last|full FILE")
    };
    assert!(matches!(mode.as_str(), "first" | "last" | "full"));
    let bytes = if path == "-" {
        let mut length = [0; 8];
        io::stdin().read_exact(&mut length)?;
        let size = u64::from_le_bytes(length);
        assert!(size <= 8 << 30);
        let mut bytes = vec![0; usize::try_from(size).expect("model size")];
        io::stdin().read_exact(&mut bytes)?;
        bytes
    } else {
        std::fs::read(path)?
    };
    let g = Gguf::parse(&bytes, &Limits::default()).expect("GGUF");
    let cfg = LlamaConfig::from_gguf(&g).expect("Llama");
    let model = Model::load(&g).expect("weights");
    let mut session = Session::new(
        &model,
        SessionOptions {
            kv_type: KvType::F32,
            context_len: cfg.max_seq_len.min(256),
            max_bytes: u64::MAX,
        },
    )
    .expect("session");
    let pool = ThreadPool::new(1);
    let mut input = io::stdin().lock();
    let mut output = io::BufWriter::new(io::stdout().lock());
    let mut row = vec![0f32; cfg.dim];
    let mut word = [0; 4];
    loop {
        input.read_exact(&mut word)?;
        let pos = u32::from_le_bytes(word);
        if pos == u32::MAX {
            return Ok(());
        }
        if pos == u32::MAX - 1 {
            // Compare the old cursor before accepting a coordinated rewind.
            input.read_exact(&mut word)?;
            let old = u32::from_le_bytes(word);
            input.read_exact(&mut word)?;
            let keep = u32::from_le_bytes(word);
            assert_eq!(session.position(), old as usize, "stale cache cursor");
            assert!(session.truncate(keep as usize), "invalid cache cursor");
            output.write_all(&old.to_le_bytes())?;
            output.write_all(&keep.to_le_bytes())?;
            output.flush()?;
            continue;
        }
        if pos == u32::MAX - 2 {
            let state = session.park().expect("snapshot");
            let rows = state.f32_rows().expect("F32 KV");
            output.write_all(&(state.position() as u32).to_le_bytes())?;
            output.write_all(&u32::try_from(rows.len()).unwrap().to_le_bytes())?;
            for value in rows {
                output.write_all(&value.to_le_bytes())?;
            }
            output.flush()?;
            continue;
        }
        if pos == u32::MAX - 3 {
            input.read_exact(&mut word)?;
            let cursor = u32::from_le_bytes(word);
            input.read_exact(&mut word)?;
            let count = u32::from_le_bytes(word);
            if count > 1 << 26
                || cursor == 0
                || cursor as usize > cfg.max_seq_len.min(256)
                || count as usize
                    != cfg.n_layers * 2 * cfg.n_kv_heads * cfg.head_dim * cursor as usize
            {
                return Err(io::ErrorKind::InvalidData.into());
            }
            let mut rows = Vec::with_capacity(count as usize);
            for _ in 0..count {
                input.read_exact(&mut word)?;
                rows.push(f32::from_le_bytes(word));
            }
            if !session.restore_shard_rows(cursor as usize, rows) {
                return Err(io::ErrorKind::InvalidData.into());
            }
            output.write_all(&cursor.to_le_bytes())?;
            output.write_all(&count.to_le_bytes())?;
            output.flush()?;
            continue;
        }
        assert_eq!(session.position(), pos as usize, "out of order");
        let result = if mode == "last" {
            for v in &mut row {
                input.read_exact(&mut word)?;
                *v = f32::from_le_bytes(word);
            }
            session
                .decode_shard(ShardInput::Residual(&row), true, &Scalar, &pool)
                .expect("last stage")
        } else {
            input.read_exact(&mut word)?;
            let token = u32::from_le_bytes(word);
            if mode == "full" {
                session
                    .decode(token, &Scalar, &pool, &mut NoHook)
                    .expect("reference");
                session.logits()
            } else {
                session
                    .decode_shard(ShardInput::Token(token), false, &Scalar, &pool)
                    .expect("first stage")
            }
        };
        output.write_all(&pos.to_le_bytes())?;
        output.write_all(&(result.len() as u32).to_le_bytes())?;
        for value in result {
            assert!(value.is_finite());
            output.write_all(&value.to_le_bytes())?;
        }
        output.flush()?;
    }
}
