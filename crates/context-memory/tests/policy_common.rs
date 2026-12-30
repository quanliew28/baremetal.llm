#![allow(dead_code)]
use context_memory::caps::HostFacts;
use context_memory::config::*;

pub fn geometry() -> ModelGeometry {
    ModelGeometry {
        arch: ArchKind::Llama,
        attn_layers: 4,
        heads: 8,
        kv_heads: 2,
        head_dim: 64,
        rope_dims: 64,
        native_context: 8192,
        recurrent_bytes: 0,
        sliding_window: None,
        weights_bytes: 1000,
        paged_weights: false,
    }
}

pub fn host() -> HostFacts {
    HostFacts {
        free_ram: 1 << 32,
        free_storage: Some(1 << 34),
        storage_verified: true,
        file_store: true,
        neon: true,
        fp16: true,
        dotprod: true,
        experimental: true,
        persistence_consent: true,
    }
}

pub fn config(preset: ContextPreset, tokens: u64) -> ContextConfig {
    let mut c = ContextConfig::preset(preset);
    c.params.requested_tokens = tokens;
    c
}
