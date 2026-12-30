//! What the user chooses. Independent axes, composed; `caps::validate` decides
//! whether a combination can run and never replaces one choice by another.

use compute::kv::KvCodec;

macro_rules! named {
    ($(#[$m:meta])* $name:ident { $($(#[$vm:meta])* $v:ident = $s:literal),+ $(,)? }) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum $name { $($(#[$vm])* $v),+ }
        impl $name {
            pub const ALL: &'static [Self] = &[$(Self::$v),+];
            /// Stable name for command lines, profiles and reports.
            pub const fn name(self) -> &'static str {
                match self { $(Self::$v => $s),+ }
            }
            pub fn parse(s: &str) -> Option<Self> {
                Self::ALL.iter().copied().find(|v| v.name() == s)
            }
        }
    };
}

named!(
    /// What the user picks first. All but `Auto` and `Custom` fill in the axes.
    ContextPreset {
        Auto = "auto",
        FullKv = "full",
        SlidingWindow = "sliding",
        QuantizedKv = "quantized",
        PagedKv = "paged",
        HorizonKv = "horizon",
        Hybrid = "hybrid",
        Custom = "custom",
    }
);
named!(KvPrecision {
    /// What the session's own KV type is.
    Native = "native",
    F32 = "f32",
    F16 = "f16",
    Q8 = "int8",
    /// Experimental.
    Q4 = "int4",
});
named!(AttentionPolicy {
    Dense = "dense",
    Sliding = "sliding",
    SparseRetrieval = "sparse",
});
named!(StorageBackend {
    /// Cold pages in memory. Never reported as storage I/O.
    Ram = "ram",
    File = "file",
    /// A bare-metal volume through `storage_api`; refused until verified.
    Native = "native",
    Tiered = "tiered",
});
named!(FactualMemory { Disabled = "off", Orbital = "orbital" });
named!(Persistence {
    Disabled = "off",
    Manual = "manual",
    Automatic = "automatic",
});
named!(RetrievalPolicy {
    Disabled = "off",
    /// Every page, for comparison with exact attention.
    All = "all",
    Recency = "recency",
    /// Query against the middle of a page's keys.
    Similarity = "similarity",
    /// Upper bound from the page's smallest and largest key values.
    BlockRelevance = "block",
    Representative = "representative",
    /// Half by bound, half by middle: HorizonKV's two channels.
    TopK = "top-k",
    Adaptive = "adaptive",
    /// The attention a page's own keys would get. Only with pages in memory.
    Keys = "keys",
});

impl KvPrecision {
    /// The codec, or `None` for `Native`.
    pub const fn codec(self) -> Option<KvCodec> {
        match self {
            Self::Native => None,
            Self::F32 => Some(KvCodec::F32),
            Self::F16 => Some(KvCodec::F16),
            Self::Q8 => Some(KvCodec::Q8 { group: 32 }),
            Self::Q4 => Some(KvCodec::Q4 { group: 32 }),
        }
    }
}

/// Numbers behind the axes. Zero turns a tier off where that makes sense.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextParams {
    /// History the user asks for, in tokens. Not the model's native context.
    pub requested_tokens: u64,
    /// Most recent tokens kept exactly.
    pub window: u32,
    /// First tokens kept exactly for good (attention sinks, system prompt).
    pub sinks: u32,
    /// 16, 32, 64, 128 or 256.
    pub page_tokens: u32,
    /// Everything resident but weights and inference scratch, metadata,
    /// indexes, working sets and prefetch buffers included.
    pub resident_budget: u64,
    pub cold_budget: u64,
    /// Pages attended per layer besides the window.
    pub top_k_pages: u32,
    /// Tokens between two selections.
    pub refresh_interval: u32,
    /// Pages read ahead; 0 reads synchronously.
    pub prefetch_depth: u32,
    pub orbital_budget: u64,
    /// Tokens between automatic checkpoints.
    pub checkpoint_interval: u32,
    /// Bytes written to storage per million tokens at most; 0 = no limit.
    pub write_budget_per_mtok: u64,
}

pub const PAGE_SIZES: [u32; 5] = [16, 32, 64, 128, 256];
pub const MIB: u64 = 1 << 20;

impl Default for ContextParams {
    fn default() -> Self {
        Self {
            requested_tokens: 32_768,
            window: 1024,
            sinks: 16,
            page_tokens: 64,
            resident_budget: 128 * MIB,
            cold_budget: 1024 * MIB,
            top_k_pages: 8,
            refresh_interval: 8,
            prefetch_depth: 0,
            orbital_budget: MIB,
            checkpoint_interval: 4096,
            write_budget_per_mtok: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextConfig {
    pub preset: ContextPreset,
    /// Precision of pages (and, for `QuantizedKv`, of the window).
    pub key: KvPrecision,
    pub value: KvPrecision,
    pub attention: AttentionPolicy,
    pub storage: StorageBackend,
    pub factual: FactualMemory,
    pub persistence: Persistence,
    pub retrieval: RetrievalPolicy,
    pub params: ContextParams,
}

impl Default for ContextConfig {
    /// The path that existed before Phase 61.
    fn default() -> Self {
        Self::preset(ContextPreset::FullKv)
    }
}

impl ContextConfig {
    pub fn preset(preset: ContextPreset) -> Self {
        let mut c = Self {
            preset,
            key: KvPrecision::Native,
            value: KvPrecision::Native,
            attention: AttentionPolicy::Dense,
            storage: StorageBackend::Ram,
            factual: FactualMemory::Disabled,
            persistence: Persistence::Disabled,
            retrieval: RetrievalPolicy::Disabled,
            params: ContextParams::default(),
        };
        match preset {
            ContextPreset::Auto | ContextPreset::FullKv | ContextPreset::Custom => {}
            ContextPreset::SlidingWindow => c.attention = AttentionPolicy::Sliding,
            ContextPreset::QuantizedKv => {
                c.key = KvPrecision::Q8;
                c.value = KvPrecision::Q8;
            }
            ContextPreset::PagedKv => {
                c.key = KvPrecision::Q8;
                c.value = KvPrecision::Q8;
                c.retrieval = RetrievalPolicy::All;
            }
            ContextPreset::HorizonKv => {
                c.key = KvPrecision::Q8;
                c.value = KvPrecision::Q8;
                c.attention = AttentionPolicy::SparseRetrieval;
                c.retrieval = RetrievalPolicy::Keys;
            }
            ContextPreset::Hybrid => {
                c.key = KvPrecision::Q8;
                c.value = KvPrecision::Q8;
                c.attention = AttentionPolicy::SparseRetrieval;
                c.factual = FactualMemory::Orbital;
                c.retrieval = RetrievalPolicy::Keys;
            }
        }
        c
    }

    /// Where cold pages go. `Keys` reads pages in memory only, so it becomes
    /// `BlockRelevance` for any other store; choosing `Keys` again afterwards
    /// is refused by [`crate::caps::validate`].
    pub fn set_storage(&mut self, storage: StorageBackend) {
        self.storage = storage;
        if storage != StorageBackend::Ram && self.retrieval == RetrievalPolicy::Keys {
            self.retrieval = RetrievalPolicy::BlockRelevance;
        }
    }

    /// Whether the session runs on the original contiguous cache.
    pub fn is_native(&self) -> bool {
        self.attention == AttentionPolicy::Dense
            && self.retrieval == RetrievalPolicy::Disabled
            && self.key == self.value
            && self.key != KvPrecision::Q4
    }
}

named!(ArchKind {
    Llama = "llama",
    GraniteMoe = "granitemoe",
    Qwen35 = "qwen35",
    Lfm3 = "lfm3",
});

/// What of the model decides which memory fits it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelGeometry {
    pub arch: ArchKind,
    /// Layers with an attention KV cache of their own.
    pub attn_layers: u32,
    pub heads: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    /// Leading dimensions of a head that RoPE turns.
    pub rope_dims: u32,
    /// Longest position the model was trained for.
    pub native_context: u32,
    /// Recurrent or convolution state besides KV: kept whole, never paged.
    pub recurrent_bytes: u64,
    /// The model's own sliding window on some layers, if any.
    pub sliding_window: Option<u32>,
    pub weights_bytes: u64,
    /// Weights are read from storage as they are used.
    pub paged_weights: bool,
}
