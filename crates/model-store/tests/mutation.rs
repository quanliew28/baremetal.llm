//! Seeded damage to a small synthetic model of each architecture: `inspect`,
//! the parser, the loader and the tokenizer neither panic nor hold more than
//! `LIMIT` bytes. One test only: the allocation count is the process's.

mod support;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use inference_core::Model;
use model_format::{Gguf, Limits, MetaValue};
use model_store::{inspect_bytes, InspectLimits};
use support::rewrite::rewrite;
use support::{synthetic_granite, synthetic_lfm3, synthetic_model, synthetic_qwen35};
use tokenizer::Tokenizer;

const LIMIT: usize = 32 << 20;
const ROUNDS: usize = 3000;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static OVER: AtomicBool = AtomicBool::new(false);

struct Capped;

// SAFETY: hands every request to `System`, or refuses it with a null pointer
// as `GlobalAlloc` allows.
unsafe impl GlobalAlloc for Capped {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size() > LIMIT {
            LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
            OVER.store(true, Ordering::Relaxed);
            return std::ptr::null_mut();
        }
        // SAFETY: the caller's layout, unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: `ptr` came from `System.alloc` with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Capped = Capped;

/// xorshift64.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

fn damage(base: &[u8], header: usize, rng: &mut Rng) -> Vec<u8> {
    const WIDE: [u64; 8] = [
        0,
        1,
        1025,
        1 << 24,
        1 << 31,
        u32::MAX as u64,
        1 << 62,
        u64::MAX,
    ];
    let mut out = base.to_vec();
    for _ in 0..1 + rng.below(3) {
        let at = rng.below(header);
        match rng.below(4) {
            0 => out[at] ^= 1 << rng.below(8),
            1 => out[at] = rng.below(256) as u8,
            2 => {
                let v = (WIDE[rng.below(WIDE.len())] as u32).to_le_bytes();
                let end = (at + 4).min(out.len());
                out[at..end].copy_from_slice(&v[..end - at]);
            }
            _ => {
                let v = WIDE[rng.below(WIDE.len())].to_le_bytes();
                let end = (at + 8).min(out.len());
                out[at..end].copy_from_slice(&v[..end - at]);
            }
        }
    }
    if rng.below(16) == 0 {
        out.truncate(rng.below(out.len()));
    }
    out
}

/// Whether the parser got as far as handing the file to the loader.
fn read(bytes: &[u8]) -> bool {
    let _ = inspect_bytes(bytes, &InspectLimits::default());
    let Ok(gguf) = Gguf::parse(bytes, &Limits::default()) else {
        return false;
    };
    let _ = Model::load(&gguf);
    let _ = Tokenizer::from_gguf(&gguf);
    true
}

#[test]
fn damaged_models_are_refused_without_panic_or_large_allocation() {
    let bases = [
        synthetic_model(),
        synthetic_granite(),
        synthetic_qwen35(true),
        synthetic_lfm3(),
    ];
    for (which, base) in bases.iter().enumerate() {
        // A tokenizer for the fixtures that carry none.
        let base = rewrite(
            base,
            &[("tokenizer.ggml.model", MetaValue::Str("llama"))],
            |_| {},
        );
        let data: usize = Gguf::parse(&base, &Limits::default())
            .unwrap()
            .tensors()
            .iter()
            .map(|t| t.data.len())
            .sum();
        let header = base.len().saturating_sub(data).max(64);
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 + which as u64);
        let mut parsed = 0;
        for round in 0..ROUNDS {
            let bytes = damage(&base, header, &mut rng);
            parsed += usize::from(read(&bytes));
            assert!(
                !OVER.load(Ordering::Relaxed),
                "model {which}, round {round}: over {LIMIT} bytes"
            );
        }
        // The damage must not all stop at the parser.
        assert!(parsed > ROUNDS / 10, "model {which}: only {parsed} parsed");
    }
}
