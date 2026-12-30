//! Which cores run the pool, and how many threads each phase uses.
//!
//! `--cpus` picks CPUs by rank in the real topology (`cpu_capacity` and
//! `cpuinfo_max_freq` from sysfs, fastest first), never by fixed numbers;
//! `--prefill-workers` and `--decode-workers` size the two phases apart.

use crate::affinity::{self, Cpu};
use crate::ThreadPool;
use compute::{Activation, Backend, Phase, WeightMatrix};
use std::ops::Range;

/// The placement flags of `run`, `bench` and `tune`. All unset: nothing
/// changes from `--workers` and `--affinity` alone.
#[derive(Clone, Debug, Default)]
pub struct Placement {
    pub prefill_workers: Option<usize>,
    pub decode_workers: Option<usize>,
    /// `--cpus`: `auto` (the fast cores), `all`, `topN` or a list `4-7,0`.
    pub cpus: Option<String>,
    /// `--pin`: one thread per CPU, the caller on the fastest.
    pub pin: bool,
}

/// What [`Placement::resolve`] settled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Resolved {
    /// The CPUs chosen, fastest first; empty without `--cpus` or `--pin`.
    pub cpus: Vec<u32>,
    pub prefill: usize,
    pub decode: usize,
}

impl Resolved {
    /// Threads the pool needs.
    pub fn threads(&self) -> usize {
        self.prefill.max(self.decode)
    }
}

impl Placement {
    /// Handle one command line flag; `Ok(false)`: not a placement flag.
    pub fn flag(
        &mut self,
        name: &str,
        value: &mut dyn FnMut() -> Result<String, String>,
    ) -> Result<bool, String> {
        let count = |text: String| {
            text.parse::<usize>()
                .ok()
                .filter(|&n| (1..=1024).contains(&n))
                .ok_or_else(|| format!("invalid {name}: {text} (1 or more)"))
        };
        match name {
            "--prefill-workers" => self.prefill_workers = Some(count(value()?)?),
            "--decode-workers" => self.decode_workers = Some(count(value()?)?),
            "--cpus" => self.cpus = Some(value()?),
            "--pin" => self.pin = true,
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Whether the flags choose the cores, so `--affinity` must not.
    pub fn chooses_cpus(&self) -> bool {
        self.cpus.is_some() || self.pin
    }

    /// The counts and CPUs. `workers`: `--workers`, or what the caller uses
    /// without it. A phase's own flag wins over `--workers`, which wins over
    /// the number of CPUs in `--cpus`.
    pub fn resolve(
        &self,
        topology: &[Cpu],
        workers: Option<usize>,
        fallback: usize,
    ) -> Result<Resolved, String> {
        let cpus = match self.cpus.as_deref() {
            Some(spec) => affinity::select(topology, spec)?,
            None if self.pin => affinity::select(topology, "auto")?,
            None => Vec::new(),
        };
        let base = workers
            .or((!cpus.is_empty()).then_some(cpus.len()))
            .unwrap_or(fallback)
            .max(1);
        let prefill = self.prefill_workers.unwrap_or(base);
        let decode = self.decode_workers.unwrap_or(base);
        if self.pin && prefill.max(decode) > cpus.len() {
            return Err(format!(
                "--pin: {} threads for {} CPUs",
                prefill.max(decode),
                cpus.len()
            ));
        }
        Ok(Resolved {
            cpus,
            prefill,
            decode,
        })
    }

    /// Bind this thread as asked and start the pool at the prefill count.
    pub fn start_pool(&self, chosen: &Resolved) -> Result<ThreadPool, String> {
        let pool = if self.pin {
            ThreadPool::pinned(&chosen.cpus[..chosen.threads()])
        } else {
            if !chosen.cpus.is_empty() {
                // Before the pool starts, so the workers inherit it.
                affinity::set_mask(&chosen.cpus)
                    .map_err(|e| format!("--cpus: cannot set the cores: {e}"))?;
            }
            ThreadPool::new(chosen.threads())
        };
        pool.set_active_workers(chosen.prefill);
        Ok(pool)
    }
}

/// A backend that sets the pool's size for the phase it is told of. Everything
/// else goes to `inner`, so results are the same.
pub struct PhaseWorkers<'a> {
    pub inner: &'a dyn Backend,
    pub pool: &'a ThreadPool,
    pub prefill: usize,
    pub decode: usize,
}

impl std::fmt::Debug for PhaseWorkers<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PhaseWorkers")
            .field("prefill", &self.prefill)
            .field("decode", &self.decode)
            .finish()
    }
}

impl Backend for PhaseWorkers<'_> {
    fn begin_phase(&self, phase: Phase) {
        self.pool.set_active_workers(match phase {
            Phase::Prefill => self.prefill,
            Phase::Decode => self.decode,
        });
        self.inner.begin_phase(phase);
    }
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn takes_whole(&self, w: &WeightMatrix<'_>) -> bool {
        self.inner.takes_whole(w)
    }
    fn shares(&self, w: &WeightMatrix<'_>) -> bool {
        self.inner.shares(w)
    }
    fn lost(&self) -> bool {
        self.inner.lost()
    }
    fn wants_wide_rows(&self, w: &WeightMatrix<'_>) -> bool {
        self.inner.wants_wide_rows(w)
    }
    fn start_matmul(
        &self,
        w: &WeightMatrix<'_>,
        x: &[f32],
        xq: Option<&[u8]>,
        xq_k: Option<&[u8]>,
        tokens: usize,
    ) -> usize {
        self.inner.start_matmul(w, x, xq, xq_k, tokens)
    }
    fn finish_matmul(
        &self,
        w: &WeightMatrix<'_>,
        x: &[f32],
        xq: Option<&[u8]>,
        xq_k: Option<&[u8]>,
        tokens: usize,
        out: &mut [f32],
    ) -> bool {
        self.inner.finish_matmul(w, x, xq, xq_k, tokens, out)
    }
    fn matvec(
        &self,
        w: &WeightMatrix<'_>,
        x: &Activation<'_>,
        rows: Range<usize>,
        out: &mut [f32],
    ) {
        self.inner.matvec(w, x, rows, out)
    }
    fn matmul(
        &self,
        w: &WeightMatrix<'_>,
        x: &[f32],
        xq: Option<&[u8]>,
        xq_k: Option<&[u8]>,
        tokens: usize,
        rows: Range<usize>,
        out: &mut [f32],
    ) {
        self.inner.matmul(w, x, xq, xq_k, tokens, rows, out)
    }
    fn quantize_row_q8_0(&self, x: &[f32], out: &mut [u8]) {
        self.inner.quantize_row_q8_0(x, out)
    }
    fn quantize_row_q8_k(&self, x: &[f32], out: &mut [u8]) {
        self.inner.quantize_row_q8_k(x, out)
    }
    fn rmsnorm(&self, out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
        self.inner.rmsnorm(out, x, weight, eps)
    }
    fn softmax(&self, x: &mut [f32]) {
        self.inner.softmax(x)
    }
    fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        self.inner.dot(a, b)
    }
    fn axpy(&self, a: f32, x: &[f32], y: &mut [f32]) {
        self.inner.axpy(a, x, y)
    }
    fn silu_mul(&self, gate: &mut [f32], up: &[f32]) {
        self.inner.silu_mul(gate, up)
    }
    fn conv_silu(&self, data: &mut [f32], state: &mut [f32], weights: &[f32], channels: usize) {
        self.inner.conv_silu(data, state, weights, channels)
    }
    fn attention_head(
        &self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        self.inner
            .attention_head(q, k, v, kv_len, head_dim, scale, scores, out)
    }
    fn attention_head_f16(
        &self,
        q: &[f32],
        k: &[u16],
        v: &[u16],
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        self.inner
            .attention_head_f16(q, k, v, kv_len, head_dim, scale, scores, out)
    }
    fn attention_head_f16_batch(
        &self,
        n: usize,
        q: &[f32],
        q_stride: usize,
        k: &[u16],
        v: &[u16],
        kv_lens: &[usize],
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        scores_stride: usize,
        out: &mut [f32],
        out_stride: usize,
    ) {
        self.inner.attention_head_f16_batch(
            n,
            q,
            q_stride,
            k,
            v,
            kv_lens,
            head_dim,
            scale,
            scores,
            scores_stride,
            out,
            out_stride,
        )
    }
    fn attention_head_q8(
        &self,
        q: &[f32],
        k: &[u8],
        v: &[u8],
        kv_len: usize,
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        out: &mut [f32],
    ) {
        self.inner
            .attention_head_q8(q, k, v, kv_len, head_dim, scale, scores, out)
    }
    fn attention_head_batch(
        &self,
        n: usize,
        q: &[f32],
        q_stride: usize,
        k: &[f32],
        v: &[f32],
        kv_lens: &[usize],
        head_dim: usize,
        scale: f32,
        scores: &mut [f32],
        scores_stride: usize,
        out: &mut [f32],
        out_stride: usize,
    ) {
        self.inner.attention_head_batch(
            n,
            q,
            q_stride,
            k,
            v,
            kv_lens,
            head_dim,
            scale,
            scores,
            scores_stride,
            out,
            out_stride,
        )
    }
    fn kv_scores4(
        &self,
        codec: compute::kv::KvCodec,
        q: [&[f32]; 4],
        rows: &[u8],
        scale: f32,
        out: &mut [f32],
    ) {
        self.inner.kv_scores4(codec, q, rows, scale, out)
    }
    fn kv_accumulate4(&self, codec: compute::kv::KvCodec, p: &[f32], rows: &[u8], out: &mut [f32]) {
        self.inner.kv_accumulate4(codec, p, rows, out)
    }
    fn kv_weights(&self, logits: &mut [f32], floor: f32) -> (f32, f32) {
        self.inner.kv_weights(logits, floor)
    }
    fn kv_scores(
        &self,
        codec: compute::kv::KvCodec,
        q: &[f32],
        rows: &[u8],
        scale: f32,
        out: &mut [f32],
    ) {
        self.inner.kv_scores(codec, q, rows, scale, out)
    }
    fn kv_accumulate(&self, codec: compute::kv::KvCodec, p: &[f32], rows: &[u8], out: &mut [f32]) {
        self.inner.kv_accumulate(codec, p, rows, out)
    }
    fn delta_net_step(
        &self,
        state: &mut [f32],
        q: &[f32],
        k: &[f32],
        v: &[f32],
        beta: f32,
        gate: f32,
        delta: &mut [f32],
        out: &mut [f32],
    ) {
        self.inner
            .delta_net_step(state, q, k, v, beta, gate, delta, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A trait method left out would silently run its slow default.
    #[test]
    fn every_backend_method_is_forwarded() {
        let source = include_str!("../../../crates/compute/src/lib.rs");
        let start = source.find("pub trait Backend: Sync {").unwrap();
        let body = &source[start..];
        let body = &body[..body.find("\n}\n").unwrap()];
        let own = include_str!("placement.rs");
        let methods: Vec<&str> = body
            .lines()
            .filter_map(|l| l.strip_prefix("    fn ")?.split('(').next())
            .collect();
        assert!(methods.len() >= 22, "{methods:?}");
        let mut missing: Vec<String> = Vec::new();
        for name in &methods {
            assert!(own.contains(&format!("fn {name}(")), "{name} not forwarded");
        }
        for (file, source) in [
            ("paged.rs", include_str!("paged.rs")),
            (
                "timing.rs",
                include_str!("../../../crates/compute/src/timing.rs"),
            ),
            (
                "profile.rs",
                include_str!("../../../crates/gpu-offload/src/profile.rs"),
            ),
        ] {
            for name in &methods {
                // Paged weights are read from storage first, so nothing may
                // hand a whole matmul past the wrapper.
                let kept_back = file == "paged.rs"
                    && [
                        "begin_phase",
                        "takes_whole",
                        "shares",
                        "start_matmul",
                        "finish_matmul",
                    ]
                    .contains(name);
                if !kept_back && !source.contains(&format!("fn {name}(")) {
                    missing.push(format!("{file}: {name}"));
                }
            }
        }
        assert!(missing.is_empty(), "not forwarded: {missing:?}");
    }

    fn sm8250() -> Vec<Cpu> {
        (0..8)
            .map(|id| Cpu {
                id,
                capacity: [378, 871, 1024][usize::from(id >= 4) + usize::from(id == 7)],
                max_khz: [1_804_800, 2_419_200, 3_187_200]
                    [usize::from(id >= 4) + usize::from(id == 7)],
            })
            .collect()
    }

    fn parsed(args: &[&str]) -> Placement {
        let mut p = Placement::default();
        let mut it = args.iter();
        while let Some(&a) = it.next() {
            let mut value = || it.next().map(|v| v.to_string()).ok_or("no value".into());
            assert!(p.flag(a, &mut value).unwrap(), "{a}");
        }
        p
    }

    #[test]
    fn counts_and_cpus_come_from_the_flags() {
        let t = sm8250();
        let r = parsed(&[]).resolve(&t, None, 4).unwrap();
        assert_eq!((r.cpus.len(), r.prefill, r.decode), (0, 4, 4));
        let r = parsed(&["--cpus", "top6", "--decode-workers", "3"])
            .resolve(&t, None, 4)
            .unwrap();
        assert_eq!(r.cpus, [7, 4, 5, 6, 0, 1]);
        assert_eq!((r.prefill, r.decode, r.threads()), (6, 3, 6));
        let r = parsed(&["--prefill-workers", "8"])
            .resolve(&t, Some(2), 4)
            .unwrap();
        assert_eq!((r.prefill, r.decode), (8, 2));
        let r = parsed(&["--pin", "--decode-workers", "1"])
            .resolve(&t, None, 8)
            .unwrap();
        assert_eq!(r.cpus, [7, 4, 5, 6]);
        assert_eq!((r.prefill, r.decode), (4, 1));
        assert!(parsed(&["--pin", "--prefill-workers", "5"])
            .resolve(&t, None, 4)
            .is_err());
        assert!(parsed(&["--cpus", "9"]).resolve(&t, None, 4).is_err());
        let mut p = Placement::default();
        assert!(p.flag("--decode-workers", &mut || Ok("0".into())).is_err());
    }
}
