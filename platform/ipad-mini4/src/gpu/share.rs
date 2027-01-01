//! A `compute::Backend` that gives the GPU some rows of each large matrix
//! while the processor calculates the others. How many follows from how long
//! both took before.

use super::firmware::BORDER_SIZE;
use super::memory::Access;
use super::mul::{self, Programs, Work, ACTIVATION, GROUP_ROWS};
use super::{address, check, Error, Gpu, BLOCK};
use crate::storage::Room;
use crate::uart::print;
use crate::{mmio, mmu};
use alloc::vec::Vec;
use compute::{Activation, Backend, GgmlType, Phase, WeightMatrix};
use core::ops::Range;
use core::sync::atomic::{AtomicBool, Ordering};
use spin_mutex::Mutex;

/// Bytes for activations and sizes, not cached.
const INPUT: usize = 2 << 20;
const SCALES_AT: usize = 1 << 20;
const SIZES_AT: usize = INPUT - 16 * mul::MAX_STARTS;
/// Bytes for results, cached: the processor reads all of them.
const OUTPUT: usize = 2 << 20;
/// A smaller part is not worth a job: each takes a millisecond to begin.
const LEAST_WEIGHTS: usize = 1 << 20;
/// Only a matrix with this many weights is shared, and only for one token: of
/// a language model that is the last one, with a row for each word. On an iPad
/// the others, and prompts, were slower with the GPU than without.
const LEAST_MATRIX: usize = 24 << 20;
/// A shorter wait for the GPU counts as none.
const WAIT_US: u64 = 200;

/// What is known of a matrix, by where its bytes are.
#[derive(Clone, Copy, Debug)]
struct Known {
    start: usize,
    len: usize,
    at: u64,
    /// Rows for the GPU: for one token, and for many.
    share: [usize; 2],
}

#[derive(Clone, Copy, Debug)]
struct Running {
    known: usize,
    many: usize,
    rows: usize,
    begin: u64,
}

/// What the GPU did since the last report.
#[derive(Clone, Copy, Debug, Default)]
struct Totals {
    jobs: u64,
    rows: u64,
    of_rows: u64,
    waited_us: u64,
    gpu_us: u64,
    prepare_us: u64,
}

struct Worker {
    gpu: Gpu,
    programs: Programs,
    input: super::memory::Memory,
    output: Room,
    known: Vec<Known>,
    running: Option<Running>,
    totals: [Totals; 2],
}

static WORKER: Mutex<Option<Worker>> = Mutex::new(None);
static ON: AtomicBool = AtomicBool::new(false);

/// Starts the GPU for calculations, with what the host sent: the firmware,
/// and the border table behind it.
pub fn start(file: &[u8], say: &mut dyn FnMut(&str)) -> Result<(), Error> {
    let mut worker = WORKER.lock();
    if worker.is_some() {
        return Ok(());
    }
    let split = file.len().checked_sub(BORDER_SIZE).ok_or(Error::Room)?;
    let (firmware, border) = file.split_at(split);
    let block = check::uncached(BLOCK).ok_or(Error::Room)?;
    let input = check::uncached(INPUT).ok_or(Error::Room)?;
    let output = Room::new(OUTPUT).ok_or(Error::Room)?;
    let mut gpu = Gpu::start(block, firmware, border, check::states(), say)?;
    let programs = Programs::new(&mut gpu)?;
    gpu.share(input.physical, INPUT as u64, Access::Direct)?;
    gpu.share(output.address() as u64, OUTPUT as u64, Access::Direct)?;
    *worker = Some(Worker {
        gpu,
        programs,
        input,
        output,
        known: Vec::new(),
        running: None,
        totals: [Totals::default(); 2],
    });
    ON.store(true, Ordering::Release);
    Ok(())
}

/// Whether the GPU works for the model.
pub fn is_on() -> bool {
    ON.load(Ordering::Acquire)
}

/// Lets the GPU rest, or work again if it was started.
pub fn allow(on: bool) -> bool {
    let started = WORKER.lock().as_ref().is_some_and(|w| !w.gpu.is_dead());
    ON.store(on && started, Ordering::Release);
    on && started
}

/// For the log: how the work was shared since the last time.
pub fn report() {
    if let Some(worker) = WORKER.lock().as_mut() {
        for (name, t) in ["token", "prompt"].into_iter().zip(&mut worker.totals) {
            let t = core::mem::take(t);
            print(format_args!(
                "BMLLM: GPU share {name} jobs={} rows={}% gpu_ms={} waited_ms={} prepare_ms={}\n",
                t.jobs,
                100 * t.rows / t.of_rows.max(1),
                t.gpu_us / 1000,
                t.waited_us / 1000,
                t.prepare_us / 1000
            ));
        }
    }
}

/// How many rows the GPU gets next: as many as let both finish together. The
/// GPU does not say when it was done, so if the processor did not have to wait
/// the GPU gets a little more until it has to.
fn balance(rows: usize, gpu_rows: usize, gpu_us: u64, cpu_us: u64, waited_us: u64) -> usize {
    if waited_us < WAIT_US {
        let next = (gpu_rows + gpu_rows / 32).next_multiple_of(GROUP_ROWS);
        return next
            .max(gpu_rows + GROUP_ROWS)
            .min((rows - 1) / GROUP_ROWS * GROUP_ROWS);
    }
    let cpu_rows = rows - gpu_rows;
    // Rows a microsecond of each, times what the other took.
    let gpu = gpu_rows as u64 * cpu_us.max(1);
    let cpu = cpu_rows as u64 * gpu_us.max(1);
    let ideal = (rows as u64 * gpu / (gpu + cpu).max(1)) as usize;
    // Half of the way, so that one odd measurement does little.
    let next = (gpu_rows + ideal).div_ceil(2);
    next / GROUP_ROWS * GROUP_ROWS
}

impl Worker {
    fn know(&mut self, w: &WeightMatrix<'_>) -> Option<usize> {
        let (start, len) = (w.data().as_ptr() as usize, w.data().len());
        if let Some(i) = self
            .known
            .iter()
            .position(|k| (k.start, k.len) == (start, len))
        {
            return Some(i);
        }
        // The model was changed in place before; the GPU reads the memory.
        mmu::clean_range(start, start + len);
        let at = self
            .gpu
            .share(start as u64, len as u64, Access::Cached)
            .ok()?;
        let first = w.rows() / 5 / GROUP_ROWS * GROUP_ROWS;
        self.known.push(Known {
            start,
            len,
            at,
            share: [first; 2],
        });
        Some(self.known.len() - 1)
    }

    fn start(&mut self, w: &WeightMatrix<'_>, xq: &[u8], tokens: usize) -> usize {
        let begin = mmio::now_us();
        let Some(known) = self.know(w) else { return 0 };
        let many = usize::from(tokens > 1);
        let blocks = w.cols() / 32 * tokens;
        let rows = self.known[known].share[many];
        if rows * w.cols() * tokens < LEAST_WEIGHTS
            || 4 * mul::PAIRS * blocks > SCALES_AT
            || 4 * mul::SCALES * blocks > SIZES_AT - SCALES_AT
            || 4 * rows * tokens > OUTPUT
            || tokens > mul::MAX_STARTS
        {
            return 0;
        }
        let Some(xq) = xq.get(..blocks * ACTIVATION) else {
            return 0;
        };
        let pairs = self.input.part(0, SCALES_AT);
        let scales = self.input.part(SCALES_AT, SIZES_AT - SCALES_AT);
        mul::put(&pairs, &scales, xq);
        let base = address(self.input.physical);
        let out = self.output.address();
        // No line of it may be written back later over the results.
        mmu::clean_invalidate_range(out, out + 4 * rows * tokens);
        let work = Work {
            weights: self.known[known].at,
            pairs: base,
            scales: base + SCALES_AT as u64,
            out: address(out as u64),
            sizes: self.input.part(SIZES_AT, 16 * mul::MAX_STARTS),
            sizes_at: base + SIZES_AT as u64,
            cols: w.cols(),
            rows,
            tokens,
        };
        let prepared = mmio::now_us();
        if let Err(e) = self.programs.submit(&mut self.gpu, &work) {
            stop(e);
            return 0;
        }
        self.totals[many].prepare_us += prepared - begin;
        self.running = Some(Running {
            known,
            many,
            rows,
            begin: prepared,
        });
        rows
    }

    fn finish(&mut self, rows: usize, tokens: usize, out: &mut [f32]) -> bool {
        let Some(run) = self.running.take() else {
            return false;
        };
        let now = mmio::now_us();
        let waited = match self.gpu.finish() {
            Ok(us) => us,
            Err(e) => {
                stop(e);
                return false;
            }
        };
        let gpu_us = mmio::now_us() - run.begin;
        let start = self.output.address();
        let len = 4 * run.rows * tokens;
        mmu::invalidate_range(start, start + len);
        mmu::dsb_sy();
        // SAFETY: `len` bytes at the start of a room that is ours and larger
        // (`start` checked it); the GPU wrote them and is done, and any bits
        // are an `f32`.
        let from = unsafe { core::slice::from_raw_parts(start as *const f32, len / 4) };
        for (to, from) in out.chunks_exact_mut(rows).zip(from.chunks_exact(run.rows)) {
            to[..run.rows].copy_from_slice(from);
        }
        let known = &mut self.known[run.known];
        known.share[run.many] = balance(rows, run.rows, gpu_us, now - run.begin, waited);
        let t = &mut self.totals[run.many];
        t.jobs += 1;
        t.rows += run.rows as u64;
        t.of_rows += rows as u64;
        t.waited_us += waited;
        t.gpu_us += gpu_us;
        true
    }
}

fn stop(e: Error) {
    ON.store(false, Ordering::Release);
    print(format_args!(
        "BMLLM: GPU off, the processor goes on alone: {e:x?} registers={:x?}\n",
        super::bus::look()
    ));
}

/// The processor's backend with the GPU beside it.
#[derive(Debug)]
pub struct WithGpu<B> {
    cpu: B,
}

impl<B: Backend> WithGpu<B> {
    pub const fn new(cpu: B) -> Self {
        Self { cpu }
    }
}

impl<B: Backend> Backend for WithGpu<B> {
    fn name(&self) -> &'static str {
        self.cpu.name()
    }

    fn begin_phase(&self, phase: Phase) {
        self.cpu.begin_phase(phase);
    }

    fn takes_whole(&self, w: &WeightMatrix<'_>) -> bool {
        self.cpu.takes_whole(w)
    }

    fn shares(&self, w: &WeightMatrix<'_>) -> bool {
        is_on()
            && w.ty() == GgmlType::Q4_0r4
            && w.first_held() == 0
            && w.rows() >= 2 * GROUP_ROWS
            && w.cols().is_multiple_of(32)
            && w.rows() * w.cols() >= LEAST_MATRIX
    }

    fn start_matmul(
        &self,
        w: &WeightMatrix<'_>,
        _x: &[f32],
        xq: Option<&[u8]>,
        _xq_k: Option<&[u8]>,
        tokens: usize,
    ) -> usize {
        let Some(xq) = xq.filter(|_| tokens == 1 && self.shares(w)) else {
            return 0;
        };
        match WORKER.lock().as_mut() {
            Some(worker) => worker.start(w, xq, tokens),
            None => 0,
        }
    }

    fn finish_matmul(
        &self,
        w: &WeightMatrix<'_>,
        _x: &[f32],
        _xq: Option<&[u8]>,
        _xq_k: Option<&[u8]>,
        tokens: usize,
        out: &mut [f32],
    ) -> bool {
        match WORKER.lock().as_mut() {
            Some(worker) => worker.finish(w.rows(), tokens, out),
            None => false,
        }
    }

    fn matvec(
        &self,
        w: &WeightMatrix<'_>,
        x: &Activation<'_>,
        rows: Range<usize>,
        out: &mut [f32],
    ) {
        self.cpu.matvec(w, x, rows, out)
    }
    #[allow(clippy::too_many_arguments)]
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
        self.cpu.attention_head_batch(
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
    #[allow(clippy::too_many_arguments)]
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
        self.cpu.attention_head_f16_batch(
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

    fn lost(&self) -> bool {
        self.cpu.lost()
    }
    fn wants_wide_rows(&self, w: &WeightMatrix<'_>) -> bool {
        self.cpu.wants_wide_rows(w)
    }
    fn quantize_row_q8_0(&self, x: &[f32], out: &mut [u8]) {
        self.cpu.quantize_row_q8_0(x, out)
    }
    fn quantize_row_q8_k(&self, x: &[f32], out: &mut [u8]) {
        self.cpu.quantize_row_q8_k(x, out)
    }
    fn rmsnorm(&self, out: &mut [f32], x: &[f32], weight: &[f32], eps: f32) {
        self.cpu.rmsnorm(out, x, weight, eps)
    }
    fn softmax(&self, x: &mut [f32]) {
        self.cpu.softmax(x)
    }
    fn dot(&self, a: &[f32], b: &[f32]) -> f32 {
        self.cpu.dot(a, b)
    }
    fn axpy(&self, a: f32, x: &[f32], y: &mut [f32]) {
        self.cpu.axpy(a, x, y)
    }
    fn silu_mul(&self, gate: &mut [f32], up: &[f32]) {
        self.cpu.silu_mul(gate, up)
    }
    fn conv_silu(&self, data: &mut [f32], state: &mut [f32], weights: &[f32], channels: usize) {
        self.cpu.conv_silu(data, state, weights, channels)
    }
    fn kv_scores4(
        &self,
        codec: compute::kv::KvCodec,
        q: [&[f32]; 4],
        rows: &[u8],
        scale: f32,
        out: &mut [f32],
    ) {
        self.cpu.kv_scores4(codec, q, rows, scale, out)
    }
    fn kv_accumulate4(&self, codec: compute::kv::KvCodec, p: &[f32], rows: &[u8], out: &mut [f32]) {
        self.cpu.kv_accumulate4(codec, p, rows, out)
    }
    fn kv_weights(&self, logits: &mut [f32], floor: f32) -> (f32, f32) {
        self.cpu.kv_weights(logits, floor)
    }
    fn kv_scores(
        &self,
        codec: compute::kv::KvCodec,
        q: &[f32],
        rows: &[u8],
        scale: f32,
        out: &mut [f32],
    ) {
        self.cpu.kv_scores(codec, q, rows, scale, out)
    }
    fn kv_accumulate(&self, codec: compute::kv::KvCodec, p: &[f32], rows: &[u8], out: &mut [f32]) {
        self.cpu.kv_accumulate(codec, p, rows, out)
    }
    #[allow(clippy::too_many_arguments)]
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
        self.cpu
            .delta_net_step(state, q, k, v, beta, gate, delta, out)
    }
    #[allow(clippy::too_many_arguments)]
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
        self.cpu.matmul(w, x, xq, xq_k, tokens, rows, out)
    }
    #[allow(clippy::too_many_arguments)]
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
        self.cpu
            .attention_head(q, k, v, kv_len, head_dim, scale, scores, out)
    }
    #[allow(clippy::too_many_arguments)]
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
        self.cpu
            .attention_head_f16(q, k, v, kv_len, head_dim, scale, scores, out)
    }
    #[allow(clippy::too_many_arguments)]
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
        self.cpu
            .attention_head_q8(q, k, v, kv_len, head_dim, scale, scores, out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_share_moves_to_where_both_finish_together() {
        // The GPU is three times as fast: it should get three quarters.
        let rows = 4096;
        let mut share = rows / 2;
        for _ in 0..12 {
            let (gpu, cpu) = (share as u64 / 3, (rows - share) as u64);
            share = balance(rows, share, gpu, cpu, gpu.saturating_sub(cpu));
        }
        assert!((2816..=3456).contains(&share), "{share}");
        // It takes long however little it gets: nothing in the end.
        for _ in 0..12 {
            share = balance(rows, share, 1_000_000, (rows - share) as u64, 900_000);
        }
        assert_eq!(share, 0);
    }
}
