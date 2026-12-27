//! A simulated A650 for host tests. It decodes the real command stream, takes
//! the addresses and scalars from the constants that stream loads, and
//! computes every dispatched matrix kernel from the repacked buffers, as the
//! GLSL does. It does not use `backends/scalar`. It says nothing about the
//! compiled code or the GPU.

use std::time::Duration;

use adreno::decode::{check, Packet};
use adreno::pm4::op;
use adreno::registers::reg;
use adreno::DeviceAddr;
use adreno_package::{Package, ParamKind};
use compute::GgmlType;
use gpu_offload::{Format, FORMATS};
use kgsl::gpu::Device;

const BASE: u64 = 0x10_0000_0000;
const SPAN: u64 = 1 << 32;

/// What goes wrong, from the given count on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)] // each test binary uses its own
pub enum Fault {
    None,
    /// The n-th submission computes wrong words and reports no completion.
    Timeout(u64),
    /// The n-th submission completes without writing the fence.
    NoFence(u64),
    /// The n-th submission stops before its end marker.
    NoMarker(u64),
    /// The GPU is at 65 C after the n-th submission.
    Hot(u64),
    /// The GPU is at 60 C from the start.
    Warm,
    /// The n-th allocation fails.
    Alloc(u64),
    /// The clock request fails.
    NoMaxClock,
    /// Submission n completes normally but one output word is wrong.
    WrongWord(u64),
    /// The GPU is reset during the n-th submission: it never completes and
    /// what the arena held is gone.
    Reset(u64),
    /// The n-th submission is refused and nothing runs, as by a speed vote.
    Refused(u64),
    /// The n-th submission completes too hot and without its fence word.
    HotNoFence(u64),
    /// The sensors cannot be read after the n-th submission.
    Unreadable(u64),
}

#[derive(Debug)]
pub struct Sim {
    /// Submissions by weight ([`Device::pace_weight`]), 8 and more together.
    /// Of a fixed size: tests count the heap.
    pub weights: [u64; 9],
    weight: u32,
    /// The bytes of its arena; `None`: no limit.
    pub room: Option<u64>,
    /// A submission timed out and may still be running.
    hung: bool,
    pub freed: u64,
    /// The result of a submission not yet waited for.
    pending: Option<Result<Duration, String>>,
    buffers: Vec<Vec<u32>>,
    pub fault: Fault,
    pub submissions: u64,
    pub allocs: u64,
    pub dispatches: u64,
    pub clock_requests: Vec<bool>,
    /// Dispatches that read a texel buffer, and `SP_CS_TEXMEMOBJ_BASE`.
    pub texel_dispatches: u64,
    textures: u64,
}

/// The kernel whose code was found at an address.
struct Found {
    format: &'static Format,
    gemm: bool,
    bytes: &'static [u8],
    /// Tokens one invocation computes.
    per: usize,
}

struct Args {
    scalars: Vec<u32>,
    addresses: Vec<u64>,
}

impl Sim {
    pub fn new(fault: Fault) -> Sim {
        Sim {
            weights: [0; 9],
            weight: 1,
            room: None,
            hung: false,
            freed: 0,
            pending: None,
            // More than any test makes, so that the list never grows while a
            // test counts the heap.
            buffers: Vec::with_capacity(512),
            fault,
            submissions: 0,
            allocs: 0,
            dispatches: 0,
            clock_requests: Vec::new(),
            texel_dispatches: 0,
            textures: 0,
        }
    }

    /// Every buffer, in the order of allocation.
    #[allow(dead_code)]
    pub fn contents(&self) -> &[Vec<u32>] {
        &self.buffers
    }

    fn locate(&self, addr: u64) -> (usize, usize) {
        let off = addr.checked_sub(BASE).expect("address below the arena");
        ((off / SPAN) as usize, (off % SPAN) as usize / 4)
    }

    fn get(&self, addr: u64, i: usize) -> u32 {
        let (b, at) = self.locate(addr);
        self.buffers[b][at + i]
    }

    fn set(&mut self, addr: u64, i: usize, v: u32) {
        let (b, at) = self.locate(addr);
        self.buffers[b][at + i] = v;
    }

    fn float(&self, addr: u64, i: usize) -> f32 {
        f32::from_bits(self.get(addr, i))
    }

    fn bytes(&self, addr: u64, i: usize, words: usize) -> Vec<u8> {
        (0..words)
            .flat_map(|k| self.get(addr, i + k).to_le_bytes())
            .collect()
    }

    /// The integer block sum and `d_w * d_x` of block `b` of row `r` with
    /// activation block `x`.
    fn block(&self, f: &Format, a: &Args, r: usize, b: usize, x: usize) -> (i32, f32) {
        let (ws, wd) = (a.addresses[0], a.addresses[1]);
        let blocks = a.scalars[0] as usize;
        if f.r > 1 && f.ty == GgmlType::TQ1_0 {
            // 2 bits a weight, rows side by side: chunk k of row r is at
            // chunk ((r / R) * per_row + k) * R + r % R.
            let chunk = |k: usize, per_row: usize| (r / f.r * per_row + k) * f.r + r % f.r;
            let dw = self.float(ws, chunk(b, blocks));
            let q = self.bytes(a.addresses[2], x * 73 + 1, 64);
            let mut sum = 0;
            for w in 0..f.data_words {
                let at = chunk(b * 4 + w / 4, blocks * 4) * 4 + w % 4;
                let bits = self.get(wd, at);
                for n in 0..16 {
                    let (s4, i) = (n / 4, n % 4);
                    let trit = ((bits >> (8 * i + 2 * s4)) & 3) as i32 - 1;
                    sum += trit * i32::from(q[w * 16 + n] as i8);
                }
            }
            return (sum, dw * self.float(a.addresses[2], x * 73));
        }
        // One `vec4` a block for `Q4_0`, side by side over `R` rows.
        let at = (r / f.r * blocks + b) * f.r + r % f.r;
        let data = self.bytes(wd, at * f.data_words, f.data_words);
        let dw = self.float(ws, at);
        if f.ty == GgmlType::TQ1_0 {
            let mut block = [0u8; 54];
            block[..52].copy_from_slice(&data);
            let q = self.bytes(a.addresses[2], x * 73 + 1, 64);
            let sum = compute::tq1_0_trits(&block)
                .iter()
                .zip(&q)
                .map(|(&t, &q)| i32::from(t) * i32::from(q as i8))
                .sum();
            return (sum, dw * self.float(a.addresses[2], x * 73));
        }
        let q = self.bytes(a.addresses[3], x * 8, 8);
        let dx = self.float(a.addresses[2], x * 2);
        let sum = (0..32)
            .map(|i| {
                let w = if f.ty == GgmlType::Q4_0 {
                    let b = data[i % 16];
                    i32::from(if i < 16 { b & 0x0f } else { b >> 4 }) - 8
                } else {
                    i32::from(data[i]) - 128
                };
                w * i32::from(q[i] as i8)
            })
            .sum();
        (sum, dw * dx)
    }

    /// The word of a `Q3_K` head row and token: the layout of
    /// `adreno_repack::q3_k`, four rows side by side, read as the GLSL reads it.
    fn head_row(&self, f: &Format, a: &Args, r: usize, t: usize) -> f32 {
        let (ws, wd) = (a.addresses[0], a.addresses[1]);
        let blocks = a.scalars[0] as usize;
        let mut lanes = [0.0f32; 8];
        for b in 0..blocks {
            let at = r / f.r * blocks + b;
            let word = |w: usize| self.get(wd, (at * f.data_words + w) * f.r + r % f.r);
            let x = (t * blocks + b) * 73;
            let q = self.bytes(a.addresses[2], x + 1, 64);
            let scales: Vec<u8> = (24..27).flat_map(|w| word(w).to_le_bytes()).collect();
            let scales = compute::q3_k_scales(&scales);
            let mut sums = [0i32; 8];
            for (g, &scale) in scales.iter().enumerate() {
                for s in 0..4 {
                    for j in 0..4 {
                        let n = 16 * g + 4 * (s / 2) + s % 2 + 8 * (j % 2) + 2 * (j / 2);
                        let low = (word(g) >> (8 * j + 2 * s)) & 3;
                        let high = (word(16 + g / 2) >> (8 * j + 4 * (g % 2) + s)) & 1;
                        let quant = (low | (high << 2)) as i32 - 4;
                        sums[n % 8] += (i32::from(scale) - 32) * quant * i32::from(q[n] as i8);
                    }
                }
            }
            let d = self.float(ws, at * f.r + r % f.r) * self.float(a.addresses[2], x);
            for (lane, sum) in lanes.iter_mut().zip(sums) {
                *lane += sum as f32 * d;
            }
        }
        lanes.iter().fold(0.0, |total, &lane| total + lane)
    }

    fn execute(&mut self, found: &Found, local: u32, a: &Args, groups: [u32; 3]) {
        let (f, gemm) = (found.format, found.gemm);
        let (blocks, first, count) = (a.scalars[0], a.scalars[1], a.scalars[2]);
        let (tokens, rows) = if gemm {
            (a.scalars[3], a.scalars[4])
        } else {
            (1, 0)
        };
        let per = found.per as u32;
        let y = *a.addresses.last().unwrap();
        assert_eq!(groups[2], 1);
        self.dispatches += 1;
        for gy in 0..groups[1] {
            // A shader of several rows checks `first_row` and the count as here.
            assert!(
                (first as usize).is_multiple_of(f.r),
                "rows start at {first}"
            );
            for i in 0..groups[0] * local * f.r as u32 {
                if i >= count || gy * per >= tokens {
                    continue;
                }
                let r = first + i;
                for t in gy * per..((gy + 1) * per).min(tokens) {
                    if f.ty == GgmlType::Q3_K {
                        let v = self.head_row(f, a, r as usize, t as usize);
                        self.set(y, (t * rows + r) as usize, v.to_bits());
                        continue;
                    }
                    let mut acc = 0.0f32;
                    for b in 0..blocks {
                        let (s, d) =
                            self.block(f, a, r as usize, b as usize, (t * blocks + b) as usize);
                        acc += s as f32 * d;
                    }
                    self.set(y, (t * rows + r) as usize, acc.to_bits());
                }
            }
        }
    }

    /// Run every dispatch of a stream.
    fn run(&mut self, stream: &[u32]) -> Result<(), String> {
        let mut packets = Vec::new();
        check(stream, |p| {
            if let Packet::Op { opcode, payload } = p {
                packets.push((opcode, payload.to_vec()));
            }
        })
        .map_err(|e| format!("stream does not decode: {e:?}"))?;
        let mut constants = vec![0u32; 2048];
        let mut code = 0u64;
        for (opcode, payload) in packets {
            match opcode {
                op::MEM_WRITE => self.write_word(&payload),
                op::EVENT_WRITE if payload.len() == 4 => self.write_word(&payload[1..]),
                op::CONTEXT_REG_BUNCH => {
                    for pair in payload.chunks(2) {
                        if pair[0] == reg::SP_CS_BASE {
                            code = (code & !0xffff_ffff) | u64::from(pair[1]);
                        } else if pair[0] == reg::SP_CS_BASE + 1 {
                            code = (code & 0xffff_ffff) | (u64::from(pair[1]) << 32);
                        } else if pair[0] == reg::SP_CS_TEXMEMOBJ_BASE {
                            self.textures = (self.textures & !0xffff_ffff) | u64::from(pair[1]);
                        } else if pair[0] == reg::SP_CS_TEXMEMOBJ_BASE + 1 {
                            self.textures =
                                (self.textures & 0xffff_ffff) | (u64::from(pair[1]) << 32);
                        }
                    }
                }
                op::LOAD_STATE6_FRAG if (payload[0] >> 14) & 3 == 1 => {
                    let at = (payload[0] & 0x3fff) as usize * 4;
                    constants[at..at + payload.len() - 3].copy_from_slice(&payload[3..]);
                }
                op::EXEC_CS => {
                    let groups = [payload[1], payload[2], payload[3]];
                    let found = self.kernel(code)?;
                    let package = Package::parse(found.bytes).unwrap();
                    let base = usize::from(package.push_const_dword);
                    let mut args = Args {
                        scalars: Vec::new(),
                        addresses: Vec::new(),
                    };
                    for p in package.params() {
                        let d = base + usize::from(p.offset / 4);
                        match p.kind {
                            ParamKind::Scalar => args.scalars.push(constants[d]),
                            // A texel buffer's base is in its descriptor.
                            ParamKind::Pointer if p.texel => {
                                let at = self.textures + u64::from(p.offset) * 64;
                                let base =
                                    u64::from(self.get(at, 4)) | (u64::from(self.get(at, 5)) << 32);
                                args.addresses.push(base);
                                self.texel_dispatches += 1;
                            }
                            ParamKind::Pointer => args.addresses.push(
                                u64::from(constants[d]) | (u64::from(constants[d + 1]) << 32),
                            ),
                        }
                    }
                    let local = u32::from(package.local_size[0]);
                    self.execute(&found, local, &args, groups);
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn write_word(&mut self, w: &[u32]) {
        let addr = u64::from(w[0]) | (u64::from(w[1]) << 32);
        self.set(addr, 0, w[2]);
    }

    /// Which package's code is at `addr`.
    fn kernel(&self, addr: u64) -> Result<Found, String> {
        let (b, _) = self.locate(addr);
        for f in &FORMATS {
            let mut all = vec![(false, f.gemv, 1), (true, f.gemm, f.per)];
            if let Some(gemv) = f.q4_texel {
                all.push((false, gemv, 1));
            }
            if let Some(t) = &f.texel {
                all.extend([(false, t.gemv, 1), (true, t.gemm, t.per)]);
            }
            for (gemm, (_, bytes), per) in all {
                let code = Package::parse(bytes).unwrap().code();
                if code.len() / 4 <= self.buffers[b].len()
                    && code
                        .chunks(4)
                        .zip(&self.buffers[b])
                        .all(|(c, &w)| c == w.to_le_bytes())
                {
                    return Ok(Found {
                        format: f,
                        gemm,
                        bytes,
                        per,
                    });
                }
            }
        }
        Err("unknown code".into())
    }
}

impl Sim {
    fn complete(&mut self, ib: usize, dwords: usize) -> Result<Duration, String> {
        self.submissions += 1;
        let n = self.submissions;
        let stream = self.buffers[ib][..dwords].to_vec();
        if matches!(self.fault, Fault::NoFence(k) | Fault::HotNoFence(k) if k == n) {
            return Ok(Duration::from_micros(100));
        }
        if self.fault == Fault::Reset(n) {
            for b in self.buffers.iter_mut() {
                b.fill(0x5a5a_5a5a);
            }
            return Err("simulated reset".into());
        }
        let before: Vec<Vec<u32>> = if matches!(self.fault, Fault::WrongWord(k) if k == n) {
            self.buffers.clone()
        } else {
            Vec::new()
        };
        // The marker is the last packet: a header and four words.
        let end = if self.fault == Fault::NoMarker(n) {
            stream.len() - 5
        } else {
            stream.len()
        };
        self.run(&stream[..end])?;
        if self.fault == Fault::Timeout(n) {
            // What a hung submission may leave behind.
            for b in self.buffers.iter_mut().skip(2) {
                if let Some(w) = b.last_mut() {
                    *w ^= 1;
                }
            }
            self.hung = true;
            return Err("simulated timeout".into());
        }
        if !before.is_empty() {
            // Flip one bit of the first word of an output (not the fence).
            let hit = (2..before.len())
                .find_map(|b| {
                    let at = (0..before[b].len()).find(|&i| before[b][i] != self.buffers[b][i]);
                    at.map(|i| (b, i))
                })
                .expect("the submission wrote nothing");
            self.buffers[hit.0][hit.1] ^= 1;
        }
        Ok(Duration::from_micros(100))
    }
}

impl Device for Sim {
    type Buf = usize;

    fn free_bytes(&self) -> Option<u64> {
        let used: u64 = self
            .buffers
            .iter()
            .filter(|b| !b.is_empty())
            .map(|b| (b.len() as u64 * 4).next_multiple_of(4096))
            .sum();
        Some(self.room.unwrap_or(1 << 40).saturating_sub(used))
    }

    fn pace_weight(&mut self, weight: u32) {
        self.weight = weight;
    }

    fn chip_id(&self) -> u32 {
        adreno::registers::A650_CHIP_ID
    }

    fn alloc(&mut self, words: usize) -> Result<usize, String> {
        self.allocs += 1;
        if self.fault == Fault::Alloc(self.allocs) {
            return Err("simulated allocation failure".into());
        }
        // Exactly as long as asked: an access past the end panics.
        self.buffers.push(vec![0xdead_beef; words.max(1)]);
        Ok(self.buffers.len() - 1)
    }

    fn free(&mut self, buf: usize) -> bool {
        if self.hung || self.pending.is_some() {
            return false;
        }
        self.buffers[buf] = Vec::new();
        self.freed += 1;
        true
    }

    fn hung(&self) -> bool {
        self.hung
    }

    fn free_all(&mut self) -> bool {
        if self.hung || self.pending.is_some() {
            return false;
        }
        self.buffers.clear();
        true
    }

    fn addr(&self, buf: usize) -> DeviceAddr {
        DeviceAddr(BASE + buf as u64 * SPAN)
    }

    fn words(&self, buf: usize) -> usize {
        self.buffers[buf].len()
    }

    fn write(&mut self, buf: usize, at: usize, data: &[u32]) {
        assert!(self.pending.is_none(), "written while running");
        assert!(!self.hung, "written while the GPU may write");
        self.buffers[buf][at..at + data.len()].copy_from_slice(data);
    }

    fn read(&self, buf: usize, at: usize, data: &mut [u32]) {
        assert!(self.pending.is_none(), "read while running");
        assert!(!self.hung, "read while the GPU may write");
        data.copy_from_slice(&self.buffers[buf][at..at + data.len()]);
    }

    fn begin(&mut self, ib: usize, dwords: usize) -> Result<(), String> {
        assert!(self.pending.is_none(), "submitted while running");
        assert!(!self.hung, "submitted to a hung GPU");
        let weight = std::mem::replace(&mut self.weight, 1);
        self.weights[weight.min(8) as usize] += 1;
        if self.fault == Fault::Refused(self.submissions + 1) {
            self.submissions += 1;
            return Err("simulated refused speed vote".into());
        }
        let result = self.complete(ib, dwords);
        self.pending = Some(result);
        Ok(())
    }

    fn end(&mut self) -> Result<Duration, String> {
        self.pending.take().expect("nothing was submitted")
    }

    fn zones(&mut self) -> Vec<Option<i64>> {
        if matches!(self.fault, Fault::Unreadable(n) if self.submissions >= n) {
            return vec![None];
        }
        let hot = match self.fault {
            Fault::Warm => true,
            Fault::Hot(n) | Fault::HotNoFence(n) => self.submissions >= n,
            _ => false,
        };
        let warm = if self.fault == Fault::Warm {
            60_000
        } else {
            65_000
        };
        vec![Some(if hot { warm } else { 40_000 })]
    }

    fn clock_hz(&self) -> Option<u64> {
        None
    }

    fn max_clock(&mut self, on: bool) -> Result<(), String> {
        self.clock_requests.push(on);
        if self.fault == Fault::NoMaxClock && on {
            return Err("simulated refusal".into());
        }
        Ok(())
    }
}
