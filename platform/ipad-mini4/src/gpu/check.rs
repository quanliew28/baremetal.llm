//! Turns the GPU on and compares what it calculates with the processor.

use super::firmware::BORDER_SIZE;
use super::job::{Dispatch, Program};
use super::memory::{Access, Memory};
use super::{address, mul, Error, Gpu, BLOCK};
use crate::loader::Area as _;
use crate::storage::Room;
use crate::uart::print;
use crate::{mmio, mmu, usb};

const STORE: &[u8] = include_bytes!("programs/store.usc");
const ADD: &[u8] = include_bytes!("programs/add.usc");

/// Memory that is not cached, for ever.
pub fn uncached(len: usize) -> Option<Memory> {
    let room = Room::new(len)?;
    let at = room.address();
    // SAFETY: the room is new and stays ours: it is never given back once its
    // map has changed.
    let changed = unsafe { mmu::uncache(at, len) };
    if !changed {
        return None;
    }
    let _ = core::mem::ManuallyDrop::new(room);
    // SAFETY: `len` bytes of our own that live for ever; the map is the
    // identity.
    Some(unsafe { Memory::new(at as *mut u8, at as u64, len) })
}

/// The lowest and the highest clock state for the GPU.
pub fn states() -> (u32, u32) {
    (3, 3)
}

pub fn say(step: &str) {
    print(format_args!("BMLLM: GPU step {step}\n"));
    // If the next step stops the chip, the host has read this.
    usb::drain(100_000);
}

/// Starts the GPU for the model's calculations, with what the host sent: the
/// firmware, and the border table behind it.
pub fn start(file: &[u8]) {
    let start = mmio::now_us();
    tell(start, super::share::start(file, &mut say));
}

/// Starts it for a comparison with the processor instead.
pub fn run(file: &[u8]) {
    let start = mmio::now_us();
    tell(start, try_run(file));
}

fn tell(start: u64, result: Result<(), Error>) {
    match result {
        Ok(()) => print(format_args!(
            "BMLLM: GPU ready ms={}\n",
            (mmio::now_us() - start) / 1000
        )),
        Err(e) => print(format_args!(
            "BMLLM: GPU failed: {e:x?} registers={:x?}\n",
            super::bus::look()
        )),
    }
}

fn try_run(file: &[u8]) -> Result<(), Error> {
    let split = file.len().checked_sub(BORDER_SIZE).ok_or(Error::Room)?;
    let (firmware, border) = file.split_at(split);
    let block = uncached(BLOCK).ok_or(Error::Room)?;
    let data = uncached(2 << 20).ok_or(Error::Room)?;
    let mut gpu = Gpu::start(block, firmware, border, states(), &mut say)?;
    let base = gpu.share(data.physical, data.len as u64, Access::Direct)?;
    let store = gpu.add_program(STORE, 6, 32).ok_or(Error::Room)?;
    let add = gpu.add_program(ADD, 9, 32).ok_or(Error::Room)?;
    debug_assert_eq!(base, address(data.physical));
    const GROUPS: u32 = 64;
    const N: usize = GROUPS as usize * 32;
    let quarter = data.len / 4;

    data.clear();
    say("first job");
    job(&mut gpu, "store", store, &[base], GROUPS)?;
    let wrong = (0..N)
        .filter(|i| data.get32(4 * i) != *i as u32 + 0x1000)
        .count();
    let beyond = (N..N + 64).filter(|i| data.get32(4 * i) != 0).count();
    print(format_args!(
        "BMLLM: GPU store wrong={wrong} beyond={beyond} of {N}, first {:x?}\n",
        [0, 1, 2, 3].map(|i| data.get32(4 * i))
    ));

    let (a, b) = (
        |i: usize| i as f32 * 0.37 - 11.0,
        |i: usize| 1.0 / (i as f32 + 3.0),
    );
    for i in 0..N {
        data.put32(4 * i, a(i).to_bits());
        data.put32(quarter + 4 * i, b(i).to_bits());
    }
    let q = quarter as u64;
    for _ in 0..3 {
        job(
            &mut gpu,
            "add",
            add,
            &[base, base + q, base + 2 * q],
            GROUPS,
        )?;
    }
    let wrong = (0..N)
        .filter(|i| data.get32(2 * quarter + 4 * i) != (a(*i) + b(*i)).to_bits())
        .count();
    print(format_args!("BMLLM: GPU add wrong={wrong} of {N}\n"));
    multiply(&mut gpu, data)
}

/// Multiplies made-up numbers, compares some with the processor, and says how
/// fast it was.
fn multiply(gpu: &mut Gpu, data: Memory) -> Result<(), Error> {
    const COLS: usize = 1024;
    const ROWS: usize = 14_336;
    const TOKENS: usize = 16;
    const BLOCKS: usize = COLS / 32;
    const GROUP: usize = 72 * BLOCKS;
    let len = ROWS / 4 * GROUP;
    let mut seed = 1u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 24) as u8
    };
    let mut weights = Room::new(len).ok_or(Error::Room)?;
    let mut piece = [0u8; 72];
    for _ in 0..len / 72 {
        for scale in piece[..8].chunks_exact_mut(2) {
            // Half floats between 1/64 and 1/16.
            scale.copy_from_slice(&[next(), 0x24 + next() % 8]);
        }
        piece[8..].fill_with(&mut next);
        weights.push(&piece);
    }
    let start = weights.address();
    mmu::clean_range(start, start + len);
    let at = gpu.share(start as u64, len as u64, Access::Cached)?;
    let programs = mul::Programs::new(gpu)?;

    let (pairs, scales, out, sizes) = (0, 0x1_0000, 0x2_0000, 0x1F_0000);
    let base = address(data.physical);
    let mut blocks = [[0u8; mul::ACTIVATION]; BLOCKS * TOKENS];
    for (i, block) in blocks.iter_mut().enumerate() {
        block.fill_with(|| next().max(0x81) ^ (next() & 0x80));
        block
            .iter_mut()
            .filter(|b| **b == 0x80)
            .for_each(|b| *b = 0);
        let (p, s) = mul::pack(block, scale_of(i));
        data.put_words(pairs + 4 * mul::PAIRS * i, &p);
        data.put_words(scales + 4 * mul::SCALES * i, &s);
    }
    let mut work = mul::Work {
        weights: at,
        pairs: base + pairs as u64,
        scales: base + scales as u64,
        out: base + out as u64,
        sizes: data.part(sizes, 16 * mul::MAX_STARTS),
        sizes_at: base + sizes as u64,
        cols: COLS,
        rows: ROWS,
        tokens: 1,
    };
    for tokens in [1, 1, 4, 5, TOKENS, TOKENS] {
        work.tokens = tokens;
        programs.submit(gpu, &work)?;
        let us = gpu.finish()?;
        let mut worst = 0.0f32;
        for i in 0..200 {
            let (row, token) = (i * 7919 % ROWS, i % tokens);
            let group = &weights.bytes()[row / 4 * GROUP..][..GROUP];
            let (mut sum, mut size) = (0.0f32, 0.0f32);
            for (b, g) in group.chunks_exact(72).enumerate() {
                let i = token * BLOCKS + b;
                let half = u16::from_le_bytes([g[2 * (row % 4)], g[2 * (row % 4) + 1]]);
                let nibbles = &g[8 + 16 * (row % 4)..][..16];
                let dot: i32 = (0..32)
                    .map(|j| {
                        let w = i32::from(nibbles[j % 16] >> (j / 16 * 4) & 15) - 8;
                        w * i32::from(blocks[i][2 + j] as i8)
                    })
                    .sum();
                let part = dot as f32 * (compute::f16::f16_to_f32(half) * scale_of(i));
                sum += part;
                size += part.abs();
            }
            let got = f32::from_bits(data.get32(out + 4 * (token * ROWS + row)));
            let off = (got - sum).abs() / size;
            if off.is_nan() || off > worst {
                worst = off;
            }
        }
        let rate = (ROWS * COLS * tokens) as u64 / us.max(1);
        let read = len as u64 * tokens.div_ceil(4) as u64 / us.max(1);
        print(format_args!(
            "BMLLM: GPU mul tokens={tokens} us={us} million_weights_s={rate} read_MB_s={read} worst={worst:e}\n"
        ));
    }
    // The GPU's tables still name these pages.
    let _ = weights.leak();
    Ok(())
}

fn scale_of(block: usize) -> f32 {
    (block % 7 + 1) as f32 / 512.0
}

fn job(
    gpu: &mut Gpu,
    name: &str,
    program: Program,
    buffers: &[u64],
    groups: u32,
) -> Result<(), Error> {
    let start = mmio::now_us();
    let number = gpu.submit(&[Dispatch {
        program,
        buffers,
        groups: [groups, 1, 1],
    }])?;
    let submitted = mmio::now_us() - start;
    let waited = gpu.finish()?;
    print(format_args!(
        "BMLLM: GPU job {number} {name} groups={groups} submit_us={submitted} wait_us={waited} start={start} times={:?}\n",
        gpu.times().map(|t| t as i64 / 24 - start as i64)
    ));
    Ok(())
}
