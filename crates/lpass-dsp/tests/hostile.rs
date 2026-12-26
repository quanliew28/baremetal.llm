//! Nothing from outside (files, the DSP's writes) makes the code panic or grow
//! without bound.

use lpass_dsp::glink::{Glink, MAX_WAITING};
use lpass_dsp::mdt::{self, MdtError};
use lpass_dsp::shared::{Shared, SMEM_SIZE};
use lpass_dsp::{apr, smem, smp2p};

struct Random(u64);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 32) as u32
    }
}

struct Memory(Vec<u8>);

impl Shared for Memory {
    fn read(&mut self, at: u32, out: &mut [u8]) {
        match self.0.get(at as usize..at as usize + out.len()) {
            Some(s) => out.copy_from_slice(s),
            None => out.fill(0),
        }
    }
    fn write32(&mut self, at: u32, value: u32) {
        if let Some(s) = self.0.get_mut(at as usize..at as usize + 4) {
            s.copy_from_slice(&value.to_le_bytes());
        }
    }
    fn barrier(&mut self) {}
}

fn put(m: &mut Memory, at: u32, v: u32) {
    m.write32(at, v);
}

/// A partition with the three GLINK items.
fn linked() -> Memory {
    let mut m = Memory(vec![0; SMEM_SIZE as usize]);
    let toc = SMEM_SIZE - 0x1000;
    m.0[toc as usize..][..4].copy_from_slice(b"$TOC");
    put(&mut m, toc + 4, 1);
    put(&mut m, toc + 8, 1);
    put(&mut m, toc + 32, 0x1000);
    put(&mut m, toc + 36, 0x1_0000);
    put(&mut m, toc + 44, 2 << 16);
    put(&mut m, toc + 48, 64);
    m.0[0x1000..0x1004].copy_from_slice(b"$PRT");
    put(&mut m, 0x1008, 0x1_0000);
    put(&mut m, 0x100c, 32);
    put(&mut m, 0x1010, 0x1_0000);
    for (id, size) in [(478, 32), (479, 0x1000), (480, 0x1000)] {
        smem::alloc(&mut m, id, size).unwrap();
    }
    m
}

#[test]
fn damaged_headers_are_errors() {
    let mut m = vec![0u8; 52 + 64 + 8];
    m[..6].copy_from_slice(b"\x7fELF\x01\x01");
    m[28] = 52;
    m[42] = 32;
    m[44] = 2;
    assert_eq!(mdt::plan(&m, 0, 1 << 20), Err(MdtError::Empty));
    assert_eq!(mdt::plan(&m[..3], 0, 1 << 20), Err(MdtError::Header));
    let mut r = Random(1);
    for _ in 0..200_000 {
        let mut bad = m.clone();
        for _ in 0..1 + r.next() % 8 {
            let at = r.next() as usize % bad.len();
            bad[at] = r.next() as u8;
        }
        bad.truncate(r.next() as usize % (bad.len() + 1));
        if let Ok(p) = mdt::plan(&bad, 0x8000_0000, 0x10_0000) {
            assert!(p.size <= 0x10_0000);
            for s in p.segments {
                assert!(u64::from(s.offset) + u64::from(s.memory_size) <= u64::from(p.size));
            }
        }
    }
}

#[test]
fn a_shared_memory_of_noise_finds_nothing_and_does_not_panic() {
    let mut r = Random(2);
    for _ in 0..300 {
        let mut m = linked();
        for _ in 0..1 + r.next() % 20 {
            let toc = SMEM_SIZE - 0x1000;
            let base = [toc, 0x1000, 0x1020][r.next() as usize % 3];
            let at = base + (r.next() % 25) * 4;
            let v = if r.next().is_multiple_of(2) {
                r.next()
            } else {
                r.next() % 0x2_0000
            };
            put(&mut m, at, v);
        }
        let _ = smem::find(&mut m, 480);
        let _ = smem::alloc(&mut m, 999, 64);
        let _ = Glink::find(&mut m);
    }
}

#[test]
fn a_dsp_that_writes_noise_is_bounded() {
    let mut r = Random(3);
    for _ in 0..2000 {
        let mut m = linked();
        let mut g = Glink::find(&mut m).unwrap();
        g.start(&mut m);
        let d = smem::find(&mut m, 478).unwrap().at;
        let q = smem::find(&mut m, 480).unwrap().at;
        for i in 0..64 {
            let v = match r.next() % 3 {
                0 => (r.next() % 16) | ((r.next() % 16) << 16),
                1 => r.next() % 64,
                _ => r.next(),
            };
            put(&mut m, q + i * 4, v);
        }
        let head = if r.next().is_multiple_of(4) {
            r.next()
        } else {
            (r.next() % 64) * 4
        };
        put(&mut m, d + 12, head);
        for _ in 0..4 {
            g.pump(&mut m);
            g.send(&mut m, 0, &[1; 24]);
        }
        let mut waiting = 0;
        while g.receive().is_some() {
            waiting += 1;
        }
        assert!(waiting <= MAX_WAITING);
    }
    let mut noise = [0u8; 80];
    for _ in 0..100_000 {
        noise.iter_mut().for_each(|b| *b = r.next() as u8);
        let n = r.next() as usize % 81;
        let _ = apr::decode(&noise[..n]);
        let _ = lpass_dsp::glink::qrtr_answer(&noise[..n]);
    }
}

#[test]
fn smp2p_answers_a_restart() {
    let mut m = Memory(vec![0; 4096]);
    let (ours, theirs) = (0, 1024);
    smp2p::init_ours(&mut m, ours);
    put(&mut m, theirs, 0x504d_5324);
    put(&mut m, theirs + 4, 1 << 8 | 1);
    assert!(!smp2p::listen(&mut m, ours, theirs));
    put(&mut m, theirs + 16, 1);
    assert!(smp2p::listen(&mut m, ours, theirs));
    assert_eq!(m.word(ours + 16), 2);
    assert!(!smp2p::listen(&mut m, ours, theirs));
    assert!(smp2p::set_stop(&mut m, ours, true));
    assert_eq!(smp2p::their_state(&mut m, theirs), 0);
}
