//! CPU topology discovered from the device tree + per-core MIDR_EL1.
//!
//! Core indices are the MPIDR affinity-0 ids used by the PSCI worker pool.
//! Part names are decoded from each core's captured `MIDR_EL1`; frequencies
//! are `None` (QEMU virt has no cpufreq source) and never fabricated.

use platform_api::{CoreInfo, CpuTopology};

use crate::fdt::MAX_CPUS;
use crate::worker::{core_midr, MAX_WORKERS};

#[derive(Clone, Copy, Debug)]
pub struct QemuCpuTopology {
    mpidrs: [u64; MAX_CPUS],
    count: usize,
}

impl QemuCpuTopology {
    pub fn new(mpidrs: &[u64]) -> Self {
        let mut stored = [0u64; MAX_CPUS];
        let count = mpidrs.len().min(MAX_CPUS);
        stored[..count].copy_from_slice(&mpidrs[..count]);
        Self {
            mpidrs: stored,
            count,
        }
    }
}

impl CpuTopology for QemuCpuTopology {
    fn cores(&self, out: &mut [CoreInfo]) -> usize {
        let written = out.len().min(self.count);
        for (i, slot) in out.iter_mut().enumerate().take(written) {
            let mpidr = self.mpidrs[i];
            let cpu = (mpidr & 0xff) as u16;
            let part = if usize::from(cpu) < MAX_WORKERS {
                core_midr(usize::from(cpu)).and_then(telemetry::topology::decode_midr_part)
            } else {
                None
            };
            *slot = CoreInfo {
                cpu,
                mpidr: Some(mpidr),
                cluster: None,
                part,
                max_khz: None,
            };
        }
        written
    }
}
