//! `bmllm.ufs=state` (owner-approved, read-only): prints the UFS host
//! controller's request-list state as ABL left it, and every apps-SMMU
//! stream-match entry that covers the UFS stream IDs. No register is written.
//!
//! Register offsets are the JEDEC UFSHCI layout; the UFS stream IDs
//! (`0x0e0`, `0x4e0`) come from mainline `sm8250.dtsi` (`iommus` of
//! `ufshc@1d84000`, read as documentation only). SMMU SMR/S2CR layout is the
//! Arm SMMUv2 architecture (SMR at GR0 `0x800 + 4n`, S2CR at `0xc00 + 4n`).

use crate::usb::{smmu_read, APPS_SMMU_WINDOW};
use sm8250::ufs_probe::ALIOTH_UFSHCI_BASE;

const UFS_SIDS: [u32; 2] = [0x0e0, 0x4e0];

/// Readable UFSHCI registers (name, offset). Write-only/clear registers
/// (`UTRLCLR`, `UTMRLCLR`) are deliberately absent.
const REGS: [(&str, usize); 16] = [
    ("CAP", 0x00),
    ("VER", 0x08),
    ("AHIT", 0x18),
    ("IS", 0x20),
    ("IE", 0x24),
    ("HCS", 0x30),
    ("HCE", 0x34),
    ("UECPA", 0x38),
    ("UTRIACR", 0x4c),
    ("UTRLBA", 0x50),
    ("UTRLBAU", 0x54),
    ("UTRLDBR", 0x58),
    ("UTRLRSR", 0x60),
    ("UTMRLBA", 0x70),
    ("UTMRLBAU", 0x74),
    ("UTMRLDBR", 0x78),
];
const UTMRLRSR: usize = 0x80;

pub fn requested(bootargs: Option<&str>) -> bool {
    bootargs.is_some_and(|a| a.split_whitespace().any(|t| t == "bmllm.ufs=state"))
}

fn ufs_read(off: usize) -> u32 {
    // SAFETY: the UFSHCI window (0x01d84000 + 0x3000) is in the Device
    // identity map; aligned 32-bit loads of documented readable registers.
    unsafe { crate::mmio::read32(ALIOTH_UFSHCI_BASE + off) }
}

/// Prints the snapshot. Read-only.
pub fn dump() {
    for (name, off) in REGS {
        crate::uart::print(format_args!(
            "BMLLM: ufs-state {}=0x{:08x}\n",
            name,
            ufs_read(off)
        ));
    }
    crate::uart::print(format_args!(
        "BMLLM: ufs-state UTMRLRSR=0x{:08x}\n",
        ufs_read(UTMRLRSR)
    ));

    let cr0 = smmu_read(0x0);
    let idr0 = smmu_read(0x20);
    let num_smrg = (idr0 & 0xff) as usize;
    crate::uart::print(format_args!(
        "BMLLM: ufs-state smmu sCR0=0x{:08x} USFCFG={} CLIENTPD={} IDR0=0x{:08x} smrg={}\n",
        cr0,
        (cr0 >> 10) & 1,
        cr0 & 1,
        idr0,
        num_smrg
    ));
    let mut matched = 0;
    for i in 0..num_smrg.min(128) {
        if 0x800 + 4 * i >= APPS_SMMU_WINDOW {
            break;
        }
        let smr = smmu_read(0x800 + 4 * i);
        if smr & (1 << 31) == 0 {
            continue;
        }
        let id = smr & 0xffff;
        let mask = (smr >> 16) & 0x7fff;
        if UFS_SIDS.iter().any(|&sid| (sid & !mask) == (id & !mask)) {
            matched += 1;
            let s2cr = smmu_read(0xc00 + 4 * i);
            crate::uart::print(format_args!(
                "BMLLM: ufs-state smmu SMR[{}]=0x{:08x} (id 0x{:x} mask 0x{:x}) S2CR=0x{:08x} type={} cb={}\n",
                i,
                smr,
                id,
                mask,
                s2cr,
                (s2cr >> 16) & 3,
                s2cr & 0xff
            ));
        }
    }
    crate::uart::print(format_args!(
        "BMLLM: ufs-state smmu smr-matches={}\n",
        matched
    ));
    context_banks();
}

/// Context-bank registers for the banks the UFS SMRs point at: CBAR (GR1),
/// SCTLR (+0x0), TCR2 (+0x10), TTBR0 (+0x20/+0x24), TCR (+0x30), FSR
/// (+0x58). Arm SMMUv2 layout; read-only.
fn context_banks() {
    let idr1 = smmu_read(0x24);
    let page_shift = if idr1 & (1 << 31) != 0 { 16 } else { 12 };
    let numpage = 1usize << (((idr1 >> 28) & 7) + 1);
    let cb_base = numpage << page_shift;
    let gr1 = 1usize << page_shift;
    let num_cb = (idr1 & 0xff) as usize;
    let num_smrg = (smmu_read(0x20) & 0xff) as usize;
    for i in 0..num_smrg.min(128) {
        let smr = smmu_read(0x800 + 4 * i);
        let id = smr & 0xffff;
        if smr & (1 << 31) == 0 || !UFS_SIDS.contains(&id) {
            continue;
        }
        let cb = (smmu_read(0xc00 + 4 * i) & 0xff) as usize;
        let off = cb_base + (cb << page_shift);
        if cb >= num_cb || off + 0x60 > APPS_SMMU_WINDOW {
            continue;
        }
        crate::uart::print(format_args!(
            "BMLLM: ufs-state smmu CB{} (sid 0x{:x}) CBAR=0x{:08x} CBA2R=0x{:08x} SCTLR=0x{:08x} TCR=0x{:08x} TCR2=0x{:08x} TTBR0=0x{:08x}_{:08x} FSR=0x{:08x}\n",
            cb,
            id,
            smmu_read(gr1 + 4 * cb),
            smmu_read(gr1 + 0x800 + 4 * cb),
            smmu_read(off),
            smmu_read(off + 0x30),
            smmu_read(off + 0x10),
            smmu_read(off + 0x24),
            smmu_read(off + 0x20),
            smmu_read(off + 0x58)
        ));
    }
}
