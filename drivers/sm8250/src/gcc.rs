//! Qualcomm GCC (Global Clock Controller) status for the alioth touch path.
//!
//! Register facts are from mainline Linux v6.12 commit
//! `adc218676eef25575469234709c2d87185ca223a` (GPL-2.0, read as documentation
//! only; no code copied):
//!
//! * `drivers/clk/qcom/gcc-sm8250.c`: GCC base is the alioth DT node
//!   `qcom,gcc@100000` (`reg = <0x100000 0x1f0000>`); the QUPv3 wrapper 0
//!   AHB branch halves are `gcc_qupv3_wrap_0_m_ahb_clk` (halt `0x17004`) and
//!   `gcc_qupv3_wrap_0_s_ahb_clk` (halt `0x17008`); the SE4 branch is
//!   `gcc_qupv3_wrap0_s4_clk` (halt `0x174cc`); all three are voted through
//!   `0x52008` bits 6, 7 and 14; the SE4 root is
//!   `gcc_qupv3_wrap0_s4_clk_src` (`cmd_rcgr = 0x174d0`).
//! * `drivers/clk/qcom/clk-branch.h`: `CBCR_CLK_OFF` is bit 31 of the halt
//!   register; `CBCR_NOC_FSM_STATUS` is bits `[30:28]`; busy/halt polarity for
//!   `BRANCH_HALT` is `1 = halted`.
//! * `drivers/clk/qcom/clk-rcg2.c`: `CMD_ROOT_OFF` is bit 31 of the RCG
//!   `CMD_RCGR` register (`0x174d0`); `CFG_RCGR` is at `+0x4` with source
//!   divider `[7:0]`, source select `[10:8]`, mode `[13:12]`; M/N/D are at
//!   `+0x8/+0xc/+0x10`.
//! * `drivers/clk/qcom/gdsc.c`: a GDSC is powered when its `GDSCR` bit 31
//!   (`PWR_ON_MASK`) reads 1.
//!
//! The alioth DT has **no GDSC node for QUPv3 SE4** (its power domain is
//! RPMh CX). `usb30_prim_gdsc` at GCC `+0xf004` is read only as a documented
//! GCC GDSCR status check, not as touch power state.
//!
//! This module is read-only in Phase 16 except for the opt-in, UNVALIDATED
//! [`enable_qupv3_se4_clocks`] write path (see `docs/provenance.md`).

/// Alioth GCC base (`qcom,gcc@100000` in the live DT).
pub const ALIOTH_GCC_BASE: usize = 0x0010_0000;

/// Enable-vote register shared by QUPv3 wrapper 0 clocks (`gcc-sm8250.c`).
pub const QUPV3_0_ENABLE_VOTE: usize = 0x52008;
pub const M_AHB_VOTE_BIT: u32 = 1 << 6;
pub const S_AHB_VOTE_BIT: u32 = 1 << 7;
pub const SE4_VOTE_BIT: u32 = 1 << 14;
/// QUPv3 wrapper 0 core clocks (`gcc_qupv3_wrap0_core_clk` bit 8, halt
/// `0x23000`; `gcc_qupv3_wrap0_core_2x_clk` bit 9, halt `0x23008`).
pub const CORE_VOTE_BIT: u32 = 1 << 8;
pub const CORE_2X_VOTE_BIT: u32 = 1 << 9;
pub const QUPV3_0_CORE_HALT: usize = 0x23000;
pub const QUPV3_0_CORE_2X_HALT: usize = 0x23008;
/// `CBCR` hardware clock-gating enable (`hwcg_bit = 1` for the S-AHB branch).
const CBCR_HWCG: u32 = 1 << 1;

/// Branch halt/status registers (`gcc-sm8250.c`).
pub const QUPV3_0_M_AHB_HALT: usize = 0x17004;
pub const QUPV3_0_S_AHB_HALT: usize = 0x17008;
pub const SE4_HALT: usize = 0x174cc;

/// SE4 RCG `CMD_RCGR` (`gcc_qupv3_wrap0_s4_clk_src.cmd_rcgr`).
pub const SE4_RCG_CMD_RCGR: usize = 0x174d0;

/// GCC `usb30_prim_gdsc` `GDSCR` (DT `qcom,gdsc@10f004` = GCC + 0xf004).
pub const USB30_PRIM_GDSC_GDSCR: usize = 0xf004;

const CBCR_CLK_OFF: u32 = 1 << 31;
const CBCR_NOC_FSM_SHIFT: u32 = 28;
const CBCR_NOC_FSM_MASK: u32 = 0x7 << 28;
const CMD_ROOT_OFF: u32 = 1 << 31;
const GDSC_PWR_ON: u32 = 1 << 31;
const GCC_POLL_LIMIT: u32 = 100_000;

/// Failure of the opt-in GCC clock write path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GccError {
    /// A branch stayed off. `readback` is the vote register read straight
    /// after the write (before it was restored), to show whether it stuck.
    Timeout { readback: u32 },
}

/// ORs the QUPv3 wrapper 0 AHB and SE4 enable votes into `vote`.
pub const fn with_qupv3_se4_votes(vote: u32) -> u32 {
    vote | M_AHB_VOTE_BIT | S_AHB_VOTE_BIT | SE4_VOTE_BIT | CORE_VOTE_BIT | CORE_2X_VOTE_BIT
}

/// Read-only GCC status snapshot for the QUPv3 SE4 touch path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GccTouchStatus {
    pub enable_vote: u32,
    pub m_ahb_halt: u32,
    pub s_ahb_halt: u32,
    pub se4_halt: u32,
    pub rcg_cmd: u32,
    pub rcg_cfg: u32,
    pub rcg_m: u32,
    pub rcg_n: u32,
    pub rcg_d: u32,
    pub usb_gdsc: u32,
}

impl GccTouchStatus {
    pub const fn m_ahb_voted(&self) -> bool {
        self.enable_vote & M_AHB_VOTE_BIT != 0
    }
    pub const fn s_ahb_voted(&self) -> bool {
        self.enable_vote & S_AHB_VOTE_BIT != 0
    }
    pub const fn se4_voted(&self) -> bool {
        self.enable_vote & SE4_VOTE_BIT != 0
    }
    /// `CBCR_CLK_OFF` bit 31: true means the branch reports halted/off.
    pub const fn m_ahb_halted(&self) -> bool {
        self.m_ahb_halt & CBCR_CLK_OFF != 0
    }
    /// The S-AHB branch runs in hardware clock-gating mode (`CBCR` bit 1),
    /// where CLK_OFF can read set while idle; it only counts as halted when
    /// gating is disabled.
    pub const fn s_ahb_halted(&self) -> bool {
        self.s_ahb_halt & CBCR_CLK_OFF != 0 && self.s_ahb_halt & CBCR_HWCG == 0
    }
    pub const fn se4_halted(&self) -> bool {
        self.se4_halt & CBCR_CLK_OFF != 0
    }
    pub const fn m_ahb_noc_fsm(&self) -> u32 {
        (self.m_ahb_halt & CBCR_NOC_FSM_MASK) >> CBCR_NOC_FSM_SHIFT
    }
    pub const fn s_ahb_noc_fsm(&self) -> u32 {
        (self.s_ahb_halt & CBCR_NOC_FSM_MASK) >> CBCR_NOC_FSM_SHIFT
    }
    pub const fn se4_noc_fsm(&self) -> u32 {
        (self.se4_halt & CBCR_NOC_FSM_MASK) >> CBCR_NOC_FSM_SHIFT
    }
    /// RCG root enabled when `CMD_ROOT_OFF` (bit 31) is clear.
    pub const fn rcg_root_on(&self) -> bool {
        self.rcg_cmd & CMD_ROOT_OFF == 0
    }
    pub const fn rcg_src_sel(&self) -> u32 {
        (self.rcg_cfg >> 8) & 0x7
    }
    pub const fn rcg_src_div(&self) -> u32 {
        self.rcg_cfg & 0xff
    }
    pub const fn rcg_mode(&self) -> u32 {
        (self.rcg_cfg >> 12) & 0x3
    }
    pub const fn usb_gdsc_on(&self) -> bool {
        self.usb_gdsc & GDSC_PWR_ON != 0
    }
    /// Best read-only indication that SE4 is clocked: branch voted and not
    /// halted, wrapper AHB branches voted and not halted, and RCG root on.
    pub const fn se4_clocked(&self) -> bool {
        self.m_ahb_voted()
            && self.s_ahb_voted()
            && self.se4_voted()
            && !self.m_ahb_halted()
            && !self.s_ahb_halted()
            && !self.se4_halted()
            && self.rcg_root_on()
    }
    pub const fn se4_clock_off_reasons(&self) -> Se4ClockOff {
        Se4ClockOff {
            m_ahb_vote: !self.m_ahb_voted(),
            s_ahb_vote: !self.s_ahb_voted(),
            se4_vote: !self.se4_voted(),
            m_ahb_halted: self.m_ahb_halted(),
            s_ahb_halted: self.s_ahb_halted(),
            se4_halted: self.se4_halted(),
            rcg_root_off: !self.rcg_root_on(),
        }
    }
}

/// Individual conditions that make [`GccTouchStatus::se4_clocked`] false.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Se4ClockOff {
    pub m_ahb_vote: bool,
    pub s_ahb_vote: bool,
    pub se4_vote: bool,
    pub m_ahb_halted: bool,
    pub s_ahb_halted: bool,
    pub se4_halted: bool,
    pub rcg_root_off: bool,
}

impl Se4ClockOff {
    pub const fn any(&self) -> bool {
        self.m_ahb_vote
            || self.s_ahb_vote
            || self.se4_vote
            || self.m_ahb_halted
            || self.s_ahb_halted
            || self.se4_halted
            || self.rcg_root_off
    }
}

/// Read-only GCC status read for the QUPv3 SE4 touch path.
///
/// # Safety
///
/// `cc_base` must be the identity-mapped Device-nGnRE alioth GCC window
/// (`0x100000`, at least `0x17500` bytes) and the GCC bus clock must be
/// running. Only 32-bit aligned volatile reads are performed.
pub unsafe fn probe_qupv3_se4(cc_base: usize) -> GccTouchStatus {
    // SAFETY: caller contract guarantees the GCC MMIO window and alignment;
    // every offset is a fixed 4-byte-aligned register documented above.
    unsafe {
        let read = |off: usize| -> u32 { crate::mmio::read32(cc_base + off) };
        GccTouchStatus {
            enable_vote: read(QUPV3_0_ENABLE_VOTE),
            m_ahb_halt: read(QUPV3_0_M_AHB_HALT),
            s_ahb_halt: read(QUPV3_0_S_AHB_HALT),
            se4_halt: read(SE4_HALT),
            rcg_cmd: read(SE4_RCG_CMD_RCGR),
            rcg_cfg: read(SE4_RCG_CMD_RCGR + 0x4),
            rcg_m: read(SE4_RCG_CMD_RCGR + 0x8),
            rcg_n: read(SE4_RCG_CMD_RCGR + 0xc),
            rcg_d: read(SE4_RCG_CMD_RCGR + 0x10),
            usb_gdsc: read(USB30_PRIM_GDSC_GDSCR),
        }
    }
}

/// Enables the QUPv3 wrapper 0 AHB clocks and SE4 branch (UNVALIDATED).
///
/// Sequence (documented facts from `clk-branch.c` / `clk-rcg2.c` /
/// `gcc-sm8250.c`): the three branches are `BRANCH_HALT_VOTED` clocks, so
/// 1. OR the wrapper 0 core / core-2x, M-AHB / S-AHB and SE4 enable votes
///    (bits 8, 9, 6, 7, 14) into `0x52008`;
/// 2. poll, bounded by [`GCC_POLL_LIMIT`], until `CBCR_CLK_OFF` (bit 31)
///    clears in all five halt registers, skipping a branch whose `CBCR`
///    hardware clock-gating bit (bit 1) is set (the S-AHB branch).
///
/// Phone run 3 (2026-12-16) showed the vote write sticks but the SE4 branch
/// stays off while the wrapper core clocks (bits 8/9) are unvoted.
///
/// The SE4 RCG is left alone: on alioth its `CFG_RCGR` has hardware clock
/// control (bit 20) set, so the root turns on by itself when the SE4 branch
/// requests it. The first version forced `CMD_ROOT_EN` before voting and
/// timed out on the phone (2026-12-16, root stayed off with no branch
/// requesting it). If any branch stays off, the vote register is restored to
/// its previous value. Only reachable behind `bmllm.touch=on`.
///
/// # Safety
///
/// `cc_base` must be the identity-mapped Device-nGnRE alioth GCC window
/// (`0x100000`, at least `0x17500` bytes). The caller owns the QUPv3 SE4
/// clock branch on alioth and accepts that enabling a clock is a hardware
/// write; no other clock's bits are changed.
pub unsafe fn enable_qupv3_se4_clocks(cc_base: usize) -> Result<(), GccError> {
    // SAFETY: caller contract guarantees the GCC window and alignment; all
    // offsets are fixed 4-byte-aligned documented registers above.
    unsafe {
        enable_voted_branches(
            |off| crate::mmio::read32(cc_base + off),
            |off, v| crate::mmio::write32(cc_base + off, v),
            GCC_POLL_LIMIT,
        )
    }
}

/// Register-level sequence of [`enable_qupv3_se4_clocks`], host-testable.
fn enable_voted_branches(
    mut read: impl FnMut(usize) -> u32,
    mut write: impl FnMut(usize, u32),
    poll_limit: u32,
) -> Result<(), GccError> {
    let before = read(QUPV3_0_ENABLE_VOTE);
    write(QUPV3_0_ENABLE_VOTE, with_qupv3_se4_votes(before));
    let readback = read(QUPV3_0_ENABLE_VOTE);
    for _ in 0..poll_limit {
        let off = [
            QUPV3_0_CORE_HALT,
            QUPV3_0_CORE_2X_HALT,
            QUPV3_0_M_AHB_HALT,
            QUPV3_0_S_AHB_HALT,
            SE4_HALT,
        ]
        .iter()
        .any(|&halt| {
            let cbcr = read(halt);
            // A branch in hardware clock-gating mode may read CLK_OFF while
            // idle; like clk-branch.c, do not wait on it.
            cbcr & CBCR_CLK_OFF != 0 && cbcr & CBCR_HWCG == 0
        });
        if !off {
            return Ok(());
        }
        core::hint::spin_loop();
    }
    write(QUPV3_0_ENABLE_VOTE, before);
    Err(GccError::Timeout { readback })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::collections::BTreeMap;
    use std::vec::Vec;

    /// Fake GCC: a branch's CLK_OFF clears once its vote bit is set, unless stuck.
    struct FakeGcc {
        regs: RefCell<BTreeMap<usize, u32>>,
        stuck: Option<usize>,
        writes: RefCell<Vec<(usize, u32)>>,
    }

    impl FakeGcc {
        fn new(vote: u32, stuck: Option<usize>) -> Self {
            let regs = BTreeMap::from([(QUPV3_0_ENABLE_VOTE, vote)]);
            Self {
                regs: RefCell::new(regs),
                stuck,
                writes: RefCell::new(Vec::new()),
            }
        }
        fn read(&self, off: usize) -> u32 {
            let vote = self.regs.borrow()[&QUPV3_0_ENABLE_VOTE];
            let bit = match off {
                QUPV3_0_CORE_HALT => CORE_VOTE_BIT,
                QUPV3_0_CORE_2X_HALT => CORE_2X_VOTE_BIT,
                QUPV3_0_M_AHB_HALT => M_AHB_VOTE_BIT,
                QUPV3_0_S_AHB_HALT => S_AHB_VOTE_BIT,
                SE4_HALT => SE4_VOTE_BIT,
                _ => return self.regs.borrow()[&off],
            };
            if vote & bit != 0 && self.stuck != Some(off) {
                0
            } else {
                CBCR_CLK_OFF
            }
        }
        fn write(&self, off: usize, v: u32) {
            self.writes.borrow_mut().push((off, v));
            self.regs.borrow_mut().insert(off, v);
        }
    }

    #[test]
    fn votes_branches_without_touching_the_rcg_and_waits_for_clk_off_clear() {
        let g = FakeGcc::new(0x0410_0040, None);
        assert_eq!(
            enable_voted_branches(|o| g.read(o), |o, v| g.write(o, v), 10),
            Ok(())
        );
        // Only the vote register is written, other bits preserved.
        assert_eq!(
            *g.writes.borrow(),
            [(
                QUPV3_0_ENABLE_VOTE,
                0x0410_0040 | S_AHB_VOTE_BIT | SE4_VOTE_BIT | CORE_VOTE_BIT | CORE_2X_VOTE_BIT
            )]
        );
    }

    #[test]
    fn stuck_branch_times_out_and_restores_the_previous_votes() {
        let g = FakeGcc::new(0x0410_0040, Some(SE4_HALT));
        assert_eq!(
            enable_voted_branches(|o| g.read(o), |o, v| g.write(o, v), 10),
            Err(GccError::Timeout {
                readback: 0x0410_0040
                    | S_AHB_VOTE_BIT
                    | SE4_VOTE_BIT
                    | CORE_VOTE_BIT
                    | CORE_2X_VOTE_BIT
            })
        );
        let writes = g.writes.borrow();
        assert_eq!(writes.len(), 2);
        assert_eq!(writes[1], (QUPV3_0_ENABLE_VOTE, 0x0410_0040));
        assert!(writes.iter().all(|&(off, _)| off == QUPV3_0_ENABLE_VOTE));
    }

    #[test]
    fn hw_gated_branch_reading_off_is_not_waited_on() {
        // S-AHB as on the phone: CLK_OFF set but HWCG (bit 1) enabled.
        let g = FakeGcc::new(0x0410_0040, Some(QUPV3_0_S_AHB_HALT));
        let read = |o| {
            if o == QUPV3_0_S_AHB_HALT {
                0x8000_0002
            } else {
                g.read(o)
            }
        };
        assert_eq!(
            enable_voted_branches(read, |o, v| g.write(o, v), 10),
            Ok(())
        );
    }

    fn status() -> GccTouchStatus {
        GccTouchStatus {
            enable_vote: M_AHB_VOTE_BIT | S_AHB_VOTE_BIT | SE4_VOTE_BIT,
            m_ahb_halt: 0,
            s_ahb_halt: 0,
            se4_halt: 0,
            rcg_cmd: 0,
            rcg_cfg: (1 << 8) | 7,
            rcg_m: 0,
            rcg_n: 0,
            rcg_d: 0,
            usb_gdsc: GDSC_PWR_ON,
        }
    }

    #[test]
    fn running_clock_decodes() {
        let s = status();
        assert!(s.se4_clocked());
        assert!(!s.se4_clock_off_reasons().any());
        assert_eq!(s.rcg_src_sel(), 1);
        assert_eq!(s.rcg_src_div(), 7);
        assert_eq!(s.rcg_mode(), 0);
        assert!(s.usb_gdsc_on());
    }

    #[test]
    fn clock_off_bits_and_votes_decode() {
        let mut s = status();
        s.enable_vote &= !SE4_VOTE_BIT;
        assert!(!s.se4_voted());
        assert!(!s.se4_clocked());
        assert!(s.se4_clock_off_reasons().se4_vote);
        assert!(s.se4_clock_off_reasons().any());

        let mut s = status();
        s.m_ahb_halt = CBCR_CLK_OFF | (2 << CBCR_NOC_FSM_SHIFT);
        assert!(s.m_ahb_halted());
        assert_eq!(s.m_ahb_noc_fsm(), 2);
        assert!(s.se4_clock_off_reasons().m_ahb_halted);

        let mut s = status();
        s.rcg_cmd = CMD_ROOT_OFF | 1;
        assert!(!s.rcg_root_on());
        assert!(!s.se4_clocked());
        assert!(s.se4_clock_off_reasons().rcg_root_off);

        let mut s = status();
        s.s_ahb_halt = CBCR_CLK_OFF;
        s.se4_halt = CBCR_CLK_OFF;
        assert!(s.s_ahb_halted());
        assert!(s.se4_halted());
        assert!(!s.se4_clocked());
        assert!(s.usb_gdsc_on());
    }

    #[test]
    fn enable_vote_keeps_other_bits() {
        let v = with_qupv3_se4_votes(1 << 20);
        assert_eq!(v & (1 << 20), 1 << 20);
        assert_ne!(v & M_AHB_VOTE_BIT, 0);
        assert_ne!(v & S_AHB_VOTE_BIT, 0);
        assert_ne!(v & SE4_VOTE_BIT, 0);
        assert_eq!(with_qupv3_se4_votes(v), v);
    }
}
