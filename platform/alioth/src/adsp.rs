//! The hardware side of the audio DSP (`lpass_dsp::dsp::Hw`): the shared
//! memory, its lock, the doorbells, the always-on processor's mailbox, two
//! rails, the secure world and the DSP's memory; and our sample buffers behind
//! the SMMU. Call from the main core, except `quiesce`.

use core::cell::UnsafeCell;
use core::fmt;
use core::sync::atomic::{AtomicBool, Ordering};

pub use lpass_dsp;
use lpass_dsp::dsp::{self, Dsp, Hw, Image, Stopped, MEMORY_BASE, MEMORY_SIZE, SMEM_BASE};
use lpass_dsp::scm::PasCall;
use lpass_dsp::session::{DspMemory, Session, MEMORY_BYTES};
use lpass_dsp::shared::{Shared, SMEM_SIZE};
use lpass_dsp::{smem, smmu, smp2p};
use platform_qemu_virt::timer::now_ns;
use sm8250::rpmh;

use crate::mmu;

const TCSR_LOCK: usize = 0x01f4_3000;
/// Our number in the hardware lock.
const APPS: u32 = 1;
const IPCC: usize = 0x0040_8000;
const IPCC_SEND: usize = 0x0c;
const IPCC_ENABLE: usize = 0x14;
const IPCC_DISABLE: usize = 0x18;
const IPCC_CLEAR: usize = 0x1c;
const LPASS: u32 = 3;
const AOSS: usize = 0x0c30_0000;
const AOSS_SIZE: u32 = 0x400;
const APPS_SMMU: usize = 0x1500_0000;
const APPS_SMMU_SIZE: u32 = 0x10_0000;
/// The DSP's rails, their level while it starts (`qcom,vdd_cx-uV-uA`) and the
/// one the device tree starts them at (`qcom,init-voltage-level`).
const RAILS: [&str; 2] = ["lcx.lvl", "lmx.lvl"];
const LEVEL_ON: u16 = 0x180;
const LEVEL_OFF: u16 = 0x10;
/// Times an interrupted secure call is resumed.
const MAX_RESUMES: usize = 1_000_000;
const PAGE: usize = 4096;
const METADATA_PAGES: usize = 4;
const AUDIO_PAGES: usize = MEMORY_BYTES as usize / PAGE;

#[repr(C, align(4096))]
struct Pages<const N: usize>(UnsafeCell<[[u8; PAGE]; N]>);

// SAFETY: each is used by the one `Adsp` there is (`TAKEN`), on one core.
unsafe impl<const N: usize> Sync for Pages<N> {}

impl<const N: usize> Pages<N> {
    const fn new() -> Self {
        Pages(UnsafeCell::new([[0; PAGE]; N]))
    }
    fn at(&self) -> usize {
        self.0.get() as usize
    }
}

static METADATA: Pages<METADATA_PAGES> = Pages::new();
static AUDIO: Pages<AUDIO_PAGES> = Pages::new();
static TABLES: Pages<3> = Pages::new();
/// One DSP at a time.
static TAKEN: AtomicBool = AtomicBool::new(false);
/// Out of reset and not yet shut down: what `quiesce` looks at.
static RUNNING: AtomicBool = AtomicBool::new(false);

fn dsb() {
    // SAFETY: a barrier without memory operands.
    unsafe { core::arch::asm!("dsb sy", options(nostack)) };
}

fn read32(at: usize) -> u32 {
    // SAFETY: the callers pass registers of the blocks named above, inside
    // their windows, in the identity-mapped device memory of the SM8250.
    unsafe { crate::mmio::read32(at) }
}

fn write32(at: usize, value: u32) {
    // SAFETY: as `read32`.
    unsafe { crate::mmio::write32(at, value) };
    dsb();
}

/// The memory attribute of the page at `address` (MAIR's byte), if mapped.
fn attribute(address: u64) -> Option<u8> {
    let par: u64;
    // SAFETY: an address translation for a read at EL1; it touches PAR_EL1
    // and no memory.
    unsafe {
        core::arch::asm!("at s1e1r, {}", "isb", "mrs {}, par_el1",
            in(reg) address, out(reg) par, options(nostack));
    }
    (par & 1 == 0).then_some((par >> 56) as u8)
}

/// The hardware, as the steps touch it.
#[derive(Debug)]
pub struct Alioth {
    /// The boot device tree, to see what it reserves.
    dtb: &'static [u8],
}

impl Shared for Alioth {
    fn read(&mut self, at: u32, out: &mut [u8]) {
        if u64::from(at) + out.len() as u64 > u64::from(SMEM_SIZE) {
            return out.fill(0);
        }
        let from = SMEM_BASE as usize + at as usize;
        // Cached until the kernel maps it otherwise; then this costs little.
        mmu::clean_invalidate_range(from, from + out.len());
        for (i, b) in out.iter_mut().enumerate() {
            // SAFETY: inside the shared memory, checked above.
            *b = unsafe { ((from + i) as *const u8).read_volatile() };
        }
    }

    fn write32(&mut self, at: u32, value: u32) {
        // Only steps after `uncached` said yes write here.
        if at <= SMEM_SIZE - 4 && at.is_multiple_of(4) {
            write32(SMEM_BASE as usize + at as usize, value);
        }
    }

    fn barrier(&mut self) {
        dsb();
    }
}

impl Hw for Alioth {
    fn now_ms(&mut self) -> u64 {
        now_ns() / 1_000_000
    }

    fn pause_us(&mut self, us: u32) {
        let end = now_ns() + u64::from(us) * 1000;
        while now_ns() < end {
            core::hint::spin_loop();
        }
    }

    fn log(&mut self, line: fmt::Arguments<'_>) {
        crate::uart::print(format_args!("BMLLM: {line}\n"));
    }

    fn reserved(&mut self, base: u64, size: u64) -> bool {
        if self.dtb.is_empty() {
            return false;
        }
        // SAFETY: the boot device tree, which the parser took at boot and
        // nothing writes.
        let Ok(info) = (unsafe { platform_qemu_virt::fdt::parse(self.dtb.as_ptr() as usize) })
        else {
            return false;
        };
        info.reserved
            .iter()
            .take(info.reserved_count)
            .any(|r| r.base <= base && base + size <= r.base.saturating_add(r.size))
    }

    fn uncached(&mut self, base: u64, size: u64) -> bool {
        (base..base + size)
            .step_by(PAGE)
            .all(|a| matches!(attribute(a), Some(0x44 | 0x00 | 0x04)))
    }

    fn lock(&mut self, take: bool) -> bool {
        if !take {
            write32(TCSR_LOCK, 0);
            return true;
        }
        let end = now_ns() + 1_000_000_000;
        loop {
            write32(TCSR_LOCK, APPS);
            if read32(TCSR_LOCK) == APPS {
                return true;
            }
            if now_ns() > end {
                return false;
            }
            self.pause_us(10);
        }
    }

    fn ring(&mut self, signal: u16) {
        write32(IPCC + IPCC_SEND, LPASS << 16 | u32::from(signal));
    }

    fn ring_aop(&mut self) {
        write32(IPCC + IPCC_SEND, 0);
    }

    fn listen(&mut self, on: bool) {
        // We poll the shared memory: no interrupt is taken.
        for signal in [0, 2] {
            let value = LPASS << 16 | signal;
            write32(IPCC + IPCC_CLEAR, value);
            write32(IPCC + if on { IPCC_ENABLE } else { IPCC_DISABLE }, value);
        }
    }

    fn rails(&mut self, on: bool) -> Result<(), &'static str> {
        let level = if on { LEVEL_ON } else { LEVEL_OFF };
        let mut cmds = [(0, 0); 2];
        for (cmd, name) in cmds.iter_mut().zip(RAILS) {
            let rail = rpmh::cmd_db_levels(
                rpmh::ALIOTH_CMD_DB_SIZE,
                // SAFETY: the offset is bounds-checked against the reserved,
                // mapped and here read-only cmd_db region.
                |off| unsafe { ((rpmh::ALIOTH_CMD_DB_BASE + off) as *const u8).read_volatile() },
                name,
            )
            .map_err(|_| "no such rail in the command database")?;
            let index = rail
                .levels()
                .iter()
                .position(|&l| l >= level)
                .ok_or("the rail has no such level")?;
            *cmd = (rail.addr, index as u32);
        }
        let layout = rpmh::RscLayout::for_version(read32(rpmh::ALIOTH_APPS_RSC_DRV2))
            .map_err(|_| "unknown RSC version")?;
        let tcs = rpmh::ALIOTH_APPS_RSC_DRV2 + rpmh::ALIOTH_TCS_OFFSET;
        crate::uart::print(format_args!("BMLLM: adsp: rail votes {cmds:x?}\n"));
        rpmh::send_active(
            layout,
            rpmh::ALIOTH_ACTIVE_TCS,
            &cmds,
            |off| read32(tcs + off),
            |off, v| write32(tcs + off, v),
            1_000_000,
        )
        .map_err(|_| "RPMh did not take the rail votes")
    }

    fn aoss_read(&mut self, at: u32) -> u32 {
        if at < AOSS_SIZE {
            read32(AOSS + at as usize)
        } else {
            0
        }
    }

    fn aoss_write(&mut self, at: u32, value: u32) {
        if at < AOSS_SIZE {
            write32(AOSS + at as usize, value);
        }
    }

    fn scm(&mut self, call: &PasCall) -> (i32, u64) {
        let mut x0 = u64::from(call.function_id);
        let mut session = 0u64;
        let [a, b, c] = call.args;
        for _ in 0..MAX_RESUMES {
            let result: u64;
            dsb();
            // SAFETY: a secure monitor call by the SMC calling convention; the
            // caller-saved registers are declared. The one buffer it names is
            // `METADATA`, and the DSP's memory, which nothing else uses.
            unsafe {
                core::arch::asm!("smc #0",
                    inout("x0") x0,
                    inout("x1") call.arg_info => result,
                    inout("x2") a => _,
                    inout("x3") b => _,
                    inout("x4") c => _,
                    inout("x5") 0u64 => _,
                    inout("x6") session,
                    clobber_abi("C"), options(nostack));
            }
            match x0 {
                // Interrupted: call again with 1 and the same session.
                1 => {}
                0 => {
                    if result == 0 {
                        match call.function_id & 0xff {
                            5 => RUNNING.store(true, Ordering::Release),
                            6 => RUNNING.store(false, Ordering::Release),
                            _ => {}
                        }
                    }
                    return (0, result);
                }
                error => return (error as i32, 0),
            }
        }
        (i32::MIN, 0)
    }

    fn metadata(&mut self, mdt: &[u8]) -> Option<u64> {
        if mdt.len() > METADATA_PAGES * PAGE {
            return None;
        }
        let at = METADATA.at();
        // SAFETY: `METADATA` is ours alone and large enough, checked above.
        unsafe {
            core::ptr::write_bytes(at as *mut u8, 0, METADATA_PAGES * PAGE);
            core::ptr::copy_nonoverlapping(mdt.as_ptr(), at as *mut u8, mdt.len());
        }
        mmu::clean_invalidate_range(at, at + METADATA_PAGES * PAGE);
        Some(at as u64)
    }

    fn place(&mut self, offset: u32, data: &[u8], zeros: u32) -> bool {
        let len = data.len() as u64 + u64::from(zeros);
        if u64::from(offset) + len > u64::from(MEMORY_SIZE) {
            return false;
        }
        let at = MEMORY_BASE as usize + offset as usize;
        let len = len as usize;
        // Bytes up to a word boundary and after the last one, words between.
        let head = at.wrapping_neg() % 8;
        let head = head.min(len);
        let tail = head + (len - head) / 8 * 8;
        let word = |i: usize| {
            u64::from_le_bytes(core::array::from_fn(|k| {
                data.get(i + k).copied().unwrap_or(0)
            }))
        };
        let singles = || (0..head).chain(tail..len);
        let words = || (head..tail).step_by(8);
        // The reads and writes below are inside the DSP's reserved memory,
        // checked above, which our allocator never had.
        for i in singles() {
            // SAFETY: as said.
            unsafe { ((at + i) as *mut u8).write_volatile(word(i) as u8) };
        }
        for i in words() {
            // SAFETY: as said, and aligned.
            unsafe { ((at + i) as *mut u64).write_volatile(word(i)) };
        }
        mmu::clean_invalidate_range(at, at + len);
        singles()
            // SAFETY: as above.
            .all(|i| unsafe { ((at + i) as *const u8).read_volatile() } == word(i) as u8)
            // SAFETY: as above.
            && words().all(|i| unsafe { ((at + i) as *const u64).read_volatile() } == word(i))
    }
}

/// A firmware file inside this image (feature `adsp-fw-embedded`).
#[allow(unused_variables)]
pub fn embedded(name: &str) -> Option<&'static [u8]> {
    #[cfg(feature = "adsp-fw-embedded")]
    {
        macro_rules! files {
            ($($file:literal)*) => {
                match name {
                    $($file => return Some(include_bytes!(concat!(env!("BMLLM_ADSP_FW"), "/", $file))),)*
                    _ => {}
                }
            };
        }
        files!("adsp.mdt" "adsp.b00" "adsp.b01" "adsp.b02" "adsp.b03" "adsp.b04" "adsp.b05" "adsp.b06" "adsp.b07" "adsp.b08" "adsp.b09" "adsp.b10" "adsp.b11" "adsp.b12" "adsp.b13" "adsp.b14" "adsp.b15" "adsp.b16" "adsp.b17" "adsp.b18");
    }
    None
}

struct Smmu;

impl smmu::Regs for Smmu {
    fn read(&mut self, at: u32) -> u32 {
        if at < APPS_SMMU_SIZE {
            read32(APPS_SMMU + at as usize)
        } else {
            0
        }
    }
    fn write(&mut self, at: u32, value: u32) {
        if at < APPS_SMMU_SIZE {
            write32(APPS_SMMU + at as usize, value);
        }
    }
}

/// Our sample buffers, as the DSP reaches them.
#[derive(Debug)]
pub struct Buffers {
    attached: smmu::Attached,
}

impl Buffers {
    fn attach() -> Result<Self, &'static str> {
        crate::uart::print(format_args!(
            "BMLLM: adsp: about to give SMMU stream 0x1801 page tables over {MEMORY_BYTES} bytes\n"
        ));
        let (audio, tables) = (AUDIO.at(), TABLES.at());
        // SAFETY: both statics are ours alone while `TAKEN` is set, and the
        // DSP has no way to them yet. `TABLES` is 3 pages of 512 words.
        let entries = unsafe {
            core::ptr::write_bytes(audio as *mut u8, 0, AUDIO_PAGES * PAGE);
            &mut *(tables as *mut [u64; smmu::TABLE_ENTRIES])
        };
        if !smmu::build_tables(entries, tables as u64, audio as u64, AUDIO_PAGES) {
            return Err("the page tables cannot be built");
        }
        mmu::clean_invalidate_range(audio, audio + AUDIO_PAGES * PAGE);
        mmu::clean_invalidate_range(tables, tables + 3 * PAGE);
        match smmu::attach(&mut Smmu, tables as u64) {
            Ok(attached) => Ok(Buffers { attached }),
            Err(e) => {
                crate::uart::print(format_args!("BMLLM: adsp: SMMU: {e:?}\n"));
                Err("the SMMU does not give the DSP our buffers")
            }
        }
    }

    fn span(at: u32, len: usize) -> Option<usize> {
        (at as usize + len <= AUDIO_PAGES * PAGE).then(|| AUDIO.at() + at as usize)
    }
}

impl DspMemory for Buffers {
    fn address(&self) -> u64 {
        smmu::DSP_ADDRESS
    }

    fn write(&mut self, at: u32, data: &[u8]) {
        if let Some(to) = Self::span(at, data.len()) {
            // SAFETY: inside `AUDIO`, checked; the session gives a part of it
            // to the DSP only after this.
            unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), to as *mut u8, data.len()) };
            mmu::clean_range(to, to + data.len());
        }
    }

    fn read(&mut self, at: u32, out: &mut [u8]) {
        if let Some(from) = Self::span(at, out.len()) {
            mmu::clean_invalidate_range(from, from + out.len());
            // SAFETY: inside `AUDIO`, checked; the DSP has handed this part
            // back.
            unsafe {
                core::ptr::copy_nonoverlapping(from as *const u8, out.as_mut_ptr(), out.len())
            };
        }
    }
}

/// The running DSP, as the sound code uses it (`lpass_dsp::audio::Audio`).
pub type Adsp = Session<Dsp<Alioth>, Buffers>;

/// Steps 1 to `last`. With all of them done, the DSP stays up and is returned:
/// give it to [`stop`]. Otherwise it is stopped again before this returns.
pub fn start(dtb: &'static [u8], image: Image<'_>, last: u8) -> Result<Option<Adsp>, Stopped> {
    if TAKEN.swap(true, Ordering::AcqRel) {
        return Err(Stopped {
            step: 0,
            why: "the DSP is in use",
        });
    }
    let mut dsp = Dsp::new(Alioth { dtb });
    let outcome = dsp.start(image, last).and_then(|()| {
        if last < dsp::STEPS {
            return Ok(None);
        }
        Buffers::attach()
            .map(Some)
            .map_err(|why| Stopped { step: last, why })
    });
    match outcome {
        Ok(Some(buffers)) => Ok(Some(Session::new(dsp, buffers))),
        other => {
            // `TAKEN` stays set for a DSP that does not shut down.
            if dsp.stop() {
                TAKEN.store(false, Ordering::Release);
            }
            other.map(|_| None)
        }
    }
}

/// Closes what is open, stops the DSP and takes its way to our buffers back.
/// Bounded. False: the secure world did not shut it down.
pub fn stop(mut adsp: Adsp) -> bool {
    use lpass_dsp::audio::Audio;
    let end = now_ns() + 5_000_000_000;
    if !adsp.idle() && adsp.cancel().is_ok() {
        while !adsp.idle() && now_ns() < end {
            adsp.poll(now_ns() / 1_000_000);
            while adsp.next_event().is_some() {}
        }
    }
    if !adsp.transport().stop() {
        return false;
    }
    let (_, buffers) = adsp.into_parts();
    let faults = smmu::faults(&mut Smmu, &buffers.attached);
    if faults != (0, 0) {
        crate::uart::print(format_args!("BMLLM: adsp: SMMU faults {faults:x?}\n"));
    }
    smmu::detach(&mut Smmu, &buffers.attached);
    // SAFETY: all of `AUDIO`, which the DSP is off and detached from: what was
    // said is not kept.
    unsafe { core::ptr::write_bytes(AUDIO.at() as *mut u8, 0, AUDIO_PAGES * PAGE) };
    mmu::clean_invalidate_range(AUDIO.at(), AUDIO.at() + AUDIO_PAGES * PAGE);
    TAKEN.store(false, Ordering::Release);
    true
}

/// For the panic path and before a restart: asks a running DSP to stop and has
/// it shut down. No allocation, no lock, bounded (about 2 s at most).
pub fn quiesce() {
    if !RUNNING.swap(false, Ordering::AcqRel) {
        return;
    }
    let mut hw = Alioth { dtb: &[] };
    let ours = smem::find(&mut hw, smp2p::ITEM_OURS);
    let theirs = smem::find(&mut hw, smp2p::ITEM_THEIRS);
    if let (Some(ours), Some(theirs)) = (ours, theirs) {
        dsp::ask_to_stop(&mut hw, ours.at, theirs.at, 1000);
    }
    hw.scm(&lpass_dsp::scm::shutdown());
}
