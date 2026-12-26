//! The phone's side of `drivers/qca6390`: registers, RPMh votes, the one
//! arena the Wi-Fi chip may reach, its SMMU context and the mark on the
//! screen. Nothing here runs without `bmllm.wifi_step` or a call of
//! [`radio`].

extern crate alloc;

use alloc::alloc::{alloc_zeroed, Layout};
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use qca6390::pcie::smmu::{self, Attached, Regs, SmmuError, TABLE_ENTRIES};
use qca6390::{Bus, Firmware, Memory, Say};
use sm8250::rpmh;

use crate::board::{CONT_SPLASH_BASE, FB_STRIDE_BYTES, FB_WIDTH};

/// The chip's only memory.
const ARENA_BYTES: usize = 32 << 20;
/// Its alignment: the SMMU maps blocks of this size.
const ARENA_ALIGN: usize = 2 << 20;
const SMMU: usize = 0x1500_0000;
/// The I/O registers of PERST (gpio79) and WLAN_EN (gpio20), north tile.
const PERST_IO: u32 = 0x0f90_0000 + 79 * 0x1000 + 4;
const WLAN_EN_IO: u32 = 0x0f90_0000 + 20 * 0x1000 + 4;
/// PCIe0's registers: below DRAM, which `mmu::init` maps as device memory.
const PCIE_WINDOW: core::ops::Range<u32> = 0x6000_0000..0x6400_0000;
const RPMH_POLLS: u32 = 1_000_000;

/// The mark: a blue square left of the camera's.
const MARK: u32 = 48;
const MARK_X: u32 = FB_WIDTH - 2 * (MARK + 8);
const MARK_Y: u32 = 8;

/// The arena, taken once and never given back: a chip that was not stopped
/// could still write to it.
static ARENA: AtomicUsize = AtomicUsize::new(0);
/// The chip has its enable pin high.
static ON: AtomicBool = AtomicBool::new(false);
/// [`radio`] has been given out.
static RADIO: AtomicBool = AtomicBool::new(false);

#[repr(C, align(4096))]
struct Tables([u64; TABLE_ENTRIES]);
// SAFETY: borrowed in one place, by the main core, before the chip can use it.
static mut TABLES: Tables = Tables([0; TABLE_ENTRIES]);

/// Holds the chip in reset and off, if it has been switched on: for a stalled
/// main loop, a panic and before a restart. It waits for nothing.
pub fn quiesce() {
    if ON.load(Ordering::Acquire) {
        for io in [PERST_IO, WLAN_EN_IO] {
            // SAFETY: the pin's output register, mapped; only this driver
            // drives these two pins.
            unsafe { crate::mmio::write32(io as usize, 0) };
        }
    }
}

fn dsb() {
    // SAFETY: a barrier with no memory operands.
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("dsb sy", options(nostack));
    }
}

fn now_us() -> u64 {
    // The 19.2 MHz counter.
    (u128::from(crate::timer::counter_value()) * 5 / 96) as u64
}

/// The arena, or nothing: `len` is 0 until [`Ram::take`] has succeeded.
struct Ram {
    at: u32,
    len: u32,
}

impl Ram {
    const NONE: Ram = Ram { at: 0, len: 0 };

    /// Zeroed, below 4 GiB, in no cache.
    fn take() -> Option<Ram> {
        let layout = Layout::from_size_align(ARENA_BYTES, ARENA_ALIGN).ok()?;
        let mut at = ARENA.load(Ordering::Acquire);
        if at == 0 {
            // SAFETY: the size is not zero.
            at = unsafe { alloc_zeroed(layout) } as usize;
            if at == 0 {
                return None;
            }
            // The kernel's mapping is the identity, so this is the bus address.
            // The chip writes beside our own words: no cache may be between.
            // On failure the memory is not given back; it is only 32 MiB.
            if (at as u64).checked_add(ARENA_BYTES as u64)? > 1 << 32
                || crate::mmu::make_uncached(at as u64, ARENA_BYTES as u64).is_err()
            {
                return None;
            }
            ARENA.store(at, Ordering::Release);
        }
        Some(Ram {
            at: at as u32,
            len: ARENA_BYTES as u32,
        })
    }

    /// Where `len` bytes at `at` are, if all inside the arena.
    fn span(&self, at: u32, len: usize) -> Option<usize> {
        let offset = at.checked_sub(self.at)? as usize;
        (offset.checked_add(len)? <= self.len as usize).then(|| self.at as usize + offset)
    }

    fn clear(&mut self) {
        if self.len != 0 {
            // SAFETY: the whole of our arena; the chip is in reset.
            unsafe { core::ptr::write_bytes(self.at as usize as *mut u8, 0, self.len as usize) };
            dsb();
        }
    }
}

impl Memory for Ram {
    fn arena(&self) -> (u32, u32) {
        (self.at, self.len)
    }

    fn read(&mut self, at: u32, out: &mut [u8]) {
        let Some(from) = self.span(at, out.len()) else {
            return out.fill(0);
        };
        dsb();
        // SAFETY: inside the arena; the bytes are plain data.
        unsafe { core::ptr::copy_nonoverlapping(from as *const u8, out.as_mut_ptr(), out.len()) };
    }

    fn write(&mut self, at: u32, data: &[u8]) {
        let Some(to) = self.span(at, data.len()) else {
            return;
        };
        // SAFETY: inside the arena.
        unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), to as *mut u8, data.len()) };
        dsb();
    }

    // One load and one store: the chip may change a word while it is read.
    fn read32(&mut self, at: u32) -> u32 {
        match self.span(at, 4) {
            Some(from) if from % 4 == 0 => {
                dsb();
                // SAFETY: an aligned word inside the arena.
                unsafe { (from as *const u32).read_volatile() }
            }
            _ => 0,
        }
    }

    fn write32(&mut self, at: u32, value: u32) {
        if let Some(to) = self.span(at, 4).filter(|to| to % 4 == 0) {
            // SAFETY: an aligned word inside the arena.
            unsafe { (to as *mut u32).write_volatile(value) };
            dsb();
        }
    }
}

struct SmmuRegs;

impl Regs for SmmuRegs {
    fn read(&mut self, at: u32) -> u32 {
        // SAFETY: the applications SMMU's 1 MiB window, device memory; `at`
        // is inside it. One plain load: the hypervisor traps these.
        unsafe { crate::mmio::read32(SMMU + at as usize) }
    }

    fn write(&mut self, at: u32, value: u32) {
        // SAFETY: as for `read`; the registers used are unowned ones.
        unsafe { crate::mmio::write32(SMMU + at as usize, value) };
        dsb();
    }
}

struct Phone {
    ram: Ram,
    attached: Option<Attached>,
    /// Why `confine` said no.
    why: Option<&'static str>,
    /// The SMMU register that did not hold, what was written and what was read.
    refused: Option<(u32, u32, u32)>,
    /// The pixels under the mark while it is up.
    under: Option<Vec<u32>>,
    drawn_at: u64,
}

/// One pixel of the screen; `x` and `y` are inside it.
fn pixel(x: u32, y: u32) -> *mut u32 {
    let at = y as usize * FB_STRIDE_BYTES as usize + x as usize * 4;
    (CONT_SPLASH_BASE as usize + at) as *mut u32
}

impl Phone {
    fn new(ram: Ram) -> Phone {
        Phone {
            ram,
            attached: None,
            why: None,
            refused: None,
            under: None,
            drawn_at: 0,
        }
    }

    fn draw(&mut self, under: bool) {
        // Blue, in either byte order a shade of blue or red on an empty corner.
        let blue = match crate::board::framebuffer_format() {
            platform_api::PixelFormat::Xbgr8888 => 0x00ff_0000,
            _ => 0x0000_00ff,
        };
        for y in 0..MARK {
            for x in 0..MARK {
                let value = match (&self.under, under) {
                    (Some(saved), true) => saved[(y * MARK + x) as usize],
                    _ => blue,
                };
                // SAFETY: inside the framebuffer, which the board maps
                // Normal-NC.
                unsafe { pixel(MARK_X + x, MARK_Y + y).write_volatile(value) };
            }
        }
        self.drawn_at = now_us();
    }

    fn mark(&mut self, on: bool) {
        ON.store(on, Ordering::Release);
        if on && self.under.is_none() {
            let mut under = Vec::with_capacity((MARK * MARK) as usize);
            for y in 0..MARK {
                for x in 0..MARK {
                    // SAFETY: as in `draw`.
                    under.push(unsafe { pixel(MARK_X + x, MARK_Y + y).read_volatile() });
                }
            }
            self.under = Some(under);
            self.draw(false);
        } else if !on && self.under.is_some() {
            self.draw(true);
            self.under = None;
        }
    }
}

/// Sends one active-only request on the applications processor's RSC.
fn rpmh_send(cmds: &[(u32, u32)]) -> bool {
    // SAFETY: the apps RSC's DRV-2 window is device memory in the low mapping;
    // the version register is read-only.
    let id = unsafe { crate::mmio::read32(rpmh::ALIOTH_APPS_RSC_DRV2) };
    let Ok(layout) = rpmh::RscLayout::for_version(id) else {
        return false;
    };
    let tcs = rpmh::ALIOTH_APPS_RSC_DRV2 + rpmh::ALIOTH_TCS_OFFSET;
    // SAFETY: TCS registers of that window; `send_active` refuses a TCS in use
    // and this runs on the main core alone.
    let read = |off: usize| unsafe { crate::mmio::read32(tcs + off) };
    // SAFETY: as above.
    let write = |off: usize, v: u32| unsafe { crate::mmio::write32(tcs + off, v) };
    rpmh::send_active(
        layout,
        rpmh::ALIOTH_ACTIVE_TCS,
        cmds,
        read,
        write,
        RPMH_POLLS,
    )
    .is_ok()
}

fn cmd_db(off: usize) -> u8 {
    // SAFETY: the parser bounds `off` by the reserved cmd_db region, which is
    // mapped and only read.
    unsafe { ((rpmh::ALIOTH_CMD_DB_BASE + off) as *const u8).read_volatile() }
}

impl Bus for Phone {
    fn read(&mut self, at: u32) -> u32 {
        if !qca6390::pcie::is_register(at) {
            return 0;
        }
        // SAFETY: inside GCC, TLMM or PCIe0 (checked above), all identity
        // mapped device memory; PCIe0's are read with its clocks on.
        let value = unsafe { crate::mmio::read32(at as usize) };
        if PCIE_WINDOW.contains(&at) {
            dsb();
        }
        value
    }

    fn write(&mut self, at: u32, value: u32) {
        if !qca6390::pcie::is_register(at) {
            return;
        }
        // SAFETY: as for `read`; the driver owns these registers while it runs.
        unsafe { crate::mmio::write32(at as usize, value) };
        dsb();
        if at == WLAN_EN_IO {
            self.mark(value & 2 != 0);
        }
    }

    fn delay_us(&mut self, us: u32) {
        let end = now_us() + u64::from(us);
        while now_us() < end {
            core::hint::spin_loop();
        }
        // The console scrolls over the mark: draw it again now and then.
        if self.under.is_some() && now_us() - self.drawn_at > 100_000 {
            self.draw(false);
        }
    }

    fn now_us(&mut self) -> u64 {
        now_us()
    }

    fn supply(&mut self, resource: &str, millivolts: u32) -> bool {
        let size = rpmh::ALIOTH_CMD_DB_SIZE;
        if resource.ends_with(".lvl") {
            // Here the number is a level.
            let Ok(levels) = rpmh::cmd_db_levels(size, cmd_db, resource) else {
                return false;
            };
            let index = levels
                .levels()
                .iter()
                .position(|&l| u32::from(l) >= millivolts);
            return index.is_some_and(|i| rpmh_send(&[(levels.addr, i as u32)]));
        }
        let Ok(at) = rpmh::cmd_db_lookup(size, cmd_db, resource) else {
            return false;
        };
        let [voltage, mode, enable] = rpmh::ldo_on_cmds(at, millivolts);
        // The mode's numbers are an LDO's: a switching supply keeps its own.
        if resource.starts_with("ldo") {
            rpmh_send(&[voltage, mode, enable])
        } else {
            rpmh_send(&[voltage, enable])
        }
    }

    fn confine(&mut self) -> bool {
        let (base, len) = (u64::from(self.ram.at), u64::from(self.ram.len));
        let tables = &raw mut TABLES;
        // SAFETY: the main core alone runs this, and no context uses the
        // tables while `attached` is empty.
        let tables = unsafe { &mut (*tables).0 };
        let at = tables.as_ptr() as usize;
        if self.attached.is_some() || !smmu::build_tables(tables, at as u64, base, len) {
            self.why = Some("no arena to map");
            return false;
        }
        crate::mmu::clean_range(at, at + core::mem::size_of_val(tables));
        match smmu::attach(&mut SmmuRegs, at as u64) {
            Ok(attached) => {
                self.attached = Some(attached);
                true
            }
            Err(e) => {
                self.why = Some(match e {
                    SmmuError::NotAsKnown => "off, unmatched streams pass, or another shape",
                    SmmuError::Taken => "PCIe0's streams are somebody's",
                    SmmuError::Full => "no match register or context free",
                    SmmuError::Refused { at, wrote, found } => {
                        self.refused = Some((at, wrote, found));
                        "a write did not hold"
                    }
                });
                false
            }
        }
    }

    fn release(&mut self) {
        if let Some(attached) = self.attached.take() {
            smmu::detach(&mut SmmuRegs, &attached);
        }
        self.ram.clear();
    }

    fn fault(&mut self) -> Option<(u32, u64)> {
        smmu::fault(&mut SmmuRegs, self.attached.as_ref()?)
    }
}

/// The arena as the driver's steps see it, while `Phone` is their bus. The
/// same memory as `Phone::ram`.
fn arena_view(ram: &Ram) -> Ram {
    Ram {
        at: ram.at,
        len: ram.len,
    }
}

/// The chip's own firmware, if it is inside this image (feature
/// `wifi-fw-embedded`). The board file is the one this phone's Android takes
/// for its model: the chip reports no board id.
fn embedded() -> Option<Firmware<'static>> {
    #[cfg(feature = "wifi-fw-embedded")]
    {
        macro_rules! file {
            ($name:literal) => {
                include_bytes!(concat!(env!("BMLLM_WIFI_FW"), "/", $name))
            };
        }
        Some(Firmware {
            amss: file!("amss20.bin"),
            m3: file!("m3.bin"),
            board: &|_| Some(file!("bd_k11agl.elf")),
            regdb: Some(file!("regdb.bin")),
        })
    }
    #[cfg(not(feature = "wifi-fw-embedded"))]
    None
}

fn random(out: &mut [u8]) -> bool {
    crate::random::fill(out).is_ok()
}

/// The Wi-Fi radio, off until turned on; its log lines go to `say`. There is
/// one: the second call gets `None`, as does an image without the firmware.
pub fn radio(say: fn(core::fmt::Arguments<'_>)) -> Option<impl wlan::radio::Radio> {
    the_radio(say)
}

fn the_radio(
    say: fn(core::fmt::Arguments<'_>),
) -> Option<qca6390::Radio<Phone, impl qca6390::Memory, qca6390::Pcie>> {
    let firmware = embedded()?;
    if RADIO.swap(true, Ordering::AcqRel) {
        return None;
    }
    let Some(ram) = Ram::take() else {
        RADIO.store(false, Ordering::Release);
        return None;
    };
    let memory = arena_view(&ram);
    Some(qca6390::Radio::new(
        Phone::new(ram),
        memory,
        qca6390::Pcie,
        firmware,
        random,
        alloc::boxed::Box::new(say),
    ))
}

/// `bmllm.wifi_step=6`: the radio on, one scan and off, twice. Joins nothing.
/// 7: the steps of a join with an access point that does not exist, up to the
/// first frame, and what the firmware says if it stops. Nothing is sent.
pub fn restart(step: u8, country: Option<[u8; 2]>, say: fn(core::fmt::Arguments<'_>)) {
    let mut out = say;
    let Some(country) = country else {
        return out(format_args!(
            "step {step} needs bmllm.wifi_country=; nothing touched"
        ));
    };
    let Some(mut radio) = the_radio(say) else {
        return out(format_args!(
            "no Wi-Fi firmware or no memory; nothing touched"
        ));
    };
    let mut delay = |us: u32| {
        let end = now_us() + u64::from(us);
        while now_us() < end {
            core::hint::spin_loop();
        }
    };
    if step == 7 {
        out(format_args!(
            "{}",
            if radio.trial_peer(country) {
                "step done"
            } else {
                "step failed"
            }
        ));
        return;
    }
    if qca6390::radio::trial_restart(&mut radio, country, &mut delay, &mut out) {
        out(format_args!("step done"));
    } else {
        out(format_args!("step failed"));
    }
}

/// Runs one step of `bmllm.wifi_step`, saying what it does.
pub fn run(step: u8, country: Option<[u8; 2]>, say: &mut Say<'_>) {
    let mut phone = Phone::new(Ram::NONE);
    if step == 5 && country.is_none() {
        return say(format_args!(
            "step 5 needs bmllm.wifi_country=; nothing touched"
        ));
    }
    let firmware = if step >= 4 {
        match embedded() {
            Some(firmware) => Some(firmware),
            None => {
                return say(format_args!(
                    "no Wi-Fi firmware in this image; nothing touched"
                ))
            }
        }
    } else {
        None
    };
    if step >= 3 {
        match Ram::take() {
            Some(ram) => phone.ram = ram,
            None => return say(format_args!("no 32 MiB below 4 GiB; nothing touched")),
        }
        say(format_args!("arena: {} MiB", ARENA_BYTES >> 20));
    }
    let mut memory = arena_view(&phone.ram);
    let result = match &firmware {
        Some(firmware) => qca6390::start::trial(
            &mut phone,
            &mut memory,
            firmware,
            country.filter(|_| step == 5),
            say,
        ),
        None => qca6390::pcie::run(&mut phone, &mut memory, step, say),
    };
    if let Some(why) = phone.why {
        say(format_args!("SMMU: {why}"));
        if let Some((at, wrote, found)) = phone.refused {
            say(format_args!(
                "SMMU: at {at:#x} wrote {wrote:#x}, read {found:#x}"
            ));
        }
    }
    match result {
        Ok(()) => say(format_args!("step done")),
        Err(e) => say(format_args!("step failed: {e:?}")),
    }
}
