//! Apple iPad mini 4 (A8 / T7000, 2 GiB) board support.
//!
//! Started from memory only: checkm8 in DFU mode, PongoOS, then m1n1 with this
//! kernel and the iPad's device tree as its payload. m1n1 enters at EL1 with
//! the MMU off and leaves a lit framebuffer, a spin table for the second core
//! and, optionally, a GGUF file as the "initramfs". Nothing here writes to the
//! iPad's storage; there is no driver for it. A restart brings back iPadOS.
//!
//! Generic pieces (device tree parser, heap, timer, worker pool) come from
//! `platform-qemu-virt`. Differences to the other boards: no GIC (the timer
//! arrives as an FIQ), no PSCI, and Apple's own watchdog, clock and USB PHY.

#![cfg_attr(not(test), no_std)]

extern crate alloc;

pub mod backlight;
pub mod charge;
pub mod clock;
pub mod gauge;
pub mod gpu;
pub mod heat;
pub mod loader;
mod mmio;
pub mod mmu;
mod picture;
pub mod props;
#[cfg(target_os = "none")]
pub mod reload;
#[cfg(not(target_os = "none"))]
#[path = "reload_host.rs"]
pub mod reload;
pub mod storage;
pub mod touch;
pub mod uart;
pub mod usb;
pub mod watchdog;

pub use platform_qemu_virt::{cpu, heap, timer, worker};
pub use screen_console as screen;

use core::fmt;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use platform_api::{
    BootEnvironment, CpuFrequency, CpuTopology, ModelStore, PlatformInfo, ThermalSensor,
};
use platform_qemu_virt::fdt::{
    self, FdtError, FixedStr, FramebufferRegion, FwCfgInfo, MemoryRegion,
};
use platform_qemu_virt::memory::QemuMemorySource;
use platform_qemu_virt::topology::QemuCpuTopology;
use platform_qemu_virt::{add_exclusion, build_free_regions, sort_exclusions, MAX_EXCLUSIONS};
use timer::GenericTimer;
use uart::{print, IpadConsole};
use worker::WorkerPool;

#[derive(Clone, Copy, Debug)]
pub enum InitError {
    Fdt(FdtError),
    Mmu(mmu::MapError),
    Memory,
}

impl fmt::Display for InitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fdt(e) => write!(f, "device tree: {e}"),
            Self::Mmu(e) => write!(f, "MMU: {e:?}"),
            Self::Memory => f.write_str("no usable memory"),
        }
    }
}

/// Platform handle passed to the kernel's modes.
pub struct KernelPlatform {
    pub clock: GenericTimer,
    pub console: IpadConsole,
    pub workers: WorkerPool,
    pub info: PlatformInfo,
    pub framebuffer: Option<FramebufferRegion>,
    pub thermal: Option<&'static dyn ThermalSensor>,
    pub frequency: Option<&'static dyn CpuFrequency>,
    pub topology: QemuCpuTopology,
    pub memory: QemuMemorySource,
    bootargs: Option<FixedStr<{ fdt::MAX_BOOTARGS }>>,
    dtb: &'static [u8],
}

impl fmt::Debug for KernelPlatform {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KernelPlatform")
            .field("info", &self.info)
            .field("framebuffer", &self.framebuffer)
            .finish_non_exhaustive()
    }
}

/// See [`KernelPlatform::read_byte`].
pub fn read_byte() -> Option<u8> {
    storage::serve();
    usb::tell_failure();
    heartbeat(1);
    usb::read_byte()
}

impl KernelPlatform {
    /// One byte of typed input. Also does what the host asks for, so every
    /// loop that waits for input can load a model or start another kernel.
    pub fn read_byte(&self) -> Option<u8> {
        read_byte()
    }

    pub fn model_store(&self) -> Option<&'static dyn ModelStore> {
        Some(storage::model_store())
    }

    pub fn thermal_sensor(&self) -> Option<&dyn ThermalSensor> {
        self.thermal
    }

    pub fn cpu_frequency(&self) -> Option<&dyn CpuFrequency> {
        self.frequency
    }

    pub fn cpu_topology(&self) -> &dyn CpuTopology {
        &self.topology
    }

    pub fn memory_source(&self) -> &dyn telemetry::MemorySource {
        &self.memory
    }

    pub fn memory_breakdown(&self) -> telemetry::MemoryBreakdown {
        let mut out = telemetry::MemoryBreakdown::default();
        telemetry::MemorySource::fill_memory(&self.memory, &mut out);
        out
    }

    pub fn bootargs(&self) -> Option<&str> {
        self.bootargs.as_ref().map(FixedStr::as_str)
    }

    pub fn fw_cfg(&self) -> Option<FwCfgInfo> {
        None
    }

    pub fn dtb_slice(&self) -> &'static [u8] {
        self.dtb
    }

    /// Rests until the next tick, for loops that only wait for input.
    pub fn rest(&self) {
        rest();
    }

    /// The end of a mode: the screen stays, and the host can send another
    /// kernel or restart the iPad.
    pub fn power_off(&self) -> ! {
        let counts = usb::counts();
        print(format_args!(
            "BMLLM: done; holding the screen (usb resets={} in={} out={})\n",
            counts.resets, counts.received, counts.sent
        ));
        heat::set_busy(false);
        loop {
            if self.read_byte().is_none() {
                self.rest();
            }
        }
    }
}

/// Paints a square at the lower edge, for boots that die before the console:
/// the number of squares says how far this one came. Works with the MMU off.
fn mark(fb: &FramebufferRegion, n: u32) {
    let info = fb.info;
    let (x0, y0) = (60 + n * 60, info.height.saturating_sub(80));
    if info.format.bytes_per_pixel() != 4 {
        return;
    }
    for y in y0..(y0 + 40).min(info.height) {
        for x in x0..(x0 + 40).min(info.width) {
            let at = u64::from(y) * u64::from(info.stride_bytes) + u64::from(x) * 4;
            if at + 4 <= fb.size {
                // SAFETY: inside the framebuffer that the loader left on.
                unsafe { ((fb.base + at) as *mut u32).write_volatile(0x3FFF_FFFF) };
            }
        }
    }
}

/// Starts the second core through the loader's spin table: it waits, with its
/// MMU off, for an address to appear at `release`.
fn start_second_core(release: u64, entry: usize) -> bool {
    if release == 0 || !release.is_multiple_of(8) {
        return false;
    }
    // SAFETY: the device tree names this word for exactly this; it is in RAM,
    // and the heap does not exist yet.
    unsafe { (release as *mut u64).write_volatile(entry as u64) };
    mmu::clean_range(release as usize, release as usize + 8);
    mmu::dsb_sy();
    // SAFETY: only wakes a core that waits for an event.
    unsafe { core::arch::asm!("sev", options(nomem, nostack)) };
    true
}

/// Sleeps until the next interrupt: at most until the next tick (100 Hz).
fn rest() {
    // SAFETY: only waits.
    unsafe { core::arch::asm!("wfi", options(nomem, nostack)) };
}

fn argument<'a>(args: &'a str, key: &str) -> Option<&'a str> {
    args.split_whitespace().find_map(|t| t.strip_prefix(key))
}

/// Full board bring-up. `dtb` is the address passed in x0.
pub fn boot(
    dtb: usize,
    kernel_start: usize,
    kernel_end: usize,
    secondary_entry: usize,
) -> Result<KernelPlatform, InitError> {
    // SAFETY: the arm64 boot protocol passes the device tree in x0; it is in
    // RAM and nothing writes to it during the parse.
    let tree = unsafe { fdt::parse(dtb) }.map_err(InitError::Fdt)?;
    if let Some(fb) = &tree.framebuffer {
        mark(fb, 0);
    }
    let frame = tree.framebuffer.map(|fb| MemoryRegion {
        base: fb.base,
        size: fb.size,
    });
    let ram = &tree.memory[..tree.memory_count];
    mmu::init(ram, frame).map_err(InitError::Mmu)?;
    if let Some(fb) = &tree.framebuffer {
        mark(fb, 1);
        // SAFETY: mapped uncached by `mmu::init`, outside of the heap, and
        // written by nobody else but `mark` above.
        unsafe { screen::init(fb.base, fb.info) };
        // SAFETY: as above.
        unsafe { picture::init(fb) };
    }
    backlight::set(100);
    usb::keep_log();
    watchdog::start();
    print(format_args!(
        "BMLLM: iPad mini 4 kernel=0x{kernel_start:x}..0x{kernel_end:x} el={} cntfrq={}\n",
        cpu::current_el(),
        timer::read_frequency()
    ));
    for r in ram {
        print(format_args!(
            "BMLLM: hw memory 0x{:x} + 0x{:x}\n",
            r.base, r.size
        ));
    }
    match &tree.framebuffer {
        Some(fb) => print(format_args!(
            "BMLLM: hw framebuffer 0x{:x} {}x{} stride={} {:?}\n",
            fb.base, fb.info.width, fb.info.height, fb.info.stride_bytes, fb.info.format
        )),
        None => print(format_args!("BMLLM: hw framebuffer none\n")),
    }
    reload::set_dtb(dtb, tree.dtb_size as usize);
    // SAFETY: the parsed tree stays in RAM and out of the heap. Only a request
    // to start another kernel changes it.
    let blob = unsafe { core::slice::from_raw_parts(dtb as *const u8, tree.dtb_size as usize) };

    // The second core waits in memory that nothing reserves: start it before
    // there is a heap.
    let (features, _, isar0, _) = cpu::detect_features();
    worker::record_core_midr(0, cpu::read_midr());
    let release = props::number(blob, &["cpus", "cpu@1"], "cpu-release-addr").unwrap_or(0);
    let args = tree.bootargs.as_ref().map_or("", FixedStr::as_str);
    let second = argument(args, "bmllm.cores=") != Some("1");
    let online = worker::bring_up_with(&[(1, 1)], |_, _| {
        second && start_second_core(release, secondary_entry)
    });
    print(format_args!(
        "BMLLM: smp online={online}/{} isar0=0x{isar0:x} dotprod={}\n",
        tree.cpu_count, features.dotprod
    ));

    let mut exclusions = [MemoryRegion::default(); MAX_EXCLUSIONS];
    let mut count = 0;
    let mut keep = |base: u64, size: u64| {
        add_exclusion(&mut exclusions, &mut count, MemoryRegion { base, size })
            .map_err(|_| InitError::Memory)
    };
    keep(kernel_start as u64, (kernel_end - kernel_start) as u64)?;
    keep(tree.dtb_base, u64::from(tree.dtb_size))?;
    let reserved = tree.memreserve[..tree.memreserve_count]
        .iter()
        .chain(&tree.reserved[..tree.reserved_count]);
    let mut reserved_bytes = 0;
    for r in reserved {
        keep(r.base, r.size)?;
        reserved_bytes += r.size;
    }
    if let Some(r) = frame {
        keep(r.base, r.size)?;
    }
    if online < 2 && release != 0 {
        // It still runs the loader's code, somewhere around there.
        keep(release.saturating_sub(32 << 20), 64 << 20)?;
    }
    let chosen = |name| props::number(blob, &["chosen"], name);
    let model = match (chosen("linux,initrd-start"), chosen("linux,initrd-end")) {
        (Some(start), Some(end)) if start != 0 && start < end => {
            keep(start, end - start)?;
            // SAFETY: the file that the loader put into RAM, kept out of the
            // heap just now.
            Some(unsafe { core::slice::from_raw_parts(start as *const u8, (end - start) as usize) })
        }
        _ => None,
    };
    sort_exclusions(&mut exclusions[..count]);
    let (free, free_count) =
        build_free_regions(ram, &exclusions[..count]).map_err(|_| InitError::Memory)?;
    if !heap::init(&free[..free_count]) {
        return Err(InitError::Memory);
    }
    print(format_args!(
        "BMLLM: heap free={} MiB\n",
        heap::stats().free_bytes >> 20
    ));
    // `bmllm.beside=off`: wait for another one instead.
    let beside = argument(args, "bmllm.beside=") != Some("off");
    if let Some(bytes) = model.filter(|bytes| beside && bytes.starts_with(b"GGUF")) {
        print(format_args!(
            "BMLLM: model beside the kernel: {} bytes\n",
            bytes.len()
        ));
        storage::set_model(bytes);
    }

    let before = (clock::step(), clock::measure_mhz());
    let step = argument(args, "bmllm.clock=")
        .and_then(|v| v.parse().ok())
        .unwrap_or(7);
    let switched = clock::set_step(step);
    print(format_args!(
        "BMLLM: cpu clock step {}={} MHz -> step {}={} MHz ok={switched}\n",
        before.0,
        before.1,
        clock::step(),
        clock::measure_mhz()
    ));

    heat::guard(clock::step() as u8);
    print(format_args!(
        "BMLLM: temperature {:?} mC\n",
        heat::hottest()
    ));

    if argument(args, "bmllm.debug=") == Some("on") {
        storage::allow_debug();
    }
    print(format_args!("BMLLM: battery {:?}\n", gauge::read_battery()));
    if argument(args, "bmllm.charge=") == Some("off") {
        charge::forbid();
    }
    let usb = argument(args, "bmllm.usb=");
    if usb != Some("off") {
        usb::start();
    }
    let screen = tree.framebuffer.filter(|fb| {
        fb.info.stride_bytes as usize == HEART_STRIDE
            && fb.info.height >= 64
            && fb.info.format.bytes_per_pixel() == 4
    });
    if let (Some("debug"), Some(fb)) = (usb, screen) {
        HEART.store(fb.base, Ordering::Relaxed);
    }

    // SAFETY: turns this core's physical timer off, which the loader may have
    // left on: its interrupt would come as an FIQ that nobody ends.
    unsafe { core::arch::asm!("msr cntp_ctl_el0, xzr", "isb", options(nomem, nostack)) };
    let clock = timer::start(tree.timer_intid, 100);
    // SAFETY: the vectors are set, and `on_irq` serves the only source, the
    // virtual timer. Apple's cores deliver it as an FIQ.
    unsafe { core::arch::asm!("msr daifclr, #1", "isb", options(nostack)) };

    Ok(KernelPlatform {
        clock,
        console: IpadConsole,
        workers: WorkerPool::new(),
        info: PlatformInfo {
            device: "ipad-mini-4",
            boot_env: BootEnvironment::PhysicalBareMetal,
            cpu_features: features,
            cpu_count: online,
            ram_total_bytes: Some(tree.ram_total_bytes()),
        },
        framebuffer: tree.framebuffer,
        thermal: heat::hottest().map(|_| &heat::Sensor as &dyn ThermalSensor),
        frequency: None,
        topology: QemuCpuTopology::new(&tree.cpu_mpidr[..tree.cpu_count]),
        memory: QemuMemorySource {
            kernel_runtime_bytes: (kernel_end - kernel_start) as u64,
            firmware_reserved_bytes: Some(reserved_bytes),
            framebuffer_bytes: frame.map(|r| r.size),
        },
        bootargs: tree.bootargs,
        dtb: blob,
    })
}

/// Where [`heartbeat`] paints, with `bmllm.usb=debug`.
static HEART: AtomicU64 = AtomicU64::new(0);

/// Lets a small square in the top row blink twice a second: 0 for the tick, 1
/// for a program that waits for input. One that stands still has stopped.
fn heartbeat(n: usize) {
    let base = HEART.load(Ordering::Relaxed) as usize;
    if base == 0 {
        return;
    }
    let color = if (mmio::now_us() / 250_000).is_multiple_of(2) {
        0
    } else {
        0x3FFF_FFFF
    };
    for y in 0..16 {
        for x in 0..16 {
            // SAFETY: `boot` set HEART to a framebuffer with room for this:
            // at least 64 rows of `HEART_STRIDE` bytes, four a pixel.
            unsafe {
                let row = (base + (16 + y) * HEART_STRIDE) as *mut u32;
                row.add(16 + n * 32 + x).write_volatile(color);
            }
        }
    }
}
const HEART_STRIDE: usize = 1536 * 4;

/// The program is to be left at the next tick.
static RESCUE: AtomicBool = AtomicBool::new(false);
/// It was left.
static RESCUED: AtomicBool = AtomicBool::new(false);
static SECOND_CORE_LOST: AtomicBool = AtomicBool::new(false);

/// After a fatal error, or out of a program that hangs: from here on the iPad
/// only does what the host asks for, such as starting another kernel.
pub fn rescue() -> ! {
    if platform_qemu_virt::cpu::read_mpidr() & 0xFF != 0 {
        // The first core has the port; its tick sees this.
        SECOND_CORE_LOST.store(true, Ordering::Release);
        loop {
            reload::park_if_asked();
            core::hint::spin_loop();
        }
    }
    RESCUED.store(true, Ordering::Relaxed);
    usb::take_over();
    // SAFETY: the tick feeds the watchdog and turns the USB port. This core
    // may be in an exception, which it never returns from.
    unsafe { core::arch::asm!("msr daifclr, #1", options(nomem, nostack)) };
    print(format_args!(
        "BMLLM: rescue: the program ended; waiting for the host (tools/ipad-mini4.py kernel FILE)\n"
    ));
    heat::set_busy(false);
    loop {
        if read_byte().is_none() {
            rest();
        }
    }
}

static STRAY: AtomicU32 = AtomicU32::new(0);

/// The FIQ handler: the tick, which also turns the USB port.
pub fn on_irq() {
    const FIRED: u64 = 0b101;
    let control: u64;
    // SAFETY: reads this core's virtual timer control.
    unsafe {
        core::arch::asm!("mrs {}, cntv_ctl_el0", out(reg) control, options(nomem, nostack));
    }
    if control & 0b111 == FIRED {
        timer::on_interrupt();
        watchdog::feed();
        heat::tick();
        let found = usb::poll();
        // Second time: freeing the port did not help, or could not be done.
        if found == usb::Found::Jammed && RESCUE.load(Ordering::Relaxed) {
            watchdog::restart();
        }
        if found != usb::Found::Nothing || SECOND_CORE_LOST.load(Ordering::Acquire) {
            RESCUE.store(true, Ordering::Relaxed);
        }
        // Not while the program holds the screen: nobody would free it.
        if RESCUE.load(Ordering::Relaxed)
            && !RESCUED.load(Ordering::Relaxed)
            && (!screen_console::is_active() || screen_console::try_write_str(""))
        {
            rescue();
        }
        touch::tick();
        heartbeat(0);
        return;
    }
    // Not ours: turn off what could have raised it, and give up on a source
    // that goes on, or the main program would never run again.
    // SAFETY: only this core's own physical timer.
    unsafe { core::arch::asm!("msr cntp_ctl_el0, xzr", "isb", options(nomem, nostack)) };
    if STRAY.fetch_add(1, Ordering::Relaxed) == 1000 {
        watchdog::restart();
    }
}
