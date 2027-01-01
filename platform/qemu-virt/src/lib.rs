//! QEMU `virt` platform support for baremetal.llm.
//!
//! Implements the board bring-up (FDT, MMU, heap backing, PL011, GICv3,
//! architected timer, PSCI) and exposes [`KernelPlatform`] to the kernel's
//! `bmllm_main`. Hardware accesses are confined to the `unsafe` blocks tagged
//! with `// SAFETY:` comments and listed in `docs/unsafe-inventory.md`.

#![no_std]

use core::fmt;

use platform_api::{
    BootEnvironment, CpuFeatures, CpuFrequency, CpuTopology, ModelStore, PlatformInfo,
    ThermalSensor,
};

pub mod cpu;
pub mod fdt;
pub mod gic;
pub mod heap;
pub mod memory;
pub mod mmu;
pub mod model_store;
pub mod psci;
pub mod timer;
pub mod topology;
pub mod uart;
pub mod virtio_blk;
pub mod worker;

use fdt::{FdtError, FdtInfo, FixedStr, FramebufferRegion, FwCfgInfo, MemoryRegion};
use memory::QemuMemorySource;
use psci::{Conduit, Psci};
use timer::GenericTimer;
use topology::QemuCpuTopology;
use uart::Pl011Uart;
use worker::WorkerPool;

pub const MAX_EXCLUSIONS: usize = 48;
pub const MAX_FREE_REGIONS: usize = 32;

#[derive(Clone, Copy, Debug)]
pub enum InitError {
    Fdt(FdtError),
    Mmu(mmu::MmuError),
    NoGic,
    NoMemory,
    MemoryMapOverflow,
}

impl fmt::Display for InitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Fdt(e) => write!(f, "FDT: {e}"),
            Self::Mmu(e) => write!(f, "MMU: {e:?}"),
            Self::NoGic => f.write_str("no GICv3 node in DTB"),
            Self::NoMemory => f.write_str("no usable free RAM"),
            Self::MemoryMapOverflow => f.write_str("too many memory exclusions"),
        }
    }
}

/// Platform handle passed to `bmllm_main`.
pub struct KernelPlatform {
    pub clock: GenericTimer,
    pub console: Pl011Uart,
    pub workers: WorkerPool,
    pub info: PlatformInfo,
    pub framebuffer: Option<FramebufferRegion>,
    /// Optional validated temperature source (QEMU virt: None -> N/A).
    pub thermal: Option<&'static dyn ThermalSensor>,
    /// Optional CPU frequency observer (QEMU virt: None -> N/A).
    pub frequency: Option<&'static dyn CpuFrequency>,
    /// CPU topology discovered from the DTB (MPIDR list + per-core MIDR).
    pub topology: QemuCpuTopology,
    /// Kernel/firmware/framebuffer/heap memory breakdown source.
    pub memory: QemuMemorySource,
    bootargs: Option<FixedStr<{ fdt::MAX_BOOTARGS }>>,
    fw_cfg: Option<FwCfgInfo>,
    dtb_base: u64,
    dtb_size: u32,
    psci: Psci,
}

impl fmt::Debug for KernelPlatform {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KernelPlatform")
            .field("clock", &self.clock)
            .field("info", &self.info)
            .field("framebuffer", &self.framebuffer)
            .finish_non_exhaustive()
    }
}

impl KernelPlatform {
    /// Optional compiled-in GGUF blob (`embed-model` feature).
    /// One byte of console input (PL011 RX), non-blocking.
    pub fn read_byte(&self) -> Option<u8> {
        uart::read_byte()
    }

    pub fn model_store(&self) -> Option<&'static dyn ModelStore> {
        model_store::model_store()
    }

    /// Validated thermal sensor, if the board provides one (QEMU: N/A).
    pub fn thermal_sensor(&self) -> Option<&dyn ThermalSensor> {
        self.thermal
    }

    /// Read-only CPU frequency observer, if the board provides one (QEMU: N/A).
    pub fn cpu_frequency(&self) -> Option<&dyn CpuFrequency> {
        self.frequency
    }

    /// CPU topology source (DTB CPUs + decoded MIDR part names).
    pub fn cpu_topology(&self) -> &dyn CpuTopology {
        &self.topology
    }

    /// Platform memory breakdown source (kernel image/stacks/page tables,
    /// FDT reserved memory, framebuffer, live heap free/total).
    pub fn memory_source(&self) -> &dyn telemetry::MemorySource {
        &self.memory
    }

    /// Snapshot of the platform-measured memory fields (engine fields such
    /// as weights/KV/scratch are filled by the caller).
    pub fn memory_breakdown(&self) -> telemetry::MemoryBreakdown {
        let mut out = telemetry::MemoryBreakdown::default();
        telemetry::MemorySource::fill_memory(&self.memory, &mut out);
        out
    }

    /// `/chosen/bootargs` from the device tree (e.g. `bmllm.mode=infer`).
    pub fn bootargs(&self) -> Option<&str> {
        self.bootargs.as_ref().map(|s| s.as_str())
    }

    /// `qemu,fw-cfg-mmio` window discovered from the device tree.
    pub fn fw_cfg(&self) -> Option<FwCfgInfo> {
        self.fw_cfg
    }

    /// Raw DTB bytes (reserved for the kernel lifetime; used by the virtio-mmio
    /// scanner in `input-drivers`).
    pub fn dtb_slice(&self) -> &'static [u8] {
        // SAFETY: the DTB blob at `dtb_base..dtb_base+dtb_size` was validated by
        // the FDT parser, excluded from the heap and is never remapped.
        unsafe { core::slice::from_raw_parts(self.dtb_base as *const u8, self.dtb_size as usize) }
    }

    /// Powers the machine off with PSCI SYSTEM_OFF; halts if it returns.
    pub fn power_off(&self) -> ! {
        let _ = self.psci.system_off();
        loop {
            // SAFETY: WFI is safe to execute with interrupts masked and simply
            // parks the core if PSCI SYSTEM_OFF is unavailable.
            unsafe { core::arch::asm!("wfi", options(nomem, nostack)) };
        }
    }
}

fn exclusion_from_region(region: MemoryRegion) -> MemoryRegion {
    region
}

/// Adds a range that must not become heap.
pub fn add_exclusion(
    exclusions: &mut [MemoryRegion; MAX_EXCLUSIONS],
    count: &mut usize,
    region: MemoryRegion,
) -> Result<(), InitError> {
    if region.size == 0 {
        return Ok(());
    }
    if *count >= MAX_EXCLUSIONS {
        return Err(InitError::MemoryMapOverflow);
    }
    exclusions[*count] = exclusion_from_region(region);
    *count += 1;
    Ok(())
}

/// Sorts exclusions by address, as [`build_free_regions`] needs them.
pub fn sort_exclusions(exclusions: &mut [MemoryRegion]) {
    for i in 1..exclusions.len() {
        let mut j = i;
        while j > 0 && exclusions[j].base < exclusions[j - 1].base {
            exclusions.swap(j, j - 1);
            j -= 1;
        }
    }
}

/// What is left of `memory` without the sorted `exclusions`.
pub fn build_free_regions(
    memory: &[MemoryRegion],
    exclusions: &[MemoryRegion],
) -> Result<([MemoryRegion; MAX_FREE_REGIONS], usize), InitError> {
    let mut free = [MemoryRegion::default(); MAX_FREE_REGIONS];
    let mut free_count = 0usize;
    for region in memory {
        let Some(region_end) = region.base.checked_add(region.size) else {
            continue;
        };
        if region_end <= region.base {
            continue;
        }
        let mut cursor = region.base;
        for ex in exclusions {
            let Some(ex_end) = ex.base.checked_add(ex.size) else {
                continue;
            };
            if ex_end <= cursor || ex.base >= region_end {
                continue;
            }
            if ex.base > cursor {
                let gap_end = ex.base.min(region_end);
                if gap_end > cursor {
                    if free_count >= MAX_FREE_REGIONS {
                        return Err(InitError::MemoryMapOverflow);
                    }
                    free[free_count] = MemoryRegion {
                        base: cursor,
                        size: gap_end - cursor,
                    };
                    free_count += 1;
                }
            }
            cursor = cursor.max(ex_end.min(region_end));
            if cursor >= region_end {
                break;
            }
        }
        if cursor < region_end {
            if free_count >= MAX_FREE_REGIONS {
                return Err(InitError::MemoryMapOverflow);
            }
            free[free_count] = MemoryRegion {
                base: cursor,
                size: region_end - cursor,
            };
            free_count += 1;
        }
    }
    Ok((free, free_count))
}

fn print_hardware_summary(fdt: &FdtInfo, features: CpuFeatures, pfr0: u64, isar0: u64, isar1: u64) {
    uart::print(format_args!(
        "BMLLM: hw dtb=0x{:x} size={}\n",
        fdt.dtb_base, fdt.dtb_size
    ));
    for i in 0..fdt.memory_count {
        let r = fdt.memory[i];
        uart::print(format_args!(
            "BMLLM: hw memory[{}] base=0x{:x} size=0x{:x}\n",
            i, r.base, r.size
        ));
    }
    for i in 0..fdt.memreserve_count {
        let r = fdt.memreserve[i];
        uart::print(format_args!(
            "BMLLM: hw memreserve[{}] base=0x{:x} size=0x{:x}\n",
            i, r.base, r.size
        ));
    }
    for i in 0..fdt.reserved_count {
        let r = fdt.reserved[i];
        uart::print(format_args!(
            "BMLLM: hw reserved[{}] base=0x{:x} size=0x{:x}\n",
            i, r.base, r.size
        ));
    }
    uart::print(format_args!("BMLLM: hw cpus={}", fdt.cpu_count));
    for i in 0..fdt.cpu_count {
        uart::print(format_args!(" 0x{:x}", fdt.cpu_mpidr[i]));
    }
    uart::print(format_args!(
        " psci={:?} enable_method={}\n",
        fdt.psci_method, fdt.psci_enable
    ));
    match fdt.gic {
        Some(g) => uart::print(format_args!(
            "BMLLM: hw gicv3 dist=0x{:x}+0x{:x} redist=0x{:x}+0x{:x}\n",
            g.dist_base, g.dist_size, g.redist_base, g.redist_size
        )),
        None => uart::print(format_args!("BMLLM: hw gicv3 none\n")),
    }
    uart::print(format_args!(
        "BMLLM: hw timer intid={} freq={}Hz\n",
        fdt.timer_intid,
        timer::read_frequency()
    ));
    match fdt.uart {
        Some(u) => uart::print(format_args!(
            "BMLLM: hw uart pl011 base=0x{:x} size=0x{:x}\n",
            u.base, u.size
        )),
        None => uart::print(format_args!("BMLLM: hw uart pl011 none\n")),
    }
    match fdt.stdout_path {
        Some(p) => uart::print(format_args!("BMLLM: hw stdout-path={}\n", p.as_str())),
        None => uart::print(format_args!("BMLLM: hw stdout-path=<none>\n")),
    }
    if let Some(p) = fdt.serial_alias {
        uart::print(format_args!("BMLLM: hw serial0={}\n", p.as_str()));
    }
    if let Some(fw) = fdt.fw_cfg {
        uart::print(format_args!(
            "BMLLM: hw fw_cfg base=0x{:x} size=0x{:x}\n",
            fw.base, fw.size
        ));
    }
    if let Some(bootargs) = fdt.bootargs {
        uart::print(format_args!("BMLLM: hw bootargs={}\n", bootargs.as_str()));
    }
    match fdt.framebuffer {
        Some(fb) => uart::print(format_args!(
            "BMLLM: hw framebuffer base=0x{:x} size=0x{:x} {}x{} stride={} fmt={:?}\n",
            fb.base, fb.size, fb.info.width, fb.info.height, fb.info.stride_bytes, fb.info.format
        )),
        None => uart::print(format_args!("BMLLM: hw framebuffer none\n")),
    }
    uart::print(format_args!(
        "BMLLM: hw cpu_features neon={} fp16={} dotprod={} i8mm={} sve={}\n",
        features.neon, features.fp16, features.dotprod, features.i8mm, features.sve
    ));
    uart::print(format_args!(
        "BMLLM: hw id_aa64pfr0=0x{:016x} id_aa64isar0=0x{:016x} id_aa64isar1=0x{:016x}\n",
        pfr0, isar0, isar1
    ));
}

/// Full board bring-up. `dtb` is the physical address passed in x0,
/// `kernel_start..kernel_end` is the loaded kernel image (including BSS and
/// stacks) and `secondary_entry` is the physical entry point for PSCI CPU_ON.
pub fn boot(
    dtb: usize,
    kernel_start: usize,
    kernel_end: usize,
    secondary_entry: usize,
) -> Result<KernelPlatform, InitError> {
    // SAFETY: QEMU's arm64 boot protocol passes the DTB physical address in
    // x0; it is backed by the identity-mapped DRAM image populated before
    // `boot` runs, and `boot` is the single boot-time parser.
    let fdt = unsafe { fdt::parse(dtb) }.map_err(InitError::Fdt)?;
    if let Some(u) = fdt.uart {
        uart::set_base(u.base as usize);
    }
    uart::enable();

    let fb_range = fdt.framebuffer.map(|fb| mmu::FramebufferRange {
        base: fb.base,
        size: fb.size,
    });
    mmu::init(&fdt.memory[..fdt.memory_count], fb_range).map_err(InitError::Mmu)?;

    let (features, pfr0, isar0, isar1) = cpu::detect_features();
    worker::record_core_midr(0, cpu::read_midr());
    uart::print(format_args!(
        "BMLLM: image base=0x{:x} end=0x{:x} boot_el={}\n",
        kernel_start,
        kernel_end,
        cpu::current_el()
    ));
    print_hardware_summary(&fdt, features, pfr0, isar0, isar1);

    // Build the heap free list from DTB memory minus kernel, DTB, memreserve,
    // reserved-memory and framebuffer regions.
    let mut exclusions = [MemoryRegion::default(); MAX_EXCLUSIONS];
    let mut excl_count = 0usize;
    if kernel_end > kernel_start {
        add_exclusion(
            &mut exclusions,
            &mut excl_count,
            MemoryRegion {
                base: kernel_start as u64,
                size: (kernel_end - kernel_start) as u64,
            },
        )?;
    }
    add_exclusion(
        &mut exclusions,
        &mut excl_count,
        MemoryRegion {
            base: fdt.dtb_base,
            size: u64::from(fdt.dtb_size),
        },
    )?;
    for i in 0..fdt.memreserve_count {
        add_exclusion(&mut exclusions, &mut excl_count, fdt.memreserve[i])?;
    }
    for i in 0..fdt.reserved_count {
        add_exclusion(&mut exclusions, &mut excl_count, fdt.reserved[i])?;
    }
    if let Some(fb) = fdt.framebuffer {
        add_exclusion(
            &mut exclusions,
            &mut excl_count,
            MemoryRegion {
                base: fb.base,
                size: fb.size,
            },
        )?;
    }
    // Memory the identity map does not reach must not be handed out.
    add_exclusion(
        &mut exclusions,
        &mut excl_count,
        MemoryRegion {
            base: mmu::MAPPED_END,
            size: 1 << 40,
        },
    )?;
    sort_exclusions(&mut exclusions[..excl_count]);
    let (free_regions, free_count) =
        build_free_regions(&fdt.memory[..fdt.memory_count], &exclusions[..excl_count])?;
    let heap_stats = {
        if !heap::init(&free_regions[..free_count]) {
            return Err(InitError::NoMemory);
        }
        heap::stats()
    };
    uart::print(format_args!(
        "BMLLM: heap free=0x{:x} total=0x{:x} blocks={}\n",
        heap_stats.free_bytes, heap_stats.total_bytes, heap_stats.blocks
    ));

    let gic_info = fdt.gic.ok_or(InitError::NoGic)?;
    gic::init(gic_info);
    let timer = timer::init(fdt.timer_intid, 100);
    // SAFETY: DAIFClr clears the IRQ mask; VBAR_EL1 and the GIC/timer
    // are already initialised, so taking an IRQ is now safe.
    unsafe {
        core::arch::asm!("msr daifclr, #2", options(nostack));
        core::arch::asm!("isb", options(nostack));
    }

    let conduit = match fdt.psci_method {
        fdt::PsciMethod::Hvc => Conduit::Hvc,
        fdt::PsciMethod::Smc => Conduit::Smc,
    };
    let psci = Psci::new(
        conduit,
        fdt.psci_cpu_on,
        fdt.psci_cpu_off,
        fdt.psci_migrate,
        fdt.psci_system_off,
    );
    let online = worker::bring_up(&psci, &fdt.cpu_mpidr[..fdt.cpu_count], secondary_entry);
    uart::print(format_args!(
        "BMLLM: smp online={}/{}\n",
        online, fdt.cpu_count
    ));

    let info = PlatformInfo {
        device: "qemu-virt",
        boot_env: BootEnvironment::QemuVirt,
        cpu_features: features,
        cpu_count: online,
        ram_total_bytes: Some(fdt.ram_total_bytes()),
    };
    let topology = QemuCpuTopology::new(&fdt.cpu_mpidr[..fdt.cpu_count]);
    let mut reserved_bytes = 0u64;
    for r in fdt.memreserve[..fdt.memreserve_count].iter() {
        reserved_bytes = reserved_bytes.saturating_add(r.size);
    }
    for r in fdt.reserved[..fdt.reserved_count].iter() {
        reserved_bytes = reserved_bytes.saturating_add(r.size);
    }
    let memory = QemuMemorySource {
        kernel_runtime_bytes: (kernel_end.saturating_sub(kernel_start)) as u64,
        firmware_reserved_bytes: Some(reserved_bytes),
        framebuffer_bytes: fdt.framebuffer.map(|fb| fb.size),
    };

    Ok(KernelPlatform {
        clock: timer,
        console: Pl011Uart::new(),
        workers: WorkerPool::new(),
        info,
        framebuffer: fdt.framebuffer,
        thermal: None,
        frequency: None,
        topology,
        memory,
        bootargs: fdt.bootargs,
        fw_cfg: fdt.fw_cfg,
        dtb_base: fdt.dtb_base,
        dtb_size: fdt.dtb_size,
        psci,
    })
}

/// Single IRQ dispatch called by the kernel's IRQ stub.
pub fn on_irq() {
    let intid = gic::acknowledge();
    if intid >= 1020 {
        return;
    }
    if intid == timer::intid() {
        timer::on_interrupt();
    }
    gic::end_interrupt(intid);
}
