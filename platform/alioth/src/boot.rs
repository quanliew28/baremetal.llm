//! Alioth stage-2 board bring-up (opt-in, default OFF).
//!
//! Called only when stage 1 saw `bmllm.stage=2` in `/chosen/bootargs` or the
//! kernel was built with the `alioth-stage2`/`alioth-smp` feature. It parses
//! the DTB, installs the alioth identity MMU map (Normal-WB DRAM, Device-nGnRE
//! MMIO default, Normal-NC framebuffer pages), builds the heap from DTB
//! `/memory` minus kernel/DTB/memreserve/reserved-memory/framebuffer/ramoops,
//! initialises GICv3 at the DTB addresses and the architected timer, and
//! optionally brings up secondaries via PSCI CPU_ON over SMC only when the
//! `smp` compile-time feature is enabled (default OFF).
//!
//! Nothing in this path has run on physical alioth hardware.

use platform_api::{BootEnvironment, PlatformInfo};
use platform_qemu_virt::fdt::{FramebufferRegion, MemoryRegion, PsciMethod};
use platform_qemu_virt::psci::Conduit;

use crate::board::{framebuffer_info, CONT_SPLASH_BASE, CONT_SPLASH_SIZE, TIMER_FREQ_HZ};
use crate::platform::KernelPlatform;
use crate::{cpu, fdt, gic, heap, mmu, psci, screen, timer, uart, worker};
use crate::{AliothCpuTopology, InitError, RAMOOPS_BASE, RAMOOPS_SIZE};

const MAX_EXCLUSIONS: usize = 64;
const MAX_FREE_REGIONS: usize = 64;

fn add_exclusion(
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
    exclusions[*count] = region;
    *count += 1;
    Ok(())
}

fn sort_exclusions(exclusions: &mut [MemoryRegion]) {
    for i in 1..exclusions.len() {
        let mut j = i;
        while j > 0 && exclusions[j].base < exclusions[j - 1].base {
            exclusions.swap(j, j - 1);
            j -= 1;
        }
    }
}

fn align_up_u64(value: u64, align: u64) -> Option<u64> {
    let mask = align.checked_sub(1)?;
    value.checked_add(mask).map(|v| v & !mask)
}

/// Reserve a Normal-NC DMA pool (USB, GPU) from the first free heap region that
/// can hold it with the required alignment. It is added as a heap exclusion
/// before `heap::init`, so it can never overlap kernel/DTB/reserved-memory/
/// framebuffer/ramoops memory.
fn carve_dma_pool(free: &[MemoryRegion], size: u64, align: u64) -> Option<MemoryRegion> {
    for region in free {
        let Some(end) = region.base.checked_add(region.size) else {
            continue;
        };
        let Some(base) = align_up_u64(region.base, align) else {
            continue;
        };
        let Some(pool_end) = base.checked_add(size) else {
            continue;
        };
        if pool_end <= end {
            return Some(MemoryRegion { base, size });
        }
    }
    None
}

fn build_free_regions(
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

fn log_region(prefix: &str, region: MemoryRegion) {
    uart::print(format_args!(
        "BMLLM: alioth {} base=0x{:x} size=0x{:x}\n",
        prefix, region.base, region.size
    ));
}

const USB_ENUM_WAIT_SECONDS: u64 = 10;

/// Bounded wait for host enumeration. Polls the controller and returns as
/// soon as SET_CONFIGURATION(1) has been seen, on a runtime fault, or after
/// 10 seconds; the driver remains active afterwards so a late host can still
/// enumerate and inference is never blocked indefinitely.
fn wait_for_usb_enumeration() {
    if crate::usb::no_dma_test() {
        // Events are disabled: just watch the link for 10 s.
        for second in 1..=USB_ENUM_WAIT_SECONDS {
            let (pending, dsts) = crate::usb::peek().unwrap_or((0, 0));
            crate::usb::step(format_args!(
                "N{} nodma alive DSTS=0x{:08x} GEVNTCOUNT={}",
                second, dsts, pending
            ));
        }
        uart::print(format_args!(
            "BMLLM: usb-acm: nodma test survived {}s with RUN_STOP set\n",
            USB_ENUM_WAIT_SECONDS
        ));
        return;
    }
    let timeout_ticks = TIMER_FREQ_HZ.saturating_mul(USB_ENUM_WAIT_SECONDS);
    let start = timer::counter_value();
    let mut last_seen = 0u32;
    let mut traced = 0u32;
    loop {
        if let Some((pending, dsts)) = crate::usb::peek() {
            if pending != last_seen && traced < 8 {
                traced += 1;
                crate::usb::step(format_args!(
                    "E{} events pending={} bytes DSTS=0x{:08x} (handling next)",
                    traced, pending, dsts
                ));
            }
            last_seen = pending;
        }
        crate::usb::poll();
        if crate::usb::is_configured() {
            let (events, errors, dropped, overflow, last) =
                crate::usb::stats().unwrap_or((0, 0, 0, 0, 0));
            uart::print(format_args!(
                "BMLLM: usb-acm: enumerated (configured=1) events={} event_errors={} tx_dropped={} rx_overflow={} last_event=0x{:08x}\n",
                events, errors, dropped, overflow, last
            ));
            return;
        }
        if let Some(err) = crate::usb::fault() {
            uart::print(format_args!(
                "BMLLM: usb-acm: runtime fault: {} (continuing; driver stays active for late enumeration)\n",
                err
            ));
            return;
        }
        if timer::counter_value().wrapping_sub(start) >= timeout_ticks {
            let (events, errors, _, _, last) = crate::usb::stats().unwrap_or((0, 0, 0, 0, 0));
            uart::print(format_args!(
                "BMLLM: usb-acm: enumeration not observed within {}s (events={} event_errors={} last_event=0x{:08x}); continuing, still polling for a late host\n",
                USB_ENUM_WAIT_SECONDS, events, errors, last
            ));
            return;
        }
        core::hint::spin_loop();
    }
}

/// Stage-2 alioth bring-up. `dtb` is the physical DTB address from `x0`,
/// `kernel_start..kernel_end` bounds the loaded image (including BSS/stacks),
/// `secondary_entry` is the PSCI CPU_ON entry used only with `feature = "smp"`.
pub fn boot(
    dtb: usize,
    kernel_start: usize,
    kernel_end: usize,
    secondary_entry: usize,
) -> Result<KernelPlatform, InitError> {
    // SAFETY: the bootloader passes the DTB physical address in x0; it lies
    // in the DRAM region that stage 2 identity-maps before reserving it, and
    // this is the single boot-time parse of that blob.
    let fdt = unsafe { fdt::parse(dtb) }.map_err(InitError::Fdt)?;
    if fdt.memory_count == 0 {
        return Err(InitError::NoMemory);
    }
    crate::stage1::status_fmt(
        1,
        0x00FFFF,
        format_args!(
            "S2 [1] DTB parsed: memory={} reserved={} -> MMU init",
            fdt.memory_count, fdt.reserved_count
        ),
    );

    // Heap = DTB /memory minus kernel, DTB, memreserve, every reserved-memory
    // node (parsed from the DTB, including cont_splash), the framebuffer,
    // ramoops, and the opt-in USB Normal-NC DMA pool. Compute this before
    // enabling the MMU so the DMA pool range is known when building the map.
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
    add_exclusion(
        &mut exclusions,
        &mut excl_count,
        MemoryRegion {
            base: CONT_SPLASH_BASE,
            size: CONT_SPLASH_SIZE,
        },
    )?;
    add_exclusion(
        &mut exclusions,
        &mut excl_count,
        MemoryRegion {
            base: RAMOOPS_BASE,
            size: RAMOOPS_SIZE as u64,
        },
    )?;
    // `bmllm.ufs=gpt|dump-*`: keep ABL's UFS request-list pages out of the
    // heap (the controller still points at them). Read-only MMIO, MMU off.
    let ufs_args = fdt.bootargs.as_ref().map(|a| a.as_str());
    crate::ufs_gpt::set_request_bytes(ufs_args);
    // A `bmllm.model=` disk model on alioth comes from the UFS DSU image.
    // `bmllm.models=dsu` opts the TUI model catalogue into the same disk.
    let dsu_model = ufs_args.is_some_and(|a| {
        a.split_whitespace()
            .any(|t| t.starts_with("bmllm.model=") || t == "bmllm.models=dsu")
    });
    if crate::ufs_gpt::requested(ufs_args)
        || crate::ufs_dump::requested(ufs_args).is_some()
        || dsu_model
    {
        for region in crate::ufs_gpt::exclusions().into_iter().flatten() {
            add_exclusion(&mut exclusions, &mut excl_count, region)?;
        }
        crate::ufs_gpt::mark_reserved();
    }
    sort_exclusions(&mut exclusions[..excl_count]);
    let (free_before, free_before_count) =
        build_free_regions(&fdt.memory[..fdt.memory_count], &exclusions[..excl_count])?;
    let dma_pool = carve_dma_pool(
        &free_before[..free_before_count],
        crate::usb::dma_pool_size(ufs_args),
        crate::usb::DMA_POOL_ALIGN,
    );
    if let Some(pool) = dma_pool {
        add_exclusion(&mut exclusions, &mut excl_count, pool)?;
        sort_exclusions(&mut exclusions[..excl_count]);
    }
    // Only for `bmllm.gpu=start|infer` in a build that can do it.
    let gpu_pool = if let Some(size) = crate::gpu::wants_memory(ufs_args) {
        let (free, count) =
            build_free_regions(&fdt.memory[..fdt.memory_count], &exclusions[..excl_count])?;
        carve_dma_pool(&free[..count], size, crate::gpu::memory::REGION_ALIGN)
    } else {
        None
    };
    if let Some(pool) = gpu_pool {
        add_exclusion(&mut exclusions, &mut excl_count, pool)?;
        sort_exclusions(&mut exclusions[..excl_count]);
    }
    let (free_regions, free_count) =
        build_free_regions(&fdt.memory[..fdt.memory_count], &exclusions[..excl_count])?;

    // Map the kernel image and DTB Normal-WB even if they sit outside the
    // DTB `/memory` nodes (ABL loads the Image at 0x10008000 on alioth).
    let mut extra = [MemoryRegion::default(); 2];
    let mut extra_count = 0usize;
    if kernel_end > kernel_start {
        extra[extra_count] = MemoryRegion {
            base: kernel_start as u64,
            size: (kernel_end - kernel_start) as u64,
        };
        extra_count += 1;
    }
    if fdt.dtb_size > 0 {
        extra[extra_count] = MemoryRegion {
            base: fdt.dtb_base,
            size: u64::from(fdt.dtb_size),
        };
        extra_count += 1;
    }

    let as_range = |pool: MemoryRegion| mmu::FramebufferRange {
        base: pool.base,
        size: pool.size,
    };
    let dma_nc = dma_pool.map(as_range);
    mmu::init(
        &fdt.memory[..fdt.memory_count],
        &extra[..extra_count],
        mmu::FramebufferRange {
            base: CONT_SPLASH_BASE,
            size: CONT_SPLASH_SIZE,
        },
        dma_nc,
        gpu_pool.map(as_range),
        Some(mmu::FramebufferRange {
            base: crate::usb::DWC3_BASE,
            size: crate::usb::DWC3_MMIO_SIZE,
        }),
    )
    .map_err(|_| InitError::Mmu)?;
    crate::stage1::status(2, "S2 [2] MMU on -> screen console", 0x00FFFF);
    if fdt.bootargs.as_ref().is_some_and(|a| {
        a.as_str()
            .split_whitespace()
            .any(|t| t == "bmllm.ramoops=1")
    }) {
        // SAFETY: the ramoops console zone is reserved (excluded from the
        // heap) and identity-mapped Normal-WB by `mmu::init` above; the
        // console sink becomes its only writer.
        let log = unsafe {
            crate::ramoops::RamoopsLog::new(
                RAMOOPS_BASE as usize,
                crate::ramoops::RAMOOPS_CONSOLE_SIZE,
            )
        };
        if let Some(mut log) = log {
            log.open_fresh();
            uart::enable_ramoops(log);
        }
    }

    let fb_info = framebuffer_info();
    // SAFETY: CONT_SPLASH_BASE..+CONT_SPLASH_SIZE is the continuous-splash
    // framebuffer that `mmu::init` mapped Normal-NC above, it is excluded
    // from the heap, and this console becomes its sole writer for stage 2.
    unsafe { screen::init(CONT_SPLASH_BASE, fb_info) };

    let bootargs = fdt.bootargs.as_ref().map(|args| args.as_str());
    let mut ufs_snapshot = None;
    if sm8250::ufs_probe::requested(bootargs) {
        uart::print(format_args!(
            "BMLLM: ufs-probe: about to read UFSHCI at 0x{:08x}\n",
            sm8250::ufs_probe::ALIOTH_UFSHCI_BASE
        ));
        // SAFETY: The alioth UFSHCI window is in the low Device-nGnRE identity
        // map enabled above. The owner opts in via bmllm.ufs=probe for this boot.
        let regs = unsafe { sm8250::ufs_probe::snapshot() };
        uart::print(format_args!(
            "BMLLM: ufs-probe: CAP=0x{:08x} VER=0x{:08x} HCS=0x{:08x} HCE=0x{:08x}\n",
            regs.cap, regs.ver, regs.hcs, regs.hce
        ));
        ufs_snapshot = Some(regs);
    }

    // Opt-in USB CDC-ACM console (`bmllm.usb=acm`, default OFF). Bring the
    // DWC3 core up right after the screen console is live; its handoff
    // register dump goes to the screen, then all subsequent uart::print
    // output (below) is mirrored into the non-blocking ACM TX ring.
    let usb_requested = crate::usb::requested(bootargs);
    if usb_requested {
        crate::usb::configure_test_mode(bootargs);
        if bootargs.is_some_and(|a| a.split_whitespace().any(|t| t == "bmllm.smmu=dump")) {
            crate::usb::smmu_dump();
        }
        if bootargs.is_some_and(|a| a.split_whitespace().any(|t| t == "bmllm.smmu=usb-bypass")) {
            crate::usb::smmu_usb_bypass();
        }
        // Printed before the first DWC3 register access: if ABL left the
        // controller unclocked, that access can hang the bus, and this line
        // is then the last thing on screen.
        uart::print(format_args!(
            "BMLLM: usb-acm: probing DWC3 at 0x{:x} (first MMIO access)...\n",
            crate::usb::DWC3_BASE
        ));
        match dma_pool {
            Some(pool) => match crate::usb::init(
                pool.base,
                pool.size,
                crate::usb::net_requested(bootargs),
                crate::usb::msc_mode(bootargs),
            ) {
                Ok(()) => uart::print(format_args!(
                    "BMLLM: usb-acm: INIT OK (DWC3 device mode; reusing ABL clock/PHY state; test VID:PID 1209:0001)\n"
                )),
                Err(err) => uart::print(format_args!(
                    "BMLLM: usb-acm: INIT FAILED: {} (continuing without USB)\n",
                    err
                )),
            },
            None => uart::print(format_args!(
                "BMLLM: usb-acm: INIT FAILED: no DMA pool reserved (continuing without USB)\n"
            )),
        }
    }

    uart::print(format_args!(
        "\nBMLLM: alioth stage2 boot_el={} image=0x{:x}..0x{:x} dtb=0x{:x} size={}\n",
        cpu::current_el(),
        kernel_start,
        kernel_end,
        fdt.dtb_base,
        fdt.dtb_size
    ));
    // The probe ran before the USB console existed; repeat its result so
    // the serial log captures it (the values are not read again).
    if let Some(regs) = ufs_snapshot {
        uart::print(format_args!(
            "BMLLM: ufs-probe (earlier, repeated): CAP=0x{:08x} VER=0x{:08x} HCS=0x{:08x} HCE=0x{:08x}\n",
            regs.cap, regs.ver, regs.hcs, regs.hce
        ));
    }
    let model = fdt.model.unwrap_or_else(fdt::FixedStr::empty);
    let compatible = fdt.compatible.unwrap_or_else(fdt::FixedStr::empty);
    uart::print(format_args!(
        "BMLLM: alioth stage2 model=\"{}\" compatible=\"{}\" ramoops=0x{:x}+0x{:x}\n",
        model.as_str(),
        compatible.as_str(),
        RAMOOPS_BASE,
        RAMOOPS_SIZE
    ));
    for i in 0..fdt.memory_count {
        log_region("memory", fdt.memory[i]);
    }
    for i in 0..fdt.memreserve_count {
        log_region("memreserve", fdt.memreserve[i]);
    }
    uart::print(format_args!(
        "BMLLM: alioth stage2 reserved-memory nodes={} (all excluded from heap)\n",
        fdt.reserved_count
    ));

    let (features, pfr0, isar0, isar1) = cpu::detect_features();
    worker::record_core_midr(0, cpu::read_midr());
    uart::print(format_args!(
        "BMLLM: alioth cpu neon={} fp16={} dotprod={} i8mm={} sve={} pfr0=0x{:016x} isar0=0x{:016x} isar1=0x{:016x}\n",
        features.neon,
        features.fp16,
        features.dotprod,
        features.i8mm,
        features.sve,
        pfr0,
        isar0,
        isar1
    ));

    if let Some(pool) = dma_pool {
        log_region("dma-pool", pool);
    } else {
        uart::print(format_args!(
            "BMLLM: alioth stage2 WARNING: no 0x{:x}-byte DMA pool available (USB disabled)\n",
            crate::usb::dma_pool_size(ufs_args)
        ));
    }
    for region in &free_regions[..free_count] {
        log_region("heap-extent", *region);
    }
    if !heap::init(&free_regions[..free_count]) {
        return Err(InitError::NoMemory);
    }
    let heap_stats = heap::stats();
    uart::print(format_args!(
        "BMLLM: alioth heap free=0x{:x} total=0x{:x} blocks={} exclusions={}\n",
        heap_stats.free_bytes, heap_stats.total_bytes, heap_stats.blocks, excl_count
    ));

    let gic_info = fdt.gic.ok_or(InitError::NoGic)?;
    uart::print(format_args!(
        "BMLLM: alioth gicv3 dist=0x{:x}+0x{:x} redist=0x{:x}+0x{:x}\n",
        gic_info.dist_base, gic_info.dist_size, gic_info.redist_base, gic_info.redist_size
    ));
    gic::init(gic_info);
    let timer = timer::init(fdt.timer_intid, 100);
    let freq = timer.frequency_hz();
    uart::print(format_args!(
        "BMLLM: alioth timer intid={} cntfrq={}Hz (expected {}Hz on alioth)\n",
        fdt.timer_intid, freq, TIMER_FREQ_HZ
    ));
    if freq != TIMER_FREQ_HZ {
        uart::print(format_args!(
            "BMLLM: alioth timer WARNING CNTFRQ_EL0 != board constant (emulation?) using observed frequency\n"
        ));
    }
    // SAFETY: DAIFClr clears the IRQ mask only after VBAR_EL1 (installed by
    // the boot asm), GICv3 and the architected timer are initialised above.
    unsafe {
        core::arch::asm!("msr daifclr, #2", options(nostack));
        core::arch::asm!("isb", options(nostack));
    }

    let conduit = match fdt.psci_method {
        PsciMethod::Hvc => Conduit::Hvc,
        PsciMethod::Smc => Conduit::Smc,
    };
    let psci = psci::Psci::new(
        conduit,
        fdt.psci_cpu_on,
        fdt.psci_cpu_off,
        fdt.psci_migrate,
        fdt.psci_system_off,
    );
    uart::print(format_args!(
        "BMLLM: alioth psci method={:?} cpus_in_dtb={}\n",
        fdt.psci_method, fdt.cpu_count
    ));
    crate::failsafe::configure(fdt.bootargs.as_ref().map(|a| a.as_str()), psci, freq);

    // Secondaries: opt-in at runtime with `bmllm.smp=on` (or forced by the
    // `smp` feature). Each is started with PSCI CPU_ON and turns its MMU on
    // from core 0's published regime (`worker::BMLLM_SECONDARY_MMU`).
    let smp_on = cfg!(feature = "smp")
        || fdt
            .bootargs
            .as_ref()
            .is_some_and(|a| a.as_str().split_whitespace().any(|t| t == "bmllm.smp=on"));
    let online = if smp_on {
        uart::print(format_args!(
            "BMLLM: alioth smp secondaries ENABLED (PSCI CPU_ON over {:?})\n",
            conduit
        ));
        let mut targets = [(0u64, 0usize); worker::MAX_WORKERS];
        let mut n = 0usize;
        for &mpidr in &fdt.cpu_mpidr[..fdt.cpu_count] {
            if n >= worker::MAX_WORKERS {
                break;
            }
            targets[n] = (mpidr, crate::alioth_core_id(mpidr));
            n += 1;
        }
        worker::bring_up_mapped(&psci, &targets[..n], secondary_entry)
    } else {
        uart::print(format_args!(
            "BMLLM: alioth smp secondaries DISABLED (default; bmllm.smp=on to enable)\n"
        ));
        worker::bring_up(&psci, &[], secondary_entry)
    };
    for core in 0..worker::MAX_WORKERS {
        if let Some(midr) = worker::core_midr(core) {
            // Kryo 585: Silver cores report Qualcomm part 0x805; Gold/Prime
            // report ARM's own Cortex-A77 (implementer 0x41, part 0xd0d).
            let kind = match ((midr >> 24) & 0xff, (midr >> 4) & 0xfff) {
                (0x51, 0x805) => "Kryo 585 Silver (Cortex-A55)",
                (0x41, 0xd0d) => "Kryo 585 Gold/Prime (Cortex-A77)",
                _ => "other",
            };
            uart::print(format_args!(
                "BMLLM: alioth core {} online MIDR=0x{:08x} {}\n",
                core, midr, kind
            ));
        }
    }
    uart::print(format_args!(
        "BMLLM: alioth smp online={}/{} workers={}\n",
        online, fdt.cpu_count, online
    ));
    crate::cpufreq::configure(fdt.bootargs.as_ref().map(|a| a.as_str()));
    // Opt-in DDR/LLCC bandwidth request (`bmllm.memclk=<MHz>`).
    crate::memclk::configure(fdt.bootargs.as_ref().map(|a| a.as_str()));
    // Touch probe/init (`bmllm.touch=probe|on|off`, on by default with
    // `bmllm.mode=tui`); non-fatal: display and USB serial are already up and
    // continue regardless of the outcome.
    crate::touch::configure(fdt.bootargs.as_ref().map(|a| a.as_str()));

    if usb_requested && crate::usb::is_active() {
        wait_for_usb_enumeration();
    }
    // After enumeration so the serial buffer does not drop it.
    if crate::ufs_state::requested(fdt.bootargs.as_ref().map(|a| a.as_str())) {
        crate::ufs_state::dump();
    }
    if crate::ufs_gpt::requested(fdt.bootargs.as_ref().map(|a| a.as_str())) {
        crate::ufs_gpt::run();
    }
    if let Some(name) = crate::ufs_dump::requested(fdt.bootargs.as_ref().map(|a| a.as_str())) {
        crate::ufs_dump::run(name);
    }
    // Opt-in read-only battery telemetry (`bmllm.battery=probe|on`).
    crate::spmi::configure(fdt.bootargs.as_ref().map(|a| a.as_str()));
    crate::spmi::buttons::configure(fdt.bootargs.as_ref().map(|a| a.as_str()));
    // Opt-in GPU without Android (`bmllm.gpu=probe|start`).
    crate::gpu::configure(
        fdt.bootargs.as_ref().map(|a| a.as_str()),
        gpu_pool,
        &fdt.reserved[..fdt.reserved_count],
    );

    let info = PlatformInfo {
        device: platform_api::board::Board::Alioth.device_label(),
        boot_env: BootEnvironment::PhysicalBareMetal,
        cpu_features: features,
        cpu_count: online,
        ram_total_bytes: Some(fdt.ram_total_bytes()),
    };
    let topology = AliothCpuTopology::new(&fdt.cpu_mpidr[..fdt.cpu_count]);
    let mut reserved_bytes = 0u64;
    for r in fdt.memreserve[..fdt.memreserve_count].iter() {
        reserved_bytes = reserved_bytes.saturating_add(r.size);
    }
    for r in fdt.reserved[..fdt.reserved_count].iter() {
        reserved_bytes = reserved_bytes.saturating_add(r.size);
    }
    let memory = crate::memory::QemuMemorySource {
        kernel_runtime_bytes: kernel_end.saturating_sub(kernel_start) as u64,
        firmware_reserved_bytes: Some(reserved_bytes),
        framebuffer_bytes: Some(CONT_SPLASH_SIZE),
    };
    let framebuffer = FramebufferRegion {
        base: CONT_SPLASH_BASE,
        size: CONT_SPLASH_SIZE,
        info: fb_info,
    };

    // CPU temperature (hottest TSENS0 CPU/cluster sensor) for the benchmark
    // thermal gate and the TUI; `None` if TSENS is not enabled.
    // SAFETY: TSENS0 lies in the default Device-nGnRE map (stage-2 MMU is
    // on); single-threaded boot writes BOARD_THERMAL once, then only shared
    // references are handed out.
    let thermal: Option<&'static dyn platform_api::ThermalSensor> = unsafe {
        *core::ptr::addr_of_mut!(BOARD_THERMAL) = crate::AliothCpuThermal::new().ok();
        (*core::ptr::addr_of!(BOARD_THERMAL))
            .as_ref()
            .map(|t| t as &'static dyn platform_api::ThermalSensor)
    };
    match thermal.and_then(|t| t.read_millicelsius()) {
        Some(mc) => crate::uart::print(format_args!(
            "BMLLM: alioth thermal sensor: TSENS0 CPU hottest {} C\n",
            mc / 1000
        )),
        None => crate::uart::print(format_args!("BMLLM: alioth thermal sensor: N/A\n")),
    }

    Ok(KernelPlatform::new(
        timer,
        worker::WorkerPool::new(),
        info,
        Some(framebuffer),
        thermal,
        None,
        topology,
        memory,
        fdt.bootargs,
        fdt.dtb_base,
        fdt.dtb_size,
        psci,
    ))
}

/// TSENS0 CPU sensor exposed as the platform `ThermalSensor`.
static mut BOARD_THERMAL: Option<crate::AliothCpuThermal> = None;
