//! Platform handle shared with the kernel's mode code (`infer`, `tui`,
//! `bench`, self-tests). Mirrors the QEMU-virt `KernelPlatform` surface so the
//! kernel can select boards with a cfg alias instead of hard-coding one.

use core::fmt;

use platform_api::{
    BootEnvironment, CoreInfo, CpuFrequency, CpuTopology, ModelStore, PlatformInfo, ThermalSensor,
};
use platform_qemu_virt::fdt::FramebufferRegion;
use platform_qemu_virt::fdt::{FixedStr, FwCfgInfo, MemoryRegion};
use platform_qemu_virt::memory::QemuMemorySource;
use platform_qemu_virt::psci::Psci;
use platform_qemu_virt::timer::GenericTimer;
use platform_qemu_virt::worker::{core_midr, WorkerPool, MAX_WORKERS};

/// CPU topology discovered from the alioth DTB (8 Kryo cores, MPIDR Aff0).
#[derive(Clone, Copy, Debug)]
pub struct AliothCpuTopology {
    mpidrs: [u64; MAX_WORKERS],
    count: usize,
}

impl AliothCpuTopology {
    #[allow(dead_code)]
    pub(crate) fn new(mpidrs: &[u64]) -> Self {
        let mut stored = [0u64; MAX_WORKERS];
        let count = mpidrs.len().min(MAX_WORKERS);
        stored[..count].copy_from_slice(&mpidrs[..count]);
        Self {
            mpidrs: stored,
            count,
        }
    }
}

impl CpuTopology for AliothCpuTopology {
    fn cores(&self, out: &mut [CoreInfo]) -> usize {
        let written = out.len().min(self.count);
        for (i, slot) in out.iter_mut().enumerate().take(written) {
            let mpidr = self.mpidrs[i];
            let cpu = crate::alioth_core_id(mpidr) as u16;
            let part = core_midr(usize::from(cpu)).and_then(telemetry::topology::decode_midr_part);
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

/// Console sink type for alioth (screen console in stage 2; no UART).
#[derive(Clone, Copy, Debug, Default)]
pub struct AliothConsole;

impl platform_api::Console for AliothConsole {
    fn write_str(&mut self, s: &str) {
        crate::uart::write_str(s);
    }
}

/// Platform handle passed to the kernel's mode functions.
pub struct KernelPlatform {
    pub clock: GenericTimer,
    pub console: AliothConsole,
    pub workers: WorkerPool,
    pub info: PlatformInfo,
    pub framebuffer: Option<FramebufferRegion>,
    pub thermal: Option<&'static dyn ThermalSensor>,
    pub frequency: Option<&'static dyn CpuFrequency>,
    pub topology: AliothCpuTopology,
    pub memory: QemuMemorySource,
    bootargs: Option<FixedStr<{ platform_qemu_virt::fdt::MAX_BOOTARGS }>>,
    dtb_base: u64,
    dtb_size: u32,
    psci: Psci,
}

impl fmt::Debug for KernelPlatform {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KernelPlatform")
            .field("info", &self.info)
            .field("framebuffer", &self.framebuffer)
            .finish_non_exhaustive()
    }
}

impl KernelPlatform {
    pub fn model_store(&self) -> Option<&'static dyn ModelStore> {
        platform_qemu_virt::model_store::model_store()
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
        self.bootargs.as_ref().map(|s| s.as_str())
    }

    pub fn fw_cfg(&self) -> Option<FwCfgInfo> {
        None
    }

    pub fn dtb_slice(&self) -> &'static [u8] {
        // SAFETY: the DTB blob at dtb_base..dtb_base+dtb_size was validated by
        // the FDT parser, excluded from the heap and is never remapped.
        unsafe { core::slice::from_raw_parts(self.dtb_base as *const u8, self.dtb_size as usize) }
    }

    /// Holds the stage-2 screen and, when the USB CDC-ACM console is up,
    /// serves two line commands from the host:
    ///
    /// * `reboot` — PSCI SYSTEM_RESET (normal boot to Android);
    /// * `reboot bootloader` — writes the bootloader reboot reason
    ///   (0x77665500) to the IMEM `restart_reason` cell named by the alioth
    ///   DT (`qcom,msm-imem-restart_reason` @ 0x146bf65c), then resets, so
    ///   ABL can stay in fastboot for the next RAM boot.
    ///
    /// Without USB this is the old behaviour: hold until Power is held.
    /// One byte of console input (USB CDC-ACM), non-blocking. Never
    /// returns for `reboot` lines handled by [`Self::hold`]; callers pass
    /// complete lines through [`Self::serial_command`] first.
    pub fn read_byte(&self) -> Option<u8> {
        crate::usb::read_byte()
    }

    /// Handles the hold-loop serial commands (`reboot`, `reboot bootloader`)
    /// from any input loop. Returns false when `line` is not one of them.
    pub fn serial_command(&self, line: &str) -> bool {
        match line.trim() {
            "reboot" => self.reboot(false),
            "reboot bootloader" => self.reboot(true),
            _ => false,
        }
    }

    pub fn hold(&self) -> ! {
        crate::failsafe::mark_done();
        crate::cpufreq::summary();
        let usb = crate::usb::is_active();
        if usb {
            crate::uart::print(format_args!(
                "BMLLM: holding; serial commands: 'reboot' | 'reboot bootloader'\n"
            ));
        }
        let mut line = [0u8; 32];
        let mut len = 0usize;
        loop {
            if !usb {
                // SAFETY: WFE only waits for an event; harmless to repeat.
                unsafe { core::arch::asm!("wfe", options(nomem, nostack)) };
                continue;
            }
            let Some(byte) = crate::usb::read_byte() else {
                core::hint::spin_loop();
                continue;
            };
            match byte {
                b'\r' | b'\n' => {
                    let cmd = core::str::from_utf8(&line[..len]).unwrap_or("").trim();
                    len = 0;
                    match cmd {
                        "reboot" => self.reboot(false),
                        "reboot bootloader" => self.reboot(true),
                        "" => {}
                        other => crate::uart::print(format_args!(
                            "BMLLM: unknown command {:?}; use 'reboot' | 'reboot bootloader'\n",
                            other
                        )),
                    }
                }
                usb_acm::link::CANCEL_LINE => len = 0,
                b => {
                    if len < line.len() {
                        line[len] = b;
                        len += 1;
                    }
                }
            }
        }
    }

    /// Lets the last line drain to the host before the end.
    fn drain_console(&self) {
        let start = crate::timer::counter_value();
        while crate::timer::counter_value().wrapping_sub(start) < crate::board::TIMER_FREQ_HZ / 5 {
            crate::usb::poll();
        }
    }

    fn reboot(&self, bootloader: bool) -> ! {
        crate::audio::quiesce();
        crate::camera::quiesce();
        crate::wifi::quiesce();
        crate::adsp::quiesce();
        crate::uart::print(format_args!(
            "BMLLM: rebooting{} via PSCI SYSTEM_RESET\n",
            if bootloader { " to bootloader" } else { "" }
        ));
        if bootloader {
            crate::failsafe::restart_into_bootloader();
        }
        self.drain_console();
        let ret = self.psci.system_reset();
        crate::uart::print(format_args!("BMLLM: PSCI SYSTEM_RESET returned {}\n", ret));
        self.hold_without_usb()
    }

    fn hold_without_usb(&self) -> ! {
        loop {
            // SAFETY: WFE only waits for an event.
            unsafe { core::arch::asm!("wfe", options(nomem, nostack)) };
        }
    }

    /// PSCI SYSTEM_OFF, never yet tried on alioth: reached only with
    /// `bmllm.poweroff=on`. If the firmware gives it back, restart instead.
    pub fn power_off(&self) -> ! {
        crate::uart::print(format_args!("BMLLM: PSCI SYSTEM_OFF\n"));
        self.drain_console();
        let ret = self.psci.system_off();
        crate::uart::print(format_args!("BMLLM: PSCI SYSTEM_OFF returned {}\n", ret));
        self.reboot(false)
    }

    #[allow(clippy::too_many_arguments, dead_code)]
    pub(crate) fn new(
        clock: GenericTimer,
        workers: WorkerPool,
        info: PlatformInfo,
        framebuffer: Option<FramebufferRegion>,
        thermal: Option<&'static dyn ThermalSensor>,
        frequency: Option<&'static dyn CpuFrequency>,
        topology: AliothCpuTopology,
        memory: QemuMemorySource,
        bootargs: Option<FixedStr<{ platform_qemu_virt::fdt::MAX_BOOTARGS }>>,
        dtb_base: u64,
        dtb_size: u32,
        psci: Psci,
    ) -> Self {
        Self {
            clock,
            console: AliothConsole,
            workers,
            info,
            framebuffer,
            thermal,
            frequency,
            topology,
            memory,
            bootargs,
            dtb_base,
            dtb_size,
            psci,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn memory_regions_dummy() -> MemoryRegion {
        MemoryRegion::default()
    }

    #[allow(dead_code)]
    pub(crate) fn boot_env() -> BootEnvironment {
        BootEnvironment::PhysicalBareMetal
    }
}

/// Counter bit whose rising edge is an event: 2^16 ticks of 19.2 MHz apart,
/// 3.4 ms. The highest that CNTKCTL_EL1 can choose.
const EVENT_BIT: u64 = 15;

/// CNTKCTL_EL1 with the event stream on (EVNTEN, bit 2) at a rising edge
/// (EVNTDIR, bit 3, clear) of [`EVENT_BIT`] (EVNTI, bits 7:4). The other bits,
/// EL0's access to the counters, stay.
const fn event_stream(cntkctl: u64) -> u64 {
    (cntkctl & !0xFC) | 1 << 2 | EVENT_BIT << 4
}

/// Turns on this core's event stream, without which [`wait_briefly`] may wait
/// for ever. On the core that will wait: the register is each core's own.
pub fn enable_brief_waits() {
    // SAFETY: reads and writes this core's CNTKCTL_EL1, which only chooses the
    // event stream and what EL0 may read; nothing runs at EL0.
    unsafe {
        let old: u64;
        core::arch::asm!("mrs {}, cntkctl_el1", out(reg) old, options(nomem, nostack));
        core::arch::asm!("msr cntkctl_el1, {}", "isb", in(reg) event_stream(old),
            options(nomem, nostack));
    }
}

/// Stops this core until an event, at the latest the next of its event stream
/// (3.4 ms, see [`enable_brief_waits`]). Not WFI: the main program runs on
/// core 7, and the timer interrupt goes to core 0 alone, so nothing would end
/// a WFI there.
pub fn wait_briefly() {
    // The locks of the loop turn leave an event behind, which ends a single WFE
    // at once (seen on the phone: 34 ns a wait). SEVL and the first WFE use it
    // up; the second waits. An event lost that way costs one wait at most.
    // SAFETY: SEVL and WFE only set and wait for this core's event.
    unsafe { core::arch::asm!("sevl", "wfe", "wfe", options(nostack)) };
}

#[cfg(test)]
mod tests {
    use super::event_stream;

    #[test]
    fn the_event_stream_keeps_the_other_bits() {
        assert_eq!(event_stream(0), 0xF4);
        // EL0's bits (0, 1, 8, 9) stay; an old choice of edge and bit goes.
        assert_eq!(event_stream(0x303 | 0x5C), 0x303 | 0xF4);
    }
}
