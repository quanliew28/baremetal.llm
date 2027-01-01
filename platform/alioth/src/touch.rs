//! Touchscreen bring-up for alioth (`bmllm.touch=probe` / `on` / `off`).
//! On by default with `bmllm.mode=tui`, off by default in every other mode.
//!
//! * `bmllm.touch=probe` (default OFF, read-only): reads GCC clock branch/RCG
//!   status, the QUPv3 wrapper version, GENI SE4 status and the TLMM pin
//!   configuration of the touch pins, then prints them. No register is
//!   written and no delay/poll loop is used.
//! * `bmllm.touch=on` (hardware writes, physically verified on the owner's
//!   POCO F3 on 2026-12-16 and 2026-12-22): runs the bounded [`TouchStateMachine`].
//!   It votes the touch rails (PM8150A L10C 3.0 V, L1C 1.8 V) through the
//!   apps RSC with the values the vendor DT requests, votes the QUPv3 SE4 GCC
//!   clocks, configures the touch TLMM pins (GPIO 39 latches the falling
//!   report edge) and pulses the reset GPIO. Every outcome is non-fatal:
//!   display and USB serial keep running.
//!
//! After init the SPI engine and touch pins belong to the 100 Hz timer tick on
//! core 0 ([`on_tick`]), which queues time-stamped events; the UI loop drains
//! them through the `platform_api::InputSource` from [`take_input`].
//!
//! All addresses come from the alioth DT capture and mainline Linux register
//! documentation; see `docs/phase16/touch-support-matrix.md` and
//! `docs/provenance.md`.

use sm8250::gcc::{self, ALIOTH_GCC_BASE};
use sm8250::geni_spi::{self, ALIOTH_QUPV3_0_WRAPPER_BASE, ALIOTH_SE4_BASE};
use sm8250::rpmh;
use sm8250::tlmm::{
    ctl_drive, ctl_function, ctl_output_enabled, ctl_pull_code, intr_detect, intr_enabled,
    io_input_level, io_output_level, Tlmm, TLMM_BASE,
};

use core::sync::atomic::{AtomicBool, Ordering};

use input_drivers::alioth::{AliothTouch, CS_PIN, IRQ_GPIO, RESET_GPIO, SPI_PINS};
use input_drivers::ft3658u::{BusError, ChipInfo, Delay};
use input_drivers::ring::TouchRing;
use input_drivers::sampler::{self, Sampler, TouchPort, TouchStats};
use input_drivers::touch_init::{
    drive, PowerError, TouchHardware, TouchInit, TouchInitConfig, TouchPower, TouchPresence,
    TouchStateMachine,
};
use platform_api::{InputEvent, InputSource, TouchPhase};
use sm8250::geni_spi::Deadline;

/// Upper bound on state-machine transitions (never blocks boot).
const MAX_INIT_STEPS: u32 = 16;

/// Touch bootarg value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TouchMode {
    Off,
    Probe,
    On,
}

/// Parses `bmllm.touch=probe|on|off` from the bootargs. Without it touch is on
/// for the touch interface (`bmllm.mode=tui`) and off in every other mode; an
/// unknown value is Off.
pub fn mode_from_bootargs(bootargs: Option<&str>) -> TouchMode {
    let arg = |name| bootargs.and_then(|a| a.split_whitespace().find_map(|t| t.strip_prefix(name)));
    match arg("bmllm.touch=") {
        Some("probe") => TouchMode::Probe,
        Some("on") => TouchMode::On,
        None if arg("bmllm.mode=") == Some("tui") => TouchMode::On,
        _ => TouchMode::Off,
    }
}

/// Non-fatal touch configuration entry point called from stage-2 boot.
pub fn configure(bootargs: Option<&str>) {
    match mode_from_bootargs(bootargs) {
        TouchMode::Off => {}
        TouchMode::Probe => run_probe(),
        TouchMode::On => run_on(),
    }
}

fn counter_ns() -> u64 {
    // 19.2 MHz architected counter -> ns (1e9 / 19.2e6 = 625 / 12).
    (crate::timer::counter_value() as u128 * 625 / 12) as u64
}

/// Busy delay on the architected counter (bounded by the requested time).
struct TimerDelay;

impl Delay for TimerDelay {
    fn delay_us(&mut self, us: u32) {
        let ticks = crate::board::TIMER_FREQ_HZ * us as u64 / 1_000_000;
        let start = crate::timer::counter_value();
        while crate::timer::counter_value().wrapping_sub(start) < ticks {
            core::hint::spin_loop();
        }
    }
}

/// SE4 serial-engine parent clock: XO (`P_BI_TCXO`), see `reset_and_identify`.
const SE4_PARENT_HZ: u32 = 19_200_000;

/// Set once the touch rails were voted on through RPMh.
static mut RAILS_VOTED: bool = false;

/// Looks up `ldoc10`/`ldoc1` in cmd-db and votes them on through the apps
/// RSC's first ACTIVE TCS.
fn vote_touch_rails() -> Result<(), rpmh::RpmhError> {
    // SAFETY: the apps RSC DRV-2 window is device MMIO in the default
    // Device-nGnRE low mapping; the version register is read-only.
    let id = unsafe { crate::mmio::read32(rpmh::ALIOTH_APPS_RSC_DRV2) };
    let layout = rpmh::RscLayout::for_version(id)?;
    let cmd_db = |off: usize| -> u8 {
        // SAFETY: `off` is bounds-checked by `cmd_db_lookup` against the
        // reserved cmd_db region, which is mapped (low 10 GiB) and read-only
        // here.
        unsafe { ((rpmh::ALIOTH_CMD_DB_BASE + off) as *const u8).read_volatile() }
    };
    let vdd = rpmh::cmd_db_lookup(rpmh::ALIOTH_CMD_DB_SIZE, cmd_db, "ldoc10")?;
    let vio = rpmh::cmd_db_lookup(rpmh::ALIOTH_CMD_DB_SIZE, cmd_db, "ldoc1")?;
    crate::uart::print(format_args!(
        "BMLLM: touch rails rsc_id=0x{:08x} ldoc10=0x{:05x} ldoc1=0x{:05x}\n",
        id, vdd, vio
    ));
    let tcs = rpmh::ALIOTH_APPS_RSC_DRV2 + rpmh::ALIOTH_TCS_OFFSET;
    // SAFETY: TCS registers of the apps RSC (device MMIO); only the first
    // ACTIVE TCS is used and `send_active` refuses it if already in use.
    let read = |off: usize| unsafe { crate::mmio::read32(tcs + off) };
    // SAFETY: same TCS window and single-owner contract as `read`.
    let write = |off: usize, v: u32| unsafe { crate::mmio::write32(tcs + off, v) };
    for (resource, millivolts) in [(vdd, 3000), (vio, 1800)] {
        rpmh::send_active(
            layout,
            rpmh::ALIOTH_ACTIVE_TCS,
            &rpmh::ldo_on_cmds(resource, millivolts),
            read,
            write,
            1_000_000,
        )?;
    }
    Ok(())
}

struct GccTouchPower;

impl TouchPower for GccTouchPower {
    fn enable_clocks(&mut self) -> Result<(), PowerError> {
        // SAFETY: GCC window is Device-nGnRE identity mapped by stage-2 MMU;
        // only reachable behind the explicit `bmllm.touch=on` bootarg.
        let result = unsafe { gcc::enable_qupv3_se4_clocks(ALIOTH_GCC_BASE) };
        // SAFETY: read-only GCC snapshot, same window as above.
        let g = unsafe { gcc::probe_qupv3_se4(ALIOTH_GCC_BASE) };
        crate::uart::print(format_args!(
            "BMLLM: touch clocks {:?}: vote=0x{:08x} m_ahb_halt=0x{:08x} s_ahb_halt=0x{:08x} se4_halt=0x{:08x} rcg_cmd=0x{:08x} rcg_cfg=0x{:08x} se4_clocked={} off={:?}\n",
            result,
            g.enable_vote,
            g.m_ahb_halt,
            g.s_ahb_halt,
            g.se4_halt,
            g.rcg_cmd,
            g.rcg_cfg,
            g.se4_clocked(),
            g.se4_clock_off_reasons()
        ));
        result.map_err(|_| PowerError::Failed)
    }

    fn enable_power(&mut self) -> Result<(), PowerError> {
        // RPMh votes (`bmllm.touch=on` only): PM8150A L10C
        // (`vdd`, 3.0 V) then L1C (`vcc_i2c`, 1.8 V), DT init voltages, HPM.
        let result = vote_touch_rails();
        crate::uart::print(format_args!("BMLLM: touch rails {:?}\n", result));
        match result {
            Ok(()) => {
                // SAFETY: single-threaded boot-time touch init.
                unsafe { RAILS_VOTED = true };
                // Let the rails settle before the reset pulse.
                TimerDelay.delay_us(20_000);
                Ok(())
            }
            Err(_) => Err(PowerError::Failed),
        }
    }
}

struct AliothTouchHw {
    device: Option<AliothTouch>,
}

impl TouchHardware for AliothTouchHw {
    fn probe(&mut self) -> TouchPresence {
        // SAFETY: read-only GCC snapshot, see `run_probe`.
        let g = unsafe { gcc::probe_qupv3_se4(ALIOTH_GCC_BASE) };
        TouchPresence {
            clocks_running: g.se4_clocked(),
            // Unknown until this kernel has voted them: report off so the
            // state machine runs `enable_power` once (`bmllm.touch=on`).
            // SAFETY: single-threaded boot-time touch init.
            rails_on: Some(unsafe { RAILS_VOTED }),
        }
    }

    fn reset_and_identify(&mut self) -> Result<ChipInfo, BusError> {
        // SAFETY: windows are identity-mapped Device memory; clocks were just
        // verified by `probe`; rails are assumed left on by ABL (unverified)
        // and a dead panel simply fails the chip-id poll (bounded).
        // SE4 parent: the SE4 RCG selects source 0 = `P_BI_TCXO` (19.2 MHz,
        // `gcc-sm8250.c` `gcc_parent_map_0`) with no divider (CFG 0x00100000
        // read on the phone), so pass the real rate and let the GENI driver
        // divide down to the 6 MHz FTS limit (DT `spi-max-frequency`). With 0
        // the bootloader's divide-by-1 left SPI at 19.2 MHz.
        let mut dev = match unsafe {
            AliothTouch::new(
                crate::board::FB_WIDTH,
                crate::board::FB_HEIGHT,
                SE4_PARENT_HZ,
            )
        } {
            Ok(dev) => dev,
            Err(e) => {
                crate::uart::print(format_args!("BMLLM: touch device setup failed: {:?}\n", e));
                return Err(BusError::Io);
            }
        };
        let result = dev.init(&mut TimerDelay);
        for (i, read) in dev.id_trace().iter().enumerate() {
            if let Some((high, low)) = read {
                crate::uart::print(format_args!(
                    "BMLLM: touch chip-id attempt {}: high={:?} low={:?}\n",
                    i, high, low
                ));
            }
        }
        if result.is_err() {
            // SAFETY: TLMM window as above; read-only.
            let irq_level = unsafe { Tlmm::new(TLMM_BASE).read_input(39) };
            crate::uart::print(format_args!(
                "BMLLM: touch last rx={:02x?} irq_gpio39_level={:?}\n",
                dev.last_rx(),
                irq_level
            ));
        }
        let info = result?;
        self.device = Some(dev);
        Ok(info)
    }
}

/// How long one report read may take in the timer tick. A read is about
/// 0.1 ms per 72-byte frame at 6 MHz, with up to three attempts.
const READ_LIMIT_TICKS: u64 = crate::board::TIMER_FREQ_HZ / 500;

/// Events from the timer tick to the UI loop.
static RING: TouchRing<256> = TouchRing::new();
static STATS: TouchStats = TouchStats::new();
/// Set once by [`take_input`]; from then on the tick owns [`TICK`].
static ARMED: AtomicBool = AtomicBool::new(false);
/// Controller and sampling state. Written by single-threaded boot code before
/// `ARMED` is set, and only by the timer tick on core 0 afterwards.
static mut TICK: Option<(AliothTouch, Sampler)> = None;
static mut STATE: TouchInit = TouchInit::Unavailable;

/// After init the FT3658U answers report reads with a status-`0x01` frame
/// until it has produced its first report (observed on the phone,
/// 2026-12-16: until the panel is first touched). Reads start after this
/// settle time; failures before the first good report are counted but never
/// disable the backend.
const SETTLE_NS: u64 = 2_000_000_000;
/// Failed reads are reported individually up to this count, then as a
/// running total at most every 10 s.
const LOGGED_ERRORS: u32 = 4;

struct TickPort<'a>(&'a mut AliothTouch);

impl TouchPort for TickPort<'_> {
    fn take_edge(&mut self) -> bool {
        // SAFETY: GPIO 39 was configured as an input with a falling-edge
        // latch by `AliothTouch::new`, and after init only the tick touches
        // the touch pins.
        matches!(unsafe { self.0.irq_pin().take_edge() }, Ok(true))
    }

    fn line_low(&mut self) -> bool {
        // SAFETY: same pin and owner; level read.
        matches!(unsafe { self.0.irq_pin().read() }, Ok(false))
    }

    fn read(&mut self, t_ns: u64, sink: &mut dyn FnMut(InputEvent)) -> Result<(), BusError> {
        self.0.set_deadline(Some(Deadline {
            now: crate::timer::counter_value,
            at: crate::timer::counter_value().saturating_add(READ_LIMIT_TICKS),
        }));
        self.0.poll(t_ns, sink).map(|_| ())
    }

    fn last_rx(&self) -> u64 {
        let rx = self.0.last_rx();
        u64::from_be_bytes([rx[0], rx[1], rx[2], rx[3], rx[4], rx[5], rx[6], rx[7]])
    }
}

/// The controller, for the log.
pub const NAME: &str = "ft3658u";

/// Called from the timer interrupt on core 0, after the heat, failsafe,
/// cpufreq and USB work. No allocation, lock or printing; the SPI transfer is
/// limited to [`READ_LIMIT_TICKS`].
pub fn on_tick() {
    if !ARMED.load(Ordering::Acquire) {
        return;
    }
    // SAFETY: the Acquire load above pairs with the Release store in
    // `take_input`, which happens after boot (core 0) wrote `TICK`, so the
    // initialised value is visible here. Only core 0 unmasks interrupts and
    // IRQs stay masked in the handler, so this is the sole reference.
    let tick = unsafe { &mut *core::ptr::addr_of_mut!(TICK) };
    if let Some((device, sampler)) = tick {
        sampler.tick(&mut TickPort(device), &counter_ns, &RING, &STATS);
    }
}

/// Touch events sampled by the tick, drained by the UI loop.
pub struct AliothTouchInput {
    reported_reporting: bool,
    reported_not_ready: bool,
    reported_disabled: bool,
    reported_errors: u32,
    last_report_ns: u64,
}

impl AliothTouchInput {
    /// Prints what the tick recorded; the tick itself never prints.
    fn report(&mut self) {
        let not_ready = STATS.not_ready.load(Ordering::Acquire);
        if !self.reported_not_ready && not_ready > 0 {
            self.reported_not_ready = true;
            self.print_error("touch waiting for first report");
        }
        if !self.reported_reporting && STATS.reporting.load(Ordering::Acquire) != 0 {
            self.reported_reporting = true;
            crate::uart::print(format_args!(
                "BMLLM: touch reporting (after {} not-ready reads)\n",
                STATS.not_ready.load(Ordering::Relaxed)
            ));
        }
        let errors = STATS.read_errors.load(Ordering::Acquire);
        if errors != self.reported_errors {
            let now = counter_ns();
            if self.reported_errors < LOGGED_ERRORS {
                self.print_error("touch read error");
            } else if now.saturating_sub(self.last_report_ns) < 10_000_000_000 {
                return;
            } else {
                crate::uart::print(format_args!("BMLLM: touch read errors total={}\n", errors));
            }
            self.reported_errors = errors;
            self.last_report_ns = now;
        }
        if !self.reported_disabled && STATS.disabled.load(Ordering::Acquire) != 0 {
            self.reported_disabled = true;
            self.print_error("touch backend disabled");
        }
    }

    fn print_error(&self, what: &str) {
        crate::uart::print(format_args!(
            "BMLLM: {} (last {} rx={:016x})\n",
            what,
            sampler::error_name(STATS.last_error.load(Ordering::Relaxed)),
            STATS.last_rx.load(Ordering::Relaxed)
        ));
    }
}

impl InputSource for AliothTouchInput {
    /// Delivers queued events up to and including the next Up, so that the UI
    /// can redraw (and rebuild its hit rectangles) before the following tap.
    fn poll(&mut self, sink: &mut dyn FnMut(InputEvent)) {
        self.report();
        while let Some(event) = RING.pop() {
            sink(event);
            if matches!(
                event,
                InputEvent::Touch {
                    phase: TouchPhase::Up,
                    ..
                }
            ) {
                break;
            }
        }
    }
}

/// True while sampled events are waiting.
pub fn pending() -> bool {
    !RING.is_empty()
}

/// The `index`-th waiting event, left in the queue (framebuffer pixels).
pub fn peek(index: usize) -> Option<InputEvent> {
    RING.peek(index)
}

/// Counters for the log.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub downs: u32,
    pub ups: u32,
    pub dropped_moves: u32,
    pub lost_edges: u32,
    pub read_errors: u32,
    pub longest_read_us: u64,
}

pub fn counts() -> Counts {
    Counts {
        downs: STATS.downs.load(Ordering::Relaxed),
        ups: STATS.ups.load(Ordering::Relaxed),
        dropped_moves: RING.dropped_moves(),
        lost_edges: STATS.lost_edges.load(Ordering::Relaxed),
        read_errors: STATS.read_errors.load(Ordering::Relaxed),
        longest_read_us: STATS.longest_read_ns.load(Ordering::Relaxed) / 1000,
    }
}

/// Final init state (`Unavailable` unless `bmllm.touch=on` ran).
pub fn init_state() -> TouchInit {
    // SAFETY: written once during single-threaded boot, read-only afterwards.
    unsafe { STATE }
}

/// Takes the touch backend if `bmllm.touch=on` reached `Ready`, and starts the
/// tick reading the controller.
pub fn take_input() -> Option<AliothTouchInput> {
    if init_state() != TouchInit::Ready || ARMED.swap(true, Ordering::AcqRel) {
        return None;
    }
    Some(AliothTouchInput {
        reported_reporting: false,
        reported_not_ready: false,
        reported_disabled: false,
        reported_errors: 0,
        last_report_ns: 0,
    })
}

fn run_on() {
    crate::uart::print(format_args!(
        "BMLLM: touch on (hardware writes: RPMh rail votes, SE4 clock votes, touch pins, reset GPIO)\n"
    ));
    let mut sm = TouchStateMachine::new(TouchInitConfig::default());
    let mut hw = AliothTouchHw { device: None };
    let mut power = GccTouchPower;
    let state = drive(&mut sm, &mut hw, &mut power, 0, 1, MAX_INIT_STEPS);
    // SAFETY: single-threaded boot.
    unsafe {
        STATE = state;
        if let (TouchInit::Ready, Some(device)) = (state, hw.device.take()) {
            let sampler = Sampler::new(counter_ns().saturating_add(SETTLE_NS));
            *core::ptr::addr_of_mut!(TICK) = Some((device, sampler));
        }
    }
    match (state, sm.chip_info()) {
        (TouchInit::Ready, Some(c)) => crate::uart::print(format_args!(
            "BMLLM: touch ready chip_id=0x{:04x} fw={:?}\n",
            c.chip_id, c.fw_version
        )),
        _ => crate::uart::print(format_args!(
            "BMLLM: touch init ended in {:?}; continuing without touch (display/USB unaffected)\n",
            state
        )),
    }
}

fn print_tlmm_pin(tlmm: Tlmm, pin: u32, role: &str) {
    // SAFETY: stage-2 MMU maps the TLMM window (0xf000000) Device-nGnRE and
    // the probe runs single-threaded before any touch pin writer; the pin
    // number comes from a fixed list below and `read_pin_config` validates it.
    match unsafe { tlmm.read_pin_config(pin) } {
        Ok(cfg) => crate::uart::print(format_args!(
            "BMLLM: touch probe tlmm gpio{} {}: ctl=0x{:08x} func={} pull={} drive={} oe={} io=0x{:08x} in={} out={} intr_cfg=0x{:08x} intr_en={} detect={}\n",
            pin,
            role,
            cfg.ctl,
            ctl_function(cfg.ctl),
            ctl_pull_code(cfg.ctl),
            ctl_drive(cfg.ctl),
            ctl_output_enabled(cfg.ctl),
            cfg.io,
            io_input_level(cfg.io),
            io_output_level(cfg.io),
            cfg.intr_cfg,
            intr_enabled(cfg.intr_cfg),
            intr_detect(cfg.intr_cfg)
        )),
        Err(e) => crate::uart::print(format_args!(
            "BMLLM: touch probe tlmm gpio{} {}: read error {:?}\n",
            pin, role, e
        )),
    }
}

/// Read-only touch register probe (`bmllm.touch=probe`).
pub fn run_probe() {
    crate::uart::print(format_args!(
        "BMLLM: touch probe (read-only, no writes): gcc=0x{:x} wrapper=0x{:x} se4=0x{:x} tlmm=0x{:x}\n",
        ALIOTH_GCC_BASE, ALIOTH_QUPV3_0_WRAPPER_BASE, ALIOTH_SE4_BASE, TLMM_BASE
    ));

    // SAFETY: the stage-2 identity MMU maps the alioth SoC MMIO windows
    // Device-nGnRE; the GCC base is the DT qcom,gcc@100000 window and the
    // probe is a single-threaded read-only snapshot (32-bit aligned reads).
    let gcc = unsafe { gcc::probe_qupv3_se4(ALIOTH_GCC_BASE) };
    let off = gcc.se4_clock_off_reasons();
    crate::uart::print(format_args!(
        "BMLLM: touch probe gcc vote=0x{:08x} m_ahb(vote={} halt=0x{:08x} clk_off={} fsm={}) s_ahb(vote={} halt=0x{:08x} clk_off={} fsm={}) se4(vote={} halt=0x{:08x} clk_off={} fsm={})\n",
        gcc.enable_vote,
        gcc.m_ahb_voted(),
        gcc.m_ahb_halt,
        gcc.m_ahb_halted(),
        gcc.m_ahb_noc_fsm(),
        gcc.s_ahb_voted(),
        gcc.s_ahb_halt,
        gcc.s_ahb_halted(),
        gcc.s_ahb_noc_fsm(),
        gcc.se4_voted(),
        gcc.se4_halt,
        gcc.se4_halted(),
        gcc.se4_noc_fsm()
    ));
    crate::uart::print(format_args!(
        "BMLLM: touch probe gcc se4_rcg cmd=0x{:08x} cfg=0x{:08x} m=0x{:08x} n=0x{:08x} d=0x{:08x} root_on={} src_sel={} div={} mode={} => se4_clocked={} reasons(m_vote={} s_vote={} se_vote={} m_halt={} s_halt={} se_halt={} root_off={})\n",
        gcc.rcg_cmd,
        gcc.rcg_cfg,
        gcc.rcg_m,
        gcc.rcg_n,
        gcc.rcg_d,
        gcc.rcg_root_on(),
        gcc.rcg_src_sel(),
        gcc.rcg_src_div(),
        gcc.rcg_mode(),
        gcc.se4_clocked(),
        off.m_ahb_vote,
        off.s_ahb_vote,
        off.se4_vote,
        off.m_ahb_halted,
        off.s_ahb_halted,
        off.se4_halted,
        off.rcg_root_off
    ));
    crate::uart::print(format_args!(
        "BMLLM: touch probe gcc qup_gdsc=none (no QUPv3 GDSC in DT; RPMh CX domain) usb30_prim_gdscr=0x{:08x} usb30_prim_on={} (informational, not touch power)\n",
        gcc.usb_gdsc,
        gcc.usb_gdsc_on()
    ));

    // SAFETY: wrapper 0x9c0000 and SE4 0x990000 are the identity-mapped
    // Device-nGnRE GENI windows from the DT; `probe_geni` only performs
    // 32-bit aligned volatile reads of documented register offsets.
    let geni = unsafe { geni_spi::probe_geni(ALIOTH_SE4_BASE, ALIOTH_QUPV3_0_WRAPPER_BASE) };
    crate::uart::print(format_args!(
        "BMLLM: touch probe qup hw_ver=0x{:08x} major={} minor={}\n",
        geni.hw_ver,
        geni.hw_major(),
        geni.hw_minor()
    ));
    crate::uart::print(format_args!(
        "BMLLM: touch probe se4 fw_rev=0x{:08x} protocol={} is_spi={} ser_m_clk_cfg=0x{:08x} ser_clk_en={} div={} hw_param0=0x{:08x} width_bits={} tx_depth={} if_disable=0x{:x} fifo_disabled={} dma_mode_en=0x{:x} dma_enabled={} m_irq_status=0x{:08x}\n",
        geni.fw_revision,
        geni.protocol(),
        geni.is_spi(),
        geni.ser_m_clk_cfg,
        geni.clock_enabled(),
        geni.clock_divisor(),
        geni.hw_param0,
        geni.fifo_width_bits(),
        geni.fifo_tx_depth(),
        geni.if_disable,
        geni.fifo_disabled(),
        geni.dma_mode_en,
        geni.dma_enabled(),
        geni.m_irq_status
    ));

    // SAFETY: stage-2 MMU maps TLMM (0xf000000) Device-nGnRE; `Tlmm::new`
    // only stores the base and `read_pin_config` validates each pin index and
    // performs read-only aligned volatile reads.
    let tlmm = unsafe { Tlmm::new(TLMM_BASE) };
    for pin in SPI_PINS {
        print_tlmm_pin(tlmm, pin, "spi");
    }
    print_tlmm_pin(tlmm, CS_PIN, "cs");
    print_tlmm_pin(tlmm, RESET_GPIO, "reset");
    print_tlmm_pin(tlmm, IRQ_GPIO, "irq");
    crate::uart::print(format_args!(
        "BMLLM: touch probe done (all reads; no writes, no reset)\n"
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn touch_is_on_by_default_only_in_the_touch_interface() {
        let mode = |args| mode_from_bootargs(Some(args));
        assert_eq!(mode_from_bootargs(None), TouchMode::Off);
        assert_eq!(mode("bmllm.stage=2"), TouchMode::Off);
        assert_eq!(mode("bmllm.stage=2 bmllm.mode=tui"), TouchMode::On);
        for other in [
            "bmllm.mode=infer",
            "bmllm.mode=chat",
            "bmllm.mode=bench",
            "bmllm.mode=tuix",
        ] {
            assert_eq!(mode(other), TouchMode::Off, "{other}");
        }
        assert_eq!(mode("bmllm.mode=tui bmllm.touch=off"), TouchMode::Off);
        assert_eq!(mode("bmllm.mode=tui bmllm.touch=yes"), TouchMode::Off);
        assert_eq!(mode("bmllm.mode=tui bmllm.touch=probe"), TouchMode::Probe);
        assert_eq!(mode("bmllm.touch=on bmllm.mode=infer"), TouchMode::On);
    }
}
