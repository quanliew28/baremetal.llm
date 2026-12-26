//! Qualcomm GENI serial-engine SPI master (SM8250 QUPv3), polled FIFO mode.
//!
//! Register offsets and programming order are derived from mainline Linux
//! v6.12 commit `adc218676eef25575469234709c2d87185ca223a`:
//! `include/linux/soc/qcom/geni-se.h`, `drivers/soc/qcom/qcom-geni-se.c`,
//! `drivers/spi/spi-geni-qcom.c` and `drivers/pinctrl/qcom/pinctrl-sm8250.c`.
//! No GPL code was copied; the driver below is an independent implementation
//! of the documented register interface.
//!
//! The touchscreen's serial engine is `qupv3_se4_spi` at `0x0099_0000`
//! (chip select 0, mode 0, 6 MHz max) inside the `qupv3_0` wrapper at
//! `0x009c_0000` (vendor DTB). The QUP wrapper/SE clocks, interconnect votes
//! and the PM8150A L1/L10 supplies are **not** managed here: the caller must
//! enable them (GCC + RPMh/regulator drivers, not yet present in this
//! project). Until then this master is unverified on hardware.
//!
//! Transfers use the primary sequencer in FIFO mode: assert CS, program
//! TX/RX word counts, start `GENI_SE_SPI` (opcode 3, TX|RX), push at most
//! `tx_depth - 1` FIFO words, poll `M_IRQ_STATUS` with a bounded loop, drain
//! the RX FIFO, repeat for the remainder, then de-assert CS. No interrupts and
//! no DMA.

use crate::tlmm::GpioError;

/// SE4 (`qupv3_se4_spi`) register base from the alioth vendor DTB.
pub const ALIOTH_SE4_BASE: usize = 0x0099_0000;
/// `qupv3_0` wrapper base (holds the QUP hardware version register).
pub const ALIOTH_QUPV3_0_WRAPPER_BASE: usize = 0x009c_0000;

const QUP_HW_VER_REG: usize = 0x4;

const GENI_FORCE_DEFAULT_REG: usize = 0x20;
const GENI_OUTPUT_CTRL: usize = 0x24;
const GENI_CGC_CTRL: usize = 0x28;
const GENI_SER_M_CLK_CFG: usize = 0x48;
const GENI_IF_DISABLE_RO: usize = 0x64;
const GENI_FW_REVISION_RO: usize = 0x68;
const SE_GENI_CLK_SEL: usize = 0x7c;
const SE_GENI_DMA_MODE_EN: usize = 0x258;
const SE_GENI_M_CMD0: usize = 0x600;
const SE_GENI_M_IRQ_STATUS: usize = 0x610;
const SE_GENI_M_IRQ_CLEAR: usize = 0x618;
const SE_GENI_S_IRQ_CLEAR: usize = 0x648;
const SE_GENI_TX_FIFO: usize = 0x700;
const SE_GENI_RX_FIFO: usize = 0x780;
const SE_GENI_TX_FIFO_STATUS: usize = 0x800;
const SE_GENI_RX_FIFO_STATUS: usize = 0x804;
const SE_GENI_TX_PACKING_CFG0: usize = 0x260;
const SE_GENI_TX_PACKING_CFG1: usize = 0x264;
const SE_GENI_RX_PACKING_CFG0: usize = 0x284;
const SE_GENI_RX_PACKING_CFG1: usize = 0x288;
const SE_GENI_BYTE_GRAN: usize = 0x254;
const SE_GENI_RX_WATERMARK_REG: usize = 0x810;
const SE_GENI_RX_RFR_WATERMARK_REG: usize = 0x814;
const SE_HW_PARAM_0: usize = 0xe24;
const SE_IRQ_EN: usize = 0xe1c;
const SE_GSI_EVENT_EN: usize = 0xe18;
const SE_DMA_GENERAL_CFG: usize = 0xe30;

const SE_SPI_CPHA: usize = 0x224;
const SE_SPI_CPOL: usize = 0x230;
const SE_SPI_DEMUX_SEL: usize = 0x250;
const SE_SPI_TRANS_CFG: usize = 0x25c;
const SE_SPI_WORD_LEN: usize = 0x268;
const SE_SPI_TX_TRANS_LEN: usize = 0x26c;
const SE_SPI_RX_TRANS_LEN: usize = 0x270;

const GENI_SE_SPI_PROTOCOL: u32 = 1;
const M_CMD_DONE: u32 = 1 << 0;
const M_IRQ_ERRORS: u32 =
    (1 << 1) | (1 << 2) | (1 << 3) | (1 << 24) | (1 << 25) | (1 << 28) | (1 << 29);
const FRAGMENTATION: u32 = 1 << 2;
const SPI_TX_ONLY: u32 = 1;
const SPI_RX_ONLY: u32 = 2;
const SPI_CS_ASSERT: u32 = 8;
const SPI_CS_DEASSERT: u32 = 9;
const CS_TOGGLE: u32 = 1 << 1;
const SER_CLK_EN: u32 = 1 << 0;
const CLK_DIV_SHFT: u32 = 4;
const CLK_DIV_MAX: u32 = 0xfff;
const FORCE_DEFAULT: u32 = 1 << 0;
const DEFAULT_IO_OUTPUT_CTRL_MSK: u32 = 0x7f;
const DEFAULT_CGC_EN: u32 = 0x7f;
const DMA_GENERAL_CFG_ON: u32 = 0xf;
const RX_FIFO_WC_MSK: u32 = 0x1ff_ffff;
const TX_FIFO_WC_MSK: u32 = 0xfff_ffff;
const POLL_LIMIT: u32 = 2_000_000;
/// Most RX FIFO words drained per pass (the FIFO is at most 255 deep).
const RX_DRAIN_MAX: u32 = 256;

/// Configuration for one SPI serial engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeniSpiConfig {
    /// Requested SPI clock (alioth FT3658U: 6 MHz).
    pub spi_hz: u32,
    /// Serial-engine parent clock. Use 0 to leave the clock registers alone
    /// (caller/bootloader has already programmed them).
    pub ser_clk_hz: u32,
    /// `SE_GENI_CLK_SEL` source index chosen by the clock framework.
    pub clk_sel: u8,
    /// Chip select / demux output (0 for `focaltech@0`).
    pub cs: u8,
}

impl GeniSpiConfig {
    /// FTS configuration for alioth. `ser_clk_hz` is unverified; the vendor
    /// kernel derives it from the QUP clock plan, which this project does not
    /// yet implement.
    pub const fn alioth_fts(ser_clk_hz: u32) -> Self {
        Self {
            spi_hz: 6_000_000,
            ser_clk_hz,
            clk_sel: 0,
            cs: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeniError {
    BadArgs,
    BadProtocol(u32),
    NoFifo,
    /// `GENI_SER_M_CLK_CFG.SER_CLK_EN` (bit 0) is clear at init: the SE clock
    /// is not enabled by bootloader/firmware. This driver never enables it.
    ClockDisabled,
    Timeout,
    Fifo,
    Gpio(GpioError),
}

/// Polled GENI SPI master.
pub struct GeniSpi {
    se: usize,
    tx_depth: u32,
    bytes_per_word: u32,
    major: u32,
    minor: u32,
    /// Absolute time limit for transfers (see [`GeniSpi::set_deadline`]).
    deadline: Option<Deadline>,
    pub config: GeniSpiConfig,
}

/// A time limit on a free-running counter: transfers fail with
/// [`GeniError::Timeout`] once `now()` reaches `at`.
#[derive(Clone, Copy, Debug)]
pub struct Deadline {
    pub now: fn() -> u64,
    pub at: u64,
}

impl Deadline {
    fn passed(self) -> bool {
        (self.now)() >= self.at
    }
}

impl core::fmt::Debug for GeniSpi {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("GeniSpi")
            .field("se", &self.se)
            .field("tx_depth", &self.tx_depth)
            .field("bytes_per_word", &self.bytes_per_word)
            .field("major", &self.major)
            .field("minor", &self.minor)
            .field("config", &self.config)
            .finish()
    }
}

impl GeniSpi {
    /// Probes and initialises the SE for SPI mode 0, 8 bits per word.
    ///
    /// # Safety
    ///
    /// `se_base` and `wrapper_base` must be live identity-mapped device MMIO
    /// windows (at least 0x4000 and 0x2000 bytes). The SE and wrapper clocks,
    /// interconnect votes and board supplies must already be enabled; this
    /// constructor only programs the SE registers.
    pub unsafe fn new(
        se_base: usize,
        wrapper_base: usize,
        config: GeniSpiConfig,
    ) -> Result<Self, GeniError> {
        if !se_base.is_multiple_of(4) || !wrapper_base.is_multiple_of(4) || config.spi_hz == 0 {
            return Err(GeniError::BadArgs);
        }
        let dev = Self {
            se: se_base,
            tx_depth: 0,
            bytes_per_word: 4,
            major: 0,
            minor: 0,
            deadline: None,
            config,
        };
        // SAFETY: caller guarantees both MMIO windows for the driver lifetime.
        let hw_ver = unsafe { dev.read32(wrapper_base, QUP_HW_VER_REG) };
        let major = hw_ver >> 28;
        let minor = (hw_ver >> 16) & 0xfff;
        let dev = Self {
            major,
            minor,
            ..dev
        };
        // SAFETY: same windows.
        let protocol = unsafe { dev.read32(se_base, GENI_FW_REVISION_RO) >> 8 } & 0xff;
        if protocol != GENI_SE_SPI_PROTOCOL {
            return Err(GeniError::BadProtocol(protocol));
        }
        // Read-only check of the SE master clock configuration: this driver
        // assumes bootloader/firmware left SE clocks enabled and must refuse
        // to start (rather than hanging on a gated bus) if SER_CLK_EN is 0.
        // SAFETY: same SE window; GENI_SER_M_CLK_CFG is a defined register.
        let m_clk_cfg = unsafe { dev.read32(se_base, GENI_SER_M_CLK_CFG) };
        if !se_clock_enabled(m_clk_cfg) {
            return Err(GeniError::ClockDisabled);
        }
        // SAFETY: same window.
        let hw0 = unsafe { dev.read32(se_base, SE_HW_PARAM_0) };
        let width_bits = (hw0 >> 24) & 0x3f;
        let depth_mask = if major > 3 || (major == 3 && minor >= 10) {
            0xff
        } else {
            0x3f
        };
        let tx_depth = (hw0 >> 16) & depth_mask;
        // SAFETY: same SE window.
        let fifo_disabled = unsafe { dev.read32(se_base, GENI_IF_DISABLE_RO) } & 1 != 0;
        if width_bits < 8 || tx_depth < 2 || fifo_disabled {
            return Err(GeniError::NoFifo);
        }
        let bytes_per_word = (width_bits / 8).clamp(1, 4);
        let dev = Self {
            tx_depth,
            bytes_per_word,
            ..dev
        };
        dev.init_registers()?;
        Ok(dev)
    }

    /// Bounds every following transfer in time, in addition to the pass
    /// limit. Required for transfers made from an interrupt: the pass limit
    /// alone can take far longer than a timer period on a stuck bus. `None`
    /// restores the pass limit only (boot-time init).
    pub fn set_deadline(&mut self, deadline: Option<Deadline>) {
        self.deadline = deadline;
    }

    fn expired(&self) -> bool {
        self.deadline.is_some_and(Deadline::passed)
    }

    fn init_registers(&self) -> Result<(), GeniError> {
        let oversampling = if self.major == 1 && self.minor == 0 {
            2
        } else {
            1
        };
        // SAFETY: the constructor contract covers every register write below.
        unsafe {
            self.write32(self.se, SE_GSI_EVENT_EN, 0);
            self.write32(self.se, SE_IRQ_EN, 0);
            self.write32(self.se, SE_GENI_M_IRQ_CLEAR, u32::MAX);
            self.write32(self.se, SE_GENI_S_IRQ_CLEAR, u32::MAX);
            self.write32(self.se, GENI_CGC_CTRL, DEFAULT_CGC_EN);
            self.write32(self.se, SE_DMA_GENERAL_CFG, DMA_GENERAL_CFG_ON);
            self.write32(self.se, GENI_OUTPUT_CTRL, DEFAULT_IO_OUTPUT_CTRL_MSK);
            self.write32(self.se, GENI_FORCE_DEFAULT_REG, FORCE_DEFAULT);
            let dma = self.read32(self.se, SE_GENI_DMA_MODE_EN);
            self.write32(self.se, SE_GENI_DMA_MODE_EN, dma & !1);
            self.write32(
                self.se,
                SE_GENI_RX_WATERMARK_REG,
                self.tx_depth.saturating_sub(3),
            );
            self.write32(
                self.se,
                SE_GENI_RX_RFR_WATERMARK_REG,
                self.tx_depth.saturating_sub(2),
            );

            // 8-bit words, packing of `bytes_per_word` SPI words per FIFO word.
            let (cfg0, cfg1) = packing_cfg(self.bytes_per_word as u8);
            self.write32(self.se, SE_GENI_TX_PACKING_CFG0, cfg0);
            self.write32(self.se, SE_GENI_TX_PACKING_CFG1, cfg1);
            self.write32(self.se, SE_GENI_RX_PACKING_CFG0, cfg0);
            self.write32(self.se, SE_GENI_RX_PACKING_CFG1, cfg1);
            self.write32(self.se, SE_GENI_BYTE_GRAN, 0);
            self.write32(self.se, SE_SPI_WORD_LEN, (8 - 4) & 0x3ff);
            self.write32(self.se, SE_SPI_CPHA, 0);
            self.write32(self.se, SE_SPI_CPOL, 0);
            self.write32(self.se, SE_SPI_DEMUX_SEL, self.config.cs as u32);
            let trans = self.read32(self.se, SE_SPI_TRANS_CFG);
            self.write32(self.se, SE_SPI_TRANS_CFG, trans & !CS_TOGGLE);

            if self.config.ser_clk_hz != 0 {
                let div = clock_divisor(self.config.ser_clk_hz, self.config.spi_hz, oversampling);
                self.write32(self.se, SE_GENI_CLK_SEL, (self.config.clk_sel & 0x7) as u32);
                self.write32(
                    self.se,
                    GENI_SER_M_CLK_CFG,
                    (div << CLK_DIV_SHFT) | SER_CLK_EN,
                );
            }
        }
        Ok(())
    }

    unsafe fn read32(&self, base: usize, off: usize) -> u32 {
        // SAFETY: `base + off` is a 4-byte-aligned register in the caller's
        // MMIO window (constructor contract).
        unsafe { crate::mmio::read32(base + off) }
    }

    unsafe fn write32(&self, base: usize, off: usize, value: u32) {
        // SAFETY: same register/window contract as `read32`.
        unsafe { crate::mmio::write32(base + off, value) }
    }

    fn set_cs(&self, assert: bool) -> Result<(), GeniError> {
        let opcode = if assert {
            SPI_CS_ASSERT
        } else {
            SPI_CS_DEASSERT
        };
        // SAFETY: the constructor contract guarantees the SE window.
        unsafe {
            self.write32(self.se, SE_GENI_M_CMD0, opcode << 27);
        }
        self.wait_done()
    }

    fn wait_done(&self) -> Result<(), GeniError> {
        for _ in 0..POLL_LIMIT {
            // SAFETY: constructor contract.
            let status = unsafe { self.read32(self.se, SE_GENI_M_IRQ_STATUS) };
            if status & M_IRQ_ERRORS != 0 {
                // SAFETY: same window; ack all latched sources.
                unsafe {
                    self.write32(self.se, SE_GENI_M_IRQ_CLEAR, status);
                }
                return Err(GeniError::Fifo);
            }
            if status & M_CMD_DONE != 0 {
                // SAFETY: same window.
                unsafe {
                    self.write32(self.se, SE_GENI_M_IRQ_CLEAR, status);
                }
                return Ok(());
            }
            if self.expired() {
                break;
            }
            core::hint::spin_loop();
        }
        Err(GeniError::Timeout)
    }

    /// Full-duplex SPI transfer (mode 0, 8 bits per word). `tx.len()` must
    /// equal `rx.len()`. Chip select is asserted for the whole call, including
    /// multi-FIFO chunking, so a multi-byte protocol frame stays contiguous.
    pub fn transfer(&mut self, tx: &[u8], rx: &mut [u8]) -> Result<(), GeniError> {
        if tx.len() != rx.len() || tx.is_empty() {
            return Err(GeniError::BadArgs);
        }
        if self.tx_depth == 0 || self.bytes_per_word == 0 {
            return Err(GeniError::NoFifo);
        }
        self.set_cs(true)?;
        let result = self.transfer_stream(tx, rx);
        let deassert = self.set_cs(false);
        match result {
            Ok(()) => deassert,
            Err(e) => Err(e),
        }
    }

    /// One GENI command for the whole frame, servicing both FIFOs while it
    /// runs (as `spi-geni-qcom.c` does from its watermark IRQs): keep the TX
    /// FIFO below `tx_depth - 1` words and drain RX as words arrive, so
    /// frames longer than the FIFO neither stall on the RX watermark nor
    /// overflow. Bounded by [`POLL_LIMIT`] passes without progress.
    fn transfer_stream(&self, tx: &[u8], rx: &mut [u8]) -> Result<(), GeniError> {
        let bpw = self.bytes_per_word as usize;
        let words = tx.len().div_ceil(bpw);
        let tx_room = self.tx_depth.saturating_sub(1).max(1);
        // SAFETY: constructor contract; lengths are in 8-bit SPI words.
        unsafe {
            self.write32(self.se, SE_SPI_TX_TRANS_LEN, tx.len() as u32);
            self.write32(self.se, SE_SPI_RX_TRANS_LEN, tx.len() as u32);
            self.write32(
                self.se,
                SE_GENI_M_CMD0,
                ((SPI_TX_ONLY | SPI_RX_ONLY) << 27) | FRAGMENTATION,
            );
        }
        let (mut sent, mut got_words, mut got) = (0usize, 0usize, 0usize);
        let mut done = false;
        let mut idle = 0u32;
        while !(done && got_words >= words) {
            let mut progress = false;
            // SAFETY: same window; FIFO status reads.
            let tx_wc = unsafe { self.read32(self.se, SE_GENI_TX_FIFO_STATUS) } & TX_FIFO_WC_MSK;
            let mut free = tx_room.saturating_sub(tx_wc);
            while sent < words && free > 0 {
                let mut word = 0u32;
                for j in 0..bpw {
                    if let Some(&b) = tx.get(sent * bpw + j) {
                        word |= (b as u32) << (8 * j);
                    }
                }
                // SAFETY: FIFO has room (checked above).
                unsafe { self.write32(self.se, SE_GENI_TX_FIFO, word) };
                sent += 1;
                free -= 1;
                progress = true;
            }
            // SAFETY: same window.
            // Clamped so that a garbage count cannot keep the drain loop
            // from returning to the time check below.
            let mut rx_wc = (unsafe { self.read32(self.se, SE_GENI_RX_FIFO_STATUS) }
                & RX_FIFO_WC_MSK)
                .min(RX_DRAIN_MAX);
            while rx_wc > 0 {
                // SAFETY: a word is available (RX word count > 0).
                let word = unsafe { self.read32(self.se, SE_GENI_RX_FIFO) };
                for j in 0..bpw {
                    if got < rx.len() {
                        rx[got] = (word >> (8 * j)) as u8;
                        got += 1;
                    }
                }
                got_words += 1;
                rx_wc -= 1;
                progress = true;
            }
            if !done {
                // SAFETY: same window.
                let status = unsafe { self.read32(self.se, SE_GENI_M_IRQ_STATUS) };
                if status & M_IRQ_ERRORS != 0 {
                    // SAFETY: ack latched sources.
                    unsafe { self.write32(self.se, SE_GENI_M_IRQ_CLEAR, status) };
                    return Err(GeniError::Fifo);
                }
                if status & M_CMD_DONE != 0 {
                    // SAFETY: ack.
                    unsafe { self.write32(self.se, SE_GENI_M_IRQ_CLEAR, status) };
                    done = true;
                    progress = true;
                }
            }
            if !(done && got_words >= words) && self.expired() {
                return Err(GeniError::Timeout);
            }
            if progress {
                idle = 0;
            } else {
                idle += 1;
                if idle >= POLL_LIMIT {
                    return Err(if done {
                        GeniError::Fifo
                    } else {
                        GeniError::Timeout
                    });
                }
                core::hint::spin_loop();
            }
        }
        Ok(())
    }
}

/// Read-only register snapshot of one GENI serial engine and its QUP wrapper.
///
/// Fields correspond to the documented offsets in this module
/// (`QUP_HW_VER_REG`, `GENI_FW_REVISION_RO`, `GENI_SER_M_CLK_CFG`,
/// `SE_HW_PARAM_0`, `GENI_IF_DISABLE_RO`, `SE_GENI_DMA_MODE_EN`,
/// `SE_GENI_M_IRQ_STATUS`). No register is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeniProbe {
    pub hw_ver: u32,
    pub fw_revision: u32,
    pub ser_m_clk_cfg: u32,
    pub hw_param0: u32,
    pub if_disable: u32,
    pub dma_mode_en: u32,
    pub m_irq_status: u32,
}

impl GeniProbe {
    pub const fn hw_major(&self) -> u32 {
        self.hw_ver >> 28
    }
    pub const fn hw_minor(&self) -> u32 {
        (self.hw_ver >> 16) & 0xfff
    }
    /// GENI protocol field (`GENI_FW_REVISION_RO >> 8 & 0xff`); SPI is 1.
    pub const fn protocol(&self) -> u32 {
        (self.fw_revision >> 8) & 0xff
    }
    pub const fn is_spi(&self) -> bool {
        self.protocol() == GENI_SE_SPI_PROTOCOL
    }
    /// `GENI_SER_M_CLK_CFG.SER_CLK_EN` (bit 0).
    pub const fn clock_enabled(&self) -> bool {
        se_clock_enabled(self.ser_m_clk_cfg)
    }
    pub const fn clock_divisor(&self) -> u32 {
        (self.ser_m_clk_cfg >> CLK_DIV_SHFT) & CLK_DIV_MAX
    }
    pub const fn fifo_width_bits(&self) -> u32 {
        (self.hw_param0 >> 24) & 0x3f
    }
    pub const fn fifo_tx_depth(&self) -> u32 {
        let depth_mask = if self.hw_major() > 3 || (self.hw_major() == 3 && self.hw_minor() >= 10) {
            0xff
        } else {
            0x3f
        };
        (self.hw_param0 >> 16) & depth_mask
    }
    pub const fn fifo_disabled(&self) -> bool {
        self.if_disable & 1 != 0
    }
    pub const fn dma_enabled(&self) -> bool {
        self.dma_mode_en & 1 != 0
    }
}

/// Reads the documented GENI status registers of one SE and wrapper.
///
/// # Safety
///
/// `se_base` and `wrapper_base` must be the identity-mapped Device-nGnRE
/// alioth GENI windows (`0x990000`/`0x4000` and `0x9c0000`/`0x2000`) with
/// their bus clocks running. Only 32-bit aligned volatile reads are performed.
pub unsafe fn probe_geni(se_base: usize, wrapper_base: usize) -> GeniProbe {
    // SAFETY: caller contract guarantees both MMIO windows and alignment;
    // every offset is one of the fixed 4-byte-aligned constants above.
    unsafe {
        let read = |base: usize, off: usize| -> u32 { crate::mmio::read32(base + off) };
        GeniProbe {
            hw_ver: read(wrapper_base, QUP_HW_VER_REG),
            fw_revision: read(se_base, GENI_FW_REVISION_RO),
            ser_m_clk_cfg: read(se_base, GENI_SER_M_CLK_CFG),
            hw_param0: read(se_base, SE_HW_PARAM_0),
            if_disable: read(se_base, GENI_IF_DISABLE_RO),
            dma_mode_en: read(se_base, SE_GENI_DMA_MODE_EN),
            m_irq_status: read(se_base, SE_GENI_M_IRQ_STATUS),
        }
    }
}

/// True when `GENI_SER_M_CLK_CFG` reports `SER_CLK_EN` (bit 0) set.
pub const fn se_clock_enabled(m_clk_cfg: u32) -> bool {
    m_clk_cfg & SER_CLK_EN != 0
}

/// Divider programmed into `GENI_SER_M_CLK_CFG` for the requested SPI rate.
pub fn clock_divisor(ser_clk_hz: u32, spi_hz: u32, oversampling: u32) -> u32 {
    if spi_hz == 0 || oversampling == 0 {
        return 1;
    }
    let target = (spi_hz as u64) * (oversampling as u64);
    let div = (ser_clk_hz as u64).div_ceil(target) as u32;
    div.clamp(1, CLK_DIV_MAX)
}

/// Packing configuration words for 8-bit SPI words packed `pack_words` per
/// FIFO entry (from the algorithm documented in `qcom-geni-se.c`).
pub fn packing_cfg(pack_words: u8) -> (u32, u32) {
    let pack = pack_words.clamp(1, 4) as usize;
    let mut cfg = [0u32; 4];
    for (i, slot) in cfg.iter_mut().enumerate().take(pack) {
        let idx = (7 + i * 8) as u32;
        *slot = (idx << 5) | (1 << 4) | (7 << 1);
    }
    cfg[pack - 1] |= 1; // stop bit
    (cfg[0] | (cfg[1] << 10), cfg[2] | (cfg[3] << 10))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A counter that advances one unit per look, so a time limit is reached
    /// after a known number of checks.
    fn fake_now() -> u64 {
        use core::sync::atomic::{AtomicU64, Ordering};
        static NOW: AtomicU64 = AtomicU64::new(0);
        NOW.fetch_add(1, Ordering::Relaxed)
    }

    #[test]
    fn a_stuck_bus_returns_at_the_time_limit() {
        // Plain memory standing in for the two register windows: the command
        // never completes, as on a hung serial engine.
        let mut se = [0u32; 0x1000];
        let mut wrapper = [0u32; 2];
        wrapper[QUP_HW_VER_REG / 4] = 0x2005_0000;
        se[GENI_FW_REVISION_RO / 4] = GENI_SE_SPI_PROTOCOL << 8;
        se[GENI_SER_M_CLK_CFG / 4] = SER_CLK_EN;
        se[SE_HW_PARAM_0 / 4] = (32 << 24) | (16 << 16);
        let config = GeniSpiConfig::alioth_fts(19_200_000);
        // SAFETY: both "windows" are live arrays of the required size.
        let mut spi = unsafe {
            GeniSpi::new(
                se.as_mut_ptr() as usize,
                wrapper.as_mut_ptr() as usize,
                config,
            )
        }
        .expect("mock engine");
        let start = fake_now();
        spi.set_deadline(Some(Deadline {
            now: fake_now,
            at: start + 100,
        }));
        let mut rx = [0u8; 72];
        assert_eq!(spi.transfer(&[0u8; 72], &mut rx), Err(GeniError::Timeout));
        // Far fewer checks than the 2,000,000-pass limit.
        assert!(fake_now() - start < 200);
    }

    #[test]
    fn se_clock_enable_bit_is_checked_read_only() {
        assert!(se_clock_enabled(0x0000_0071)); // div=7, SER_CLK_EN bit 0
        assert!(!se_clock_enabled(0x0000_0070)); // bit 0 clear
        assert!(!se_clock_enabled(0));
    }

    #[test]
    fn clock_divisor_is_ceiling_and_bounded() {
        assert_eq!(clock_divisor(100_000_000, 6_000_000, 1), 17);
        assert_eq!(clock_divisor(96_000_000, 6_000_000, 1), 16);
        assert_eq!(clock_divisor(100_000_000, 6_000_000, 2), 9);
        assert_eq!(clock_divisor(0, 6_000_000, 1), 1);
        assert_eq!(clock_divisor(100_000_000, 0, 1), 1);
        assert_eq!(clock_divisor(u32::MAX, 1, 1), CLK_DIV_MAX);
    }

    #[test]
    fn packing_words_match_reference_vectors() {
        assert_eq!(packing_cfg(1), (255, 0));
        assert_eq!(packing_cfg(2), (523_518, 0));
        assert_eq!(packing_cfg(3), (522_494, 767));
        assert_eq!(packing_cfg(4), (522_494, 1_048_318));
        // Clamped input.
        assert_eq!(packing_cfg(0), packing_cfg(1));
        assert_eq!(packing_cfg(9), packing_cfg(4));
    }

    #[test]
    fn alioth_fts_configuration() {
        let cfg = GeniSpiConfig::alioth_fts(100_000_000);
        assert_eq!(cfg.spi_hz, 6_000_000);
        assert_eq!(cfg.cs, 0);
        assert_eq!(clock_divisor(cfg.ser_clk_hz, cfg.spi_hz, 1), 17);
    }

    #[test]
    fn geni_probe_decodes_status_fields() {
        let p = GeniProbe {
            hw_ver: 0x2001_0000,
            fw_revision: 0x0000_0100, // protocol SPI = 1
            ser_m_clk_cfg: (16 << CLK_DIV_SHFT) | SER_CLK_EN,
            hw_param0: (32 << 24) | (15 << 16),
            if_disable: 0,
            dma_mode_en: 1,
            m_irq_status: 0,
        };
        assert_eq!(p.hw_major(), 2);
        assert_eq!(p.hw_minor(), 1);
        assert!(p.is_spi());
        assert_eq!(p.protocol(), 1);
        assert!(p.clock_enabled());
        assert_eq!(p.clock_divisor(), 16);
        assert_eq!(p.fifo_width_bits(), 32);
        assert_eq!(p.fifo_tx_depth(), 15);
        assert!(!p.fifo_disabled());
        assert!(p.dma_enabled());

        let off = GeniProbe {
            ser_m_clk_cfg: 16 << CLK_DIV_SHFT,
            if_disable: 1,
            fw_revision: 0x0000_0200,
            ..p
        };
        assert!(!off.clock_enabled());
        assert!(!off.is_spi());
        assert!(off.fifo_disabled());

        let old = GeniProbe {
            hw_ver: 0x2000_0500,
            hw_param0: (8 << 24) | (0xff << 16),
            ..p
        };
        assert_eq!(old.fifo_tx_depth(), 0x3f);
    }
}
