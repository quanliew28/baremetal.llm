//! Qualcomm TLMM pin controller (SM8250 / `kona`), limited to the six GPIOs
//! this project uses on alioth.
//!
//! Register layout from mainline `drivers/pinctrl/qcom/pinctrl-sm8250.c`
//! (commit `adc218676eef25575469234709c2d87185ca223a`): the TLMM is split
//! into three tiles (mainline `sm8250.dtsi` `reg-names = "west", "south",
//! "north"` at `0x0f100000`, `0x0f500000`, `0x0f900000`), each pin belongs to
//! one tile (`PINGROUP(id, tile, ...)`), and its 0x1000-byte block sits at
//! `tile_base + 0x1000 * id`.
//!
//! There is no table for the whole SoC. [`tile_of`] lists only the touch-panel
//! pins, whose numbers come from the phone's own device tree. These addresses
//! were exercised on the phone on 2026-12-16: the driver read the touch
//! controller's chip ID over SPI and received touches
//! (`benchmarks/results/alioth-baremetal/phase16-physical-2026-12-16/`). Other
//! pins are refused; confirm a new pin's tile on the phone before adding it.
//!
//! | offset | register | fields used here |
//! |---|---|---|
//! | +0x00 | CTL | mux [5:2] (0 = GPIO), pull [1:0], drive [8:6], OE bit 9 |
//! | +0x04 | IO | input bit 0, output bit 1 |
//! | +0x08 | INTR_CFG | enable bit 0, polarity bit 1, detection [3:2], raw status bit 4, target [7:5] |
//! | +0x0c | INTR_STATUS | status/ack bit 0 |
//!
//! Pull values follow `pinctrl-msm`: 0 none, 1 pull-down, 2 keeper, 3 pull-up.
//! Interrupt target value 3 routes to the KPSS (AP) GIC.
//!
//! The caller must have mapped the TLMM window as device memory and enabled
//! its clock/bus votes. Nothing here touches clocks or power.

/// SM8250 TLMM base address (vendor DTB `pinctrl@f000000`).
pub const TLMM_BASE: usize = 0x0f00_0000;
const GPIO_STRIDE: usize = 0x1000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tile {
    South,
    North,
}
/// Tile of a supported GPIO, or `None` for a pin this driver does not know.
const fn tile_of(pin: u32) -> Option<Tile> {
    match pin {
        // Touch SPI (8..=10) and its chip select (11).
        8..=11 => Some(Tile::North),
        // Touch reset (33) and interrupt (39).
        33 | 39 => Some(Tile::South),
        _ => None,
    }
}

/// Tile base offsets relative to [`TLMM_BASE`] (`0x0f000000`).
const fn tile_offset(tile: Tile) -> usize {
    match tile {
        Tile::South => 0x50_0000,
        Tile::North => 0x90_0000,
    }
}

/// Detection [3:2] and polarity bit 1 for `trigger` (`pinctrl-msm`, two-bit
/// detection field: rising 1, falling 2, both 3; polarity set for all edges
/// and level-high).
const fn edge_bits(trigger: IrqTrigger) -> u32 {
    match trigger {
        IrqTrigger::Rising => 1 << 2 | INTR_POLARITY,
        IrqTrigger::Falling => 2 << 2 | INTR_POLARITY,
        IrqTrigger::Both => 3 << 2 | INTR_POLARITY,
        IrqTrigger::LevelLow => 0,
        IrqTrigger::LevelHigh => INTR_POLARITY,
    }
}

/// Offset of a pin's CTL register from [`TLMM_BASE`].
const fn pin_offset(pin: u32) -> Result<usize, GpioError> {
    match tile_of(pin) {
        Some(tile) => Ok(tile_offset(tile) + pin as usize * GPIO_STRIDE),
        None => Err(GpioError::InvalidPin),
    }
}

const CTL_MUX_MASK: u32 = 0b1111 << 2;
const CTL_PULL_MASK: u32 = 0b11;
const CTL_DRIVE_MASK: u32 = 0b111 << 6;
const CTL_OE: u32 = 1 << 9;
const IO_IN: u32 = 1 << 0;
const IO_OUT: u32 = 1 << 1;

const INTR_ENABLE: u32 = 1 << 0;
const INTR_POLARITY: u32 = 1 << 1;
const INTR_DETECT_MASK: u32 = 0b11 << 2;
const INTR_RAW_STATUS: u32 = 1 << 4;
const INTR_TARGET_MASK: u32 = 0b111 << 5;
const INTR_TARGET_KPSS: u32 = 3 << 5;

/// Raw configuration registers of one pin, as read by
/// [`Tlmm::read_pin_config`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinConfig {
    /// CTL (+0x00): mux [5:2], pull [1:0], drive [8:6], OE bit 9.
    pub ctl: u32,
    /// IO (+0x04): input bit 0, output bit 1.
    pub io: u32,
    /// INTR_CFG (+0x08).
    pub intr_cfg: u32,
}

/// Pin mux/function index from a CTL register (`[5:2]`, 0 = GPIO).
pub const fn ctl_function(ctl: u32) -> u32 {
    (ctl & CTL_MUX_MASK) >> 2
}

/// Pull code from a CTL register (`[1:0]`): 0 none, 1 down, 2 keeper, 3 up.
pub const fn ctl_pull_code(ctl: u32) -> u8 {
    (ctl & CTL_PULL_MASK) as u8
}

/// Drive-strength field from a CTL register (`[8:6]`).
pub const fn ctl_drive(ctl: u32) -> u8 {
    ((ctl & CTL_DRIVE_MASK) >> 6) as u8
}

/// Output-enable bit from a CTL register (bit 9).
pub const fn ctl_output_enabled(ctl: u32) -> bool {
    ctl & CTL_OE != 0
}

/// Input level bit from an IO register (bit 0).
pub const fn io_input_level(io: u32) -> bool {
    io & IO_IN != 0
}

/// Output level bit from an IO register (bit 1).
pub const fn io_output_level(io: u32) -> bool {
    io & IO_OUT != 0
}

/// Interrupt enable bit from an INTR_CFG register (bit 0).
pub const fn intr_enabled(intr_cfg: u32) -> bool {
    intr_cfg & INTR_ENABLE != 0
}

/// Interrupt detection field from an INTR_CFG register (`[3:2]`).
pub const fn intr_detect(intr_cfg: u32) -> u32 {
    (intr_cfg & INTR_DETECT_MASK) >> 2
}

/// Bias configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pull {
    None,
    Down,
    Keeper,
    Up,
}

impl Pull {
    const fn bits(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Down => 1,
            Self::Keeper => 2,
            Self::Up => 3,
        }
    }
}

/// Interrupt trigger configuration (2-bit detection + polarity).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IrqTrigger {
    Rising,
    Falling,
    Both,
    LevelLow,
    LevelHigh,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpioError {
    InvalidPin,
    InvalidFunction,
    InvalidDrive,
}

/// TLMM controller window.
#[derive(Clone, Copy, Debug)]
pub struct Tlmm {
    base: usize,
}

impl Tlmm {
    /// # Safety
    ///
    /// `base` must be the identity-mapped TLMM register window (`0x0f000000`,
    /// at least `0xc00000` bytes so all three tiles are covered), with the TLMM clock enabled and the region
    /// mapped as device memory.
    pub const unsafe fn new(base: usize) -> Self {
        Self { base }
    }

    unsafe fn read32(&self, off: usize) -> u32 {
        // SAFETY: `base + off` is inside the caller-provided TLMM window and
        // 4-byte aligned for the offsets used by this module.
        unsafe { crate::mmio::read32(self.base + off) }
    }

    unsafe fn write32(&self, off: usize, value: u32) {
        // SAFETY: same window/alignment contract as `read32`.
        unsafe { crate::mmio::write32(self.base + off, value) }
    }

    /// Configures a pin as a GPIO with the given pull and drive strength
    /// (0..=7). Does not change direction or output level.
    ///
    /// # Safety
    ///
    /// Caller must ensure no other driver owns the pin and that the TLMM
    /// window is mapped and clocked.
    pub unsafe fn configure_gpio(&self, pin: u32, pull: Pull, drive: u8) -> Result<(), GpioError> {
        let off = pin_offset(pin)?;
        if drive > 7 {
            return Err(GpioError::InvalidDrive);
        }
        // SAFETY: checked pin index, caller guarantees the TLMM window.
        let mut ctl = unsafe { self.read32(off) };
        ctl &= !(CTL_MUX_MASK | CTL_PULL_MASK | CTL_DRIVE_MASK);
        ctl |= pull.bits();
        ctl |= ((drive as u32) & 0b111) << 6;
        // SAFETY: same checked register.
        unsafe { self.write32(off, ctl) };
        Ok(())
    }

    /// Selects one of the ten pin functions (0 = GPIO, 1..=9 = the SoC's
    /// function table; for SM8250 GPIO 8..=11 function 1 is `qup4`).
    ///
    /// # Safety
    ///
    /// Same contract as [`Self::configure_gpio`]; the caller must know the
    /// function index for the pin from the SoC pin-function table.
    pub unsafe fn set_function(&self, pin: u32, function: u32) -> Result<(), GpioError> {
        let off = pin_offset(pin)?;
        if function > 9 {
            return Err(GpioError::InvalidFunction);
        }
        // SAFETY: checked pin/index and caller-provided window.
        let mut ctl = unsafe { self.read32(off) };
        ctl &= !CTL_MUX_MASK;
        ctl |= (function << 2) & CTL_MUX_MASK;
        // SAFETY: same register.
        unsafe { self.write32(off, ctl) };
        Ok(())
    }

    /// Sets the pin direction; an output keeps its current level.
    ///
    /// # Safety
    ///
    /// Same contract as [`Self::configure_gpio`].
    pub unsafe fn set_direction(&self, pin: u32, output: bool) -> Result<(), GpioError> {
        let off = pin_offset(pin)?;
        // SAFETY: checked pin/index and caller-provided window.
        let mut ctl = unsafe { self.read32(off) };
        if output {
            ctl |= CTL_OE;
        } else {
            ctl &= !CTL_OE;
        }
        // SAFETY: same register.
        unsafe { self.write32(off, ctl) };
        Ok(())
    }

    /// Drives an output pin high or low.
    ///
    /// # Safety
    ///
    /// The pin must be configured as an output owned by the caller.
    pub unsafe fn set_level(&self, pin: u32, high: bool) -> Result<(), GpioError> {
        let off = pin_offset(pin)? + 4;
        // SAFETY: checked pin; IO register is at +0x4.
        let mut io = unsafe { self.read32(off) };
        if high {
            io |= IO_OUT;
        } else {
            io &= !IO_OUT;
        }
        // SAFETY: same register.
        unsafe { self.write32(off, io) };
        Ok(())
    }

    /// Read-only snapshot of one pin's CTL, IO and INTR_CFG registers.
    ///
    /// # Safety
    ///
    /// Caller must have mapped the TLMM window (Device-nGnRE) and must not be
    /// racing another writer. No register is written.
    pub unsafe fn read_pin_config(&self, pin: u32) -> Result<PinConfig, GpioError> {
        let off = pin_offset(pin)?;
        // SAFETY: checked pin index; CTL/IO/INTR_CFG are the fixed 0x00/0x04/
        // 0x08 4-byte-aligned registers inside the caller-provided TLMM window.
        unsafe {
            let read = |delta: usize| -> u32 { crate::mmio::read32(self.base + off + delta) };
            Ok(PinConfig {
                ctl: read(0),
                io: read(4),
                intr_cfg: read(8),
            })
        }
    }

    /// Reads the input level of a pin.
    ///
    /// # Safety
    ///
    /// Caller must have mapped the TLMM window and must not rely on the value
    /// for pins whose function is not GPIO.
    pub unsafe fn read_input(&self, pin: u32) -> Result<bool, GpioError> {
        let off = pin_offset(pin)? + 4;
        // SAFETY: checked pin; IO register at +0x4.
        let io = unsafe { self.read32(off) };
        Ok(io & IO_IN != 0)
    }

    /// Latches `trigger` edges in the pin's `INTR_STATUS` register without
    /// enabling interrupt delivery (`INTR_ENABLE` clear, raw-status enable
    /// bit 4 set), so a short pulse can be polled with
    /// [`Self::take_edge`]. Same detection/polarity encoding as
    /// [`Self::configure_irq`] (`pinctrl-msm` `msm_gpio_irq_set_type`).
    ///
    /// # Safety
    ///
    /// Same contract as [`Self::configure_gpio`].
    pub unsafe fn configure_edge_latch(
        &self,
        pin: u32,
        trigger: IrqTrigger,
    ) -> Result<(), GpioError> {
        let off = pin_offset(pin)? + 8;
        // SAFETY: checked pin; INTR_CFG at +0x8.
        let mut cfg = unsafe { self.read32(off) };
        cfg &= !(INTR_ENABLE | INTR_DETECT_MASK | INTR_POLARITY);
        cfg |= INTR_RAW_STATUS;
        cfg |= edge_bits(trigger);
        // SAFETY: same register.
        unsafe { self.write32(off, cfg) };
        // SAFETY: INTR_STATUS at +0xc; writing 0 clears a stale latch.
        unsafe { self.write32(off + 4, 0) };
        Ok(())
    }

    /// Returns whether a latched edge was pending, clearing it (`INTR_STATUS`
    /// bit 0; SM8250 acks by writing 0).
    ///
    /// # Safety
    ///
    /// Same contract as [`Self::configure_gpio`].
    pub unsafe fn take_edge(&self, pin: u32) -> Result<bool, GpioError> {
        let off = pin_offset(pin)? + 0xc;
        // SAFETY: checked pin; INTR_STATUS at +0xc.
        let pending = unsafe { self.read32(off) } & 1 != 0;
        if pending {
            // SAFETY: same register.
            unsafe { self.write32(off, 0) };
        }
        Ok(pending)
    }

    /// Configures a GPIO interrupt with the given trigger and routes it to
    /// the AP (KPSS) GIC. The interrupt is left enabled.
    ///
    /// # Safety
    ///
    /// Same contract as [`Self::configure_gpio`]; the caller owns the pin and
    /// is responsible for the GIC mapping of the TLMM summary interrupt.
    pub unsafe fn configure_irq(&self, pin: u32, trigger: IrqTrigger) -> Result<(), GpioError> {
        let off = pin_offset(pin)? + 8;
        // SAFETY: checked pin; INTR_CFG at +0x8.
        let mut cfg = unsafe { self.read32(off) };
        cfg &= !(INTR_DETECT_MASK | INTR_POLARITY | INTR_TARGET_MASK);
        cfg |= INTR_ENABLE | INTR_TARGET_KPSS | INTR_RAW_STATUS;
        cfg |= edge_bits(trigger);
        // SAFETY: same register.
        unsafe { self.write32(off, cfg) };
        Ok(())
    }

    /// A single pin handle for the touchscreen reset/IRQ lines.
    pub const fn pin(self, pin: u32) -> TlmmPin {
        TlmmPin { tlmm: self, pin }
    }
}

/// One TLMM GPIO.
#[derive(Clone, Copy, Debug)]
pub struct TlmmPin {
    tlmm: Tlmm,
    pin: u32,
}

impl TlmmPin {
    pub const fn number(&self) -> u32 {
        self.pin
    }

    /// # Safety
    ///
    /// See [`Tlmm::read_pin_config`].
    pub unsafe fn read_config(&self) -> Result<PinConfig, GpioError> {
        // SAFETY: forwarded caller contract.
        unsafe { self.tlmm.read_pin_config(self.pin) }
    }

    /// # Safety
    ///
    /// See [`Tlmm::configure_gpio`].
    pub unsafe fn configure(&self, pull: Pull, drive: u8) -> Result<(), GpioError> {
        // SAFETY: forwarded caller contract.
        unsafe { self.tlmm.configure_gpio(self.pin, pull, drive) }
    }

    /// # Safety
    ///
    /// See [`Tlmm::set_function`].
    pub unsafe fn set_function(&self, function: u32) -> Result<(), GpioError> {
        // SAFETY: forwarded caller contract.
        unsafe { self.tlmm.set_function(self.pin, function) }
    }

    /// # Safety
    ///
    /// See [`Tlmm::set_direction`].
    pub unsafe fn set_output(&self, high: bool) -> Result<(), GpioError> {
        // SAFETY: forwarded caller contract.
        unsafe {
            self.tlmm.set_direction(self.pin, true)?;
            self.tlmm.set_level(self.pin, high)
        }
    }

    /// # Safety
    ///
    /// See [`Tlmm::set_direction`].
    pub unsafe fn set_input(&self) -> Result<(), GpioError> {
        // SAFETY: forwarded caller contract.
        unsafe { self.tlmm.set_direction(self.pin, false) }
    }

    /// # Safety
    ///
    /// See [`Tlmm::set_level`].
    pub unsafe fn set_high(&self, high: bool) -> Result<(), GpioError> {
        // SAFETY: forwarded caller contract.
        unsafe { self.tlmm.set_level(self.pin, high) }
    }

    /// # Safety
    ///
    /// See [`Tlmm::read_input`].
    pub unsafe fn read(&self) -> Result<bool, GpioError> {
        // SAFETY: forwarded caller contract.
        unsafe { self.tlmm.read_input(self.pin) }
    }

    /// # Safety
    ///
    /// See [`Tlmm::configure_irq`].
    pub unsafe fn configure_irq(&self, trigger: IrqTrigger) -> Result<(), GpioError> {
        // SAFETY: forwarded caller contract.
        unsafe { self.tlmm.configure_irq(self.pin, trigger) }
    }

    /// # Safety
    ///
    /// See [`Tlmm::configure_edge_latch`].
    pub unsafe fn configure_edge_latch(&self, trigger: IrqTrigger) -> Result<(), GpioError> {
        // SAFETY: forwarded caller contract.
        unsafe { self.tlmm.configure_edge_latch(self.pin, trigger) }
    }

    /// # Safety
    ///
    /// See [`Tlmm::take_edge`].
    pub unsafe fn take_edge(&self) -> Result<bool, GpioError> {
        // SAFETY: forwarded caller contract.
        unsafe { self.tlmm.take_edge(self.pin) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pull_field_values() {
        assert_eq!(Pull::None.bits(), 0);
        assert_eq!(Pull::Down.bits(), 1);
        assert_eq!(Pull::Keeper.bits(), 2);
        assert_eq!(Pull::Up.bits(), 3);
    }

    #[test]
    fn only_the_touch_pins_are_accepted() {
        for pin in 0..=u8::MAX as u32 {
            let known = matches!(pin, 8..=11 | 33 | 39);
            assert_eq!(pin_offset(pin).is_ok(), known, "pin {pin}");
        }
        assert_eq!(pin_offset(u32::MAX), Err(GpioError::InvalidPin));
    }

    #[test]
    fn touch_pins_resolve_to_their_tiles() {
        // GPIO 8..=11 (SE4 SPI + CS) are NORTH, reset 33 and IRQ 39 SOUTH.
        assert_eq!(pin_offset(8), Ok(0x90_0000 + 0x8000));
        assert_eq!(pin_offset(11), Ok(0x90_0000 + 0xb000));
        assert_eq!(pin_offset(33), Ok(0x50_0000 + 0x21000));
        assert_eq!(pin_offset(39), Ok(0x50_0000 + 0x27000));
        // Absolute addresses read on the phone.
        assert_eq!(TLMM_BASE + pin_offset(8).unwrap(), 0x0f90_8000);
        assert_eq!(TLMM_BASE + pin_offset(33).unwrap(), 0x0f52_1000);
    }

    #[test]
    fn supported_pins_stay_inside_the_mapped_window() {
        for pin in [8, 9, 10, 11, 33, 39] {
            assert!(pin_offset(pin).unwrap() + 0x10 <= 0x100_0000, "pin {pin}");
        }
    }

    #[test]
    fn register_offsets_follow_sm8250_layout() {
        // Documented as constants adjacent to their use; this test pins the
        // field positions the driver relies on.
        assert_eq!(GPIO_STRIDE, 0x1000);
        assert_eq!(CTL_MUX_MASK, 0x3c);
        assert_eq!(CTL_OE, 1 << 9);
        assert_eq!(IO_IN, 1);
        assert_eq!(IO_OUT, 2);
        assert_eq!(INTR_TARGET_KPSS, 3 << 5);
    }

    #[test]
    fn pin_config_fields_decode() {
        // GPIO 9 active pinctrl: function qup4 (1), pull none (0), drive 6 mA
        // field 3, output enable set.
        let ctl = (1 << 2) | (3 << 6) | (1 << 9);
        assert_eq!(ctl_function(ctl), 1);
        assert_eq!(ctl_pull_code(ctl), 0);
        assert_eq!(ctl_drive(ctl), 3);
        assert!(ctl_output_enabled(ctl));
        // CS GPIO 11: qup4, pull-up (3), drive 16 mA clamped field 7.
        let cs = (1 << 2) | 3 | (7 << 6);
        assert_eq!(ctl_function(cs), 1);
        assert_eq!(ctl_pull_code(cs), 3);
        assert_eq!(ctl_drive(cs), 7);
        assert!(!ctl_output_enabled(cs));
        // IRQ GPIO 39 input, pull-up: function gpio (0), input reads high.
        let irq = 3 | (2 << 6);
        assert_eq!(ctl_function(irq), 0);
        assert_eq!(ctl_pull_code(irq), 3);
        assert!(io_input_level(1));
        assert!(!io_input_level(0));
        assert!(io_output_level(2));
        assert!(!io_output_level(1));
        assert!(intr_enabled(1));
        assert_eq!(intr_detect((2 << 2) | 1), 2);
    }
}
