//! Power, clock and the start of the GPU. The order and the waits are those
//! of the `powervr` driver of Orchard Linux for this chip (`t7000_boot`,
//! `t7000_release`; `pvr_apple_s8003.c`, MIT; see NOTICE): a register of the
//! GPU that is read at a wrong moment stops the whole chip.

use super::firmware::{AIC, FENDER, RGX};
use crate::mmio::{delay_us, wait};
#[cfg(not(test))]
use crate::mmio::{read, write};
#[cfg(test)]
use tests::{read, write};

const PMGR: usize = 0x2_0E00_0000;
const POWER: usize = PMGR + 0x2_0320;
const CLOCK: usize = PMGR + 0x5004;
const CLOCK_LOCKED: u32 = 1 << 30;
const STATES: usize = PMGR + 0x1_C000;
const VOLTAGE: usize = PMGR + 0x2_3000;
const VOLTAGE_CHIP: usize = PMGR + 0x2_D000;
const GATING: usize = PMGR + 0x3_2000;
const BRIDGES: usize = 0x2_01F0_0000;

const CONTROL: usize = FENDER as usize;
const WRITES_STATE: usize = CONTROL + 0x10;
const WAKE: usize = CONTROL + 0x14;
const STATE: usize = CONTROL + 0x1000;
const WRITES: usize = CONTROL + 0x1_0000;
const CORE: usize = CONTROL + 0x2_0000;
const BUSY: u32 = 0x10;
const BOOT: u32 = 0x4000_0000;
const WRITES_END: u32 = 0xFFFF_0000;

/// What did not happen in time, with the register's last value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// It is on already: somebody else's.
    On(u32),
    /// Clock states that the boot program did not fill in.
    States,
    Voltage(u32),
    Power(u32),
    Clock(u32),
    /// The unit that starts the core is still busy. Nothing may be touched
    /// any more.
    Stuck(u32),
    /// Another chip.
    Core(u32),
}

fn get(address: usize) -> u32 {
    // SAFETY: the callers read registers of the power manager, which is always
    // on, or of the GPU's control unit after `power_on`.
    unsafe { read(address) }
}

fn put(address: usize, value: u32) {
    // SAFETY: as in `get`; the values are the ones that Apple's driver writes.
    unsafe { write(address, value) }
}

fn set_power(on: bool) -> Result<(), Fault> {
    let target = if on { 0xF } else { 0 };
    let mut r = get(POWER);
    if r & 1 << 28 != 0 {
        put(POWER, r & 0xEFFF_FCFF);
    }
    r = r & 0xEFFF_FCF0 | target;
    if !on {
        r |= 3 << 8;
    }
    put(POWER, r);
    if !wait(200_000, || get(POWER) >> 4 & 0xF == target) {
        return Err(Fault::Power(get(POWER)));
    }
    if on {
        // From now on it may rest by itself.
        r = r & !(3 << 8) | 1 << 28;
        put(POWER, r);
        if r & 1 << 30 != 0 {
            r &= !(1 << 30);
            put(POWER, r);
        }
        if r & 1 << 10 != 0 {
            put(POWER, r & !(1 << 10));
        }
    }
    Ok(())
}

fn idle() -> Result<(), Fault> {
    if wait(100_000, || get(STATE) & BUSY == 0) {
        Ok(())
    } else {
        Err(Fault::Stuck(get(STATE)))
    }
}

fn set_state(state: u32) -> Result<(), Fault> {
    put(STATE, BUSY | state);
    idle()
}

/// Switches the GPU on, up to where its registers answer.
pub fn power_on() -> Result<(), Fault> {
    let power = get(POWER);
    if power >> 4 & 0xF != 0 {
        return Err(Fault::On(power));
    }
    if (1..=3).any(|n| get(STATES + 0x10 * n) & 1 << 21 == 0) {
        return Err(Fault::States);
    }
    put(GATING, get(GATING) | 1);
    if get(VOLTAGE) & 0xF00 != 0 {
        return Err(Fault::Voltage(get(VOLTAGE)));
    }
    if get(VOLTAGE_CHIP) & 1 == 0 {
        put(VOLTAGE_CHIP, get(VOLTAGE_CHIP) | 1);
        delay_us(100);
    }
    if !wait(100_000, || get(VOLTAGE_CHIP + 0x100) & 1 != 0) {
        return Err(Fault::Voltage(get(VOLTAGE_CHIP + 0x100)));
    }
    delay_us(10);
    put(POWER, get(POWER) & 0xFFF0_FCFF);
    if let Err(e) = set_power(true) {
        let _ = set_power(false);
        return Err(e);
    }
    put(BRIDGES + 0x18, 0x8001_0004);
    for (i, value) in BRIDGE.into_iter().enumerate() {
        put(BRIDGES + 0x8_0000 + 4 * i, value);
    }
    delay_us(10);
    put(WRITES, WRITES_END);
    put(CONTROL, BOOT);
    set_state(1)?;
    if !wait(100_000, || get(CLOCK) & CLOCK_LOCKED != 0) {
        return Err(Fault::Clock(get(CLOCK)));
    }
    delay_us(10);
    Ok(())
}

const BRIDGE: [u32; 32] = [
    0x007C_7C01,
    0x007C_7C01,
    0x007C_7C01,
    0x007C_7901,
    0x007C_7901,
    0x007C_7C01,
    0x007C_7C01,
    0x007C_7C01,
    0x007C_7C01,
    0x007C_7C01,
    0x007C_7C01,
    0x007C_7C01,
    0x006C_6901,
    0x007C_7901,
    0x007C_7C01,
    0x007C_7C01,
    0x0074_7201,
    0x0074_7201,
    0x0074_7201,
    0x0074_7201,
    0x007C_7C01,
    0x007C_7C01,
    0x007C_7C01,
    0x006C_6901,
    0x007C_7C01,
    0x0079_7901,
    0x0079_7901,
    0x007C_7C01,
    0x006C_6901,
    0x0079_7901,
    0x0079_7901,
    0x0079_7901,
];

/// Whether the core is awake with its clock running; asked right before each
/// of its registers.
fn awake() -> Result<(), Fault> {
    let (state, clock) = (get(STATE), get(CLOCK));
    if state & 0x1F != 1 {
        Err(Fault::Core(state))
    } else if clock & CLOCK_LOCKED == 0 {
        Err(Fault::Clock(clock))
    } else {
        Ok(())
    }
}

/// The core's revision and number, right after [`power_on`]; it sleeps then.
pub fn identify() -> Result<(u32, u32), Fault> {
    awake()?;
    let revision = get(RGX as usize + 0x20);
    awake()?;
    let core = get(RGX as usize + 0x18);
    delay_us(10);
    set_state(0)?;
    if revision == 0x0003_0A00 {
        Ok((revision, core))
    } else {
        Err(Fault::Core(revision))
    }
}

/// Register writes that the control unit repeats when the core wakes.
struct Writes(usize);

impl Writes {
    fn word(&mut self, value: u32) {
        put(WRITES + self.0, value);
        self.0 += 4;
    }

    fn put32(&mut self, register: u32, value: u32) {
        self.word(register | 0xFF << 16);
        self.word(value);
    }

    fn put64(&mut self, register: u32, value: u64) {
        self.word(register + 4);
        self.word((value >> 32) as u32);
        self.put32(register, value as u32);
    }
}

/// Lets the firmware start, with the page table at `top`, in clock `state`.
/// Everything it reads must be in memory.
pub fn release(top: u64, state: u32) -> Result<(), Fault> {
    set_state(0)?;
    delay_us(10);
    let _ = get(WRITES_STATE);
    put(WRITES_STATE, 0);
    let _ = get(WRITES_STATE);
    put(CONTROL, BOOT);
    const RESET: u32 = 0x100;
    let mut w = Writes(0);
    w.put64(RESET, 0x00E7_FFFF_FFFF_FC1D);
    w.put64(RESET, 0x00E7_FE07_1FFF_FC1D);
    w.put64(RESET, 1 << 32);
    w.put32(0xBF8, 1); // Its own processor starts by itself.
    w.put64(0x1200, top);
    w.put64(0x3800, 0x20_0001); // The cache.
    w.put64(0x3808, 1);
    w.put64(RESET, 0);
    w.word(WRITES_END);
    crate::mmu::dsb_sy();
    delay_us(10);
    put(CORE, 0);
    idle()?;
    put(STATE, BUSY | state);
    Ok(())
}

/// Stops the core and switches the GPU off.
pub fn power_off() -> Result<(), Fault> {
    if get(POWER) >> 4 & 0xF != 0xF {
        return Ok(());
    }
    put(CORE, 0);
    idle()?;
    set_state(0)?;
    put(WRITES, WRITES_END);
    set_power(false)
}

/// Tells the firmware to look at its rings; `who` is its number for the
/// kind of work.
pub fn ring(who: u32) -> bool {
    crate::mmu::dsb_sy();
    put(WAKE, 7);
    let state = get(STATE);
    if state & 0xF == 0 {
        // Asleep: the write above wakes it, if it is set up to.
        let (control, wake) = (get(CONTROL), get(WAKE));
        if control == 0 || control & 1 << 29 == 0 && wake & 2 == 0 {
            return false;
        }
    }
    put(RGX as usize + 0xB00, 0x10 | who);
    true
}

/// Takes back the firmware's interrupt, which nobody listens to here.
pub fn quiet() {
    put(AIC as usize + 0x4080 + 4 * 4, 1 << 10);
}

/// The registers that say how it stands: power, state, clock.
pub fn look() -> [u32; 3] {
    let power = get(POWER);
    let on = power >> 4 & 0xF == 0xF;
    [power, if on { get(STATE) } else { 0 }, get(CLOCK)]
}

/// Registers that answer like the real ones, for tests of all above them.
#[cfg(test)]
pub mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;

    std::thread_local! {
        static VALUES: RefCell<HashMap<usize, u32>> = RefCell::new(HashMap::new());
        /// Plays the firmware: hears who rang, or [`BEGIN`].
        pub static FIRMWARE: Cell<Option<fn(u32)>> = const { Cell::new(None) };
    }
    pub const BEGIN: u32 = u32::MAX;

    /// # Safety
    /// None needed: a table stands in for the registers.
    pub unsafe fn read(address: usize) -> u32 {
        let value = VALUES.with_borrow(|v| v.get(&address).copied().unwrap_or(0));
        const REVISION: usize = RGX as usize + 0x20;
        const STATE_1: usize = STATES + 0x10;
        const STATE_2: usize = STATES + 0x20;
        const STATE_3: usize = STATES + 0x30;
        const VOLTAGE_GOOD: usize = VOLTAGE_CHIP + 0x100;
        match address {
            POWER => value & !0xF0 | (value & 0xF) << 4,
            STATE => value & !BUSY,
            CLOCK => CLOCK_LOCKED,
            STATE_1 | STATE_2 | STATE_3 => 1 << 21,
            VOLTAGE_GOOD => 1,
            REVISION => 0x0003_0A00,
            _ => value,
        }
    }

    /// # Safety
    /// None needed, as for `read`.
    pub unsafe fn write(address: usize, value: u32) {
        VALUES.with_borrow_mut(|v| v.insert(address, value));
        const RING: usize = RGX as usize + 0xB00;
        let who = match address {
            // `release` starts it with this write.
            CORE if VALUES.with_borrow(|v| v.contains_key(&(WRITES + 4))) => BEGIN,
            RING => value & 0xF,
            _ => return,
        };
        if let Some(play) = FIRMWARE.get() {
            play(who);
        }
    }

    #[test]
    fn goes_on_and_off_again() {
        power_on().unwrap();
        assert!(matches!(power_on(), Err(Fault::On(_))));
        assert_eq!(identify().unwrap().0, 0x0003_0A00);
        release(0x8_1234_4000, 1).unwrap();
        assert!(ring(2));
        power_off().unwrap();
        assert_eq!(look()[0] >> 4 & 0xF, 0);
        power_on().unwrap();
    }
}
