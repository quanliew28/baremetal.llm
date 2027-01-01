//! What saves power without touching a clock or a panel: when the main loop
//! may wait for the next interrupt, when the drawn picture is dimmed or made
//! black, the profiles, and the order of a restart. All of it takes the time as
//! an argument, so that host tests run it on a clock of their own.

use platform_api::{Framebuffer, PixelFormat, Rect};

// ------------------------------------------------------------------ idle

/// How long after the last sign of work the loop goes on without waiting.
pub const IDLE_HOLD_NS: u64 = 500_000_000;

/// Says when the main loop may wait, and counts how long it did.
#[derive(Clone, Copy, Debug, Default)]
pub struct IdleGate {
    enabled: bool,
    last_busy_ns: u64,
    waits: u64,
    waited_ns: u64,
}

impl IdleGate {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            ..Self::default()
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// One turn of the loop. `busy`: something is under way or came in this
    /// turn. True: nothing has for [`IDLE_HOLD_NS`], so it may wait.
    pub fn turn(&mut self, now_ns: u64, busy: bool) -> bool {
        if busy {
            self.last_busy_ns = now_ns;
            return false;
        }
        self.enabled && now_ns.saturating_sub(self.last_busy_ns) >= IDLE_HOLD_NS
    }

    pub fn waited(&mut self, ns: u64) {
        self.waits += 1;
        self.waited_ns = self.waited_ns.saturating_add(ns);
    }

    /// Times it waited, and for how long in all.
    pub fn totals(&self) -> (u64, u64) {
        (self.waits, self.waited_ns)
    }
}

// ---------------------------------------------------------------- screen

/// The choices of the setting, in minutes; 0 is never.
pub const SCREEN_MINUTES: [u32; 4] = [0, 1, 5, 15];

/// How the picture is shown. The panel itself stays on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScreenLevel {
    #[default]
    Normal,
    /// Drawn colours at a quarter.
    Dim,
    /// Every pixel black, which an OLED panel does not light.
    Blank,
}

impl ScreenLevel {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Dim => "dim",
            Self::Blank => "blank",
        }
    }
}

/// How long after the waking finger another one still belongs to it.
const SAME_TOUCH_NS: u64 = 500_000_000;

/// Dims after the chosen time without input and blanks after twice that.
#[derive(Clone, Copy, Debug, Default)]
pub struct ScreenIdle {
    level: ScreenLevel,
    /// Unset until the first turn: the time counts from there, not from reset.
    last_ns: Option<u64>,
    /// The finger slots, a bit each, of a touch that only woke the screen.
    swallowed: u32,
    /// When that touch woke it.
    woke_ns: u64,
}

impl ScreenIdle {
    pub fn level(&self) -> ScreenLevel {
        self.level
    }

    /// `keep`: something on the screen needs to be seen, so the time starts
    /// again.
    pub fn update(&mut self, now_ns: u64, minutes: u32, keep: bool) -> ScreenLevel {
        if keep || minutes == 0 {
            self.wake(now_ns);
            return self.level;
        }
        let after = u64::from(minutes).saturating_mul(60 * 1_000_000_000);
        let idle = now_ns.saturating_sub(*self.last_ns.get_or_insert(now_ns));
        self.level = match () {
            () if idle >= after.saturating_mul(2) => ScreenLevel::Blank,
            () if idle >= after => ScreenLevel::Dim,
            () => ScreenLevel::Normal,
        };
        self.level
    }

    /// Input that is not a touch: a key, a command.
    pub fn wake(&mut self, now_ns: u64) {
        self.last_ns = Some(now_ns);
        self.level = ScreenLevel::Normal;
    }

    /// A finger came down, moved or went up. False: it belongs to a touch that
    /// only woke the screen, and must reach nothing.
    ///
    /// A release can be lost (a controller reset, a full queue), so nothing
    /// waits for one: a finger that comes down again is a new touch, and only
    /// fingers that arrive with the waking one are swallowed beside it.
    pub fn touch(&mut self, now_ns: u64, slot: u8, down: bool, up: bool) -> bool {
        let dark = self.level != ScreenLevel::Normal;
        self.wake(now_ns);
        let finger = 1u32 << u32::from(slot.min(31));
        if down {
            if dark {
                self.swallowed = finger;
                self.woke_ns = now_ns;
                return false;
            }
            let with_it = self.swallowed != 0
                && self.swallowed & finger == 0
                && now_ns.saturating_sub(self.woke_ns) < SAME_TOUCH_NS;
            self.swallowed &= !finger;
            if with_it {
                self.swallowed |= finger;
            }
            return !with_it;
        }
        let passes = self.swallowed & finger == 0;
        if up {
            self.swallowed &= !finger;
        }
        passes
    }
}

/// Makes what is drawn darker, or black, in place. Only the framebuffer's
/// bytes change: the panel is told nothing.
pub fn shade(fb: &mut dyn Framebuffer, level: ScreenLevel) {
    let info = fb.info();
    if level == ScreenLevel::Normal {
        return;
    }
    let pixels = fb.pixels_mut();
    match (level, info.format) {
        (ScreenLevel::Blank, _) => match info.format {
            PixelFormat::Rgb565 | PixelFormat::Xrgb2101010 => pixels.fill(0),
            // The fourth byte stays, whatever the panel makes of it.
            _ => pixels.chunks_exact_mut(4).for_each(|p| p[..3].fill(0)),
        },
        (_, PixelFormat::Rgb565) => pixels.chunks_exact_mut(2).for_each(|p| {
            let v = (u16::from_le_bytes([p[0], p[1]]) >> 2) & 0x39e7;
            p.copy_from_slice(&v.to_le_bytes());
        }),
        (_, PixelFormat::Xrgb2101010) => pixels.chunks_exact_mut(4).for_each(|p| {
            let v = (u32::from_le_bytes([p[0], p[1], p[2], p[3]]) >> 2) & 0x0FF3_FCFF;
            p.copy_from_slice(&v.to_le_bytes());
        }),
        _ => pixels
            .chunks_exact_mut(4)
            .for_each(|p| p[..3].iter_mut().for_each(|b| *b >>= 2)),
    }
    fb.present(Rect {
        x: 0,
        y: 0,
        w: info.width,
        h: info.height,
    });
}

// -------------------------------------------------------------- profiles

/// A set of the settings that exist, under one name. No profile touches a
/// clock, the pause between turns or a guard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    BatterySaver,
    Balanced,
    Performance,
    Benchmark,
    Recovery,
}

/// What a profile sets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProfileValues {
    pub workers: usize,
    pub screen_minutes: u32,
    pub telemetry_ms: u32,
}

impl Profile {
    pub const ALL: [Profile; 5] = [
        Profile::BatterySaver,
        Profile::Balanced,
        Profile::Performance,
        Profile::Benchmark,
        Profile::Recovery,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::BatterySaver => "battery saver",
            Self::Balanced => "balanced",
            Self::Performance => "performance",
            Self::Benchmark => "benchmark",
            Self::Recovery => "recovery",
        }
    }

    /// `all`: the workers this boot has.
    pub fn values(self, all: usize) -> ProfileValues {
        let all = all.max(1);
        let (workers, screen_minutes, telemetry_ms) = match self {
            Self::BatterySaver => (all.div_ceil(2), 1, 2000),
            Self::Balanced => (all, 5, 500),
            Self::Performance => (all, 15, 1000),
            Self::Benchmark => (all, 0, 500),
            Self::Recovery => (1, 5, 1000),
        };
        ProfileValues {
            workers,
            screen_minutes,
            telemetry_ms,
        }
    }

    /// The profile these settings are, if any.
    pub fn of(values: ProfileValues, all: usize) -> Option<Profile> {
        Self::ALL.into_iter().find(|p| p.values(all) == values)
    }
}

// ------------------------------------------------------------------ heat

/// What the temperature readings come to. It is shown and recorded; the
/// thermal guard, its stop and the watchdog act on their own and take nothing
/// from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Heat {
    Normal,
    Warm,
    Hot,
    Critical,
    SensorLost,
}

/// A state is left only this far below where it was entered.
pub const HEAT_HYSTERESIS_MC: i32 = 3_000;

impl Heat {
    pub fn name(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Warm => "warm",
            Self::Hot => "hot",
            Self::Critical => "critical",
            Self::SensorLost => "sensor lost",
        }
    }

    /// Warm from 10 C under the stop, hot from 5 C under, critical at it.
    fn level(temp_mc: i32, stop_mc: i32) -> u8 {
        match () {
            () if temp_mc >= stop_mc => 3,
            () if temp_mc >= stop_mc.saturating_sub(5_000) => 2,
            () if temp_mc >= stop_mc.saturating_sub(10_000) => 1,
            () => 0,
        }
    }
}

/// [`Heat`] over time.
#[derive(Clone, Copy, Debug)]
pub struct HeatTracker {
    state: Heat,
    /// The level of the last reading there was: kept across a lost sensor, so
    /// that it does not come back cooler than it left.
    level: u8,
}

impl Default for HeatTracker {
    fn default() -> Self {
        Self {
            state: Heat::SensorLost,
            level: 0,
        }
    }
}

impl HeatTracker {
    pub fn state(&self) -> Heat {
        self.state
    }

    /// The next reading, `None` or nonsense for a sensor that gave none. The
    /// new state, if it changed.
    pub fn update(&mut self, reading: Option<i32>, stop_mc: i32) -> Option<Heat> {
        let reading = reading.filter(|t| (-40_000..=200_000).contains(t));
        let state = match reading {
            None => Heat::SensorLost,
            Some(t) => {
                let now = Heat::level(t, stop_mc);
                let held = Heat::level(t.saturating_add(HEAT_HYSTERESIS_MC), stop_mc);
                self.level = now.max(held.min(self.level));
                [Heat::Normal, Heat::Warm, Heat::Hot, Heat::Critical][usize::from(self.level)]
            }
        };
        let changed = state != self.state;
        self.state = state;
        changed.then_some(state)
    }
}

// ---------------------------------------------------------------- ending

/// The longest a restart waits for files on their way.
pub const END_WAIT_NS: u64 = 3_000_000_000;

/// What the loop does next on the way to a restart.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndStep {
    /// Keep turning: files are on their way.
    Wait,
    /// End what is still open, flush, and restart.
    Finish,
}

/// The wait for transfers, which has an end.
#[derive(Clone, Copy, Debug)]
pub struct Ending {
    from_ns: u64,
    until_ns: u64,
}

impl Ending {
    pub fn new(now_ns: u64) -> Self {
        Self {
            from_ns: now_ns,
            until_ns: now_ns.saturating_add(END_WAIT_NS),
        }
    }

    /// Whether this is the turn in which the restart was asked for.
    pub fn began_at(&self, now_ns: u64) -> bool {
        self.from_ns == now_ns
    }

    /// `asked_again`: the person or the computer does not want to wait.
    pub fn step(&self, now_ns: u64, transferring: bool, asked_again: bool) -> EndStep {
        match transferring && !asked_again && now_ns < self.until_ns {
            true => EndStep::Wait,
            false => EndStep::Finish,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use platform_api::FramebufferInfo;

    const S: u64 = 1_000_000_000;

    #[test]
    fn the_loop_waits_only_when_nothing_has_happened_for_a_while() {
        let mut off = IdleGate::new(false);
        assert!(!off.turn(100 * S, false));
        let mut gate = IdleGate::new(true);
        assert!(!gate.turn(10 * S, true));
        assert!(!gate.turn(10 * S + IDLE_HOLD_NS - 1, false));
        assert!(gate.turn(10 * S + IDLE_HOLD_NS, false));
        // Any work leaves the wait at once, and the hold begins again.
        assert!(!gate.turn(20 * S, true));
        assert!(!gate.turn(20 * S + 1, false));
        gate.waited(7);
        gate.waited(5);
        assert_eq!(gate.totals(), (2, 12));
    }

    #[test]
    fn the_screen_dims_then_blanks_and_the_waking_touch_does_nothing_else() {
        let mut screen = ScreenIdle::default();
        for (at, level) in [
            (0, ScreenLevel::Normal),
            (59, ScreenLevel::Normal),
            (60, ScreenLevel::Dim),
            (119, ScreenLevel::Dim),
            (120, ScreenLevel::Blank),
        ] {
            assert_eq!(screen.update(at * S, 1, false), level, "{at}");
        }
        // A first look late after reset does not find it idle already.
        let mut late = ScreenIdle::default();
        assert_eq!(late.update(999 * S, 1, false), ScreenLevel::Normal);
        // Two fingers: neither reaches anything, to the last one up.
        assert!(!screen.touch(130 * S, 0, true, false));
        assert_eq!(screen.level(), ScreenLevel::Normal);
        assert!(!screen.touch(130 * S, 1, true, false));
        assert!(!screen.touch(130 * S, 0, false, false));
        assert!(!screen.touch(130 * S, 0, false, true));
        assert!(!screen.touch(130 * S, 1, false, true));
        assert!(screen.touch(131 * S, 0, true, false));
        assert!(screen.touch(131 * S, 0, false, true));
        // Something to be seen: never dark, and the time starts after it.
        assert_eq!(screen.update(1000 * S, 1, true), ScreenLevel::Normal);
        assert_eq!(screen.update(1059 * S, 1, false), ScreenLevel::Normal);
        assert_eq!(screen.update(1060 * S, 1, false), ScreenLevel::Dim);
        assert_eq!(screen.update(9000 * S, 0, false), ScreenLevel::Normal);
    }

    /// A screen woken at 130 s by a finger whose release never arrives.
    fn woken_by(slot: u8) -> ScreenIdle {
        let mut screen = ScreenIdle::default();
        screen.update(0, 1, false);
        screen.update(130 * S, 1, false);
        assert!(!screen.touch(130 * S, slot, true, false));
        screen
    }

    #[test]
    fn a_lost_release_does_not_swallow_touches_for_ever() {
        // A repeated down on the same finger: its release was lost.
        let mut screen = woken_by(0);
        assert!(screen.touch(131 * S, 0, true, false));
        assert!(screen.touch(131 * S, 0, false, true));
        // The lost finger is another one than all later ones.
        let mut screen = woken_by(1);
        assert!(screen.touch(132 * S, 0, true, false));
        assert!(screen.touch(132 * S, 0, false, true));
        // A second finger that comes with the waking one is swallowed too.
        let mut screen = woken_by(0);
        assert!(!screen.touch(130 * S + S / 10, 1, true, false));
        assert!(!screen.touch(131 * S, 1, false, true));
        assert!(!screen.touch(131 * S, 0, false, true));
        assert!(screen.touch(132 * S, 0, true, false));
        // Lost, and dark again: the next touch wakes, the one after passes.
        let mut screen = woken_by(0);
        screen.update(300 * S, 1, false);
        assert!(!screen.touch(300 * S, 0, true, false));
        assert!(!screen.touch(300 * S, 0, false, true));
        assert!(screen.touch(301 * S, 0, true, false));
    }

    struct Fb(Vec<u8>, PixelFormat);

    impl Framebuffer for Fb {
        fn info(&self) -> FramebufferInfo {
            FramebufferInfo {
                width: 2,
                height: 1,
                stride_bytes: 8,
                format: self.1,
            }
        }
        fn pixels_mut(&mut self) -> &mut [u8] {
            &mut self.0
        }
        fn present(&mut self, _: Rect) {}
    }

    use alloc::vec::Vec;

    #[test]
    fn shading_darkens_the_colours_and_keeps_the_fourth_byte() {
        let pixels = alloc::vec![200, 100, 40, 255, 4, 8, 12, 0];
        let mut fb = Fb(pixels.clone(), PixelFormat::Xrgb8888);
        shade(&mut fb, ScreenLevel::Normal);
        assert_eq!(fb.0, pixels);
        shade(&mut fb, ScreenLevel::Dim);
        assert_eq!(fb.0, [50, 25, 10, 255, 1, 2, 3, 0]);
        shade(&mut fb, ScreenLevel::Blank);
        assert_eq!(fb.0, [0, 0, 0, 255, 0, 0, 0, 0]);
        let mut fb = Fb(alloc::vec![0xff, 0xff, 0, 0], PixelFormat::Rgb565);
        shade(&mut fb, ScreenLevel::Dim);
        assert_eq!(fb.0, [0xe7, 0x39, 0, 0]);
    }

    #[test]
    fn profiles_set_only_what_exists_and_are_told_apart() {
        for p in Profile::ALL {
            assert_eq!(Profile::of(p.values(8), 8), Some(p));
            assert!((1..=8).contains(&p.values(8).workers));
            assert!(SCREEN_MINUTES.contains(&p.values(8).screen_minutes));
        }
    }

    /// The states a curve goes through, with the stop at 70 C.
    fn states(curve: &[Option<i32>]) -> Vec<Heat> {
        let mut tracker = HeatTracker::default();
        let changes = curve.iter().filter_map(|&t| tracker.update(t, 70_000));
        changes.collect()
    }

    fn degrees(curve: &[i32]) -> Vec<Option<i32>> {
        curve.iter().map(|&c| Some(c * 1000)).collect()
    }

    #[test]
    fn heat_states_rise_at_once_and_fall_with_hysteresis() {
        use Heat::*;
        assert_eq!(
            states(&degrees(&[40, 59, 60, 59, 61, 58, 57, 56, 60])),
            [Normal, Warm, Normal, Warm]
        );
        assert_eq!(
            states(&degrees(&[50, 66, 64, 63, 62, 70, 68, 67, 66, 40])),
            [Normal, Hot, Critical, Hot, Normal]
        );
        // The run that the guard stopped on a rapid rise (phase 23): 42.2 to
        // 50.4 C. Far from any state: the guard acts on its own.
        let recorded: Vec<Option<i32>> = (0..10).map(|i| Some(42_200 + i * 8_200 / 9)).collect();
        assert_eq!(states(&recorded), [Normal]);
    }

    #[test]
    fn a_lost_or_nonsense_sensor_is_its_own_state_and_cools_nothing() {
        use Heat::*;
        assert_eq!(HeatTracker::default().state(), SensorLost);
        let mut curve = degrees(&[50, 66]);
        curve.extend([None, Some(i32::MAX), Some(64_000), None, Some(40_000)]);
        assert_eq!(
            states(&curve),
            [Normal, Hot, SensorLost, Hot, SensorLost, Normal]
        );
    }

    #[test]
    fn a_restart_waits_for_transfers_but_not_for_ever() {
        let ending = Ending::new(5 * S);
        assert_eq!(ending.step(5 * S, false, false), EndStep::Finish);
        assert_eq!(ending.step(6 * S, true, false), EndStep::Wait);
        assert_eq!(ending.step(6 * S, true, true), EndStep::Finish);
        assert_eq!(
            ending.step(5 * S + END_WAIT_NS, true, false),
            EndStep::Finish
        );
    }
}
