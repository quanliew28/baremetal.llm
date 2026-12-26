//! The running GPU as `gpu_runner`'s device.

extern crate alloc;

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::time::Duration;

use adreno::bringup::{CpParams, Ready};
use adreno::bus::Bus;
use adreno::registers::A650_CHIP_ID;
use adreno::DeviceAddr;
use gpu_runner::gpu::{self, Zones};

use super::memory::ARENA_VA;

const PAGE: usize = 4096;
/// A submission that takes longer has hung.
const TIMEOUT_US: u64 = 1_000_000;

/// Submissions between two looks at the temperature, a submission of a longer
/// prompt chunk counting for as many as the chunks of 16 it stands for.
const LOOK_EVERY: u32 = 256;
/// From here the GPU runs slower, well before `gpu_runner` turns it off (65 C),
/// until it is this cool again.
const SLOW_AT_MC: i32 = 62_000;
const FAST_AT_MC: i32 = 58_000;
/// With [`Device::pace_in_steps`]: from [`SLOW_AT_MC`] only down to this level,
/// and to half from here.
const MID_LEVEL: u32 = 5;
const HALF_AT_MC: i32 = 63_500;
/// Speed levels, 0 (off) included.
const LEVELS: usize = adreno::a650::GX_LEVELS.len();

/// The speed for the next submissions: `top`, less when hot. In one step to
/// half of it, or with `steps` to [`MID_LEVEL`] first. It only goes back up
/// once the GPU is down to [`FAST_AT_MC`].
fn pace(now: u32, top: u32, mc: Option<i32>, steps: bool) -> u32 {
    let slow = (top / 2).max(1);
    let (mid, half_at) = match steps {
        true => (top.min(MID_LEVEL).max(slow), HALF_AT_MC),
        false => (slow, SLOW_AT_MC),
    };
    match mc {
        Some(t) if t >= half_at => slow,
        Some(t) if t >= SLOW_AT_MC && now != slow => mid,
        Some(t) if t >= SLOW_AT_MC => slow,
        Some(t) if t <= FAST_AT_MC => top,
        // Between the two it stays; from rest it starts fast.
        _ if now == slow || now == mid => now,
        _ => top,
    }
}

/// When the next look at the temperature is due.
#[derive(Debug, Default)]
struct Looks {
    since: u32,
}

impl Looks {
    /// Count a submission of `weight`. True: look before submitting it. What
    /// is over [`LOOK_EVERY`] counts towards the look after.
    fn submit(&mut self, weight: u32) -> bool {
        let due = self.since >= LOOK_EVERY;
        if due {
            self.since -= LOOK_EVERY;
        }
        self.since = self.since.saturating_add(weight);
        due
    }

    /// Look before the next submission.
    fn now(&mut self) {
        self.since = LOOK_EVERY;
    }
}

/// What the GPU did at each speed level since the device was made. Read-only
/// bookkeeping: nothing decides anything by it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Levels {
    pub changes: u64,
    pub submissions: [u64; LEVELS],
    /// The GPU's own busy time, when the runner records it.
    pub busy: [Duration; LEVELS],
    /// The highest reading this device looked at.
    pub max_mc: Option<i32>,
    /// Whether [`Device::pace_in_steps`] was on.
    pub steps: bool,
}

impl core::fmt::Display for Levels {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let pace = if self.steps { "steps" } else { "half" };
        write!(
            f,
            "pace={pace} changes={} max_mc={:?}",
            self.changes, self.max_mc
        )?;
        // `level:submissions/busy_ms`, for the levels that ran.
        for (level, (&n, busy)) in self.submissions.iter().zip(self.busy).enumerate() {
            if n != 0 {
                write!(f, " l{level}={n}/{}ms", busy.as_millis())?;
            }
        }
        Ok(())
    }
}

/// Ask until the submission begun at `start` has completed, and return how
/// long that took. `ask` gives whether it has, and the time of asking, in
/// microseconds. An error after [`TIMEOUT_US`].
fn wait(start: u64, mut ask: impl FnMut() -> Result<(bool, u64), String>) -> Result<u64, String> {
    loop {
        let (passed, now) = ask()?;
        let took = now.saturating_sub(start);
        if passed {
            return Ok(took);
        }
        if took > TIMEOUT_US {
            return Err("no completion within a second".into());
        }
        core::hint::spin_loop();
    }
}

/// Copy `words` from the arena, which the CPU maps non-cacheable: every load
/// is its own trip to memory, so they are as wide as they can be, 128 bytes a
/// turn in four pairs that may be in flight together. `memcpy` loads 8 bytes
/// at a time, which read the GPU's outputs at 0.6 GB/s on the phone.
///
/// # Safety
/// `from` must be 4-byte aligned and readable, `to` writable, for `words`
/// words each, not overlapping; nothing may be writing `from`. Unaligned
/// stores of 16 bytes must be allowed (Normal memory, `SCTLR_EL1.A` clear).
unsafe fn copy_uncached(mut from: *const u32, mut to: *mut u32, mut words: usize) {
    // Whole 16-byte loads: no load crosses a line or the end of the buffer.
    while words > 0 && !from.addr().is_multiple_of(16) {
        // SAFETY: a word is left, of the caller's `words`.
        unsafe {
            to.write_unaligned(from.read());
            (from, to) = (from.add(1), to.add(1));
        }
        words -= 1;
    }
    #[cfg(target_arch = "aarch64")]
    if words >= 32 {
        // SAFETY: `turns * 32` words are left, so every load and store is
        // within what the caller gave; the registers are declared.
        unsafe {
            core::arch::asm!(
                "2:",
                "ldp q0, q1, [{from}]",
                "ldp q2, q3, [{from}, #32]",
                "ldp q4, q5, [{from}, #64]",
                "ldp q6, q7, [{from}, #96]",
                "add {from}, {from}, #128",
                "stp q0, q1, [{to}]",
                "stp q2, q3, [{to}, #32]",
                "stp q4, q5, [{to}, #64]",
                "stp q6, q7, [{to}, #96]",
                "add {to}, {to}, #128",
                "subs {turns}, {turns}, #1",
                "b.ne 2b",
                from = inout(reg) from,
                to = inout(reg) to,
                turns = inout(reg) words / 32 => _,
                out("v0") _, out("v1") _, out("v2") _, out("v3") _,
                out("v4") _, out("v5") _, out("v6") _, out("v7") _,
                options(nostack),
            );
        }
        words %= 32;
    }
    // SAFETY: the words left of the caller's.
    unsafe { core::ptr::copy_nonoverlapping(from.cast::<u8>(), to.cast::<u8>(), 4 * words) };
}

/// A span: its place, and the number it was made with.
type Span = (u32, usize, usize);

/// Whole pages of the arena, first fit. A buffer's handle holds its slot and
/// the number it was made with, which no other buffer of this boot gets, so a
/// handle kept past [`Spans::clear`] or `free` is caught.
#[derive(Default)]
struct Spans {
    slots: Vec<Option<Span>>,
    made: u32,
}

impl Spans {
    fn take(&mut self, bytes: usize, room: usize) -> Option<usize> {
        let len = bytes.max(1).checked_next_multiple_of(PAGE)?;
        let mut used: Vec<_> = self.slots.iter().flatten().map(|s| (s.1, s.2)).collect();
        used.sort_unstable();
        let mut at = 0;
        for (start, size) in used {
            if start - at >= len {
                break;
            }
            at = start + size;
        }
        if at.checked_add(len)? > room {
            return None;
        }
        // Numbers run out after 4 thousand million buffers: then none is made.
        self.made = self.made.checked_add(1)?;
        self.slots.push(Some((self.made, at, len)));
        Some((self.made as usize) << 32 | (self.slots.len() - 1))
    }
    /// The start and length of `buf`; panics on a stale handle.
    fn get(&self, buf: usize) -> (usize, usize) {
        let span = self.slots.get(buf & 0xffff_ffff).copied().flatten();
        match span {
            Some((n, start, len)) if n as usize == buf >> 32 => (start, len),
            _ => panic!("stale GPU buffer"),
        }
    }
    fn free(&mut self, buf: usize) -> bool {
        match self.slots.get_mut(buf & 0xffff_ffff) {
            Some(slot) if slot.is_some_and(|s| s.0 as usize == buf >> 32) => {
                *slot = None;
                true
            }
            _ => false,
        }
    }
    fn clear(&mut self) {
        self.slots.clear();
    }
    fn used(&self) -> usize {
        self.slots.iter().flatten().map(|s| s.2).sum()
    }
}

/// The bus and queue of a GPU that came up, and the arena both sides see.
#[allow(missing_debug_implementations)]
pub struct Device<'d, 'c, B: Bus> {
    pub bus: &'d mut B,
    pub ready: Ready<'c>,
    cp: &'d CpParams<'c>,
    arena: usize,
    room: usize,
    spans: Spans,
    /// Fence and start time of what runs.
    running: Option<(u32, u64)>,
    /// A submission failed: it may still write memory.
    lost: bool,
    /// The chosen speed level, the present one, and submissions since the
    /// last look at the temperature.
    top: u32,
    level: u32,
    looks: Looks,
    /// [`gpu::Device::pace_weight`] of the next submission.
    weight: u32,
    levels: Levels,
    sensor: fn() -> Option<i32>,
}

impl<'d, 'c, B: Bus> Device<'d, 'c, B> {
    /// `level` is the speed the GPU runs at.
    ///
    /// # Safety
    /// `arena` must be `room` bytes of mapped memory that nothing else
    /// uses, visible to the GPU at [`ARENA_VA`] without cache maintenance.
    pub unsafe fn new(
        bus: &'d mut B,
        ready: Ready<'c>,
        cp: &'d CpParams<'c>,
        arena: usize,
        room: usize,
        level: u32,
    ) -> Self {
        Device {
            bus,
            ready,
            cp,
            arena,
            room,
            spans: Spans::default(),
            running: None,
            lost: false,
            top: level,
            level,
            looks: Looks::default(),
            weight: 1,
            levels: Levels::default(),
            sensor: super::temperature,
        }
    }

    fn set_level(&mut self, level: u32) -> Result<(), String> {
        if level != self.level {
            self.ready
                .speed(self.bus, level)
                .map_err(|e| format!("speed: {e:?}"))?;
            self.level = level;
            self.levels.changes += 1;
        }
        Ok(())
    }

    /// Slow down in two steps when hot (level 5 from 62 C, half from 63.5 C)
    /// in place of one. The limits that stop the GPU are not this type's.
    pub fn pace_in_steps(&mut self, on: bool) {
        self.levels.steps = on;
    }

    /// The counts since the device was made.
    pub fn levels(&self) -> Levels {
        self.levels
    }

    /// Read the sensors and keep the highest value seen.
    fn look(&mut self) -> Option<i32> {
        let mc = (self.sensor)();
        self.levels.max_mc = self.levels.max_mc.max(mc);
        mc
    }

    /// Run at `level` from now on.
    pub fn speed(&mut self, level: u32) -> Result<(), String> {
        self.top = level;
        self.set_level(level)
    }

    /// Run slowly until the next submission: for the time between replies.
    pub fn rest(&mut self) -> Result<(), String> {
        if self.running.is_some() || self.lost {
            return Ok(());
        }
        self.looks.now();
        self.set_level(1)
    }

    /// CPU address of `len` words of `buf`; panics outside it.
    ///
    /// **The barrier rule.** The arena is non-cacheable on both sides, so no
    /// cache is maintained, but order is. CPU writes reach the GPU because
    /// `kick` issues a barrier before the write pointer moves: a write has
    /// none of its own, and nothing may start the GPU another way. GPU writes
    /// reach the CPU because its caches are flushed before the fence and `end`
    /// issues a barrier after the fence is seen: nothing is read before that.
    fn at(&self, buf: usize, at: usize, len: usize) -> usize {
        assert!(self.running.is_none() && !self.lost, "the GPU may be busy");
        let (start, size) = self.spans.get(buf);
        assert!(at.checked_add(len).is_some_and(|end| end <= size / 4));
        self.arena + start + 4 * at
    }
}

impl<B: Bus> gpu::Device for Device<'_, '_, B> {
    type Buf = usize;

    fn chip_id(&self) -> u32 {
        A650_CHIP_ID
    }
    fn free_bytes(&self) -> Option<u64> {
        Some((self.room - self.spans.used()) as u64)
    }
    fn alloc(&mut self, words: usize) -> Result<usize, String> {
        words
            .checked_mul(4)
            .and_then(|bytes| self.spans.take(bytes, self.room))
            .ok_or_else(|| String::from("the GPU arena is full"))
    }
    fn free(&mut self, buf: usize) -> bool {
        if self.running.is_some() || self.lost {
            return false;
        }
        self.spans.free(buf)
    }
    fn hung(&self) -> bool {
        self.lost
    }
    fn free_all(&mut self) -> bool {
        if self.running.is_some() || self.lost {
            return false;
        }
        self.spans.clear();
        true
    }
    fn addr(&self, buf: usize) -> DeviceAddr {
        DeviceAddr(ARENA_VA + self.spans.get(buf).0 as u64)
    }
    fn words(&self, buf: usize) -> usize {
        self.spans.get(buf).1 / 4
    }
    fn write(&mut self, buf: usize, at: usize, data: &[u32]) {
        let to = self.at(buf, at, data.len()) as *mut u32;
        // SAFETY: in bounds of a live span (checked by `at`), aligned, and the
        // GPU is idle; `data` is not in the arena, which only this type hands
        // out by index.
        unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), to, data.len()) };
    }
    fn read(&self, buf: usize, at: usize, data: &mut [u32]) {
        let from = self.at(buf, at, data.len()) as *const u32;
        // SAFETY: as in `write`, and the arena is Normal memory on a CPU with
        // alignment checks off (`mmu`). The fence of the last submission was
        // seen, and a barrier followed it.
        unsafe { copy_uncached(from, data.as_mut_ptr(), data.len()) };
    }
    fn read_f32(&mut self, buf: usize, at: usize, data: &mut [f32]) {
        let from = self.at(buf, at, data.len()) as *const u32;
        // SAFETY: as in `read`; any 32 bits are an `f32`.
        unsafe { copy_uncached(from, data.as_mut_ptr().cast(), data.len()) };
    }
    fn begin(&mut self, ib: usize, dwords: usize) -> Result<(), String> {
        if self.running.is_some() || self.lost {
            return Err("an earlier submission has not completed".into());
        }
        if self.looks.submit(core::mem::replace(&mut self.weight, 1)) {
            let mc = self.look();
            self.set_level(pace(self.level, self.top, mc, self.levels.steps))?;
        }
        let addr = self.addr(ib);
        // Set until the GPU has taken it: a failure leaves the outcome open.
        self.lost = true;
        let start = self.bus.now_us();
        let seq = self
            .ready
            .submit(self.bus, self.cp, addr, dwords as u32)
            .map_err(|e| format!("submit: {e:?}"))?;
        self.running = Some((seq, start));
        self.lost = false;
        if let Some(n) = self.levels.submissions.get_mut(self.level as usize) {
            *n += 1;
        }
        Ok(())
    }
    fn end(&mut self) -> Result<Duration, String> {
        let (seq, start) = self.running.take().ok_or("nothing was submitted")?;
        self.lost = true;
        let (bus, ready, cp) = (&mut *self.bus, &mut self.ready, self.cp);
        let took = wait(start, || {
            let passed = ready
                .passed(bus, cp, seq)
                .map_err(|e| format!("fence: {e:?}"))?;
            Ok((passed, bus.now_us()))
        })?;
        self.bus.barrier();
        self.lost = false;
        Ok(Duration::from_micros(took))
    }
    fn pace_weight(&mut self, weight: u32) {
        self.weight = weight.max(1);
    }
    fn ran(&mut self, busy: Duration) {
        if let Some(sum) = self.levels.busy.get_mut(self.level as usize) {
            *sum += busy;
        }
    }
    fn zones(&mut self) -> Zones {
        alloc::vec![self.look().map(i64::from)]
    }
    fn clock_hz(&self) -> Option<u64> {
        None
    }
    fn max_clock(&mut self, _: bool) -> Result<(), String> {
        Err("the speed is set with `Ready::speed`".into())
    }
    fn now(&mut self) -> Duration {
        Duration::from_micros(self.bus.now_us())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern crate std;

    #[test]
    fn a_hot_gpu_slows_until_it_is_cool() {
        // Temperatures one after another, and the level after each without and
        // with the steps.
        let mut at = [1, 1]; // at rest
        for (mc, half, steps) in [
            (50_000, 7, 7),
            (60_000, 7, 7),
            (61_999, 7, 7),
            (62_000, 3, 5),
            (60_000, 3, 5),
            (63_499, 3, 5),
            (63_500, 3, 3),
            (62_500, 3, 3),
            (58_001, 3, 3),
            (58_000, 7, 7),
            (60_000, 7, 7),
            (64_999, 3, 3),
            (58_000, 7, 7),
        ] {
            at = [
                pace(at[0], 7, Some(mc), false),
                pace(at[1], 7, Some(mc), true),
            ];
            assert_eq!(at, [half, steps], "{mc}");
        }
        for steps in [false, true] {
            assert_eq!(pace(1, 1, Some(70_000), steps), 1);
            assert_eq!(pace(1, 7, None, steps), 7);
            // A boot at a lower speed never gets a higher one from the pacing.
            for top in 1..8 {
                for mc in [50_000, 60_000, 62_000, 63_500, 70_000] {
                    assert!(pace(1, top, Some(mc), steps) <= top);
                }
            }
        }
    }

    #[test]
    fn the_pacing_leaves_the_start_and_stop_limits_alone() {
        use gpu_runner::heat::{RUN_LIMIT_MC, START_LIMIT_MC};
        assert_eq!((START_LIMIT_MC, RUN_LIMIT_MC), (60_000, 65_000));
        assert!(i64::from(HALF_AT_MC) < RUN_LIMIT_MC);
    }

    /// The same warming read with chunks of 16, 32 and 64: a submission of a
    /// longer chunk takes as much longer, and counts as much more, so the look
    /// that slows the GPU comes within the same time.
    #[test]
    fn a_longer_chunk_is_looked_at_as_often_in_time() {
        // Microseconds of a submission at 16 tokens; hot from `HOT`.
        const ONE: u64 = 4_000;
        const HOT: u64 = 10_000_000;
        let slowed = |chunk: u32| {
            let (mut looks, mut at, mut level) = (Looks::default(), 0, 7);
            loop {
                if looks.submit(chunk / 16) {
                    let mc = if at >= HOT { 62_000 } else { 50_000 };
                    level = pace(level, 7, Some(mc), false);
                    if level < 7 {
                        return at;
                    }
                }
                at += ONE * u64::from(chunk / 16);
            }
        };
        let interval = u64::from(LOOK_EVERY) * ONE;
        let sixteen = slowed(16);
        assert!(sixteen >= HOT && sixteen <= HOT + interval);
        for chunk in [32, 64] {
            // The same submission boundary, or the one the longer one ends at.
            let late = slowed(chunk).abs_diff(sixteen);
            assert!(late <= ONE * u64::from(chunk / 16), "{chunk}: {late}");
        }
    }

    /// At weight 1 the looks come where counting submissions put them: before
    /// the 257th and every 256th after, and before the first after a rest.
    #[test]
    fn a_chunk_of_16_is_looked_at_as_before() {
        let mut looks = Looks::default();
        let at: alloc::vec::Vec<usize> = (0..800).filter(|_| looks.submit(1)).collect();
        assert_eq!(at, [256, 512, 768]);
        looks.now();
        assert!(looks.submit(1));
        assert!(!looks.submit(1));
    }

    #[test]
    fn a_submission_has_one_second() {
        let mut at = 500;
        let done = wait(500, || {
            at += 1000;
            Ok((at >= 500 + TIMEOUT_US, at))
        });
        assert_eq!(done, Ok(TIMEOUT_US));
        let mut asked = 0;
        let hung = wait(500, || {
            asked += 1;
            Ok((false, 500 + asked))
        });
        assert_eq!(hung.unwrap_err(), "no completion within a second");
        assert_eq!(asked, TIMEOUT_US + 1);
        assert_eq!(wait(0, || Err("fence".into())).unwrap_err(), "fence");
    }

    #[test]
    fn the_level_line_names_the_levels_that_ran() {
        let mut l = Levels {
            changes: 3,
            max_mc: Some(63_000),
            ..Levels::default()
        };
        (l.submissions[7], l.busy[7]) = (400, Duration::from_millis(1200));
        (l.submissions[3], l.busy[3]) = (2, Duration::from_millis(9));
        assert_eq!(
            alloc::format!("{l}"),
            "pace=half changes=3 max_mc=Some(63000) l3=2/9ms l7=400/1200ms"
        );
    }

    #[test]
    fn an_uncached_copy_takes_exactly_the_words_asked_for() {
        #[repr(align(16))]
        struct Aligned([u32; 160]);
        let from = Aligned(core::array::from_fn(|i| i as u32 + 1));
        for start in 0..5 {
            for to_at in 0..4 {
                for words in [0, 1, 3, 4, 31, 32, 33, 63, 64, 65, 96, 150] {
                    let mut to = [0u32; 160];
                    // SAFETY: both ranges lie in the arrays.
                    unsafe {
                        copy_uncached(
                            from.0.as_ptr().add(start),
                            to.as_mut_ptr().add(to_at),
                            words,
                        );
                    }
                    assert_eq!(to[to_at..to_at + words], from.0[start..start + words]);
                    let outside = to[..to_at].iter().chain(&to[to_at + words..]);
                    assert!(outside.copied().all(|w| w == 0), "{start} {to_at} {words}");
                }
            }
        }
    }

    #[test]
    fn spans_do_not_overlap_and_are_reused() {
        let mut s = Spans::default();
        let a = s.take(1, 4 * PAGE).unwrap();
        let b = s.take(2 * PAGE, 4 * PAGE).unwrap();
        assert_eq!((s.get(a), s.get(b)), ((0, PAGE), (PAGE, 2 * PAGE)));
        assert_eq!(s.take(2 * PAGE, 4 * PAGE), None);
        assert!(s.free(a));
        assert!(!s.free(a), "freed once");
        let c = s.take(PAGE, 4 * PAGE).unwrap();
        assert_eq!(s.get(c), (0, PAGE));
        assert_ne!(a, c);
        assert_eq!(s.used(), 3 * PAGE);
    }

    #[test]
    #[should_panic(expected = "stale GPU buffer")]
    fn a_handle_from_before_the_arena_was_emptied_is_caught() {
        let mut s = Spans::default();
        let old = s.take(PAGE, 4 * PAGE).unwrap();
        s.clear();
        // The same slot and place, a new buffer.
        let new = s.take(PAGE, 4 * PAGE).unwrap();
        assert_eq!(s.get(new), (0, PAGE));
        s.get(old);
    }
}
