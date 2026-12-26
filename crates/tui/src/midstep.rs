//! Input while the engine computes.
//!
//! The event loop dispatches input between engine steps, and a step of a large
//! model takes half a second and more. The layer hook of a step gives the main
//! core a short turn: it reads what is new, draws a mark where a finger came
//! down, and leaves every item where the loop will dispatch it after the step.
//! Nothing here reaches the app, the engine or the model.
//!
//! Nothing allocates after [`MidStep::new`], except [`MidStep::report`], which
//! is for the console between steps.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use platform_api::{Framebuffer, InputEvent, Rect};

use crate::input::{InputBackend, InputItem, InputOrigin};

/// Shortest time between two turns inside a step.
pub const POLL_INTERVAL_NS: u64 = 10_000_000;
/// How long a mark stays.
pub const MARK_NS: u64 = 200_000_000;
/// Marks shown at once; a further one replaces the oldest.
const MARKS: usize = 4;
/// Events kept from a source that cannot be looked at without taking them.
const HELD: usize = 64;

const FINE: u64 = 100_000; // 0.1 ms up to 20 ms
const MID: u64 = 1_000_000; // 1 ms up to 200 ms
const COARSE: u64 = 10_000_000; // 10 ms up to 5 s
const FINE_N: usize = 200;
const MID_N: usize = 180;
const COARSE_N: usize = 480;
const BUCKETS: usize = FINE_N + MID_N + COARSE_N + 1;

/// Durations in fixed buckets, so that percentiles need no allocation.
#[derive(Clone, Debug)]
pub struct Histogram {
    buckets: [u32; BUCKETS],
    n: u32,
    max: u64,
}

impl Default for Histogram {
    fn default() -> Self {
        Self {
            buckets: [0; BUCKETS],
            n: 0,
            max: 0,
        }
    }
}

impl Histogram {
    fn index(ns: u64) -> usize {
        let (fine_end, mid_end) = (20_000_000u64, 200_000_000u64);
        let i = if ns < fine_end {
            (ns / FINE) as usize
        } else if ns < mid_end {
            FINE_N + ((ns - fine_end) / MID) as usize
        } else {
            FINE_N + MID_N + ((ns - mid_end) / COARSE).min(COARSE_N as u64) as usize
        };
        i.min(BUCKETS - 1)
    }

    /// Upper edge of bucket `i`.
    fn edge(i: usize) -> u64 {
        if i < FINE_N {
            (i as u64 + 1) * FINE
        } else if i < FINE_N + MID_N {
            20_000_000 + (i - FINE_N + 1) as u64 * MID
        } else {
            200_000_000 + (i - FINE_N - MID_N + 1) as u64 * COARSE
        }
    }

    pub fn record(&mut self, ns: u64) {
        let b = &mut self.buckets[Self::index(ns)];
        *b = b.saturating_add(1);
        self.n = self.n.saturating_add(1);
        self.max = self.max.max(ns);
    }

    pub fn count(&self) -> u32 {
        self.n
    }

    pub fn max(&self) -> u64 {
        self.max
    }

    /// The `p`-th percentile (nearest rank), rounded up to its bucket and
    /// never above the largest value seen. 0 without samples.
    pub fn percentile(&self, p: u32) -> u64 {
        if self.n == 0 {
            return 0;
        }
        let rank = (u64::from(self.n) * u64::from(p)).div_ceil(100).max(1);
        let mut seen = 0u64;
        for (i, &count) in self.buckets.iter().enumerate() {
            seen += u64::from(count);
            if seen >= rank {
                return if i == BUCKETS - 1 {
                    self.max
                } else {
                    Self::edge(i).min(self.max)
                };
            }
        }
        self.max
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    fn json(&self) -> String {
        format!(
            "{{\"n\":{},\"p50\":{},\"p95\":{},\"max\":{}}}",
            self.n,
            self.percentile(50) / 1000,
            self.percentile(95) / 1000,
            self.max / 1000
        )
    }
}

#[derive(Clone, Copy, Debug)]
struct Mark {
    rect: Rect,
    rgb: u32,
    until_ns: u64,
    /// In the pixels now, with what was under it saved.
    drawn: bool,
}

/// Outlines drawn over the app's picture and taken away again. The app does
/// not know of them: [`Marks::lift`] before it renders, [`Marks::put`] after.
#[derive(Debug)]
pub struct Marks {
    side: u32,
    marks: [Option<Mark>; MARKS],
    /// The pixels under each mark, `side * side * 4` bytes apiece.
    under: Vec<u8>,
    next: usize,
}

/// Copies the rows of `rect` between the framebuffer and `saved`.
fn copy_rows(fb: &mut dyn Framebuffer, rect: Rect, saved: &mut [u8], restore: bool) {
    let info = fb.info();
    let bpp = info.format.bytes_per_pixel();
    let stride = info.stride_bytes as usize;
    let len = rect.w as usize * bpp;
    let pixels = fb.pixels_mut();
    for row in 0..rect.h as usize {
        let at = (rect.y as usize + row) * stride + rect.x as usize * bpp;
        let (Some(p), Some(s)) = (
            pixels.get_mut(at..at + len),
            saved.get_mut(row * len..(row + 1) * len),
        ) else {
            return;
        };
        if restore {
            p.copy_from_slice(s);
        } else {
            s.copy_from_slice(p);
        }
    }
}

impl Marks {
    pub fn new(side: u32) -> Self {
        let mut under = Vec::new();
        let bytes = side as usize * side as usize * 4 * MARKS;
        let side = if under.try_reserve_exact(bytes).is_ok() {
            under.resize(bytes, 0);
            side
        } else {
            0
        };
        Self {
            side,
            marks: [None; MARKS],
            under,
            next: 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.marks.iter().all(Option::is_none)
    }

    fn slot_len(&self) -> usize {
        self.side as usize * self.side as usize * 4
    }

    /// Saves what is under slot `i` and draws its outline.
    fn draw(&mut self, fb: &mut dyn Framebuffer, i: usize) {
        let Some(mut mark) = self.marks[i] else {
            return;
        };
        let len = self.slot_len();
        copy_rows(
            fb,
            mark.rect,
            &mut self.under[i * len..(i + 1) * len],
            false,
        );
        let info = fb.info();
        let mut canvas = crate::render::Canvas::new(fb.pixels_mut(), info);
        canvas.rect_outline(mark.rect, (self.side / 10).max(2), mark.rgb);
        mark.drawn = true;
        self.marks[i] = Some(mark);
    }

    /// Takes every mark out of the pixels, newest first, without presenting.
    pub fn lift(&mut self, fb: &mut dyn Framebuffer) {
        let len = self.slot_len();
        for step in 1..=MARKS {
            let i = (self.next + MARKS - step) % MARKS;
            if let Some(mark) = &mut self.marks[i] {
                if mark.drawn {
                    mark.drawn = false;
                    let rect = mark.rect;
                    copy_rows(fb, rect, &mut self.under[i * len..(i + 1) * len], true);
                }
            }
        }
    }

    /// Draws the marks that are still due, oldest first, and presents all
    /// that changed, the places of the expired ones included.
    pub fn put(&mut self, fb: &mut dyn Framebuffer, now_ns: u64) {
        for step in 0..MARKS {
            let i = (self.next + step) % MARKS;
            let Some(mark) = self.marks[i] else {
                continue;
            };
            if mark.until_ns > now_ns {
                self.draw(fb, i);
            } else {
                self.marks[i] = None;
            }
            fb.present(mark.rect);
        }
    }

    /// Marks the point `(x, y)` and presents it.
    pub fn place(&mut self, fb: &mut dyn Framebuffer, x: u32, y: u32, rgb: u32, now_ns: u64) {
        let info = fb.info();
        if self.side == 0 || self.side > info.width || self.side > info.height {
            return;
        }
        let rect = Rect {
            x: x.saturating_sub(self.side / 2).min(info.width - self.side),
            y: y.saturating_sub(self.side / 2).min(info.height - self.side),
            w: self.side,
            h: self.side,
        };
        // A full ring: the oldest goes. Later marks may lie over it, so all
        // of them come off and go back.
        let old = self.marks[self.next].map(|m| m.rect);
        if old.is_some() {
            self.lift(fb);
            self.marks[self.next] = None;
        }
        self.marks[self.next] = Some(Mark {
            rect,
            rgb,
            until_ns: now_ns.saturating_add(MARK_NS),
            drawn: false,
        });
        let new = self.next;
        self.next = (self.next + 1) % MARKS;
        if let Some(old) = old {
            self.put(fb, now_ns);
            fb.present(old);
        } else {
            self.draw(fb, new);
            fb.present(rect);
        }
    }
}

/// A fixed queue of events taken during a step, given back to the loop as a
/// backend of the same origin.
#[derive(Debug)]
pub struct Held {
    events: [Option<InputEvent>; HELD],
    len: usize,
    origin: InputOrigin,
    dropped: u32,
}

impl Held {
    pub fn new(origin: InputOrigin) -> Self {
        Self {
            events: [None; HELD],
            len: 0,
            origin,
            dropped: 0,
        }
    }

    pub fn push(&mut self, event: InputEvent) {
        match self.events.get_mut(self.len) {
            Some(slot) => {
                *slot = Some(event);
                self.len += 1;
            }
            None => self.dropped = self.dropped.saturating_add(1),
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn dropped(&self) -> u32 {
        self.dropped
    }

    pub fn get(&self, i: usize) -> Option<InputEvent> {
        self.events.get(i).copied().flatten()
    }

    pub fn events(&self) -> impl Iterator<Item = InputEvent> + '_ {
        self.events[..self.len].iter().copied().flatten()
    }
}

impl InputBackend for Held {
    fn name(&self) -> &'static str {
        "held"
    }
    fn origin(&self) -> InputOrigin {
        self.origin
    }
    fn poll(&mut self, _now_ns: u64, sink: &mut dyn FnMut(InputItem)) {
        for event in self.events[..self.len].iter_mut() {
            if let Some(event) = event.take() {
                sink(InputItem::Event(event));
            }
        }
        self.len = 0;
    }
}

/// The turns inside steps, and what input costs and how long it waits.
#[derive(Debug)]
pub struct MidStep {
    pub enabled: bool,
    pub marks: Marks,
    /// The marks of the app, while a guest has the picture.
    aside: Option<Marks>,
    next_ns: u64,
    last_read_ns: Option<u64>,
    /// Time between two reads of input while something is computed.
    gap: Histogram,
    /// From the read of an event by the main core to its drawn feedback.
    read_to_draw: Histogram,
    /// The same from the time the source stamped the event (touch: the timer
    /// tick that read the controller).
    sample_to_draw: Histogram,
    polls: u64,
    poll_ns_total: u64,
    poll_ns_max: u64,
}

impl MidStep {
    pub fn new(enabled: bool, mark_side: u32) -> Self {
        Self {
            enabled,
            marks: Marks::new(if enabled { mark_side } else { 0 }),
            aside: None,
            next_ns: 0,
            last_read_ns: None,
            gap: Histogram::default(),
            read_to_draw: Histogram::default(),
            sample_to_draw: Histogram::default(),
            polls: 0,
            poll_ns_total: 0,
            poll_ns_max: 0,
        }
    }

    /// A guest takes the picture (`true`) or gives it back: nothing of the
    /// app, its marks included, is drawn in between.
    pub fn cover(&mut self, on: bool, fb: &mut dyn Framebuffer) {
        if on && self.aside.is_none() {
            self.marks.lift(fb);
            let marks = core::mem::replace(&mut self.marks, Marks::new(0));
            self.aside = Some(marks);
        } else if let (false, Some(mut marks)) = (on, self.aside.take()) {
            marks.marks = [None; MARKS];
            self.marks = marks;
        }
    }

    pub fn is_covered(&self) -> bool {
        self.aside.is_some()
    }

    /// Whether a turn inside a step is due.
    pub fn due(&self, now_ns: u64) -> bool {
        self.enabled && now_ns >= self.next_ns
    }

    /// Input was read at `now_ns` while something was being computed.
    pub fn read_at(&mut self, now_ns: u64) {
        if let Some(last) = self.last_read_ns.replace(now_ns) {
            self.gap.record(now_ns.saturating_sub(last));
        }
    }

    /// Nothing is computed: the time to the next read is not a gap.
    pub fn idle(&mut self) {
        self.last_read_ns = None;
    }

    /// A turn that began at `start_ns` and ended at `end_ns`.
    pub fn polled(&mut self, start_ns: u64, end_ns: u64) {
        self.read_at(start_ns);
        self.next_ns = start_ns.saturating_add(POLL_INTERVAL_NS);
        let took = end_ns.saturating_sub(start_ns);
        self.polls += 1;
        self.poll_ns_total = self.poll_ns_total.saturating_add(took);
        self.poll_ns_max = self.poll_ns_max.max(took);
    }

    /// Feedback for an event is on the screen.
    pub fn drawn(&mut self, read_ns: u64, sample_ns: Option<u64>, drawn_ns: u64) {
        self.read_to_draw.record(drawn_ns.saturating_sub(read_ns));
        if let Some(sample) = sample_ns {
            self.sample_to_draw.record(drawn_ns.saturating_sub(sample));
        }
    }

    pub fn gap(&self) -> &Histogram {
        &self.gap
    }

    pub fn read_to_draw(&self) -> &Histogram {
        &self.read_to_draw
    }

    pub fn polls(&self) -> u64 {
        self.polls
    }

    pub fn clear_counters(&mut self) {
        self.gap.clear();
        self.read_to_draw.clear();
        self.sample_to_draw.clear();
        self.polls = 0;
        self.poll_ns_total = 0;
        self.poll_ns_max = 0;
    }

    /// One JSON object; times in microseconds.
    pub fn report(&self) -> String {
        format!(
            "{{\"midstep\":{},\"read_to_draw_us\":{},\"sample_to_draw_us\":{},\"read_gap_us\":{},\"polls\":{},\"poll_us_total\":{},\"poll_us_max\":{}}}",
            self.enabled,
            self.read_to_draw.json(),
            self.sample_to_draw.json(),
            self.gap.json(),
            self.polls,
            self.poll_ns_total / 1000,
            self.poll_ns_max / 1000
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use platform_api::{FramebufferInfo, Key, PixelFormat};

    struct Fb {
        pixels: Vec<u8>,
        presented: Vec<Rect>,
    }

    impl Framebuffer for Fb {
        fn info(&self) -> FramebufferInfo {
            FramebufferInfo {
                width: 100,
                height: 80,
                stride_bytes: 400,
                format: PixelFormat::Xrgb8888,
            }
        }
        fn pixels_mut(&mut self) -> &mut [u8] {
            &mut self.pixels
        }
        fn present(&mut self, dirty: Rect) {
            self.presented.push(dirty);
        }
    }

    fn fb() -> Fb {
        Fb {
            pixels: (0..400 * 80).map(|i| (i % 251) as u8).collect(),
            presented: Vec::new(),
        }
    }

    #[test]
    fn percentiles_of_known_values() {
        let mut h = Histogram::default();
        assert_eq!((h.percentile(50), h.max()), (0, 0));
        for ms in 1..=100u64 {
            h.record(ms * 1_000_000);
        }
        // Bucket edges: exact to 1 ms in this range.
        assert!((50_000_000..=51_000_000).contains(&h.percentile(50)));
        assert!((95_000_000..=96_000_000).contains(&h.percentile(95)));
        assert_eq!(h.percentile(100), 100_000_000);
        assert_eq!(h.max(), 100_000_000);
        h.record(60_000_000_000);
        assert_eq!(h.percentile(100), 60_000_000_000);
    }

    #[test]
    fn a_mark_leaves_the_picture_as_it_was() {
        let mut fb = fb();
        let before = fb.pixels.clone();
        let mut marks = Marks::new(20);
        marks.place(&mut fb, 0, 0, 0x00ff_ffff, 1);
        marks.place(&mut fb, 5, 5, 0x00ff_0000, 2);
        assert_ne!(fb.pixels, before);
        marks.lift(&mut fb);
        assert_eq!(fb.pixels, before);
        marks.put(&mut fb, 3);
        assert_ne!(fb.pixels, before);
        marks.lift(&mut fb);
        fb.presented.clear();
        marks.put(&mut fb, MARK_NS + 10);
        assert_eq!(fb.pixels, before);
        // Both places are shown again without their marks.
        assert_eq!(fb.presented.len(), 2);
        assert!(marks.is_empty());
    }

    #[test]
    fn more_marks_than_slots_still_restore_exactly() {
        let mut fb = fb();
        let before = fb.pixels.clone();
        let mut marks = Marks::new(20);
        for i in 0..11 {
            marks.place(&mut fb, 30 + i * 3, 30 + i * 2, 0x00ff_ffff, u64::from(i));
        }
        marks.lift(&mut fb);
        assert_eq!(fb.pixels, before);
    }

    #[test]
    fn a_mark_stays_inside_the_screen_and_needs_room() {
        let mut fb = fb();
        let mut marks = Marks::new(20);
        marks.place(&mut fb, 99, 79, 1, 0);
        assert_eq!(
            fb.presented,
            vec![Rect {
                x: 80,
                y: 60,
                w: 20,
                h: 20
            }]
        );
        let mut huge = Marks::new(200);
        fb.presented.clear();
        huge.place(&mut fb, 1, 1, 1, 0);
        assert!(fb.presented.is_empty() && huge.is_empty());
    }

    #[test]
    fn turns_are_at_least_the_interval_apart_and_counted() {
        let mut m = MidStep::new(true, 20);
        assert!(m.due(0));
        m.polled(1_000, 3_000);
        assert!(!m.due(1_000 + POLL_INTERVAL_NS - 1));
        assert!(m.due(1_000 + POLL_INTERVAL_NS));
        m.polled(20_001_000, 20_002_000);
        assert_eq!(m.polls(), 2);
        assert_eq!(m.gap().count(), 1);
        assert_eq!(m.gap().max(), 20_000_000);
        m.idle();
        m.read_at(900_000_000);
        assert_eq!(m.gap().count(), 1, "the time spent idle is not a gap");
        assert!(m
            .report()
            .contains("\"polls\":2,\"poll_us_total\":3,\"poll_us_max\":2"));
        assert!(!MidStep::new(false, 20).due(u64::MAX));
    }

    #[test]
    fn held_events_come_back_once_in_order() {
        let key = |c| InputEvent::Key {
            key: Key::Char(c),
            pressed: true,
            t_ns: 0,
        };
        let mut held = Held::new(InputOrigin::PhysicalKeyboard);
        for _ in 0..HELD + 2 {
            held.push(key('a'));
        }
        assert_eq!((held.len(), held.dropped()), (HELD, 2));
        let mut n = 0;
        held.poll(0, &mut |_| n += 1);
        held.poll(0, &mut |_| n += 1);
        assert_eq!((n, held.len()), (HELD, 0));
    }
}
