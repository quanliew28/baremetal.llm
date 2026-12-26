//! What the chat screen's camera does: open, look now and then, close.

use core::cell::RefCell;

use super::isp::mosaic;
use super::run::Both;
use super::sim::{Buffer, Sim};
use super::table::Build;
use crate::exposure::{meter, Exposure};
use crate::hw::Hw;
use crate::isp::Cfa;
use crate::mem::stride;
use crate::sensor::Sensor;
use crate::{Error, Once, Options, Request, Stream};

/// The main camera in front of an even grey of `level` (of 959).
fn phone(level: u16) -> Sim {
    let mut sim = Sim::new(Sensor::Wide);
    sim.memory = Buffer::new();
    sim.picture = mosaic(64, 32, Cfa::Rggb, |_, _| [level; 3]);
    sim
}

fn options() -> Options {
    Request::live("bmllm.camera=on").expect("on").1
}

fn open(cell: &RefCell<Sim>, sensor: Sensor) -> Result<Stream, Error> {
    let table = Build::new(sensor).table();
    Stream::open(
        &mut Both(cell),
        &mut Both(cell),
        sensor,
        table,
        options(),
        &mut |_| {},
    )
}

/// Lets `turns` frames pass, looking after each.
fn turns(cell: &RefCell<Sim>, stream: &mut Stream, turns: u32) -> Result<u32, Error> {
    let (mut hw, mut memory) = (Both(cell), Both(cell));
    let mut queued = 0;
    for _ in 0..turns {
        hw.delay_us(34_000);
        queued += u32::from(stream.poll(&mut hw, &mut memory)?);
    }
    Ok(queued)
}

fn register(cell: &RefCell<Sim>, at: u16) -> u32 {
    let sim = cell.borrow();
    let regs = &sim.devices[&Sensor::Wide.desc().slave].regs;
    u32::from(regs[&at]) << 8 | u32::from(regs[&(at + 1)])
}

#[test]
fn a_frame_is_metered_above_black() {
    let line = stride(64) as usize;
    for (level, mean, clipped) in [(0, 0, false), (172, 43, false), (959, 239, true)] {
        let frame = mosaic(64, 32, Cfa::Rggb, |_, _| [level; 3]);
        assert_eq!(meter(&frame, line), Some((mean, clipped)), "{level}");
    }
    assert_eq!(meter(&[], line), None);
}

#[test]
fn exposure_follows_the_light_within_its_bounds() {
    let mut e = Exposure::new(3000).expect("long enough");
    assert_eq!((e.lines, e.gain), (740, 256));
    assert!(!e.follow(43, false));
    // Dark: the lines go to their end before the gain rises, to 16x.
    assert!(e.follow(1, false));
    assert_eq!((e.lines, e.gain), (1480, 256));
    for _ in 0..10 {
        e.follow(0, false);
    }
    assert_eq!((e.lines, e.gain), (2960, 4096));
    assert!(!e.follow(0, false));
    assert_eq!(e.writes(Sensor::Wide)[2].value, 960);
    assert_eq!(e.writes(Sensor::Front)[2].value, 512);
    // Bright: down to the shortest, and no further.
    for _ in 0..20 {
        e.follow(239, true);
    }
    assert_eq!((e.lines, e.gain), (4, 256));
    assert_eq!(e.writes(Sensor::Wide).map(|w| w.value), [1, 4, 0, 0]);
    assert_eq!(e.writes(Sensor::Front).map(|w| w.value), [1, 4, 32, 0]);
    assert_eq!(Exposure::new(43), None);
    assert_eq!(Exposure::new(0), None);
}

#[test]
fn the_exposure_follows_the_light_on_every_camera() {
    for (level, longer) in [(8, true), (900, false)] {
        let cell = RefCell::new(phone(level));
        let mut stream = open(&cell, Sensor::Wide).expect("open");
        let first = register(&cell, 0x0202);
        turns(&cell, &mut stream, 30).expect("frames");
        assert_eq!(register(&cell, 0x0202) > first, longer, "{level}");
        stream.close(&mut Both(&cell)).expect("closed");
    }
    let mut sim = Sim::new(Sensor::Ultra);
    sim.memory = Buffer::new();
    sim.picture = mosaic(64, 32, Cfa::Rggb, |_, _| [8; 3]);
    let cell = RefCell::new(sim);
    let mut stream = open(&cell, Sensor::Ultra).expect("open");
    turns(&cell, &mut stream, 10).expect("frames");
    let slave = Sensor::Ultra.desc().slave;
    assert!(cell.borrow().devices[&slave].regs.contains_key(&0x0202));
    stream.close(&mut Both(&cell)).expect("closed");
}

#[test]
fn closing_at_any_point_leaves_the_phone_as_found() {
    for (frames, silent) in [(0, false), (1, false), (2, false), (9, false), (5, true)] {
        let mut sim = phone(100);
        sim.no_frames = silent;
        let before = sim.state();
        let cell = RefCell::new(sim);
        let mut stream = open(&cell, Sensor::Wide).expect("open");
        let queued = turns(&cell, &mut stream, frames).expect("looks");
        assert_eq!(queued > 0, frames > 2 && !silent, "{frames}");
        stream.close(&mut Both(&cell)).expect("closed");
        let sim = cell.into_inner();
        assert_eq!(sim.state(), before, "{frames}");
        assert!(!sim.anything_powered() && !sim.marked);
    }
}

#[test]
fn a_sensor_that_dies_while_open_is_powered_down() {
    let mut sim = phone(8);
    let before = sim.state();
    sim.memory = Buffer::new();
    let cell = RefCell::new(sim);
    let mut stream = open(&cell, Sensor::Wide).expect("open");
    cell.borrow_mut().sensor_dies_after = Some(0);
    let got = turns(&cell, &mut stream, 30);
    assert!(matches!(got, Err(Error::SensorWrite(_))), "{got:?}");
    assert!(stream.close(&mut Both(&cell)).is_err());
    let sim = cell.into_inner();
    assert_eq!(sim.state(), before);
    assert!(!sim.anything_powered() && !sim.marked);
}

#[test]
fn a_hundred_openings_leave_nothing_behind() {
    let cell = RefCell::new(phone(100));
    let before = cell.borrow().state();
    let buffer = Once::new();
    let mut taken = 0;
    for n in 0..100 {
        let at = buffer.get_or(|| {
            taken += 1;
            0x1000
        });
        assert_eq!(at, 0x1000);
        let mut stream = open(&cell, Sensor::Wide).unwrap_or_else(|e| panic!("{n}: {e}"));
        turns(&cell, &mut stream, 4).expect("frames");
        assert!(stream.picture(1 << 12).is_some());
        stream.close(&mut Both(&cell)).expect("closed");
        assert_eq!(cell.borrow().state(), before, "{n}");
    }
    assert_eq!(taken, 1);
    // An allocation that failed is tried again.
    let failed = Once::new();
    assert_eq!((failed.get_or(|| 0), failed.get_or(|| 7)), (0, 7));
}

#[test]
fn the_camera_is_off_without_its_word_and_its_delays_are_known() {
    assert_eq!(Request::live("bmllm.cam=4"), None);
    assert_eq!(Request::live("bmllm.camera=on bmllm.camera=off"), None);
    let live = |word: &str| Request::live(&alloc::format!("bmllm.camera=on {word}"));
    let (sensor, o) = live("bmllm.cam_mode=1 bmllm.cam_smmu=open").expect("on");
    assert_eq!(sensor, Sensor::Wide);
    assert_eq!(live("bmllm.cam_sensor=front").expect("on").0, Sensor::Front);
    assert_eq!(live("bmllm.cam_sensor=none"), None);
    assert!(o.auto_exposure && o.allow_open_smmu);
    assert_eq!(o.mode, Some(1));
    assert_eq!(Build::new(Sensor::Wide).table().delays_us(0), 4000);
}
