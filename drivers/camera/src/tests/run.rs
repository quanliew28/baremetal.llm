use std::string::String;
use std::vec::Vec;

use super::isp::mosaic;
use super::sim::{Buffer, Sim, PHYS};
use super::table::Build;
use crate::hw::{reg, Block, Hw};
use crate::isp::Cfa;
use crate::mem::{self, Layout, Memory, IOVA};
use crate::sensor::Sensor;
use crate::table::Table;
use crate::{capture, identify, look, test_pattern, Error, Options, Stream};

/// A sim whose write master writes the test pattern or `table`'s small mode.
fn phone(sensor: Sensor, width: usize, height: usize) -> Sim {
    let mut sim = Sim::new(sensor);
    sim.memory = Buffer::new();
    sim.picture = mosaic(width, height, Cfa::Rggb, |x, _| {
        if x < width / 4 {
            [600, 100, 100]
        } else {
            [100, 100, 600]
        }
    });
    sim
}

fn say(log: &mut Vec<String>) -> impl FnMut(core::fmt::Arguments<'_>) + '_ {
    |a| log.push(std::format!("{a}"))
}

#[test]
fn look_changes_nothing() {
    for sensor in Sensor::ALL {
        let mut sim = Sim::new(sensor);
        let before = sim.state();
        let mut log = Vec::new();
        look(&mut sim, sensor, &mut say(&mut log));
        assert_eq!(sim.state(), before);
        assert!(sim.written.is_empty(), "{:?}", sim.written);
        assert!(log.iter().any(|l| l.contains("held in reset")));
        assert!(log.iter().any(|l| l.contains("camcc not read")));
    }
}

#[test]
fn every_sensor_is_identified_and_all_is_put_back() {
    for sensor in Sensor::ALL {
        let mut sim = Sim::new(sensor);
        let before = sim.state();
        let table = Build::new(sensor).table();
        let mut log = Vec::new();
        let id = identify(&mut sim, sensor, &table, &mut say(&mut log));
        assert_eq!(id, Ok(sensor.desc().id), "{log:?}");
        assert_eq!(sim.state(), before, "{sensor:?}");
        assert!(!sim.marked && !sim.unmarked_power);
        assert!(log[0].contains("will drive"));
        // Only the macro's display rail stays.
        assert_eq!(sim.rails.len(), usize::from(sensor == Sensor::Macro));
    }
}

#[test]
fn surprises_stop_and_are_put_back() {
    type Break = fn(&mut Sim);
    let cases: [(Break, Error); 6] = [
        (|s| s.sensor_dies_after = Some(0), Error::SensorSilent),
        (
            |s| {
                let d = s.sensor.desc();
                s.devices.get_mut(&d.slave).unwrap().regs.insert(d.id_at, 9);
            },
            Error::ChipId(0x0982),
        ),
        (|s| s.over_current = true, Error::OverCurrent(7)),
        (|s| s.refuse_rail = true, Error::Rail("ldoc5")),
        (
            |s| {
                s.foreign_ldo = Some(7);
                let p = s.devices.get_mut(&9).unwrap();
                p.regs.insert(0x4646, 0x80);
                p.regs.insert(0x4640, 1);
            },
            Error::LdoVoltage(7),
        ),
        (
            |s| s.stuck = Some(reg(Block::Camcc, 0x5018)),
            Error::Clock(0x5018),
        ),
    ];
    for (breaks, want) in cases {
        let mut sim = Sim::new(Sensor::Wide);
        breaks(&mut sim);
        let before = sim.state();
        let pm = sim.devices[&9].regs.get(&0x4646).copied();
        let table = Build::new(Sensor::Wide).table();
        let got = identify(&mut sim, Sensor::Wide, &table, &mut |_| {});
        assert_eq!(got, Err(want));
        assert_eq!(sim.state(), before, "{want:?}");
        assert!(!sim.marked && sim.rails.is_empty(), "{want:?}");
        assert_eq!(
            sim.devices[&9].regs.get(&0x4646).copied().unwrap_or(0) & 0x80,
            pm.unwrap_or(0) & 0x80
        );
    }
}

#[test]
fn any_register_that_will_not_move_leaves_the_rest_as_found() {
    let table = Build::new(Sensor::Wide).table();
    let mut clean = Sim::new(Sensor::Wide);
    identify(&mut clean, Sensor::Wide, &table, &mut |_| {}).expect("runs");
    for &stuck in &clean.written {
        let mut sim = Sim::new(Sensor::Wide);
        sim.stuck = Some(stuck);
        let before = sim.state();
        let _ = identify(&mut sim, Sensor::Wide, &table, &mut |_| {});
        assert_eq!(sim.state(), before, "{stuck:?}");
        assert!(!sim.anything_powered(), "{stuck:?}");
    }
}

#[test]
fn a_sensor_that_dies_at_any_transfer_is_powered_down() {
    let table = Build::new(Sensor::Ultra).table();
    for n in 0..4 {
        let mut sim = Sim::new(Sensor::Ultra);
        sim.sensor_dies_after = Some(n);
        let before = sim.state();
        let _ = identify(&mut sim, Sensor::Ultra, &table, &mut |_| {});
        assert_eq!(sim.state(), before, "{n}");
        assert!(!sim.anything_powered());
    }
}

/// The sim as the hardware and, through the same cell, its buffer as the
/// memory the driver gets.
pub struct Both<'a>(pub &'a core::cell::RefCell<Sim>);

impl Hw for Both<'_> {
    fn read(&mut self, at: crate::hw::Reg) -> u32 {
        self.0.borrow_mut().read(at)
    }
    fn write(&mut self, at: crate::hw::Reg, value: u32) {
        self.0.borrow_mut().write(at, value)
    }
    fn delay_us(&mut self, us: u32) {
        self.0.borrow_mut().delay_us(us)
    }
    fn level_nom(&mut self, resource: &str) -> bool {
        self.0.borrow_mut().level_nom(resource)
    }
    fn rail(&mut self, resource: &str, mv: u32, on: bool) -> bool {
        self.0.borrow_mut().rail(resource, mv, on)
    }
    fn mark(&mut self, on: bool) {
        self.0.borrow_mut().mark(on)
    }
}

impl Memory for Both<'_> {
    fn phys(&self) -> u64 {
        PHYS
    }
    fn len(&self) -> u64 {
        self.0.borrow().memory.len()
    }
    fn write(&mut self, at: u64, data: &[u8]) {
        self.0.borrow_mut().memory.write(at, data)
    }
    fn read(&mut self, at: u64, into: &mut [u8]) {
        self.0.borrow_mut().memory.read(at, into)
    }
    fn flush(&mut self, _: u64, _: u64) {}
}

#[test]
fn the_tables_lead_the_device_to_the_slots() {
    let mut buffer = Buffer::new();
    let layout = Layout::new(64, 32).expect("fits");
    let root = mem::prepare(&mut buffer, &layout).expect("prepared");
    let walk = |iova: u64| {
        let mut table = root;
        for shift in [30, 21, 12] {
            let at = (table - PHYS + (iova >> shift & 0x1ff) * 8) as usize;
            let e = u64::from_le_bytes(buffer.0[at..at + 8].try_into().unwrap());
            if e & 1 == 0 {
                return None;
            }
            table = e & 0x0000_00ff_ffff_f000;
        }
        Some(table + (iova & 0xfff))
    };
    for n in 0..2 {
        assert_eq!(walk(layout.iova(n)), Some(PHYS + layout.slot_at(n)));
    }
    assert_eq!(walk(IOVA + layout.mapped()), None);
    assert_eq!(walk(IOVA - 4096), None);
    assert_eq!(Layout::new(8192, 8192).err(), Some(Error::FrameSize));
    // A guard that changes is seen.
    let after = layout.slot_at(2) as usize;
    buffer.0[after] = 0;
    assert_eq!(mem::check(&mut buffer, &layout).err(), Some(Error::Guard));
}

fn pattern(sim: Sim) -> (Sim, Result<crate::Pattern, Error>) {
    let cell = core::cell::RefCell::new(sim);
    let got = test_pattern(
        &mut Both(&cell),
        &mut Both(&cell),
        Sensor::Wide,
        false,
        &mut |_| {},
    );
    (cell.into_inner(), got)
}

#[test]
fn the_test_pattern_lands_in_memory_and_all_is_put_back() {
    let sim = phone(Sensor::Wide, 1600, 1200);
    let before = sim.state();
    let first: [u8; 10] = sim.picture[..10].try_into().unwrap();
    let (sim, got) = pattern(sim);
    let got = got.expect("a frame");
    assert_eq!((got.first, got.spill), (first, 100));
    assert_eq!(sim.state(), before);
    assert_eq!(sim.votes, ["mmcx.lvl", "mx.lvl"]);
    assert!(sim.rails.is_empty() && !sim.marked);
}

#[test]
fn an_smmu_that_would_not_confine_is_refused() {
    for (offset, value, why) in [
        (0x000, 0, "pass"),
        (0x000, 1 | 1 << 10, "off"),
        (0x800, 1 << 31 | 0x800, "somebody's"),
        (0x020, 2, "no two"),
    ] {
        let mut sim = phone(Sensor::Wide, 1600, 1200);
        sim.regs.insert(reg(Block::Smmu, offset), value);
        let before = sim.state();
        let (sim, got) = pattern(sim);
        assert!(
            matches!(got, Err(Error::Smmu(s)) if s.contains(why)),
            "{why} {got:?}"
        );
        assert_eq!(sim.state(), before, "{why}");
        assert_eq!(sim.frames, 0);
    }
}

#[test]
fn no_frame_a_long_frame_and_stuck_parts_end_cleanly() {
    let mut sim = phone(Sensor::Wide, 1600, 1200);
    sim.no_frames = true;
    let before = sim.state();
    let (sim, got) = pattern(sim);
    assert_eq!(got, Err(Error::NoFrame));
    assert_eq!(sim.state(), before);

    let mut sim = phone(Sensor::Wide, 1600, 1200);
    sim.spill = Layout::new(1600, 1200).unwrap().slot as usize;
    let (_, got) = pattern(sim);
    assert!(
        matches!(got, Err(Error::Guard | Error::Fault { .. })),
        "{got:?}"
    );

    for stuck in [
        reg(Block::Camcc, 0xc144),
        reg(Block::Camcc, 0x38),
        reg(Block::Camcc, 0xc018),
        reg(Block::Gcc, 0xb02c),
        reg(Block::Csid, 0x010),
        reg(Block::Ife, 0x000c),
        reg(Block::Smmu, 0x804),
    ] {
        let mut sim = phone(Sensor::Wide, 1600, 1200);
        sim.stuck = Some(stuck);
        let before = sim.state();
        let (sim, got) = pattern(sim);
        assert!(got.is_err(), "{stuck:?}");
        assert_eq!(sim.state(), before, "{stuck:?}");
        assert_eq!(
            sim.regs.get(&reg(Block::Ife, 0x1c00)).copied().unwrap_or(0),
            0
        );
    }

    let mut sim = phone(Sensor::Wide, 1600, 1200);
    sim.refuse_level = true;
    assert_eq!(pattern(sim).1, Err(Error::Level));
}

fn frames(
    sim: Sim,
    table: &Table,
    count: u32,
) -> (Sim, Result<(), Error>, Vec<image_prep::Rgb>, Vec<String>) {
    let cell = core::cell::RefCell::new(sim);
    let mut pictures = Vec::new();
    let mut log = Vec::new();
    let got = capture(
        &mut Both(&cell),
        &mut Both(&cell),
        Sensor::Wide,
        table.clone(),
        Options::default(),
        count,
        1 << 20,
        &mut |_, rgb| pictures.push(rgb),
        &mut say(&mut log),
    );
    (cell.into_inner(), got, pictures, log)
}

#[test]
fn a_sensors_frames_become_upright_pictures() {
    for cphy in [false, true] {
        let mut build = Build::new(Sensor::Wide);
        if cphy {
            build.modes[1] = (64, 32, 3, 1, Cfa::Rggb);
        }
        let sim = phone(Sensor::Wide, 64, 32);
        let before = sim.state();
        let (sim, got, pictures, log) = frames(sim, &build.table(), 3);
        assert_eq!(got, Ok(()), "{log:?}");
        assert_eq!(pictures.len(), 3);
        // 64x32, halved and turned by 90: the left side is on top.
        let p = &pictures[2];
        assert_eq!((p.width, p.height), (16, 32));
        assert!(p.data[0] > p.data[2], "red on top");
        assert!(
            p.data[p.data.len() - 1] > p.data[p.data.len() - 3],
            "blue below"
        );
        assert_eq!(sim.state(), before);
        assert!(!sim.marked && !sim.unmarked_power && !sim.anything_powered());
        assert_eq!(sim.devices[&0x10].regs.get(&0x0100), Some(&0));
    }
}

#[test]
fn a_sensor_that_stops_partway_is_put_back() {
    let table = Build::new(Sensor::Wide).table();
    for n in 0..5 {
        let mut sim = phone(Sensor::Wide, 64, 32);
        sim.sensor_dies_after = Some(n);
        let before = sim.state();
        let (sim, got, pictures, _) = frames(sim, &table, 1);
        assert!(got.is_err(), "{n}");
        assert!(pictures.is_empty() || n >= 4);
        assert_eq!(sim.state(), before, "{n}");
        assert!(!sim.anything_powered() && !sim.marked);
    }
}

#[test]
fn a_slow_reader_gets_whole_frames_and_the_queue_stays_small() {
    let table = Build::new(Sensor::Wide).table();
    let cell = core::cell::RefCell::new(phone(Sensor::Wide, 64, 32));
    let (mut hw, mut memory) = (Both(&cell), Both(&cell));
    let mut stream = Stream::open(
        &mut hw,
        &mut memory,
        Sensor::Wide,
        table,
        Options::default(),
        &mut |_| {},
    )
    .expect("open");
    let mut queued = 0;
    for _ in 0..40 {
        hw.delay_us(70_000);
        queued += u32::from(stream.poll(&mut hw, &mut memory).expect("polls"));
    }
    assert!(queued > 10);
    assert!(stream.dropped() > 0);
    assert!(stream.picture(1 << 20).expect("one").is_ok());
    assert!(stream.picture(1 << 20).is_none());
    stream.close(&mut hw).expect("closed");
    assert!(!cell.borrow().anything_powered());
}

/// One picture from `sensor` with `table`.
pub fn frames_of(sim: Sim, sensor: Sensor, table: &Table) -> (Sim, Result<(), Error>) {
    let cell = core::cell::RefCell::new(sim);
    let got = capture(
        &mut Both(&cell),
        &mut Both(&cell),
        sensor,
        table.clone(),
        Options::default(),
        1,
        1 << 20,
        &mut |_, _| {},
        &mut |_| {},
    );
    (cell.into_inner(), got)
}

#[test]
fn nothing_is_asked_for_without_the_boot_word() {
    use crate::{Request, Step};
    assert_eq!(Request::parse("bmllm.cam_sensor=front quiet"), Ok(None));
    assert_eq!(Request::parse("bmllm.cam=off"), Ok(None));
    let r = Request::parse("bmllm.cam=2 bmllm.cam=4 bmllm.cam_sensor=macro bmllm.cam_mode=1")
        .expect("understood")
        .expect("asked");
    assert_eq!(
        (r.step, r.sensor, r.options.mode),
        (Step::Frame, Sensor::Macro, Some(1))
    );
    assert!(!r.options.allow_open_smmu);
    for bad in [
        "bmllm.cam=6",
        "bmllm.cam=1 bmllm.cam_sensor=back",
        "bmllm.cam=1 bmllm.cam_mode=x",
        "bmllm.cam=3 bmllm.cam_smmu=yes",
    ] {
        assert!(Request::parse(bad).is_err(), "{bad}");
    }
}
