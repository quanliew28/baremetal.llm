use std::vec::Vec;

use crate::isp::Cfa;
use crate::sensor::{Sensor, Supply};
use crate::table::{Act, Rail, Table, TableError};

/// A made-up module's table: `(register, value, value bytes)` per write.
pub struct Build {
    pub sensor: Sensor,
    pub modes: Vec<(u16, u16, u8, u8, Cfa)>,
    pub steps: Vec<(u8, u16, u32)>,
    pub init: Vec<(u16, u16, u8)>,
    pub on: Vec<(u16, u16, u8)>,
    pub off: Vec<(u16, u16, u8)>,
}

impl Build {
    /// A 64x32 mode, D-PHY on two lanes, and a larger one.
    pub fn new(sensor: Sensor) -> Self {
        let d = sensor.desc();
        let mut steps = std::vec![(8, 0, 1000)];
        for (kind, supply) in [(1, d.vana), (6, d.custom1), (2, d.vdig), (3, d.vio)] {
            if supply != Supply::None {
                steps.push((kind, 1, 0));
            }
        }
        steps.extend([(0, 19_200, 1000), (8, 1, 2000)]);
        Self {
            sensor,
            modes: std::vec![(128, 64, 4, 0, Cfa::Rggb), (64, 32, 2, 0, Cfa::Rggb),],
            steps,
            init: std::vec![(0x0103, 1, 1), (0x0136, 0x1333, 2)],
            on: std::vec![(0x0100, 1, 1)],
            off: std::vec![(0x0100, 0, 1)],
        }
    }

    pub fn bytes(&self) -> Vec<u8> {
        let d = self.sensor.desc();
        let mut out = b"BMCAM001".to_vec();
        out.extend([self.sensor as u8, d.slave, 2, 0]);
        for v in [d.id_at, d.id, 0xffff, 0, 0x3210] {
            out.extend(v.to_le_bytes());
        }
        out.extend([self.modes.len() as u8, self.steps.len() as u8]);
        out.extend([0; 8]);
        for &(w, h, lanes, cphy, cfa) in &self.modes {
            out.extend(w.to_le_bytes());
            out.extend(h.to_le_bytes());
            out.extend([lanes, cphy]);
            out.extend(20u16.to_le_bytes());
            out.extend([cfa as u8, 0x2b, 0, 0]);
            out.extend(100_000_000u32.to_le_bytes());
            // Line and frame length.
            out.extend(4000u16.to_le_bytes());
            out.extend(3000u16.to_le_bytes());
            out.extend([0; 4]);
        }
        for &(kind, value, delay) in &self.steps {
            out.extend([kind, 0]);
            out.extend(value.to_le_bytes());
            out.extend(delay.to_le_bytes());
        }
        let res: &[(u16, u16, u8)] = &[(0x0340, 0x0c00, 2)];
        let mut tables = std::vec![&self.init[..], &self.on, &self.off];
        tables.extend(self.modes.iter().map(|_| res));
        for t in tables {
            out.extend((t.len() as u32).to_le_bytes());
            for &(at, value, bytes) in t {
                out.extend(at.to_le_bytes());
                out.extend(value.to_le_bytes());
                out.extend([2, bytes, 0, 0, 0, 0, 0, 0]);
            }
        }
        let len = out.len() as u32;
        out[24..28].copy_from_slice(&len.to_le_bytes());
        out
    }

    pub fn table(&self) -> Table {
        Table::parse(&self.bytes(), self.sensor).expect("made-up table")
    }
}

fn parse(b: &Build) -> Result<Table, TableError> {
    Table::parse(&b.bytes(), b.sensor)
}

#[test]
fn a_good_table_is_read_for_every_sensor() {
    for sensor in Sensor::ALL {
        let t = Build::new(sensor).table();
        assert_eq!(t.modes.len(), 2);
        assert_eq!(t.res.len(), 2);
        assert_eq!(t.modes[1].width, 64);
        assert_eq!(t.power_up.last().map(|s| s.act), Some(Act::Reset(true)));
        assert!(t
            .power_up
            .iter()
            .any(|s| s.act == Act::Supply(Rail::Vio, true)));
        assert_eq!(t.on.len(), 1);
    }
}

#[test]
fn another_sensors_table_is_refused() {
    let bytes = Build::new(Sensor::Wide).bytes();
    assert_eq!(
        Table::parse(&bytes, Sensor::Ultra).err(),
        Some(TableError::Sensor)
    );
    for at in [9, 12, 14] {
        let mut b = bytes.clone();
        b[at] ^= 1;
        assert_eq!(
            Table::parse(&b, Sensor::Wide).err(),
            Some(TableError::Sensor)
        );
    }
}

#[test]
fn cut_short_longer_or_changed_is_refused_without_a_panic() {
    let bytes = Build::new(Sensor::Front).bytes();
    for n in 0..bytes.len() {
        assert!(Table::parse(&bytes[..n], Sensor::Front).is_err(), "{n}");
    }
    let mut longer = bytes.clone();
    longer.push(0);
    assert_eq!(
        Table::parse(&longer, Sensor::Front).err(),
        Some(TableError::Length)
    );
    for at in 0..bytes.len() {
        for value in [0, 1, 0x7f, 0xff] {
            let mut b = bytes.clone();
            b[at] = value;
            let _ = Table::parse(&b, Sensor::Front);
        }
    }
}

#[test]
fn only_the_on_table_may_start_the_stream() {
    let cases: [&[(u16, u16, u8)]; 4] = [
        &[(0x0100, 1, 1)],
        &[(0x0100, 0x0100, 2)],
        &[(0x00ff, 0x0001, 2)],
        &[(0x6028, 0x4000, 2), (0x602a, 0x0100, 2)],
    ];
    for writes in cases {
        let mut b = Build::new(Sensor::Wide);
        b.init.extend_from_slice(writes);
        assert_eq!(parse(&b).err(), Some(TableError::Stream), "{writes:?}");
        let mut b = Build::new(Sensor::Wide);
        b.off.extend_from_slice(writes);
        assert_eq!(parse(&b).err(), Some(TableError::Stream), "{writes:?}");
    }
    // The same address in another page of the window is something else.
    let mut b = Build::new(Sensor::Wide);
    b.init
        .extend([(0x6028, 0x2000, 2), (0x602a, 0x0100, 2), (0x0100, 0, 1)]);
    assert!(parse(&b).is_ok());
}

#[test]
fn power_steps_stay_within_what_the_sensor_has() {
    let bad: [(u8, u16, u32); 5] = [
        (0, 24_000, 0),
        (4, 1, 0),
        (9, 1, 0),
        (8, 1, 200_000),
        // The front sensor has no CUSTOM1.
        (6, 1, 0),
    ];
    for step in bad {
        let mut b = Build::new(Sensor::Front);
        b.steps.push(step);
        assert_eq!(parse(&b).err(), Some(TableError::Power), "{step:?}");
    }
}

#[test]
fn modes_and_counts_are_bounded() {
    for mode in [
        (0, 32, 2, 0, Cfa::Rggb),
        (66, 32, 2, 0, Cfa::Rggb),
        (64, 33, 2, 0, Cfa::Rggb),
        (64, 32, 5, 0, Cfa::Rggb),
        (64, 32, 4, 1, Cfa::Rggb),
        (64, 32, 2, 2, Cfa::Rggb),
    ] {
        let mut b = Build::new(Sensor::Wide);
        b.modes[0] = mode;
        assert_eq!(parse(&b).err(), Some(TableError::Mode), "{mode:?}");
    }
    let mut b = Build::new(Sensor::Wide);
    b.on = std::vec![(0x0100, 1, 1); 33];
    assert_eq!(parse(&b).err(), Some(TableError::Write));
    let mut b = Build::new(Sensor::Wide);
    b.init = std::vec![(1, 0x100, 1)];
    assert_eq!(parse(&b).err(), Some(TableError::Write));
    assert_eq!(
        Table::parse(&std::vec![0; 300 * 1024], Sensor::Wide).err(),
        Some(TableError::Length)
    );
}

/// What `tools/phase37/camtable.py` makes of its made-up module file.
#[test]
fn the_host_tools_table_is_read() {
    let bytes = include_bytes!("../../../../tools/phase37/testdata/made-up-wide.tab");
    let t = Table::parse(bytes, Sensor::Wide).expect("the tool's table");
    assert_eq!(
        (t.modes[0].width, t.modes[0].height, t.modes[0].cfa),
        (64, 32, Cfa::Rggb)
    );
    assert_eq!(t.power_up.len(), 7);
    assert_eq!(t.power_up[5].act, Act::Mclk(true));
    assert_eq!(
        (t.init.len(), t.on.len(), t.off.len(), t.res.len()),
        (2, 1, 1, 1)
    );
}
