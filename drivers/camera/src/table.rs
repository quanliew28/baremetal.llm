//! The table `tools/phase37/camtable.py` makes from a sensor's module file:
//! the sensor's identity, its modes, its power-up sequence and its register
//! writes. Little-endian:
//!
//! * header, 32 bytes: `BMCAM001`, sensor u8, slave u8, id bytes u8 (2), 0,
//!   id register u16, id u16, id mask u16, 0 u16, lane assignment u16,
//!   modes u8, power steps u8, total length u32, 0 u32;
//! * per mode, 24 bytes: width u16, height u16, lanes u8, C-PHY u8, settle
//!   u16, colour order u8, data type u8, 0 u16, pixel clock u32, line length
//!   u16, frame length u16, 0 u32;
//! * per power step, 8 bytes: kind u8, 0, value u16, delay u32 (us);
//! * the tables `init`, `on`, `off` and one per mode: count u32, then per
//!   write 12 bytes: register u16, value u16, register bytes u8 (2), value
//!   bytes u8 (1 or 2), 0 u16, delay u32 (us).
//!
//! Anything else is refused. Only the `on` table may start the stream.

use alloc::vec::Vec;

use crate::isp::Cfa;
use crate::sensor::{Sensor, Supply};

pub const MAGIC: &[u8; 8] = b"BMCAM001";
pub const MAX_TABLE_BYTES: usize = 256 * 1024;
pub const MAX_MODES: usize = 16;
pub const MAX_STEPS: usize = 24;
pub const MAX_WRITES: usize = 4096;
/// The `on` and `off` tables are short.
pub const MAX_STREAM_WRITES: usize = 32;
pub const MAX_DELAY_US: u32 = 100_000;
pub const RAW10: u8 = 0x2b;
/// The one rate every module file asks for.
pub const MCLK_KHZ: u16 = 19_200;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableError {
    Magic,
    Length,
    /// Another sensor's identity or address.
    Sensor,
    Mode,
    Power,
    Write,
    /// A table other than `on` would start the stream.
    Stream,
    Memory,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mode {
    pub width: u16,
    pub height: u16,
    pub lanes: u8,
    pub cphy: bool,
    pub settle: u16,
    pub cfa: Cfa,
    pub pixel_clock: u32,
    /// Lines of a frame, blanking included.
    pub frame_length: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rail {
    Vana,
    Vdig,
    Vio,
    Custom1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Act {
    Mclk(bool),
    Supply(Rail, bool),
    /// High lets the sensor run.
    Reset(bool),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Step {
    pub act: Act,
    pub delay_us: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Write {
    pub at: u16,
    pub value: u16,
    pub two: bool,
    pub delay_us: u32,
}

#[derive(Clone, Debug)]
pub struct Table {
    pub lane_assign: u16,
    pub id_mask: u16,
    pub modes: Vec<Mode>,
    pub power_up: Vec<Step>,
    pub init: Vec<Write>,
    pub on: Vec<Write>,
    pub off: Vec<Write>,
    /// One per mode.
    pub res: Vec<Vec<Write>>,
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn bytes<const N: usize>(&mut self) -> Result<[u8; N], TableError> {
        let (head, rest) = self.0.split_first_chunk::<N>().ok_or(TableError::Length)?;
        self.0 = rest;
        Ok(*head)
    }
    fn u8(&mut self) -> Result<u8, TableError> {
        Ok(self.bytes::<1>()?[0])
    }
    fn u16(&mut self) -> Result<u16, TableError> {
        Ok(u16::from_le_bytes(self.bytes()?))
    }
    fn u32(&mut self) -> Result<u32, TableError> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
}

fn reserve<T>(n: usize) -> Result<Vec<T>, TableError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| TableError::Memory)?;
    Ok(v)
}

fn require(ok: bool, or: TableError) -> Result<(), TableError> {
    ok.then_some(()).ok_or(or)
}

fn mode(r: &mut Reader<'_>) -> Result<Mode, TableError> {
    let (width, height) = (r.u16()?, r.u16()?);
    let (lanes, cphy, settle) = (r.u8()?, r.u8()?, r.u16()?);
    let (cfa, data_type, zero) = (r.u8()?, r.u8()?, r.u16()?);
    let pixel_clock = r.u32()?;
    let (_line, frame_length, tail) = (r.u16()?, r.u16()?, r.u32()?);
    let sizes = (16..=8192).contains(&width) && (16..=8192).contains(&height);
    let lanes_ok = cphy <= 1 && lanes >= 1 && lanes <= if cphy == 1 { 3 } else { 4 };
    require(
        sizes
            && width % 4 == 0
            && height % 2 == 0
            && lanes_ok
            && data_type == RAW10
            && zero == 0
            && tail == 0
            && pixel_clock > 0,
        TableError::Mode,
    )?;
    Ok(Mode {
        width,
        height,
        lanes,
        cphy: cphy == 1,
        settle,
        cfa: Cfa::from_code(cfa).ok_or(TableError::Mode)?,
        pixel_clock,
        frame_length,
    })
}

fn step(r: &mut Reader<'_>, sensor: Sensor) -> Result<Step, TableError> {
    let (kind, zero, value, delay_us) = (r.u8()?, r.u8()?, r.u16()?, r.u32()?);
    require(zero == 0 && delay_us <= MAX_DELAY_US, TableError::Power)?;
    let on = value != 0;
    let desc = sensor.desc();
    let rail = |rail, has: Supply| {
        require(has != Supply::None, TableError::Power).map(|()| Act::Supply(rail, on))
    };
    let act = match kind {
        0 => {
            require(value == 0 || value == MCLK_KHZ, TableError::Power)?;
            Act::Mclk(on)
        }
        1 => rail(Rail::Vana, desc.vana)?,
        2 => rail(Rail::Vdig, desc.vdig)?,
        3 => rail(Rail::Vio, desc.vio)?,
        6 => rail(Rail::Custom1, desc.custom1)?,
        8 => Act::Reset(on),
        _ => return Err(TableError::Power),
    };
    Ok(Step { act, delay_us })
}

/// The stream register is `0x0100`; Samsung's parts also reach it through
/// their window (`0x6028` the page, `0x602a` the address).
fn starts_stream(w: &Write, page: &mut u16) -> bool {
    const STREAM: u16 = 0x0100;
    if w.at == 0x6028 {
        *page = w.value;
    }
    let window = w.at == 0x602a && *page == 0x4000 && (0x00ff..=STREAM).contains(&w.value);
    let direct = match (w.at, w.two) {
        (STREAM, false) => w.value != 0,
        (STREAM, true) => w.value >> 8 != 0,
        (0x00ff, true) => w.value & 0xff != 0,
        _ => false,
    };
    window || direct
}

fn writes(r: &mut Reader<'_>, max: usize, may_start: bool) -> Result<Vec<Write>, TableError> {
    let count = usize::try_from(r.u32()?).map_err(|_| TableError::Length)?;
    require(count <= max, TableError::Write)?;
    require(count * 12 <= r.0.len(), TableError::Length)?;
    let mut out = reserve(count)?;
    let mut page = 0;
    for _ in 0..count {
        let (at, value) = (r.u16()?, r.u16()?);
        let (at_bytes, value_bytes, zero, delay_us) = (r.u8()?, r.u8()?, r.u16()?, r.u32()?);
        require(
            at_bytes == 2
                && (value_bytes == 1 || value_bytes == 2)
                && (value_bytes == 2 || value <= 0xff)
                && zero == 0
                && delay_us <= MAX_DELAY_US,
            TableError::Write,
        )?;
        let w = Write {
            at,
            value,
            two: value_bytes == 2,
            delay_us,
        };
        require(
            may_start || !starts_stream(&w, &mut page),
            TableError::Stream,
        )?;
        out.push(w);
    }
    Ok(out)
}

impl Table {
    /// Reads `data`, which must be `sensor`'s table and nothing more.
    pub fn parse(data: &[u8], sensor: Sensor) -> Result<Table, TableError> {
        require(data.len() <= MAX_TABLE_BYTES, TableError::Length)?;
        let mut r = Reader(data);
        require(&r.bytes::<8>()? == MAGIC, TableError::Magic)?;
        let desc = sensor.desc();
        let (which, slave, id_bytes, zero) = (r.u8()?, r.u8()?, r.u8()?, r.u8()?);
        let (id_at, id, id_mask, zero2) = (r.u16()?, r.u16()?, r.u16()?, r.u16()?);
        let (lane_assign, modes, steps) = (r.u16()?, r.u8()?, r.u8()?);
        let (total, zero3) = (r.u32()?, r.u32()?);
        require(
            which == sensor as u8
                && slave == desc.slave
                && id_bytes == 2
                && id_at == desc.id_at
                && id == desc.id
                && id_mask != 0,
            TableError::Sensor,
        )?;
        require(
            zero == 0 && zero2 == 0 && zero3 == 0 && total as usize == data.len(),
            TableError::Length,
        )?;
        let (modes, steps) = (usize::from(modes), usize::from(steps));
        require((1..=MAX_MODES).contains(&modes), TableError::Mode)?;
        require((1..=MAX_STEPS).contains(&steps), TableError::Power)?;
        let mut table = Table {
            lane_assign,
            id_mask,
            modes: reserve(modes)?,
            power_up: reserve(steps)?,
            init: Vec::new(),
            on: Vec::new(),
            off: Vec::new(),
            res: reserve(modes)?,
        };
        for _ in 0..modes {
            table.modes.push(mode(&mut r)?);
        }
        for _ in 0..steps {
            table.power_up.push(step(&mut r, sensor)?);
        }
        table.init = writes(&mut r, MAX_WRITES, false)?;
        table.on = writes(&mut r, MAX_STREAM_WRITES, true)?;
        table.off = writes(&mut r, MAX_STREAM_WRITES, false)?;
        for _ in 0..modes {
            table.res.push(writes(&mut r, MAX_WRITES, false)?);
        }
        require(r.0.is_empty(), TableError::Length)?;
        Ok(table)
    }

    /// Lane n's position: nibble n of the assignment.
    /// The delays of powering up, starting mode `n` and streaming, added up.
    pub fn delays_us(&self, n: usize) -> u64 {
        let writes = self
            .init
            .iter()
            .chain(self.res.get(n).into_iter().flatten());
        let power = self.power_up.iter().map(|s| u64::from(s.delay_us));
        writes
            .chain(&self.on)
            .map(|w| u64::from(w.delay_us))
            .chain(power)
            .sum()
    }

    pub fn lanes(&self, mode: &Mode) -> impl Iterator<Item = u8> {
        let assign = self.lane_assign;
        (0..mode.lanes).map(move |n| ((assign >> (4 * n)) & 0xf) as u8)
    }
}
