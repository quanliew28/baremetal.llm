//! What the touch controller understands ("Z2", an N1 behind SPI).
//!
//! Out of reset a small loader answers. It takes blobs for its memory, writes
//! to its registers and an order to start; each has a byte sum and is answered
//! with a status word. Then the firmware runs, and it answers 16-byte commands
//! and hands out frames with the fingers.
//!
//! Learnt from the notes of the Orchard Linux project (docs/bring-up/j96.md
//! and touch-calibration.md) and what its driver documents of the chip.

use input_drivers::ft3658u::BusError;
use platform_api::{InputEvent, TouchPhase};

/// The wires to the chip.
pub trait Wire {
    /// Sends `bytes` with the chip selected; what comes back replaces them.
    fn transfer(&mut self, bytes: &mut [u8]) -> Result<(), BusError>;
    fn wait_us(&mut self, us: u64);
}

const COMMAND: usize = 16;
const BLOB_TAKEN: u16 = 0x4BC1;
const WRITE_TAKEN: u16 = 0x4AD1;
/// Before this the loader still answers the transfer before the last.
const REPLY_US: u64 = 500;
const ATTEMPTS: usize = 5;

const PROX_CALIBRATION: u32 = 0x1000_9600;
const CALIBRATION: u32 = 0x1000_9000;
const CALIBRATION_CHUNK: usize = 1008;
const VERSION: u32 = 0x1000_8FFC;
const MODE: u32 = 0x1000_3000;
/// A chip that wants 2 in [`MODE`] and not 3.
const VERSION_11A0: u32 = 0x434D_11A0;
const REGISTERS: [(u32, u32); 5] = [
    (0x1000_3060, 0x17C9),
    (0x1000_305C, 0x20),
    (0x1000_3058, 6),
    (MODE, 3),
    (0x1000_3518, 1),
];
const INTERFACE: u32 = 0x1000_3800;
const ENTRY: u32 = 0x1000_3400;

const BLOB_HEAD: usize = 12;
const BLOB_TAIL: usize = 4;
/// The longest blob that is put together here.
const BLOB: usize = BLOB_HEAD + CALIBRATION_CHUNK + BLOB_TAIL;

fn sum(bytes: &[u8]) -> u32 {
    bytes.iter().map(|b| u32::from(*b)).sum()
}

/// The chip's order of a number's bytes: the low half first, each half with
/// its high byte first.
const fn number(value: u32) -> [u8; 4] {
    let b = value.to_be_bytes();
    [b[2], b[3], b[0], b[1]]
}

fn half(bytes: &[u8], at: usize) -> u16 {
    u16::from_be_bytes([bytes[at], bytes[at + 1]])
}

fn little(bytes: &[u8], at: usize) -> usize {
    usize::from(u16::from_le_bytes([bytes[at], bytes[at + 1]]))
}

/// Whether `file` is one blob as this chip's loader takes it.
pub fn is_firmware(file: &[u8]) -> bool {
    let Some(words) = file.len().checked_sub(BLOB_HEAD + BLOB_TAIL) else {
        return false;
    };
    let tail = file.len() - BLOB_TAIL;
    file.starts_with(&[0x18, 0xE1, 0x30, 0x01])
        && words == usize::from(half(file, 4)) * 4
        && half(file, 10) == sum(&file[4..10]) as u16
        && file[tail..] == number(sum(&file[BLOB_HEAD..tail]))
}

/// A blob with `data` for `address`; its length.
fn blob(out: &mut [u8; BLOB], address: u32, data: &[u8]) -> usize {
    let words = data.len().div_ceil(4);
    let tail = BLOB_HEAD + words * 4;
    out.fill(0);
    out[..4].copy_from_slice(&[0x18, 0xE1, 0x30, 0x01]);
    out[4..6].copy_from_slice(&(words as u16).to_be_bytes());
    out[6..10].copy_from_slice(&number(address));
    let head = sum(&out[4..10]) as u16;
    out[10..12].copy_from_slice(&head.to_be_bytes());
    for (i, byte) in data.iter().enumerate() {
        out[BLOB_HEAD + (i ^ 1)] = *byte;
    }
    out[tail..tail + BLOB_TAIL].copy_from_slice(&number(sum(data)));
    tail + BLOB_TAIL
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    Bus(BusError),
    /// No loader answers; its first bytes.
    Silent([u8; 4]),
    /// The status word for the blob or register at this address.
    Refused(u32, u16),
}

impl From<BusError> for Failure {
    fn from(e: BusError) -> Self {
        Self::Bus(e)
    }
}

/// The question that has no effect. It also gives the chip its clock while it
/// is still in reset.
pub fn ask<W: Wire>(wire: &mut W) -> Result<[u8; COMMAND], BusError> {
    let mut bytes = [0; COMMAND];
    for pair in bytes.chunks_exact_mut(2) {
        pair.copy_from_slice(&[0x18, 0xE1]);
    }
    bytes[..2].copy_from_slice(&[0x1A, 0xA1]);
    wire.transfer(&mut bytes)?;
    Ok(bytes)
}

fn status<W: Wire>(wire: &mut W) -> Result<u16, BusError> {
    wire.wait_us(REPLY_US);
    let mut bytes = [0x1A, 0xA1];
    wire.transfer(&mut bytes)?;
    Ok(u16::from_be_bytes(bytes))
}

fn read<W: Wire>(wire: &mut W, address: u32) -> Result<u32, BusError> {
    let mut bytes = [0; 8];
    bytes[..2].copy_from_slice(&[0x1C, 0x73]);
    bytes[2..6].copy_from_slice(&number(address));
    let check = sum(&bytes[2..6]) as u16;
    bytes[6..].copy_from_slice(&check.to_be_bytes());
    wire.transfer(&mut bytes)?;
    wire.wait_us(REPLY_US);
    let mut bytes = [0x1A, 0xA1, 0x18, 0xE1, 0x18, 0xE1, 0x18, 0xE1];
    wire.transfer(&mut bytes)?;
    Ok(u32::from(half(&bytes, 2)) | u32::from(half(&bytes, 4)) << 16)
}

fn write<W: Wire>(wire: &mut W, address: u32, value: u32) -> Result<(), Failure> {
    let mut bytes = [0; COMMAND];
    bytes[..2].copy_from_slice(&[0x1E, 0x33]);
    bytes[2..6].copy_from_slice(&number(address));
    bytes[6..10].fill(0xFF); // all bits of it
    bytes[10..14].copy_from_slice(&number(value));
    let check = sum(&bytes[2..14]) as u16;
    bytes[14..].copy_from_slice(&check.to_be_bytes());
    wire.transfer(&mut bytes)?;
    match status(wire)? {
        WRITE_TAKEN => Ok(()),
        other => Err(Failure::Refused(address, other)),
    }
}

/// Sends a blob until the loader takes it. `bytes` is for what comes back.
fn send<W: Wire>(
    wire: &mut W,
    address: u32,
    bytes: &mut [u8],
    fill: impl Fn(&mut [u8]),
) -> Result<(), Failure> {
    let mut answer = 0;
    for _ in 0..ATTEMPTS {
        fill(bytes);
        wire.transfer(bytes)?;
        answer = status(wire)?;
        if answer == BLOB_TAKEN {
            return Ok(());
        }
    }
    Err(Failure::Refused(address, answer))
}

/// This iPad's own calibration, from its device tree.
#[derive(Clone, Copy, Debug)]
pub struct Calibration<'a> {
    pub touch: &'a [u8],
    pub prox: &'a [u8],
}

/// Loads and starts the firmware; the chip just came out of reset. `work` has
/// the firmware's length. Gives the chip's version.
pub fn start<W: Wire>(
    wire: &mut W,
    calibration: Calibration<'_>,
    firmware: &[u8],
    work: &mut [u8],
) -> Result<u32, Failure> {
    let hello = ask(wire)?;
    let known = |word| {
        matches!(
            word,
            0x18E1 | 0x1AA1 | 0x1F01 | 0x4879 | 0x4969 | WRITE_TAKEN | BLOB_TAKEN
        )
    };
    if !known(half(&hello, 0)) || !known(half(&hello, 2)) {
        return Err(Failure::Silent([hello[0], hello[1], hello[2], hello[3]]));
    }
    let mut small = [0; BLOB];
    let chunks = calibration.touch.chunks(CALIBRATION_CHUNK).enumerate();
    let parts = core::iter::once((PROX_CALIBRATION, calibration.prox))
        .chain(chunks.map(|(i, c)| (CALIBRATION + (i * CALIBRATION_CHUNK) as u32, c)));
    for (address, data) in parts.filter(|(_, data)| !data.is_empty()) {
        let len = blob(&mut small, address, data);
        let whole = small;
        send(wire, address, &mut small[..len], |b| {
            b.copy_from_slice(&whole[..len]);
        })?;
    }
    send(wire, 0, work, |b| b.copy_from_slice(firmware))?;

    let version = read(wire, VERSION)?;
    for (address, value) in REGISTERS {
        let old = address == MODE && version == VERSION_11A0;
        write(wire, address, if old { 2 } else { value })?;
    }
    read(wire, INTERFACE)?;
    wire.transfer(&mut [0x1F, 0x01])?; // calibrate
    wire.wait_us(65_000);
    status(wire)?;
    let mut run = [0x1D, 0x53, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0];
    run[2..6].copy_from_slice(&number(ENTRY));
    let check = sum(&run[2..10]) as u16;
    run[10..].copy_from_slice(&check.to_be_bytes());
    wire.transfer(&mut run)?;
    wire.wait_us(42_000);
    wake(wire)?;
    Ok(version)
}

/// A command to the firmware, with its sum at `end`.
fn command(bytes: &mut [u8], head: [u8; 3]) {
    bytes.fill(0);
    bytes[..3].copy_from_slice(&head);
    let end = bytes.len() - 2;
    bytes[end..].copy_from_slice(&(sum(&head) as u16).to_le_bytes());
}

pub fn wake<W: Wire>(wire: &mut W) -> Result<(), BusError> {
    let mut bytes = [0; COMMAND];
    command(&mut bytes, [0xEE, 0, 0]);
    wire.transfer(&mut bytes)?;
    wire.wait_us(2_000);
    Ok(())
}

/// How many bytes the frame in waiting has, from the answer to the question.
fn pending(answer: &[u8; COMMAND]) -> Option<usize> {
    if answer[0] & 0xF0 == 0xE0 && sum(&answer[..14]) as usize == little(answer, 14) {
        return Some(little(answer, 1));
    }
    // Now and then the answer comes one byte late, and its last is missing.
    (answer[0] <= 3 && answer[1] == 0xE1 && sum(&answer[1..15]) as u8 == answer[15])
        .then(|| little(answer, 2))
}

/// The message in a frame.
fn message(frame: &[u8]) -> Option<&[u8]> {
    let len = little(frame, 2);
    let body = frame.get(5..5 + len)?;
    let (message, check) = body.split_at(len.checked_sub(2)?);
    (sum(&frame[..5]) as u8 == 0
        && frame[0] & 0xFE == 0xEA
        && sum(message) as u16 == u16::from_le_bytes([check[0], check[1]]))
    .then_some(message)
}

const FRAME: usize = 512;
/// The surface in the chip's units.
const WIDTH: i32 = 11_980;
const HEIGHT: i32 = 15_974;
const FINGERS: usize = 24;
const FINGER: usize = 30;
/// Fingers that are told apart; the shared sampler has as many.
const SLOTS: usize = 2;

#[derive(Clone, Copy, Debug)]
struct Contact {
    finger: u8,
    x: u32,
    y: u32,
}

/// Reads frames and tells what the fingers did, in pixels.
#[derive(Debug)]
pub struct Reader {
    pixels: (u32, u32),
    odd: bool,
    contacts: [Option<Contact>; SLOTS],
    bytes: [u8; FRAME],
}

impl Reader {
    pub const fn new(width: u32, height: u32) -> Self {
        Self {
            pixels: (width, height),
            odd: false,
            contacts: [None; SLOTS],
            bytes: [0; FRAME],
        }
    }

    /// The start of the last answer.
    pub fn last(&self) -> u64 {
        let b = &self.bytes;
        u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
    }

    /// Reads one frame, if there is any; says whether there was.
    pub fn read<W: Wire>(
        &mut self,
        wire: &mut W,
        t_ns: u64,
        sink: &mut dyn FnMut(InputEvent),
    ) -> Result<bool, BusError> {
        let tag = 1 + u8::from(self.odd);
        let mut question = [0; COMMAND];
        command(&mut question, [0xEB, tag, 0]);
        wire.transfer(&mut question)?;
        self.bytes[..COMMAND].copy_from_slice(&question);
        let len = match pending(&question).ok_or(BusError::Protocol)? {
            0 => return Ok(false),
            len => len + 5,
        };
        let bytes = self.bytes.get_mut(..len).ok_or(BusError::InvalidReport)?;
        if len < 7 {
            return Err(BusError::InvalidReport);
        }
        command(bytes, [0xEB, tag, 1]);
        wire.transfer(bytes)?;
        let message = message(bytes)
            .filter(|m| m.len() + 7 == len)
            .ok_or(BusError::Crc)?;
        self.odd = !self.odd;
        fingers(&mut self.contacts, self.pixels, message, t_ns, sink);
        Ok(true)
    }
}

fn fingers(
    contacts: &mut [Option<Contact>; SLOTS],
    (width, height): (u32, u32),
    message: &[u8],
    t_ns: u64,
    sink: &mut dyn FnMut(InputEvent),
) {
    let Some(records) = message.get(FINGERS..) else {
        return; // Not about fingers.
    };
    let scale = |raw: i32, all: i32, pixels: u32| {
        (raw.clamp(0, all - 1) as u32 * pixels / all as u32).min(pixels - 1)
    };
    let down = |record: &[u8]| {
        let raw = |at| i32::from(i16::from_le_bytes([record[at], record[at + 1]]));
        matches!(record[1], 3 | 4).then(|| Contact {
            finger: record[0],
            x: scale(raw(4), WIDTH, width),
            y: height - 1 - scale(raw(6), HEIGHT, height),
        })
    };
    let count = usize::from(message[16]);
    let now = || records.chunks_exact(FINGER).take(count).filter_map(down);
    let mut tell = |slot: usize, phase, c: Contact| {
        sink(InputEvent::Touch {
            slot: slot as u8,
            phase,
            x: c.x,
            y: c.y,
            t_ns,
        });
    };
    for (slot, held) in contacts.iter_mut().enumerate() {
        if let Some(old) = *held {
            *held = now().find(|c| c.finger == old.finger);
            match *held {
                Some(new) => tell(slot, TouchPhase::Move, new),
                None => tell(slot, TouchPhase::Up, old),
            }
        }
    }
    for new in now() {
        if contacts.iter().flatten().any(|c| c.finger == new.finger) {
            continue;
        }
        if let Some(slot) = contacts.iter().position(Option::is_none) {
            contacts[slot] = Some(new);
            tell(slot, TouchPhase::Down, new);
        }
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
