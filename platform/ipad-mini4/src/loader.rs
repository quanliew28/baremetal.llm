//! What the host asks for over the serial port beside the console: lines that
//! start with byte 0x1E.
//!
//! `load model|kernel|touch|gpu|gpucheck <bytes> <crc32> [name]` asks to receive a file. The
//! memory for it is not taken here, which may run in an interrupt, but by the
//! main program, which then answers `ready`; the next `<bytes>` bytes are the
//! file. `args <text>` sets the boot arguments of the next kernel, `restart`
//! resets the iPad, `rescue` leaves a program that hangs, `battery` asks what the gauge says, `gpu on|off` lets the
//! GPU work or rest, `touch` how the
//! touch screen does, `screen` for a picture of the screen. With `bmllm.debug=on` also `peek <address> <words>` and
//! `poke <address> <value>`, in hexadecimal, for one device register each.

use usb_acm::link::LINK_BYTE;

const LINE: usize = 600;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Model,
    Kernel,
    /// The touch controller's firmware.
    Touch,
    /// The GPU's firmware, with its border table behind it.
    Gpu,
    /// The same, to compare its results with the processor's.
    GpuCheck,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Load {
    pub kind: Kind,
    pub len: usize,
    pub crc: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Request {
    Load(Load),
    /// The text is in [`Loader::line`].
    Args,
    Restart,
    Battery,
    /// Lets the GPU work or rest, and says what it did so far.
    Gpu(bool),
    /// What the touch screen did so far.
    Touch,
    /// What the screen shows.
    Screen,
    /// The last entries of the heat record.
    Heat(usize),
    /// The fastest clock step.
    Clock(u8),
    Peek {
        address: usize,
        words: usize,
    },
    Poke {
        address: usize,
        value: u32,
    },
}

/// Memory for a file that is being received.
pub trait Area {
    /// Adds bytes; there is room for all that was asked for.
    fn push(&mut self, bytes: &[u8]);
    fn left(&self) -> usize;
}

#[derive(Debug)]
pub struct Loader<A> {
    line: [u8; LINE],
    len: usize,
    in_line: bool,
    request: Option<Request>,
    rescue: bool,
    area: Option<A>,
}

impl<A: Area> Default for Loader<A> {
    fn default() -> Self {
        Self::new()
    }
}

impl<A: Area> Loader<A> {
    pub const fn new() -> Self {
        Self {
            line: [0; LINE],
            len: 0,
            in_line: false,
            request: None,
            rescue: false,
            area: None,
        }
    }

    /// Sorts received bytes into the file under way, request lines, and the
    /// console.
    pub fn feed(&mut self, mut bytes: &[u8], console: &mut dyn FnMut(u8)) {
        while let Some((&first, rest)) = bytes.split_first() {
            if let Some(area) = self.area.as_mut().filter(|a| a.left() > 0) {
                let (now, later) = bytes.split_at(area.left().min(bytes.len()));
                area.push(now);
                bytes = later;
                continue;
            }
            bytes = rest;
            if first == LINK_BYTE {
                self.in_line = true;
                self.len = 0;
            } else if !self.in_line {
                console(first);
            } else if first == b'\n' {
                self.in_line = false;
                // Whoever should answer requests may be the one that hangs.
                if self.line.get(..self.len) == Some(b"rescue") {
                    self.rescue = true;
                } else if self.request.is_none() {
                    self.request = self.line.get(..self.len).and_then(parse);
                }
            } else {
                if let Some(slot) = self.line.get_mut(self.len) {
                    *slot = first;
                }
                // One past the end marks a line that is too long.
                self.len = (self.len + 1).min(LINE + 1);
            }
        }
    }

    /// The text after the first word of the last request.
    pub fn line(&self) -> &str {
        let line = core::str::from_utf8(self.line.get(..self.len).unwrap_or(&[])).unwrap_or("");
        line.split_once(' ').map_or("", |(_, rest)| rest)
    }

    pub fn request(&self) -> Option<Request> {
        self.request
    }

    /// Whether the host asked to leave the program; true once.
    pub fn rescue(&mut self) -> bool {
        core::mem::take(&mut self.rescue)
    }

    pub fn answered(&mut self) {
        self.request = None;
    }

    /// From now on the bytes belong to this file.
    pub fn receive(&mut self, area: A) {
        self.area = Some(area);
    }

    /// Bytes of the file that are still to come.
    pub fn left(&self) -> Option<usize> {
        self.area.as_ref().map(Area::left)
    }

    /// Ends the transfer, complete or not.
    pub fn take(&mut self) -> Option<A> {
        self.area.take()
    }
}

fn parse(line: &[u8]) -> Option<Request> {
    let mut words = core::str::from_utf8(line).ok()?.split(' ');
    match words.next()? {
        "load" => {
            let kind = match words.next()? {
                "model" => Kind::Model,
                "kernel" => Kind::Kernel,
                "touch" => Kind::Touch,
                "gpu" => Kind::Gpu,
                "gpucheck" => Kind::GpuCheck,
                _ => return None,
            };
            let len = words.next()?.parse().ok().filter(|len| *len > 0)?;
            let crc = u32::from_str_radix(words.next()?, 16).ok()?;
            Some(Request::Load(Load { kind, len, crc }))
        }
        "args" => Some(Request::Args),
        "restart" => Some(Request::Restart),
        "battery" => Some(Request::Battery),
        "touch" => Some(Request::Touch),
        "gpu" => Some(Request::Gpu(words.next()? == "on")),
        "screen" => Some(Request::Screen),
        "heat" => Some(Request::Heat(words.next()?.parse().ok()?)),
        "clock" => Some(Request::Clock(words.next()?.parse().ok()?)),
        "peek" => {
            let address = usize::from_str_radix(words.next()?, 16).ok()?;
            let words = usize::from_str_radix(words.next()?, 16).ok()?;
            (address.is_multiple_of(4) && (1..=64).contains(&words))
                .then_some(Request::Peek { address, words })
        }
        "poke" => {
            let address = usize::from_str_radix(words.next()?, 16).ok()?;
            let value = u32::from_str_radix(words.next()?, 16).ok()?;
            address
                .is_multiple_of(4)
                .then_some(Request::Poke { address, value })
        }
        _ => None,
    }
}

const fn crc_table() -> [u32; 256] {
    let mut table = [0; 256];
    let mut i = 0;
    while i < 256 {
        let mut v = i as u32;
        let mut bit = 0;
        while bit < 8 {
            v = if v & 1 != 0 {
                v >> 1 ^ 0xEDB8_8320
            } else {
                v >> 1
            };
            bit += 1;
        }
        table[i] = v;
        i += 1;
    }
    table
}

static CRC: [u32; 256] = crc_table();

/// Goes on with a CRC-32 (as zlib's); start with 0.
pub fn crc32(crc: u32, bytes: &[u8]) -> u32 {
    !bytes
        .iter()
        .fold(!crc, |c, b| c >> 8 ^ CRC[usize::from(c as u8 ^ b)])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_call_for_rescue_gets_past_a_request_that_nobody_answers() {
        let mut loader = Loader::<Bytes>::new();
        loader.feed(b"\x1Ebattery\n\x1Erescue\n", &mut |_| panic!());
        assert_eq!(loader.request(), Some(Request::Battery));
        assert!(loader.rescue());
        assert!(!loader.rescue());
    }

    #[derive(Debug, PartialEq)]
    struct Bytes(Vec<u8>, usize);
    impl Area for Bytes {
        fn push(&mut self, bytes: &[u8]) {
            assert!(bytes.len() <= self.left());
            self.0.extend(bytes);
        }
        fn left(&self) -> usize {
            self.1 - self.0.len()
        }
    }

    #[test]
    fn a_file_goes_to_its_memory_and_the_rest_to_the_console() {
        let mut loader = Loader::new();
        let mut typed = Vec::new();
        loader.feed(b"hi\x1Eload model 5 3610A686 q", &mut |b| typed.push(b));
        assert_eq!(loader.request(), None);
        loader.feed(b".gguf\nyo", &mut |b| typed.push(b));
        let Some(Request::Load(load)) = loader.request() else {
            panic!();
        };
        assert_eq!((load.kind, load.len), (Kind::Model, 5));
        assert_eq!(loader.line(), "model 5 3610A686 q.gguf");
        loader.receive(Bytes(Vec::new(), load.len));
        loader.answered();
        loader.feed(b"he\x1E", &mut |b| typed.push(b));
        assert_eq!(loader.left(), Some(2));
        loader.feed(b"loabc", &mut |b| typed.push(b));
        assert_eq!(loader.left(), Some(0));
        assert_eq!(loader.take().unwrap().0, b"he\x1Elo");
        assert_eq!(typed, b"hiyoabc");
    }

    #[test]
    fn refuses_bad_lines() {
        let mut long = b"\x1Eargs ".to_vec();
        long.extend([b'x'; LINE]);
        long.push(b'\n');
        for line in [
            &b"\x1Eload model 0 0\n"[..],
            b"\x1Eload disk 5 0\n",
            b"\x1Eload model 5 xyz\n",
            b"\x1Eresume 0 0\n",
            b"\x1E\n",
            b"\x1Epeek 3 1\n",
            b"\x1Epeek 4 41\n",
            b"\x1Epoke 4\n",
            &long,
        ] {
            let mut loader = Loader::<Bytes>::new();
            loader.feed(line, &mut |_| panic!());
            assert_eq!(loader.request(), None);
        }
        let mut loader = Loader::<Bytes>::new();
        loader.feed(b"\x1Eargs bmllm.mode=chat a=b\n", &mut |_| panic!());
        assert_eq!(loader.request(), Some(Request::Args));
        assert_eq!(loader.line(), "bmllm.mode=chat a=b");
    }

    #[test]
    fn crc_is_zlibs() {
        assert_eq!(crc32(0, b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(crc32(0, b"hel"), b"lo"), 0x3610_A686);
    }
}
