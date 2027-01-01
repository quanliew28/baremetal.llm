//! The GPU of the A8, for calculations: starts Apple's firmware on it and
//! hands it jobs. It is off until the host sends that firmware
//! (`tools/ipad-mini4.py gpu FILE BORDER`).

pub mod bus;
pub mod check;
pub mod firmware;
pub mod image;
pub mod job;
pub mod memory;
pub mod mul;
pub mod share;

use crate::mmio::{delay_us, now_us, wait};
use crate::uart::print;
use bus::Fault;
use firmware::{Object, Shared, BORDER_SIZE, ROOT_SIZE, SHARED_SIZE, TABLE_SIZE};
use image::BadImage;
use job::{Dispatch, Filler, Program, Tail};
use memory::{Access, Memory, Pages, Space};

/// What the GPU itself and its firmware need, in one piece that is not cached.
pub const BLOCK: usize = 6 << 20;
/// Room for page tables: 2 GiB of RAM need all of it.
const PAGES: usize = (4 << 20) + (128 << 10);
const PROGRAMS_SIZE: usize = 128 << 10;
const RECORDS_SIZE: usize = 64 << 10;
const STATE_SIZE: usize = 0x8000;

/// RAM as programs see it: this much lower than the processor.
const RAM_SHIFT: u64 = 0x7_0000_0000;
/// The address space of our programs; the firmware's own is 0.
const SLOT: u32 = 1;
const TAG: u32 = 0x40_0000;
const RING: u32 = 256;
const CONSUMER: usize = 0;
const PRODUCER: usize = 0x10;
const ENTRY: usize = 20;
const EVENT: usize = 44;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Image(BadImage),
    Fault(Fault),
    /// Page tables, programs or data did not fit.
    Room,
    /// The firmware did not say that it runs.
    Silent,
    /// It said something else: the kind of event and its first words.
    Event([u32; 4]),
    /// A ring is not as it should be.
    Ring,
    /// The address space was not loaded; the tag it has instead.
    Slot(u32),
    /// Not done in time: the last job done and the last one retired.
    Late(u32, u32),
}

impl From<Fault> for Error {
    fn from(fault: Fault) -> Self {
        Self::Fault(fault)
    }
}

/// The address that programs use for a place in RAM.
pub fn address(physical: u64) -> u64 {
    physical - RAM_SHIFT
}

#[derive(Debug)]
pub struct Gpu {
    shared: Shared,
    pages: Pages,
    /// The firmware's own address space, and that of the programs.
    own: Space,
    space: Space,
    tag: u32,
    programs: Filler,
    data: Filler,
    records: Filler,
    state: u64,
    tail: Tail,
    kept: usize,
    number: u32,
    dead: bool,
}

impl Gpu {
    /// Switches the GPU on and starts its firmware. `block` is [`BLOCK`]
    /// bytes that nobody else uses, not cached. `say` hears of each step
    /// before it is done.
    pub fn start(
        block: Memory,
        file: &[u8],
        border: &[u8],
        states: (u32, u32),
        say: &mut dyn FnMut(&str),
    ) -> Result<Self, Error> {
        let (mut gpu, thread) = Self::new(block, file, border)?;
        say("power");
        bus::power_on()?;
        say("core");
        let (revision, core) = bus::identify()?;
        print(format_args!(
            "BMLLM: GPU revision={revision:08x} core={core:08x}\n"
        ));
        let now = platform_qemu_virt::timer::counter_value();
        let top = gpu.own.root();
        gpu.shared.build(thread, border, top, now, states);
        say("firmware");
        bus::release(top, states.0)?;
        gpu.wait_alive()?;
        say("address space");
        gpu.load_space()?;
        Ok(gpu)
    }

    /// All that is only memory: the GPU is not touched yet. Also where the
    /// firmware's thread starts.
    fn new(block: Memory, file: &[u8], border: &[u8]) -> Result<(Self, image::Thread), Error> {
        if border.len() != BORDER_SIZE || block.len < BLOCK {
            return Err(Error::Room);
        }
        block.clear();
        let mut used = 0;
        let mut part = |len: usize| {
            // The state buffer wants the largest alignment, 16 KiB.
            let at = used;
            used = (at + len).next_multiple_of(0x4000);
            block.part(at, len)
        };
        let mut pages = Pages::new(part(PAGES));
        let image = part(image::SIZE);
        let shared = Shared {
            root: part(ROOT_SIZE),
            shared: part(SHARED_SIZE),
            tables: core::array::from_fn(|_| part(TABLE_SIZE)),
        };
        let zero = part(memory::PAGE as usize);
        let programs = part(PROGRAMS_SIZE);
        let records = part(RECORDS_SIZE);
        let data = part(RECORDS_SIZE);
        let state = part(STATE_SIZE);

        let own = Space::new(&mut pages).ok_or(Error::Room)?;
        let space = Space::new(&mut pages).ok_or(Error::Room)?;
        let mut map = |space: &Space, at, physical, len, access| {
            if space.map(&mut pages, at, physical, len as u64, access) {
                Ok(())
            } else {
                Err(Error::Room)
            }
        };
        map(&own, 0, zero.physical, zero.len, Access::Firmware)?;
        for (at, m) in [
            (firmware::IMAGE, &image),
            (firmware::SHARED, &shared.shared),
            (firmware::ROOT, &shared.root),
        ] {
            map(&own, at, m.physical, m.len, Access::Firmware)?;
        }
        for (at, physical, len) in [
            (firmware::REGISTERS, firmware::FENDER, firmware::FENDER_SIZE),
            (firmware::TIME, firmware::AIC + 0x1000, 0x1000),
            (firmware::RAISE, firmware::AIC + 0x4000, 0x1000),
        ] {
            map(&own, at, physical, len as usize, Access::Firmware)?;
        }
        for (offset, m) in firmware::TABLE_OFFSETS.into_iter().zip(&shared.tables) {
            let at = firmware::TABLES + offset;
            map(&own, at, m.physical, m.len, Access::Direct)?;
            map(&space, at, m.physical, m.len, Access::Direct)?;
        }
        map(
            &space,
            firmware::PROGRAMS,
            programs.physical,
            programs.len,
            Access::Direct,
        )?;
        for m in [&records, &data, &state] {
            map(
                &space,
                address(m.physical),
                m.physical,
                m.len,
                Access::Direct,
            )?;
        }

        let mut programs = Filler::new(programs, firmware::PROGRAMS);
        let tail = Tail::new(&mut programs).ok_or(Error::Room)?;
        let first = [Object::Init.address(), Object::Control.address()];
        let thread = image::unpack(
            file,
            &image,
            firmware::IMAGE,
            firmware::name(firmware::IMAGE),
            first,
        )
        .map_err(Error::Image)?;

        let gpu = Self {
            shared,
            own,
            pages,
            space,
            tag: 0,
            kept: programs.used(),
            programs,
            data: Filler::new(data, address(data.physical)),
            records: Filler::new(records, address(records.physical)),
            state: address(state.physical),
            tail,
            number: 0,
            dead: false,
        };
        #[cfg(test)]
        tests::SHARED.set(Some(gpu.shared));
        Ok((gpu, thread))
    }

    fn wait_alive(&mut self) -> Result<(), Error> {
        let start = now_us();
        loop {
            if self.listen()? {
                return Ok(());
            }
            if now_us() - start > 3_000_000 {
                self.dead = true;
                return Err(Error::Silent);
            }
            delay_us(500);
        }
    }

    /// Reads the firmware's rings empty; a full one stops it. True if it said
    /// that it runs.
    pub fn listen(&mut self) -> Result<bool, Error> {
        use Object::{EventIndex, Events, LogIndex, StatsIndex, TraceIndex};
        let discard = |object: Object, lane: usize| {
            let ring = self.shared.object(object).part(0x30 * lane, 0x30);
            let end = ring.get32(PRODUCER);
            if end >= RING {
                return Err(Error::Ring);
            }
            if ring.get32(CONSUMER) != end {
                ring.put32(CONSUMER, end);
            }
            Ok(())
        };
        for lane in 0..4 {
            discard(LogIndex, lane)?;
        }
        let (mut alive, mut bad) = (false, None);
        let (index, events) = (self.shared.object(EventIndex), self.shared.object(Events));
        let (mut at, end) = (index.get32(CONSUMER), index.get32(PRODUCER));
        if at >= RING || end >= RING {
            return Err(Error::Ring);
        }
        crate::mmu::dsb_sy();
        while at != end {
            let event = events.part(at as usize * EVENT, EVENT);
            match event.get32(0) {
                0 => alive = true,
                1 => {}
                _ => bad = Some([0, 1, 2, 3].map(|i| event.get32(4 * i))),
            }
            at = (at + 1) % RING;
            crate::mmu::dsb_sy();
            index.put32(CONSUMER, at);
        }
        discard(StatsIndex, 0)?;
        discard(TraceIndex, 0)?;
        match bad {
            Some(event) => {
                self.dead = true;
                Err(Error::Event(event))
            }
            None => Ok(alive),
        }
    }

    /// Puts an entry into one of the rings that the firmware reads.
    fn post(&self, index: Object, ring: Object, words: &[u32]) -> u32 {
        let index = self.shared.object(index);
        let at = index.get32(PRODUCER) % RING;
        let entry = self.shared.object(ring).part(at as usize * ENTRY, ENTRY);
        entry.clear();
        entry.put_words(0, words);
        crate::mmu::dsb_sy();
        let end = (at + 1) % RING;
        index.put32(PRODUCER, end);
        end
    }

    fn load_space(&mut self) -> Result<(), Error> {
        self.tag += TAG;
        let slot = SLOT as usize;
        self.shared
            .object(Object::Roots)
            .put64(8 * slot, self.space.root());
        self.shared
            .object(Object::TagHost)
            .put32(4 * slot, self.tag);
        let end = self.post(Object::CommandIndex, Object::Commands, &[3, SLOT]);
        bus::ring(0);
        let index = self.shared.object(Object::CommandIndex);
        let start = now_us();
        while index.get32(CONSUMER) != end {
            self.listen()?;
            if now_us() - start > 1_000_000 {
                self.dead = true;
                return Err(Error::Slot(u32::MAX));
            }
        }
        let seen = self.shared.object(Object::TagSeen).get32(4 * slot);
        if seen == self.tag {
            Ok(())
        } else {
            Err(Error::Slot(seen))
        }
    }

    /// Lets programs reach `len` bytes at `physical`; the address they use.
    /// Both are widened to whole pages.
    pub fn share(&mut self, physical: u64, len: u64, access: Access) -> Result<u64, Error> {
        let page = physical & !(memory::PAGE - 1);
        let len = len + physical - page;
        if !self
            .space
            .map(&mut self.pages, address(page), page, len, access)
        {
            return Err(Error::Room);
        }
        // The next job drops what the GPU remembers of the old tables.
        self.tag = self.tag.wrapping_add(TAG).max(TAG);
        crate::mmu::dsb_sy();
        self.shared
            .object(Object::TagHost)
            .put32(4 * SLOT as usize, self.tag);
        Ok(address(physical))
    }

    /// Keeps a program for later jobs.
    pub fn add_program(&mut self, code: &[u8], registers: u32, lanes: u32) -> Option<Program> {
        self.programs.reset(self.kept);
        let at = self.programs.put_code(code)?;
        self.kept = self.programs.used();
        Some(Program {
            code: (at - firmware::PROGRAMS) as u32,
            registers,
            lanes,
        })
    }

    /// Starts a job; the one before it must be done. Its number.
    pub fn submit(&mut self, dispatches: &[Dispatch<'_>]) -> Result<u32, Error> {
        if self.dead {
            return Err(Error::Silent);
        }
        self.listen()?;
        self.programs.reset(self.kept);
        self.data.reset(0);
        self.records.reset(0);
        let stream = job::stream(
            &mut self.programs,
            &mut self.data,
            &self.tail,
            dispatches,
            &mut self.records,
        )
        .ok_or(Error::Room)?;
        let number = self.number + 1;
        let channel = self.shared.channel();
        // The record that this job writes over is that of the one before the
        // last.
        let retired = || job::done(&channel).1 + 2 >= number;
        if !wait(1_000_000, retired) {
            return Err(self.late());
        }
        let end = job::write(&channel, number, SLOT, &self.tail, stream, self.state);
        self.number = number;
        crate::mmu::dsb_sy();
        job::fill(&channel, end);
        crate::mmu::dsb_sy();
        self.post(
            Object::Work2Index,
            Object::Work2,
            &[2, firmware::COMPUTE, end],
        );
        if bus::ring(2) {
            Ok(number)
        } else {
            Err(self.late())
        }
    }

    pub fn is_done(&self) -> bool {
        job::done(&self.shared.channel()).0 >= self.number
    }

    /// Waits for the last job; microseconds waited.
    pub fn finish(&mut self) -> Result<u64, Error> {
        let start = now_us();
        let mut listened = start;
        while !self.is_done() {
            let now = now_us();
            if now - listened > 1000 {
                self.listen()?;
                listened = now;
            }
            if now - start > 2_000_000 {
                return Err(self.late());
            }
        }
        crate::mmu::dsb_sy();
        Ok(now_us() - start)
    }

    /// The words that the firmware wrote about the last job's times.
    pub fn times(&self) -> [u64; 2] {
        job::times(&self.shared.channel(), self.number)
    }

    fn late(&mut self) -> Error {
        self.dead = true;
        let (done, retired) = job::done(&self.shared.channel());
        Error::Late(done, retired)
    }

    pub fn is_dead(&self) -> bool {
        self.dead
    }
}

#[cfg(test)]
mod tests {
    use super::memory::tests::memory;
    use super::*;
    use std::cell::Cell;

    std::thread_local! {
        /// Where the firmware of these tests looks.
        pub static SHARED: Cell<Option<Shared>> = const { Cell::new(None) };
        static JOBS: Cell<u32> = const { Cell::new(0) };
    }

    /// As far as the host can tell, the firmware: says that it runs, loads
    /// address spaces, and is done with every job at once.
    fn firmware(who: u32) {
        let shared = SHARED.get().unwrap();
        match who {
            bus::tests::BEGIN => {
                let index = shared.object(Object::EventIndex);
                index.put32(PRODUCER, 1);
            }
            0 => {
                let index = shared.object(Object::CommandIndex);
                index.put32(CONSUMER, index.get32(PRODUCER));
                let slot = 4 * SLOT as usize;
                let tag = shared.object(Object::TagHost).get32(slot);
                shared.object(Object::TagSeen).put32(slot, tag);
            }
            _ => {
                JOBS.set(JOBS.get() + 1);
                job::end(&shared.channel(), JOBS.get());
            }
        }
    }

    /// Everything around the calculation: the memory is enough, and each step
    /// finds what the one before it left.
    #[test]
    fn starts_and_does_jobs_with_a_pretended_firmware() {
        bus::tests::FIRMWARE.set(Some(firmware));
        let real = std::env::var("GPU_FIRMWARE").map(|path| std::fs::read(path).unwrap());
        let file = real.unwrap_or_else(|_| image::tests::file(0x1000_0000, image::WRITES));
        let block = memory(BLOCK, 0x8_7000_0000);
        let mut steps = 0;
        let mut gpu = Gpu::start(block, &file, &[0; BORDER_SIZE], (1, 1), &mut |_| steps += 1)
            .unwrap_or_else(|e| panic!("{e:x?}"));
        assert_eq!(steps, 4);
        // All of the RAM may be shared, a model at a time.
        for part in 0..4 {
            let at = 0x8_0000_0000 + (part << 29);
            let len = 1 << 29;
            assert_eq!(gpu.share(at, len, Access::Cached).unwrap(), address(at));
        }
        let programs = mul::Programs::new(&mut gpu).unwrap();
        let mut work = mul::Work {
            weights: address(0x8_1000_0000),
            pairs: address(0x8_2000_0000),
            scales: address(0x8_2010_0000),
            out: address(0x8_2020_0000),
            sizes: memory(16 * mul::MAX_STARTS, 0x8_2030_0000),
            sizes_at: address(0x8_2030_0000),
            cols: 4096,
            rows: 1024,
            tokens: 1,
        };
        for tokens in [1, 4, 7, mul::MAX_STARTS, 1] {
            work.tokens = tokens;
            let number = programs.submit(&mut gpu, &work);
            let number = number.unwrap();
            gpu.finish().unwrap();
            assert_eq!(number, JOBS.get());
        }
        work.tokens = mul::MAX_STARTS + 1;
        assert_eq!(programs.submit(&mut gpu, &work), Err(Error::Room));
        assert!(!gpu.is_dead());
    }
}
