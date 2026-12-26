//! [`Audio`] over an APR link: command sequences that undo themselves, and the
//! two streams' buffers.

use alloc::collections::VecDeque;
use alloc::vec::Vec;

use crate::apr::{self, Packet, SVC_ADM, SVC_AFE, SVC_ASM};
use crate::audio::{
    Audio, AudioError, CaptureConfig, Clock, CoreVote, Event, PlaybackConfig, Ticket,
};
use crate::q6;

/// The link to the DSP's audio services.
pub trait Transport {
    /// Sends one APR packet; false when it cannot be taken now.
    fn send(&mut self, packet: &[u8]) -> bool;
    fn receive(&mut self) -> Option<Vec<u8>>;
    /// False once the DSP has given up.
    fn alive(&mut self) -> bool;
}

/// Memory the DSP reads and writes. The implementer keeps the caches in order.
pub trait DspMemory {
    /// The address of byte 0 as the DSP is told it.
    fn address(&self) -> u64;
    /// `at + data.len()` is within [`MEMORY_BYTES`].
    fn write(&mut self, at: u32, data: &[u8]);
    fn read(&mut self, at: u32, out: &mut [u8]);
}

/// Buffers of each stream.
pub const PERIODS: u32 = 8;
/// Frames in one: 20 ms.
pub const PERIOD_FRAMES: u32 = 960;
const STRIDE: u32 = 4096;
const AREA: u32 = PERIODS * STRIDE;
/// Bytes of [`DspMemory`]: the playback's periods, then the recording's.
pub const MEMORY_BYTES: u32 = 2 * AREA;
/// Recorded samples kept for [`Audio::read`].
pub const CAPTURE_SAMPLES: usize = 4 * PERIOD_FRAMES as usize * 2;
/// How long one command may take.
pub const COMMAND_MS: u64 = 1000;
const MAX_EVENTS: usize = 16;
/// Packets taken in one poll.
const RECEIVE_LIMIT: usize = 64;

const WRITE_TOKEN: u32 = 0x8000_0000;
const READ_TOKEN: u32 = 0x4000_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Play,
    Record,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step {
    Vote(CoreVote),
    Devote(CoreVote),
    Clock(Clock, bool),
    PortConfig(Side),
    PortStart(Side),
    PortStop(Side),
    Map(Side),
    Unmap(Side),
    AdmOpen(Side),
    AdmClose(Side),
    Route(Side),
    StreamOpen(Side),
    StreamClose(Side),
    Format(Side),
    Run(Side),
}

#[derive(Debug, Default)]
struct Stream {
    port: u16,
    channels: u8,
    play: Option<PlaybackConfig>,
    record: Option<CaptureConfig>,
    port_on: bool,
    mapped: Option<u32>,
    copp: Option<u16>,
    opened: bool,
    running: bool,
}

#[derive(Debug)]
struct Job {
    ticket: Ticket,
    steps: VecDeque<Step>,
    result: Result<(), AudioError>,
    /// What to undo if a step fails.
    undo: Option<Side>,
}

#[derive(Debug)]
struct Flight {
    step: Step,
    token: u32,
    opcode: u32,
    packet: Vec<u8>,
    sent: bool,
    deadline: Option<u64>,
}

/// See the module.
#[derive(Debug)]
pub struct Session<T, M> {
    transport: T,
    memory: M,
    job: Option<Job>,
    flight: Option<Flight>,
    events: VecDeque<Event>,
    votes: [Option<u32>; 2],
    clocks: Vec<Clock>,
    play: Stream,
    record: Stream,
    dead: bool,
    ticket: u32,
    token: u32,
    /// Which opening of a stream a buffer's token belongs to.
    generation: u32,
    /// Playback periods the DSP does not hold, a bit each.
    free: u32,
    filling: Vec<u8>,
    /// A full period that the link did not take: its number and bytes.
    unsent: Option<(u32, u32)>,
    /// Recording periods to hand to the DSP again.
    reads: u32,
    recorded: VecDeque<i16>,
}

fn vote_block(v: CoreVote) -> (u32, &'static [u8]) {
    match v {
        CoreVote::Macro => (3, b"LPASS_HW_MACRO"),
        CoreVote::Dcodec => (4, b"LPASS_HW_DCODEC"),
    }
}

fn close_steps(side: Side) -> [Step; 4] {
    [
        Step::StreamClose(side),
        Step::AdmClose(side),
        Step::PortStop(side),
        Step::Unmap(side),
    ]
}

impl<T: Transport, M: DspMemory> Session<T, M> {
    pub fn new(transport: T, memory: M) -> Self {
        Session {
            transport,
            memory,
            job: None,
            flight: None,
            events: VecDeque::new(),
            votes: [None; 2],
            clocks: Vec::new(),
            play: Stream::default(),
            record: Stream::default(),
            dead: false,
            ticket: 0,
            token: 0,
            generation: 0,
            free: 0,
            filling: Vec::new(),
            unsent: None,
            reads: 0,
            recorded: VecDeque::new(),
        }
    }

    pub fn transport(&mut self) -> &mut T {
        &mut self.transport
    }

    /// Nothing is held at the DSP and no sequence runs.
    /// The link and the buffers, when done.
    pub fn into_parts(self) -> (T, M) {
        (self.transport, self.memory)
    }

    pub fn idle(&self) -> bool {
        let quiet = |s: &Stream| !s.port_on && s.mapped.is_none() && s.copp.is_none() && !s.opened;
        self.job.is_none()
            && self.votes == [None; 2]
            && self.clocks.is_empty()
            && quiet(&self.play)
            && quiet(&self.record)
    }

    fn event(&mut self, e: Event) {
        let repeat = !matches!(e, Event::Done { .. }) && self.events.contains(&e);
        if !repeat && self.events.len() < MAX_EVENTS {
            self.events.push_back(e);
        }
    }

    fn start(&mut self, steps: &[Step], undo: Option<Side>) -> Result<Ticket, AudioError> {
        if self.dead {
            return Err(AudioError::NotReady);
        }
        if self.job.is_some() {
            return Err(AudioError::Busy);
        }
        self.ticket += 1;
        let ticket = Ticket(self.ticket);
        self.job = Some(Job {
            ticket,
            steps: steps.iter().copied().collect(),
            result: Ok(()),
            undo,
        });
        Ok(ticket)
    }

    fn stream(&mut self, side: Side) -> &mut Stream {
        match side {
            Side::Play => &mut self.play,
            Side::Record => &mut self.record,
        }
    }

    /// The packet of a step, or none if there is nothing for it to do. What
    /// may take effect without an answer is noted here, so that it is undone.
    fn command(&mut self, step: Step) -> Option<(u8, u16, u32, Vec<u8>)> {
        let base = self.memory.address();
        let area = |side| match side {
            Side::Play => base,
            Side::Record => base + u64::from(AREA),
        };
        Some(match step {
            Step::Vote(v) => {
                let (block, name) = vote_block(v);
                if self.votes[v as usize].is_some() {
                    return None;
                }
                (SVC_AFE, 0, q6::AFE_VOTE, q6::vote(block, name))
            }
            Step::Devote(v) => {
                let handle = self.votes[v as usize].take()?;
                let block = vote_block(v).0;
                (SVC_AFE, 0, q6::AFE_DEVOTE, q6::devote(block, handle))
            }
            Step::Clock(c, on) => {
                let held = self.clocks.iter().position(|k| k.id == c.id);
                match (on, held) {
                    (true, None) => self.clocks.push(c),
                    (false, Some(i)) => drop(self.clocks.remove(i)),
                    (false, None) => return None,
                    (true, Some(_)) => {}
                }
                (SVC_AFE, 0, q6::AFE_SVC_SET_PARAM, q6::clock_set(c, on))
            }
            Step::PortConfig(side) => {
                let s = self.stream(side);
                let payload = match (&s.play, &s.record) {
                    (Some(p), _) => q6::i2s_config(p),
                    (None, Some(r)) => q6::codec_dma_config(r),
                    (None, None) => return None,
                };
                (SVC_AFE, 0, q6::AFE_PORT_SET_PARAM, payload)
            }
            Step::PortStart(side) => {
                let s = self.stream(side);
                s.port_on = true;
                (SVC_AFE, 0, q6::AFE_PORT_START, q6::port_command(s.port))
            }
            Step::PortStop(side) => {
                let s = self.stream(side);
                if !core::mem::take(&mut s.port_on) {
                    return None;
                }
                (SVC_AFE, 0, q6::AFE_PORT_STOP, q6::port_command(s.port))
            }
            Step::Map(side) => (SVC_ASM, 0, q6::ASM_MAP, q6::asm_map(area(side), AREA)),
            Step::Unmap(side) => {
                let h = self.stream(side).mapped.take()?;
                (SVC_ASM, 0, q6::ASM_UNMAP, q6::handle(h))
            }
            Step::AdmOpen(side) => {
                let s = self.stream(side);
                let payload = q6::adm_open(s.port, s.channels, side == Side::Record);
                (SVC_ADM, s.port, q6::ADM_OPEN, payload)
            }
            Step::AdmClose(side) => {
                let copp = self.stream(side).copp.take()?;
                (SVC_ADM, copp, q6::ADM_CLOSE, Vec::new())
            }
            Step::Route(side) => {
                let copp = self.stream(side).copp?;
                let (session, recording) = match side {
                    Side::Play => (q6::PLAY_SESSION, false),
                    Side::Record => (q6::RECORD_SESSION, true),
                };
                let payload = q6::adm_route(session, copp, recording);
                (SVC_ADM, 0, q6::ADM_ROUTE, payload)
            }
            Step::StreamOpen(side) => {
                self.stream(side).opened = true;
                match side {
                    Side::Play => (
                        SVC_ASM,
                        q6::PLAY_PORT,
                        q6::ASM_OPEN_WRITE,
                        q6::asm_open_write(),
                    ),
                    Side::Record => (
                        SVC_ASM,
                        q6::RECORD_PORT,
                        q6::ASM_OPEN_READ,
                        q6::asm_open_read(),
                    ),
                }
            }
            Step::StreamClose(side) => {
                let s = self.stream(side);
                s.running = false;
                if !core::mem::take(&mut s.opened) {
                    return None;
                }
                let port = match side {
                    Side::Play => q6::PLAY_PORT,
                    Side::Record => q6::RECORD_PORT,
                };
                (SVC_ASM, port, q6::ASM_CLOSE, Vec::new())
            }
            Step::Format(Side::Play) => (
                SVC_ASM,
                q6::PLAY_PORT,
                q6::ASM_MEDIA_FORMAT,
                q6::asm_media_format(self.play.channels),
            ),
            Step::Format(Side::Record) => (
                SVC_ASM,
                q6::RECORD_PORT,
                q6::ASM_ENCDEC_PARAM,
                q6::asm_encoder(self.record.channels),
            ),
            Step::Run(side) => {
                let port = match side {
                    Side::Play => q6::PLAY_PORT,
                    Side::Record => q6::RECORD_PORT,
                };
                (SVC_ASM, port, q6::ASM_RUN, q6::asm_run())
            }
        })
    }

    /// Whether `p` answers the command in flight, and how.
    fn answer(&mut self, flight: &Flight, p: &Packet<'_>) -> Option<Result<(), AudioError>> {
        if p.token != flight.token {
            return None;
        }
        let special = match flight.step {
            Step::Vote(_) => q6::AFE_VOTE_RSP,
            Step::Map(_) => q6::ASM_MAP_RSP,
            Step::AdmOpen(_) => q6::ADM_OPEN_RSP,
            _ => 0,
        };
        if p.opcode == apr::BASIC_RSP_RESULT && p.word(0) == Some(flight.opcode) {
            let status = p.word(1).unwrap_or(u32::MAX);
            return Some(match status {
                // These commands must answer with their own opcode.
                0 if special != 0 => Err(AudioError::Refused(0)),
                0 => Ok(()),
                s => Err(AudioError::Refused(s)),
            });
        }
        if special == 0 || p.opcode != special {
            return None;
        }
        Some(match (flight.step, p.word(0)) {
            (Step::Vote(v), Some(handle)) => {
                self.votes[v as usize] = Some(handle);
                Ok(())
            }
            (Step::Map(side), Some(handle)) => {
                self.stream(side).mapped = Some(handle);
                Ok(())
            }
            (Step::AdmOpen(side), Some(0)) => match p.word(1) {
                Some(copp) => {
                    self.stream(side).copp = Some(copp as u16);
                    Ok(())
                }
                None => Err(AudioError::Refused(0)),
            },
            (_, status) => Err(AudioError::Refused(status.unwrap_or(0))),
        })
    }

    /// The step in flight ended.
    fn step_done(&mut self, step: Step, result: Result<(), AudioError>) {
        if let Err(e) = result {
            // A port that refused to start is not running.
            if let (Step::PortStart(side), AudioError::Refused(_)) = (step, e) {
                self.stream(side).port_on = false;
            }
            if let (Step::StreamOpen(side), AudioError::Refused(_)) = (step, e) {
                self.stream(side).opened = false;
            }
            if let (Step::Clock(c, true), AudioError::Refused(_)) = (step, e) {
                self.clocks.retain(|k| k.id != c.id);
            }
            if let Some(job) = &mut self.job {
                if job.result.is_ok() {
                    job.result = Err(e);
                    if let Some(side) = job.undo.take() {
                        job.steps = close_steps(side).into_iter().collect();
                    }
                }
            }
        } else if let Step::Run(side) = step {
            self.stream(side).running = true;
            if side == Side::Record {
                self.reads = (1 << PERIODS) - 1;
            }
        }
    }

    /// Moves the sequence on: sends the next command, or times one out.
    fn advance(&mut self, now_ms: u64) {
        loop {
            if let Some(f) = &mut self.flight {
                let deadline = *f.deadline.get_or_insert(now_ms + COMMAND_MS);
                if !f.sent {
                    f.sent = self.transport.send(&f.packet);
                }
                if now_ms < deadline {
                    return;
                }
                let e = if f.sent {
                    AudioError::Timeout
                } else {
                    AudioError::Link
                };
                let step = f.step;
                self.flight = None;
                self.step_done(step, Err(e));
            }
            let Some(job) = &mut self.job else { return };
            let Some(step) = job.steps.pop_front() else {
                let (ticket, result) = (job.ticket, job.result);
                self.job = None;
                self.event(Event::Done { ticket, result });
                return;
            };
            let Some((service, port, opcode, payload)) = self.command(step) else {
                continue;
            };
            self.token = self.token % 0x00ff_ffff + 1;
            let Some(packet) = apr::encode(service, port, self.token, opcode, &payload) else {
                self.step_done(step, Err(AudioError::Config));
                continue;
            };
            self.flight = Some(Flight {
                step,
                token: self.token,
                opcode,
                packet,
                sent: false,
                deadline: None,
            });
        }
    }

    fn take(&mut self, data: &[u8]) {
        let Some(p) = apr::decode(data) else { return };
        if p.token & (WRITE_TOKEN | READ_TOKEN) != 0 {
            return self.buffer_back(&p);
        }
        if p.service == SVC_ASM && p.opcode == q6::ASM_UNDERFLOW {
            return self.event(Event::Underflow);
        }
        let Some(flight) = self.flight.take() else {
            return;
        };
        match self.answer(&flight, &p) {
            Some(result) => self.step_done(flight.step, result),
            None => self.flight = Some(flight),
        }
    }

    /// The DSP is done with a buffer, or refused it.
    fn buffer_back(&mut self, p: &Packet<'_>) {
        let index = p.token & 0xff;
        if p.service != SVC_ASM
            || index >= PERIODS
            || (p.token >> 8) & 0xffff != self.generation & 0xffff
        {
            return;
        }
        let refused = p.opcode == apr::BASIC_RSP_RESULT;
        if p.token & WRITE_TOKEN != 0 {
            if refused && p.word(1) == Some(0) {
                return;
            }
            if refused || (p.opcode == q6::ASM_WRITE_DONE && p.word(3).is_some_and(|s| s != 0)) {
                self.event(Event::BufferError);
            } else if p.opcode != q6::ASM_WRITE_DONE {
                return;
            }
            self.free |= 1 << index;
            return;
        }
        if !self.record.running {
            return;
        }
        if refused && p.word(1) != Some(0) {
            return self.event(Event::BufferError); // Not handed over again.
        }
        if p.opcode != q6::ASM_READ_DONE {
            return;
        }
        let limit = PERIOD_FRAMES * u32::from(self.record.channels) * 2;
        match (p.word(0), p.word(4)) {
            (Some(0), Some(size)) if size <= limit && size % 2 == 0 => {
                let mut bytes = alloc::vec![0; size as usize];
                self.memory.read(AREA + index * STRIDE, &mut bytes);
                for pair in bytes.as_chunks::<2>().0 {
                    if self.recorded.len() >= CAPTURE_SAMPLES {
                        self.recorded.pop_front();
                        self.event(Event::Overrun);
                    }
                    self.recorded
                        .push_back(i16::from_le_bytes([pair[0], pair[1]]));
                }
            }
            _ => self.event(Event::BufferError),
        }
        self.reads |= 1 << index;
    }

    fn buffer_token(&self, kind: u32, index: u32) -> u32 {
        kind | (self.generation & 0xffff) << 8 | index
    }

    fn write_period(&mut self, index: u32, len: u32) -> bool {
        let Some(handle) = self.play.mapped else {
            return true;
        };
        let at = self.memory.address() + u64::from(index * STRIDE);
        let token = self.buffer_token(WRITE_TOKEN, index);
        let payload = q6::asm_write(at, handle, len, index);
        apr::encode(SVC_ASM, q6::PLAY_PORT, token, q6::ASM_WRITE, &payload)
            .is_some_and(|p| self.transport.send(&p))
    }

    fn hand_over_reads(&mut self) {
        let Some(handle) = self.record.mapped.filter(|_| self.record.running) else {
            self.reads = 0;
            return;
        };
        let len = PERIOD_FRAMES * u32::from(self.record.channels) * 2;
        for index in 0..PERIODS {
            if self.reads & 1 << index == 0 {
                continue;
            }
            let at = self.memory.address() + u64::from(AREA + index * STRIDE);
            let token = self.buffer_token(READ_TOKEN, index);
            let payload = q6::asm_read(at, handle, len, index);
            let sent = apr::encode(SVC_ASM, q6::RECORD_PORT, token, q6::ASM_READ, &payload)
                .is_some_and(|p| self.transport.send(&p));
            if !sent {
                return;
            }
            self.reads &= !(1 << index);
        }
    }

    fn died(&mut self) {
        self.dead = true;
        if let Some(job) = self.job.take() {
            self.event(Event::Done {
                ticket: job.ticket,
                result: Err(AudioError::NotReady),
            });
        }
        self.flight = None;
        self.votes = [None; 2];
        self.clocks.clear();
        self.play = Stream::default();
        self.record = Stream::default();
        self.unsent = None;
        self.reads = 0;
        self.recorded.clear();
        self.event(Event::Dead);
    }

    fn open(&mut self, side: Side, stream: Stream, steps: &[Step]) -> Result<Ticket, AudioError> {
        let s = self.stream(side);
        if s.opened || s.port_on || s.mapped.is_some() || s.copp.is_some() {
            return Err(AudioError::State);
        }
        let ticket = self.start(steps, Some(side))?;
        *self.stream(side) = stream;
        self.generation = self.generation.wrapping_add(1);
        Ok(ticket)
    }
}

impl<T: Transport, M: DspMemory> Audio for Session<T, M> {
    fn ready(&self) -> bool {
        !self.dead
    }

    fn poll(&mut self, now_ms: u64) {
        if self.dead {
            return;
        }
        for _ in 0..RECEIVE_LIMIT {
            let Some(data) = self.transport.receive() else {
                break;
            };
            self.take(&data);
        }
        if !self.transport.alive() {
            return self.died();
        }
        if let Some((index, len)) = self.unsent {
            if self.write_period(index, len) {
                self.unsent = None;
            }
        }
        self.hand_over_reads();
        self.advance(now_ms);
    }

    fn next_event(&mut self) -> Option<Event> {
        self.events.pop_front()
    }

    fn vote(&mut self, vote: CoreVote) -> Result<Ticket, AudioError> {
        self.start(&[Step::Vote(vote)], None)
    }

    fn devote(&mut self, vote: CoreVote) -> Result<Ticket, AudioError> {
        self.start(&[Step::Devote(vote)], None)
    }

    fn set_clock(&mut self, clock: Clock, on: bool) -> Result<Ticket, AudioError> {
        if on && self.clocks.len() >= 8 {
            return Err(AudioError::Config);
        }
        self.start(&[Step::Clock(clock, on)], None)
    }

    fn open_playback(&mut self, config: PlaybackConfig) -> Result<Ticket, AudioError> {
        if !(1..=2).contains(&config.channels) {
            return Err(AudioError::Config);
        }
        let side = Side::Play;
        let stream = Stream {
            port: config.port,
            channels: config.channels,
            play: Some(config),
            ..Stream::default()
        };
        let ticket = self.open(
            side,
            stream,
            &[
                Step::PortConfig(side),
                Step::PortStart(side),
                Step::Map(side),
                Step::AdmOpen(side),
                Step::StreamOpen(side),
                Step::Route(side),
                Step::Format(side),
                Step::Run(side),
            ],
        )?;
        self.free = (1 << PERIODS) - 1;
        self.filling.clear();
        self.unsent = None;
        Ok(ticket)
    }

    fn write(&mut self, samples: &[i16]) -> usize {
        if !self.play.running || self.dead {
            return 0;
        }
        let channels = usize::from(self.play.channels);
        let period = (PERIOD_FRAMES * u32::from(self.play.channels) * 2) as usize;
        let mut taken = 0;
        for frame in samples.chunks_exact(channels) {
            if self.unsent.is_some() || self.free == 0 {
                break;
            }
            for s in frame {
                self.filling.extend_from_slice(&s.to_le_bytes());
            }
            taken += channels;
            if self.filling.len() < period {
                continue;
            }
            let index = self.free.trailing_zeros();
            self.memory.write(index * STRIDE, &self.filling);
            self.filling.clear();
            self.free &= !(1 << index);
            if !self.write_period(index, period as u32) {
                self.unsent = Some((index, period as u32));
            }
        }
        taken
    }

    fn close_playback(&mut self) -> Result<Ticket, AudioError> {
        if !self.play.opened && !self.play.port_on {
            return Err(AudioError::State);
        }
        let ticket = self.start(&close_steps(Side::Play), None)?;
        self.play.running = false;
        self.unsent = None;
        self.filling.clear();
        Ok(ticket)
    }

    fn open_capture(&mut self, config: CaptureConfig) -> Result<Ticket, AudioError> {
        if !(1..=2).contains(&config.channels)
            || config.mask.count_ones() != u32::from(config.channels)
        {
            return Err(AudioError::Config);
        }
        let side = Side::Record;
        let stream = Stream {
            port: config.port,
            channels: config.channels,
            record: Some(config),
            ..Stream::default()
        };
        let ticket = self.open(
            side,
            stream,
            &[
                Step::Map(side),
                Step::StreamOpen(side),
                Step::Format(side),
                Step::AdmOpen(side),
                Step::Route(side),
                Step::PortConfig(side),
                Step::PortStart(side),
                Step::Run(side),
            ],
        )?;
        self.reads = 0;
        self.recorded.clear();
        Ok(ticket)
    }

    fn read(&mut self, out: &mut [i16]) -> usize {
        let n = out.len().min(self.recorded.len());
        for (slot, s) in out.iter_mut().zip(self.recorded.drain(..n)) {
            *slot = s;
        }
        n
    }

    fn close_capture(&mut self) -> Result<Ticket, AudioError> {
        if !self.record.opened && !self.record.port_on {
            return Err(AudioError::State);
        }
        let ticket = self.start(&close_steps(Side::Record), None)?;
        self.record.running = false;
        self.reads = 0;
        self.recorded.clear();
        Ok(ticket)
    }

    fn cancel(&mut self) -> Result<Ticket, AudioError> {
        if self.dead {
            return Err(AudioError::NotReady);
        }
        // What the command in flight may have done is already noted.
        self.flight = None;
        if let Some(job) = self.job.take() {
            self.event(Event::Done {
                ticket: job.ticket,
                result: Err(AudioError::State),
            });
        }
        let mut steps = Vec::new();
        steps.extend(close_steps(Side::Play));
        steps.extend(close_steps(Side::Record));
        steps.extend(self.clocks.iter().map(|&c| Step::Clock(c, false)));
        steps.push(Step::Devote(CoreVote::Dcodec));
        steps.push(Step::Devote(CoreVote::Macro));
        self.play.running = false;
        self.record.running = false;
        self.unsent = None;
        self.filling.clear();
        self.reads = 0;
        self.recorded.clear();
        self.start(&steps, None)
    }
}
