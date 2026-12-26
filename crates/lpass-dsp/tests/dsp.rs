//! The bring-up against a made-up DSP, secure world, AOSS and shared memory.

use std::collections::VecDeque;

use lpass_dsp::audio::{Audio, CoreVote, Event};
use lpass_dsp::dsp::*;
use lpass_dsp::scm::PasCall;
use lpass_dsp::session::{DspMemory, Session};
use lpass_dsp::shared::{Shared, SMEM_SIZE};
use lpass_dsp::{apr, q6, smem};

const PART: u32 = 0x1000;
const PART_SIZE: u32 = 0x2_0000;
const AOSS_BOX: u32 = 0x100;

#[derive(Default, Clone, Copy, PartialEq, Debug)]
enum Fault {
    #[default]
    None,
    Unreserved,
    Cached,
    AlreadyRan,
    Refuse(u32),
    NoReady,
    Fatal,
    AossSilent,
    NoRails,
    Locked,
    BadRead,
    NoChannel,
    NoServices,
    NoStopAck,
}

struct Sim {
    memory: Vec<u8>,
    time_us: u64,
    fault: Fault,
    aoss: [u32; 256],
    dsp_memory: Vec<u8>,
    calls: Vec<u32>,
    messages: Vec<String>,
    rails: bool,
    listening: bool,
    locked: bool,
    up: bool,
    /// Items the DSP made: its SMP2P word and its queue.
    theirs: u32,
    their_queue: u32,
    our_queue: u32,
    descriptor: u32,
    ours: u32,
    /// Buffers we offered per channel: ids.
    intents: [VecDeque<u32>; 2],
    log: Vec<String>,
}

fn put(m: &mut [u8], at: u32, v: u32) {
    m[at as usize..][..4].copy_from_slice(&v.to_le_bytes());
}

fn get(m: &[u8], at: u32) -> u32 {
    u32::from_le_bytes(m[at as usize..][..4].try_into().unwrap())
}

impl Sim {
    fn new(fault: Fault) -> Sim {
        let mut memory = vec![0; SMEM_SIZE as usize];
        let toc = SMEM_SIZE - 0x1000;
        memory[toc as usize..][..4].copy_from_slice(b"$TOC");
        put(&mut memory, toc + 4, 1);
        put(&mut memory, toc + 8, 1);
        let entry = toc + 32;
        put(&mut memory, entry, PART);
        put(&mut memory, entry + 4, PART_SIZE);
        put(&mut memory, entry + 12, u32::from(smem::ADSP) << 16);
        put(&mut memory, entry + 16, 64);
        memory[PART as usize..][..4].copy_from_slice(b"$PRT");
        put(&mut memory, PART + 8, PART_SIZE);
        put(&mut memory, PART + 12, 32);
        put(&mut memory, PART + 16, PART_SIZE);
        let mut aoss = [0; 256];
        aoss[0] = 0x4d41_494c;
        aoss[1] = 1;
        aoss[0x34 / 4] = 0x80;
        aoss[0x38 / 4] = AOSS_BOX;
        let mut sim = Sim {
            memory,
            time_us: 0,
            fault,
            aoss,
            dsp_memory: vec![0xee; 0x20000],
            calls: Vec::new(),
            messages: Vec::new(),
            rails: false,
            listening: false,
            locked: false,
            up: false,
            theirs: 0,
            their_queue: 0,
            our_queue: 0,
            descriptor: 0,
            ours: 0,
            intents: Default::default(),
            log: Vec::new(),
        };
        if fault == Fault::AlreadyRan {
            smem::alloc(&mut sim, 443, 340).unwrap();
        }
        sim
    }

    fn boot_dsp(&mut self) {
        self.up = true;
        let theirs = smem::alloc(self, 443, 340).unwrap().at;
        self.theirs = theirs;
        let queue = smem::alloc(self, 480, 0x1000).unwrap().at;
        self.their_queue = queue;
        self.ours = smem::find(self, 429).unwrap().at;
        self.our_queue = smem::find(self, 479).unwrap().at;
        self.descriptor = smem::find(self, 478).unwrap().at;
        put(&mut self.memory, theirs, 0x504d_5324);
        put(&mut self.memory, theirs + 4, 1 << 8 | 1);
        put(&mut self.memory, theirs + 12, 16 | 1 << 16);
        self.memory[theirs as usize + 20..][..12].copy_from_slice(b"slave-kernel");
        let state = match self.fault {
            Fault::NoReady => 0,
            Fault::Fatal => 1,
            _ => 2 | 4,
        };
        put(&mut self.memory, theirs + 36, state);
    }

    /// One message into the DSP's queue.
    fn send(&mut self, cmd: u16, p1: u16, p2: u32, more: &[u8]) {
        let mut m = cmd.to_le_bytes().to_vec();
        m.extend(p1.to_le_bytes());
        m.extend(p2.to_le_bytes());
        m.extend_from_slice(more);
        m.resize(m.len().next_multiple_of(8), 0);
        let mut head = get(&self.memory, self.descriptor + 12);
        for b in m {
            self.memory[(self.their_queue + head) as usize] = b;
            head = (head + 1) % 0x1000;
        }
        put(&mut self.memory, self.descriptor + 12, head);
    }

    fn data(&mut self, channel: u16, payload: &[u8]) {
        let c = usize::from(channel - 1);
        let id = self.intents[c].pop_front().expect("an intent of ours");
        self.intents[c].push_back(id);
        let mut more = (payload.len() as u32).to_le_bytes().to_vec();
        more.extend(0u32.to_le_bytes());
        more.extend_from_slice(payload);
        // The DSP numbers the channels 11 and 12.
        self.send(9, channel + 10, id, &more);
    }

    /// The DSP reads our queue.
    fn serve(&mut self) {
        loop {
            let head = get(&self.memory, self.descriptor + 4);
            let tail = get(&self.memory, self.descriptor);
            if head == tail {
                return;
            }
            let at = |k: u32, m: &[u8], q: u32| m[(q + (tail + k) % 0x4000) as usize];
            let bytes: Vec<u8> = (0..(head + 0x4000 - tail) % 0x4000)
                .map(|k| at(k, &self.memory, self.our_queue))
                .collect();
            let cmd = u16::from_le_bytes([bytes[0], bytes[1]]);
            let p1 = u16::from_le_bytes([bytes[2], bytes[3]]);
            let p2 = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
            let chunk = |k: usize| u32::from_le_bytes(bytes[k..k + 4].try_into().unwrap());
            let len = match cmd {
                2 => 8 + p2 as usize,
                5 => 16,
                9 => 16 + chunk(8) as usize,
                _ => 8,
            }
            .next_multiple_of(8);
            put(
                &mut self.memory,
                self.descriptor,
                (tail + len as u32) % 0x4000,
            );
            match cmd {
                0 => {
                    self.send(1, 1, p2, &[]);
                    self.send(0, 1, 1, &[]);
                    if self.fault != Fault::NoChannel {
                        self.send(2, 11, 14, b"apr_audio_svc\0");
                    }
                    self.send(2, 12, 7, b"IPCRTR\0");
                    self.send(2, 13, 6, b"other\0");
                }
                2 => {
                    self.send(4, p1, 0, &[]);
                    let mut intent = 0x1000u32.to_le_bytes().to_vec();
                    intent.extend(5u32.to_le_bytes());
                    self.send(5, p1 + 10, 1, &intent);
                }
                5 => self.intents[usize::from(p1 - 1)].push_back(chunk(12)),
                9 => {
                    self.send(14, p1 + 10, p2, &[]);
                    if p1 == 1 {
                        self.apr(&bytes[16..16 + chunk(8) as usize]);
                    }
                }
                _ => {}
            }
        }
    }

    fn apr(&mut self, packet: &[u8]) {
        let p = apr::decode(packet).unwrap();
        let (opcode, words) = match p.opcode {
            q6::CORE_GET_STATE => (
                q6::CORE_GET_STATE_RSP,
                vec![u32::from(self.fault != Fault::NoServices)],
            ),
            q6::CORE_GET_VERSIONS => (q6::CORE_GET_VERSIONS_RSP, vec![1, 2]),
            q6::AFE_VOTE => (q6::AFE_VOTE_RSP, vec![3]),
            o => (apr::BASIC_RSP_RESULT, vec![o, 0]),
        };
        let payload: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let reply = apr::encode(p.service, p.port, p.token, opcode, &payload).unwrap();
        self.data(1, &reply);
    }
}

impl Shared for Sim {
    fn read(&mut self, at: u32, out: &mut [u8]) {
        match self.memory.get(at as usize..at as usize + out.len()) {
            Some(s) => out.copy_from_slice(s),
            None => out.fill(0),
        }
    }
    fn write32(&mut self, at: u32, value: u32) {
        assert_eq!(at % 4, 0);
        put(&mut self.memory, at, value);
    }
    fn barrier(&mut self) {}
}

impl Hw for Sim {
    fn now_ms(&mut self) -> u64 {
        self.time_us += 1;
        self.time_us / 1000
    }
    fn pause_us(&mut self, us: u32) {
        self.time_us += u64::from(us);
    }
    fn log(&mut self, line: std::fmt::Arguments<'_>) {
        self.log.push(line.to_string());
    }
    fn reserved(&mut self, _: u64, _: u64) -> bool {
        self.fault != Fault::Unreserved
    }
    fn uncached(&mut self, _: u64, _: u64) -> bool {
        self.fault != Fault::Cached
    }
    fn lock(&mut self, take: bool) -> bool {
        self.locked = take && self.fault != Fault::Locked;
        !take || self.locked
    }
    fn ring(&mut self, signal: u16) {
        if !self.up {
            return;
        }
        if signal == 0 {
            self.serve();
        } else if get(&self.memory, self.ours + 36) & 1 != 0 && self.fault != Fault::NoStopAck {
            let state = get(&self.memory, self.theirs + 36);
            put(&mut self.memory, self.theirs + 36, state | 8);
        }
    }
    fn ring_aop(&mut self) {
        if self.fault == Fault::AossSilent {
            return;
        }
        let a = &mut self.aoss;
        a[0x28 / 4] = a[0x24 / 4];
        a[0x14 / 4] = a[0x2c / 4];
        a[0x30 / 4] = a[0x2c / 4];
        let at = AOSS_BOX as usize / 4;
        if a[at] != 0 {
            let text: Vec<u8> = (0..16).flat_map(|i| a[at + 1 + i].to_le_bytes()).collect();
            let text = String::from_utf8(text).unwrap();
            self.messages.push(text.trim_end_matches('\0').into());
            a[at] = 0;
        }
    }
    fn listen(&mut self, on: bool) {
        self.listening = on;
    }
    fn rails(&mut self, on: bool) -> Result<(), &'static str> {
        if on && self.fault == Fault::NoRails {
            return Err("no rail");
        }
        self.rails = on;
        Ok(())
    }
    fn aoss_read(&mut self, at: u32) -> u32 {
        self.aoss[at as usize / 4]
    }
    fn aoss_write(&mut self, at: u32, value: u32) {
        self.aoss[at as usize / 4] = value;
    }
    fn scm(&mut self, call: &PasCall) -> (i32, u64) {
        let command = call.function_id & 0xff;
        self.calls.push(command);
        if self.fault == Fault::Refuse(command) {
            return (-22, 0);
        }
        match command {
            5 => self.boot_dsp(),
            6 => self.up = false,
            _ => {}
        }
        (0, 0)
    }
    fn metadata(&mut self, _: &[u8]) -> Option<u64> {
        Some(0xa000_0000)
    }
    fn place(&mut self, offset: u32, data: &[u8], zeros: u32) -> bool {
        let at = offset as usize;
        self.dsp_memory[at..][..data.len()].copy_from_slice(data);
        self.dsp_memory[at + data.len()..][..zeros as usize].fill(0);
        self.fault != Fault::BadRead
    }
}

/// A header with a hash segment and two loadable segments, relocatable.
fn mdt() -> Vec<u8> {
    let mut m = vec![0u8; 52];
    m[..6].copy_from_slice(b"\x7fELF\x01\x01");
    put(&mut m, 28, 52);
    m[42] = 32;
    m[44] = 3;
    let segment = |kind, paddr, file, memory, flags| {
        [kind, 0, 0, paddr, file, memory, flags, 0x1000]
            .iter()
            .flat_map(|w: &u32| w.to_le_bytes())
            .collect::<Vec<u8>>()
    };
    m.extend(segment(0, 0, 40, 40, 2 << 24));
    m.extend(segment(1, 0x8000_0000, 16, 0x2000, 1 << 27));
    m.extend(segment(1, 0x8000_2000, 0, 0x1000, 0));
    m.resize(52 + 96 + 40, 7);
    m
}

const DATA: [u8; 16] = [0x5a; 16];

fn start(fault: Fault, last: u8) -> (Dsp<Sim>, Result<(), Stopped>) {
    let mdt = mdt();
    let segments = [(1, &DATA[..])];
    let image = Image {
        mdt: &mdt,
        segments: &segments,
    };
    let mut dsp = Dsp::new(Sim::new(fault));
    let result = dsp.start(image, last);
    (dsp, result)
}

/// Everything asked for has been given back.
fn undone(dsp: &mut Dsp<Sim>) {
    let started = dsp.started();
    let s = dsp.hw();
    assert!(!started && !s.up && !s.rails && !s.listening && !s.locked);
    if let Some(on) = s.messages.iter().position(|m| m.contains("val: on")) {
        assert!(s.messages[on..].iter().any(|m| m.contains("val: off")));
    }
}

struct NoMemory;

impl DspMemory for NoMemory {
    fn address(&self) -> u64 {
        0
    }
    fn write(&mut self, _: u32, _: &[u8]) {}
    fn read(&mut self, _: u32, _: &mut [u8]) {}
}

#[test]
fn all_steps_then_a_question_and_the_stop() {
    let (dsp, result) = start(Fault::None, STEPS);
    let mut session = Session::new(dsp, NoMemory);
    assert_eq!(result, Ok(()));
    let ticket = session.vote(CoreVote::Macro).unwrap();
    let mut events = Vec::new();
    for t in 0..20 {
        session.poll(t);
        events.extend(session.next_event());
    }
    assert_eq!(
        events,
        [Event::Done {
            ticket,
            result: Ok(())
        }]
    );
    let dsp = session.transport();
    assert!(dsp.stop());
    undone(dsp);
    let s = dsp.hw();
    assert_eq!(s.calls, [1, 2, 5, 6]);
    assert_eq!(&s.dsp_memory[..17], [&DATA[..], &[0]].concat());
    assert_eq!(s.messages.len(), 2);
}

#[test]
fn a_run_stopped_at_any_step_touches_only_that_much() {
    for last in 1..=STEPS {
        let (mut dsp, result) = start(Fault::None, last);
        assert_eq!(result, Ok(()), "{last}");
        assert_eq!(
            dsp.hw().calls.len(),
            [0, 0, 2, 2, 2, 3, 3, 3][last as usize - 1]
        );
        assert!(dsp.stop(), "{last}");
        undone(&mut dsp);
    }
}

#[test]
fn every_surprise_stops_and_is_undone() {
    let cases = [
        (Fault::Unreserved, 1),
        (Fault::AlreadyRan, 1),
        (Fault::Cached, 3),
        (Fault::Refuse(1), 3),
        (Fault::Refuse(2), 3),
        (Fault::BadRead, 4),
        (Fault::Locked, 5),
        (Fault::NoRails, 6),
        (Fault::AossSilent, 6),
        (Fault::Refuse(5), 6),
        (Fault::NoReady, 6),
        (Fault::Fatal, 6),
        (Fault::NoChannel, 7),
        (Fault::NoServices, 8),
    ];
    for (fault, step) in cases {
        let (mut dsp, result) = start(fault, STEPS);
        assert_eq!(result.map_err(|s| s.step), Err(step), "{fault:?}");
        undone(&mut dsp);
        let calls = &dsp.hw().calls;
        // A refusal is final.
        if let Fault::Refuse(c) = fault {
            assert_eq!(calls.last(), Some(&c), "{fault:?}");
        }
        if step < 3 {
            assert!(calls.is_empty());
        }
    }
}

#[test]
fn a_stop_that_is_not_acknowledged_still_shuts_down() {
    let (mut dsp, result) = start(Fault::NoStopAck, STEPS);
    assert_eq!(result, Ok(()));
    assert!(dsp.stop());
    undone(&mut dsp);
}

#[test]
fn a_shutdown_the_secure_world_refuses_is_told() {
    let (mut dsp, result) = start(Fault::Refuse(6), STEPS);
    assert_eq!(result, Ok(()));
    assert!(!dsp.stop());
    assert!(dsp.started());
}
