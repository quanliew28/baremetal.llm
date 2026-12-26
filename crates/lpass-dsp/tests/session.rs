//! The sound sequences against made-up audio services.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;

use lpass_dsp::apr;
use lpass_dsp::audio::*;
use lpass_dsp::q6;
use lpass_dsp::session::*;

#[derive(Default)]
struct Dsp {
    /// Commands seen: service, port, token, opcode, payload.
    seen: Vec<(u8, u16, u32, u32, Vec<u8>)>,
    replies: VecDeque<Vec<u8>>,
    /// This opcode is refused, or not answered.
    refuse: Option<u32>,
    silent: Option<u32>,
    deaf: bool,
    dead: bool,
    memory: Vec<u8>,
}

impl Dsp {
    fn reply(&mut self, service: u8, port: u16, token: u32, opcode: u32, words: &[u32]) {
        let payload: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let packet = apr::encode(service, port, token, opcode, &payload).unwrap();
        self.replies.push_back(packet);
    }
}

#[derive(Clone, Default)]
struct Link(Rc<RefCell<Dsp>>);

impl Transport for Link {
    fn send(&mut self, packet: &[u8]) -> bool {
        let mut d = self.0.borrow_mut();
        if d.deaf {
            return false;
        }
        let p = apr::decode(packet).unwrap();
        let (service, port, token, opcode) = (p.service, p.port, p.token, p.opcode);
        d.seen
            .push((service, port, token, opcode, p.payload.to_vec()));
        if d.silent == Some(opcode) {
            return true;
        }
        let basic = apr::BASIC_RSP_RESULT;
        if d.refuse == Some(opcode) {
            d.reply(service, port, token, basic, &[opcode, 2]);
            return true;
        }
        match opcode {
            q6::AFE_VOTE => d.reply(service, port, token, q6::AFE_VOTE_RSP, &[77]),
            q6::ASM_MAP => d.reply(service, port, token, q6::ASM_MAP_RSP, &[0x55]),
            q6::ADM_OPEN => d.reply(service, port, token, q6::ADM_OPEN_RSP, &[0, 9]),
            q6::ASM_WRITE | q6::ASM_READ => {}
            _ => d.reply(service, port, token, basic, &[opcode, 0]),
        }
        true
    }
    fn receive(&mut self) -> Option<Vec<u8>> {
        self.0.borrow_mut().replies.pop_front()
    }
    fn alive(&mut self) -> bool {
        !self.0.borrow().dead
    }
}

struct Memory(Rc<RefCell<Dsp>>);

impl DspMemory for Memory {
    fn address(&self) -> u64 {
        0x1_1000_0000
    }
    fn write(&mut self, at: u32, data: &[u8]) {
        self.0.borrow_mut().memory[at as usize..][..data.len()].copy_from_slice(data);
    }
    fn read(&mut self, at: u32, out: &mut [u8]) {
        out.copy_from_slice(&self.0.borrow().memory[at as usize..][..out.len()]);
    }
}

type S = Session<Link, Memory>;

fn new() -> (S, Link) {
    let link = Link::default();
    link.0.borrow_mut().memory = vec![0; MEMORY_BYTES as usize];
    (Session::new(link.clone(), Memory(link.0.clone())), link)
}

fn run(s: &mut S, from: u64) -> Vec<Event> {
    let mut events = Vec::new();
    for t in (from..from + 20_000).step_by(100) {
        s.poll(t);
        while let Some(e) = s.next_event() {
            events.push(e);
        }
    }
    events
}

fn done(ticket: Ticket, result: Result<(), AudioError>) -> Event {
    Event::Done { ticket, result }
}

fn opcodes(l: &Link) -> Vec<u32> {
    l.0.borrow().seen.iter().map(|c| c.3).collect()
}

const PLAY: PlaybackConfig = PlaybackConfig {
    port: PlaybackConfig::TERTIARY_MI2S,
    line: DataLine::Sd1,
    channels: 2,
};
const MIC: CaptureConfig = CaptureConfig {
    port: CaptureConfig::TX_CDC_DMA_TX_3,
    channels: 1,
    mask: 1,
};

#[test]
fn votes_and_clocks_are_held_and_given_back() {
    let (mut s, l) = new();
    let t = s.vote(CoreVote::Macro).unwrap();
    assert_eq!(s.vote(CoreVote::Dcodec), Err(AudioError::Busy));
    assert_eq!(run(&mut s, 0), [done(t, Ok(()))]);
    let t = s.set_clock(Clock::TX_CORE, true).unwrap();
    assert_eq!(run(&mut s, 0), [done(t, Ok(()))]);
    assert!(!s.idle());
    let t = s.cancel().unwrap();
    assert_eq!(run(&mut s, 0), [done(t, Ok(()))]);
    assert!(s.idle());
    assert_eq!(
        opcodes(&l),
        [
            q6::AFE_VOTE,
            q6::AFE_SVC_SET_PARAM,
            q6::AFE_SVC_SET_PARAM,
            q6::AFE_DEVOTE
        ]
    );
    let seen = &l.0.borrow().seen;
    assert_eq!(&seen[3].4[4..8], 77u32.to_le_bytes());
}

#[test]
fn playback_opens_streams_and_closes() {
    let (mut s, l) = new();
    assert_eq!(s.write(&[0; 8]), 0, "not open");
    let t = s.open_playback(PLAY).unwrap();
    assert_eq!(run(&mut s, 0), [done(t, Ok(()))]);
    assert_eq!(s.open_playback(PLAY), Err(AudioError::State));
    let samples: Vec<i16> = (0..960 * 2 * 9).map(|i| i as i16).collect();
    // Eight buffers, then nothing more fits.
    assert_eq!(s.write(&samples), 960 * 2 * 8);
    assert_eq!(s.write(&samples), 0);
    let writes: Vec<_> =
        l.0.borrow()
            .seen
            .iter()
            .filter(|c| c.3 == q6::ASM_WRITE)
            .cloned()
            .collect();
    assert_eq!(writes.len(), 8);
    assert_eq!(&writes[1].4[..8], 0x1_1000_1000u64.to_le_bytes());
    assert_eq!(&l.0.borrow().memory[4096..4098], (1920i16).to_le_bytes());
    // One comes back; a stale one and a wrong index are not believed.
    let token = writes[0].2;
    let done_words = [0, 0, 0, 0];
    for t in [token ^ 0x100, token | 0x20, token] {
        l.0.borrow_mut().reply(
            apr::SVC_ASM,
            q6::PLAY_PORT,
            t,
            q6::ASM_WRITE_DONE,
            &done_words,
        );
    }
    s.poll(1);
    assert_eq!(s.write(&samples), 960 * 2);
    l.0.borrow_mut()
        .reply(apr::SVC_ASM, q6::PLAY_PORT, 0, q6::ASM_UNDERFLOW, &[]);
    l.0.borrow_mut()
        .reply(apr::SVC_ASM, q6::PLAY_PORT, 0, q6::ASM_UNDERFLOW, &[]);
    s.poll(2);
    assert_eq!(s.next_event(), Some(Event::Underflow));
    assert_eq!(s.next_event(), None);
    let t = s.close_playback().unwrap();
    assert_eq!(run(&mut s, 3), [done(t, Ok(()))]);
    assert!(s.idle());
    let ops = opcodes(&l);
    assert_eq!(
        ops[ops.len() - 4..],
        [
            q6::ASM_CLOSE,
            q6::ADM_CLOSE,
            q6::AFE_PORT_STOP,
            q6::ASM_UNMAP
        ]
    );
}

#[test]
fn a_full_link_keeps_the_period_and_sends_it_later() {
    let (mut s, l) = new();
    s.open_playback(PLAY).unwrap();
    run(&mut s, 0);
    l.0.borrow_mut().deaf = true;
    assert_eq!(s.write(&[1; 960 * 2 * 3]), 960 * 2);
    l.0.borrow_mut().deaf = false;
    s.poll(1);
    assert_eq!(s.write(&[1; 960 * 2]), 960 * 2);
    assert_eq!(
        opcodes(&l).iter().filter(|&&o| o == q6::ASM_WRITE).count(),
        2
    );
}

#[test]
fn every_refused_or_unanswered_step_is_undone() {
    let steps = [
        q6::AFE_PORT_SET_PARAM,
        q6::AFE_PORT_START,
        q6::ASM_MAP,
        q6::ADM_OPEN,
        q6::ASM_OPEN_WRITE,
        q6::ADM_ROUTE,
        q6::ASM_MEDIA_FORMAT,
        q6::ASM_RUN,
    ];
    for refused in [true, false] {
        for step in steps {
            let (mut s, l) = new();
            if refused {
                l.0.borrow_mut().refuse = Some(step);
            } else {
                l.0.borrow_mut().silent = Some(step);
            }
            let t = s.open_playback(PLAY).unwrap();
            let why = if refused {
                AudioError::Refused(2)
            } else {
                AudioError::Timeout
            };
            assert_eq!(run(&mut s, 0), [done(t, Err(why))], "{step:#x} {refused}");
            assert!(s.idle(), "{step:#x} {refused}");
            assert_eq!(s.write(&[0; 4]), 0);
        }
        for step in [q6::ASM_OPEN_READ, q6::ASM_ENCDEC_PARAM, q6::AFE_PORT_START] {
            let (mut s, l) = new();
            l.0.borrow_mut().refuse = Some(step);
            let t = s.open_capture(MIC).unwrap();
            assert_eq!(run(&mut s, 0), [done(t, Err(AudioError::Refused(2)))]);
            assert!(s.idle(), "{step:#x}");
        }
    }
}

#[test]
fn a_link_that_takes_nothing_times_out() {
    let (mut s, l) = new();
    l.0.borrow_mut().deaf = true;
    let t = s.vote(CoreVote::Macro).unwrap();
    assert_eq!(run(&mut s, 0), [done(t, Err(AudioError::Link))]);
}

#[test]
fn recording_reads_bounds_and_overruns() {
    let (mut s, l) = new();
    let t = s.open_capture(MIC).unwrap();
    assert_eq!(run(&mut s, 0), [done(t, Ok(()))]);
    let reads: Vec<_> =
        l.0.borrow()
            .seen
            .iter()
            .filter(|c| c.3 == q6::ASM_READ)
            .map(|c| c.2)
            .collect();
    assert_eq!(reads.len(), 8);
    let area = 8 * 4096;
    l.0.borrow_mut().memory[area..area + 4].copy_from_slice(&[1, 0, 2, 0]);
    let answer = |size: u32, token: u32| {
        l.0.borrow_mut().reply(
            apr::SVC_ASM,
            q6::RECORD_PORT,
            token,
            q6::ASM_READ_DONE,
            &[0, 0, 0, 0, size],
        );
    };
    answer(4, reads[0]);
    s.poll(1);
    let mut out = [0; 16];
    assert_eq!(s.read(&mut out), 2);
    assert_eq!(out[..2], [1, 2]);
    // Too long for a buffer: not copied.
    answer(100_000, reads[1]);
    s.poll(2);
    assert_eq!(s.next_event(), Some(Event::BufferError));
    assert_eq!(s.read(&mut out), 0);
    for &token in reads.iter().chain(&reads) {
        answer(1920, token);
    }
    s.poll(3);
    s.poll(4);
    assert_eq!(s.next_event(), Some(Event::Overrun));
    let mut all = vec![0; 100_000];
    assert_eq!(s.read(&mut all), CAPTURE_SAMPLES);
    s.cancel().unwrap();
    run(&mut s, 5);
    assert!(s.idle());
    assert_eq!(s.read(&mut all), 0);
}

#[test]
fn a_dsp_that_dies_closes_everything() {
    let (mut s, l) = new();
    s.open_playback(PLAY).unwrap();
    run(&mut s, 0);
    let t = s.open_capture(MIC).unwrap();
    l.0.borrow_mut().dead = true;
    s.poll(1);
    assert_eq!(s.next_event(), Some(done(t, Err(AudioError::NotReady))));
    assert_eq!(s.next_event(), Some(Event::Dead));
    assert!(!s.ready() && s.idle());
    assert_eq!(s.vote(CoreVote::Macro), Err(AudioError::NotReady));
}

#[test]
fn rubbish_from_the_dsp_changes_nothing() {
    let (mut s, l) = new();
    let t = s.vote(CoreVote::Macro).unwrap();
    s.poll(0);
    let mut seed = 1u32;
    for len in 0..300 {
        let bytes: Vec<u8> = (0..len % 90)
            .map(|_| {
                seed = seed.wrapping_mul(1103515245).wrapping_add(12345);
                (seed >> 16) as u8
            })
            .collect();
        l.0.borrow_mut().replies.push_front(bytes);
        s.poll(1);
    }
    assert_eq!(run(&mut s, 2), [done(t, Ok(()))]);
}

#[test]
fn bad_configurations_are_refused() {
    let (mut s, _) = new();
    let three = PlaybackConfig {
        channels: 3,
        ..PLAY
    };
    assert_eq!(s.open_playback(three), Err(AudioError::Config));
    let mask = CaptureConfig { mask: 3, ..MIC };
    assert_eq!(s.open_capture(mask), Err(AudioError::Config));
    assert_eq!(s.close_playback(), Err(AudioError::State));
    assert_eq!(s.close_capture(), Err(AudioError::State));
}
