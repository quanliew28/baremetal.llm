mod common;

use common::Random;
use pcm::convert::{self, to_f32, to_i16};
use pcm::frame::{Frame, FrameError, Header, Reader, HEADER, MAX_PAYLOAD, MAX_SAMPLES};
use pcm::ring::{Policy, Ring};
use pcm::stream::{Receiver, Rejected};

fn header(sequence: u32, time: u64, samples: u32) -> Header {
    Header {
        stream: 5,
        sequence,
        time,
        rate: 16_000,
        channels: 1,
        samples,
        end: false,
    }
}

fn bytes(h: Header) -> Vec<u8> {
    let mut out = h.encode().to_vec();
    for n in 0..h.samples * u32::from(h.channels) {
        out.extend_from_slice(&(n as i16).to_le_bytes());
    }
    out
}

fn read(data: &[u8], size: impl FnMut() -> usize) -> Vec<(Header, Vec<u8>)> {
    let mut size = size;
    let mut reader = Reader::new().unwrap();
    let mut out = Vec::new();
    let mut rest = data;
    while !rest.is_empty() {
        let mut piece = &rest[..size().clamp(1, rest.len())];
        rest = &rest[piece.len()..];
        while !piece.is_empty() {
            let (used, frame) = reader.feed(piece).unwrap();
            if let Some(f) = frame {
                out.push((f.header, f.payload.to_vec()));
            }
            piece = &piece[used..];
        }
    }
    assert!(!reader.is_partial());
    out
}

#[test]
fn layout() {
    let h = Header {
        stream: 0x0403_0201,
        sequence: 0x0807_0605,
        time: 0x1110_0f0e_0d0c_0b0a,
        rate: 48_000,
        channels: 2,
        samples: 3,
        end: true,
    };
    let mut want = b"PCM1".to_vec();
    want.extend([1, 1, 1, 2, 1, 2, 3, 4, 5, 6, 7, 8]);
    want.extend([0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f, 0x10, 0x11]);
    want.extend([0x80, 0xbb, 0, 0, 3, 0, 0, 0, 12, 0, 0, 0]);
    assert_eq!(h.encode()[..], want[..]);
    assert_eq!(Header::parse(&h.encode()), Ok(h));
}

#[test]
fn pieces_of_every_size() {
    let mut data = bytes(header(0, 0, 160));
    data.extend(bytes(Header {
        channels: 2,
        ..header(1, 160, MAX_SAMPLES)
    }));
    data.extend(bytes(Header {
        end: true,
        ..header(2, 4960, 0)
    }));
    data.extend(bytes(header(3, 4960, 1)));
    let whole = read(&data, || usize::MAX);
    assert_eq!(whole.len(), 4);
    assert_eq!(whole[1].1.len(), MAX_PAYLOAD);
    for size in 1..200 {
        assert_eq!(read(&data, || size), whole, "{size}");
    }
    let mut random = Random(3);
    for _ in 0..200 {
        assert_eq!(read(&data, || (random.next() % 5000) as usize), whole);
    }
}

#[test]
fn bad_headers_stay_bad() {
    let good = header(0, 0, 4).encode();
    let cases: [(usize, u8, FrameError); 10] = [
        (0, b'X', FrameError::NotAFrame),
        (4, 2, FrameError::Version),
        (5, 2, FrameError::Flags),
        (6, 0, FrameError::Encoding),
        (7, 0, FrameError::Channels),
        (7, 3, FrameError::Channels),
        (24, 1, FrameError::Rate),
        (28, 0, FrameError::Length),
        (31, 1, FrameError::Length),
        (32, 9, FrameError::Length),
    ];
    for (at, value, error) in cases {
        let mut bad = good;
        bad[at] = value;
        let mut reader = Reader::new().unwrap();
        assert_eq!(reader.feed(&bad).err(), Some(error), "byte {at}");
        assert_eq!(reader.feed(&good).err(), Some(error));
        reader.reset();
        assert_eq!(reader.feed(&good).unwrap().0, HEADER);
    }
}

#[test]
fn any_bytes_do_not_panic() {
    let mut random = Random(11);
    let good = bytes(header(0, 0, 20));
    for _ in 0..20_000 {
        let mut data = good.clone();
        for _ in 0..3 {
            let at = random.next() as usize % data.len();
            data[at] = random.next() as u8;
        }
        let mut reader = Reader::new().unwrap();
        let mut rest = &data[..];
        while !rest.is_empty() {
            match reader.feed(rest) {
                Ok((used, _)) => rest = &rest[used..],
                Err(_) => break,
            }
        }
    }
}

fn give(receiver: &mut Receiver, ring: &mut Ring, h: Header) -> Result<bool, Rejected> {
    let data = bytes(h);
    let frame = Frame {
        header: h,
        payload: &data[HEADER..],
    };
    receiver.accept(&frame, ring, 0).map(|a| a.gap)
}

#[test]
fn only_what_belongs_reaches_the_ring() {
    let mut ring = Ring::new(1000, 16_000, Policy::Refuse).unwrap();
    let mut r = Receiver::new();
    assert_eq!(
        give(&mut r, &mut ring, header(0, 0, 10)),
        Err(Rejected::Closed)
    );
    for (rate, channels) in [(16_000, 0), (16_000, 3), (11_025, 1)] {
        assert_eq!(r.start(5, rate, channels), Err(Rejected::Format));
        assert_eq!(r.stream(), None);
    }
    r.start(5, 16_000, 1).unwrap();
    assert_eq!(give(&mut r, &mut ring, header(0, 0, 10)), Ok(false));
    let stale = Header {
        stream: 4,
        ..header(1, 10, 10)
    };
    assert_eq!(give(&mut r, &mut ring, stale), Err(Rejected::Stale));
    let faster = Header {
        rate: 48_000,
        ..header(1, 10, 10)
    };
    assert_eq!(give(&mut r, &mut ring, faster), Err(Rejected::Format));
    assert_eq!(
        give(&mut r, &mut ring, header(0, 10, 10)),
        Err(Rejected::Repeated)
    );
    assert_eq!(
        give(&mut r, &mut ring, header(1, 9, 10)),
        Err(Rejected::Repeated)
    );
    assert_eq!(ring.len(), 10);
    assert_eq!(ring.gaps(), 0);
    // One frame of ten samples is missing.
    assert_eq!(give(&mut r, &mut ring, header(2, 20, 10)), Ok(true));
    assert_eq!((ring.gaps(), ring.next_gap()), (1, Some(10)));
    let counts = r.counts();
    assert_eq!((counts.frames, counts.rejected), (2, 4));
    assert_eq!(
        (counts.gaps, counts.lost_frames, counts.lost_samples),
        (1, 1, 10)
    );
    // A jump in time alone is a gap too.
    assert_eq!(give(&mut r, &mut ring, header(3, 1000, 10)), Ok(true));
    let last = Header {
        end: true,
        ..header(4, 1010, 0)
    };
    assert_eq!(give(&mut r, &mut ring, last), Ok(false));
    assert_eq!(r.stream(), None);
    assert_eq!(
        give(&mut r, &mut ring, header(5, 1010, 10)),
        Err(Rejected::Closed)
    );
}

#[test]
fn a_pause_drops_and_marks() {
    let mut ring = Ring::new(1000, 16_000, Policy::Refuse).unwrap();
    let mut r = Receiver::new();
    r.start(5, 16_000, 1).unwrap();
    give(&mut r, &mut ring, header(0, 0, 10)).unwrap();
    r.pause();
    give(&mut r, &mut ring, header(1, 10, 10)).unwrap();
    assert_eq!(ring.len(), 10);
    r.resume();
    give(&mut r, &mut ring, header(2, 20, 10)).unwrap();
    assert_eq!(
        (ring.len(), ring.gaps(), ring.next_gap()),
        (20, 1, Some(10))
    );
    r.stop();
    assert_eq!(
        give(&mut r, &mut ring, header(3, 30, 10)),
        Err(Rejected::Closed)
    );
}

#[test]
fn stereo_is_averaged_and_drift_is_told() {
    let mut ring = Ring::new(8000, 16_000, Policy::Refuse).unwrap();
    let mut r = Receiver::new();
    r.start(1, 16_000, 2).unwrap();
    let h = Header {
        stream: 1,
        channels: 2,
        ..header(0, 0, 1600)
    };
    let data = bytes(h);
    let frame = Frame {
        header: h,
        payload: &data[HEADER..],
    };
    assert_eq!(r.accept(&frame, &mut ring, 500).unwrap().stored, 1600);
    let mut out = [0.0; 1600];
    ring.pop(&mut out);
    // Left is 2n, right 2n + 1.
    assert_eq!(out[700], 1400.5 / 32768.0);
    assert_eq!(r.drift_ms(600), Some(0));
    assert_eq!(r.drift_ms(650), Some(50));
}

#[test]
fn converting_saturates_and_rounds() {
    for s in i16::MIN..=i16::MAX {
        assert_eq!(to_i16(to_f32(s)), s);
    }
    let cases = [
        (1.0, 32767),
        (-1.0, -32768),
        (7.0, 32767),
        (f32::INFINITY, 32767),
        (f32::NEG_INFINITY, -32768),
        (f32::NAN, 0),
        (0.5 / 32768.0, 1),
        (-0.5 / 32768.0, -1),
        (0.49 / 32768.0, 0),
    ];
    for (from, to) in cases {
        assert_eq!(to_i16(from), to, "{from}");
    }
    let mut mono = [0.0; 2];
    assert_eq!(
        convert::stereo_to_mono(&[1.0, 0.0, -0.5, -0.5, 9.0], &mut mono),
        2
    );
    assert_eq!(mono, [0.5, -0.5]);
    let mut s = [0.5, -0.5, 0.01];
    convert::apply_gain(&mut s, 4.0);
    assert_eq!(s, [1.0, -1.0, 0.04]);
    convert::apply_gain(&mut s, f32::NAN);
    assert_eq!(s, [1.0, -1.0, 0.04]);
    let mut f = [0.0; 2];
    assert_eq!(convert::i16_to_f32(&[16384, -16384, 1], &mut f), 2);
    let mut i = [0; 3];
    assert_eq!(convert::f32_to_i16(&f, &mut i), 2);
    assert_eq!(i, [16384, -16384, 0]);
}
