mod common;

use common::Random;
use pcm::ring::{Policy, Ring, RingError, MARKS, MAX_CAPACITY};

fn ramp(from: usize, count: usize) -> Vec<f32> {
    (from..from + count).map(|n| n as f32).collect()
}

fn drain(ring: &mut Ring) -> Vec<f32> {
    let mut out = vec![0.0; ring.len()];
    assert_eq!(ring.pop(&mut out), out.len());
    out
}

#[test]
fn sizes() {
    for (capacity, rate) in [(0, 16_000), (MAX_CAPACITY + 1, 16_000), (8, 0)] {
        assert_eq!(
            Ring::new(capacity, rate, Policy::Refuse).err(),
            Some(RingError::BadSize)
        );
    }
    assert!(Ring::new(MAX_CAPACITY, 48_000, Policy::Refuse).is_ok());
}

#[test]
fn live_drops_the_oldest() {
    let mut ring = Ring::new(8, 16_000, Policy::DropOldest).unwrap();
    assert_eq!(ring.push(&ramp(0, 6), 0), 6);
    assert_eq!(ring.push(&ramp(6, 6), 0), 6);
    assert_eq!(
        (ring.len(), ring.overruns(), ring.read_position()),
        (8, 4, 4)
    );
    assert_eq!(drain(&mut ring), ramp(4, 8));
    // More than the whole ring at once.
    assert_eq!(ring.push(&ramp(12, 30), 0), 8);
    assert_eq!(ring.write_position(), 42);
    assert_eq!(ring.overruns(), 4 + 22);
    assert_eq!(drain(&mut ring), ramp(34, 8));
}

#[test]
fn a_recording_refuses() {
    let mut ring = Ring::new(8, 16_000, Policy::Refuse).unwrap();
    assert_eq!(ring.push(&ramp(0, 6), 0), 6);
    assert_eq!(ring.push(&ramp(6, 6), 0), 2);
    assert_eq!(ring.push(&ramp(8, 1), 0), 0);
    assert_eq!((ring.free(), ring.overruns()), (0, 5));
    assert_eq!(drain(&mut ring), ramp(0, 8));
}

#[test]
fn underruns_and_skip_and_clear() {
    let mut ring = Ring::new(8, 16_000, Policy::Refuse).unwrap();
    let mut out = [9.0; 4];
    assert_eq!(ring.pop(&mut out), 0);
    ring.push(&ramp(0, 2), 0);
    assert_eq!(ring.pop(&mut out), 2);
    assert_eq!(ring.underruns(), 2);
    ring.push(&ramp(2, 6), 0);
    ring.skip_to(5);
    assert_eq!(ring.pop(&mut out), 3);
    assert_eq!(out[..3], [5.0, 6.0, 7.0]);
    ring.push(&ramp(8, 3), 0);
    ring.skip_to(1000);
    assert_eq!((ring.len(), ring.read_position()), (0, 11));
    ring.push(&ramp(11, 3), 0);
    ring.clear();
    assert!(ring.is_empty());
    assert_eq!(ring.time_ms(14), None);
}

#[test]
fn times_and_gaps() {
    let mut ring = Ring::new(32_000, 16_000, Policy::Refuse).unwrap();
    ring.push(&[0.0; 160], 1_000);
    ring.push(&[0.0; 160], 1_012);
    assert_eq!(ring.time_ms(160), Some(1_012));
    assert_eq!(ring.time_ms(0), Some(1_002));
    assert_eq!(ring.time_ms(320), Some(1_022));
    for n in 0..MARKS + 3 {
        ring.push(&[0.0], n as u64);
        ring.mark_gap();
    }
    assert_eq!(ring.gaps(), MARKS as u64 + 3);
    // The oldest marks are forgotten, not the count.
    assert_eq!(ring.next_gap(), Some(324));
    assert!(!ring.take_gaps(323));
    assert!(ring.take_gaps(325));
    assert_eq!(ring.next_gap(), Some(326));
}

#[test]
fn any_order_matches_a_plain_queue() {
    for policy in [Policy::DropOldest, Policy::Refuse] {
        let mut ring = Ring::new(37, 8_000, policy).unwrap();
        let mut model = std::collections::VecDeque::new();
        let mut random = Random(7);
        let mut next = 0;
        for _ in 0..20_000 {
            if random.next().is_multiple_of(2) {
                let block = ramp(next, (random.next() % 90) as usize);
                next += block.len();
                ring.push(&block, 0);
                for s in block {
                    if model.len() < 37 {
                        model.push_back(s);
                    } else if policy == Policy::DropOldest {
                        model.pop_front();
                        model.push_back(s);
                    }
                }
            } else {
                let mut out = vec![0.0; (random.next() % 50) as usize];
                let got = ring.pop(&mut out);
                let want: Vec<f32> = model.drain(..got.min(model.len())).collect();
                assert_eq!(out[..got], want[..]);
            }
            assert_eq!(ring.len(), model.len());
        }
    }
}
