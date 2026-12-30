use super::sim::{as_native_wifi, frame, good, Chip, Ram, Registers, Reject, Rng, Which};
use super::*;
use crate::hal::Hal;
use crate::Memory;
use std::collections::VecDeque;
use std::vec::Vec;

const OWN: Mac = Mac([2, 0, 0, 0, 0, 2]);
const AP: Mac = Mac([2, 0, 0, 0, 0, 1]);

struct Rig {
    ram: Ram,
    hal: Hal,
    /// Messages to the HTT service.
    htt: VecDeque<Vec<u8>>,
    dp: Dp,
    chip: Chip,
}

macro_rules! io {
    ($rig:expr) => {
        &mut Io::new(&$rig.hal, &mut $rig.chip.regs, &mut $rig.ram)
    };
}

impl Rig {
    fn new(cfg: Config) -> Rig {
        let (mut ram, mut regs) = (Ram::new(), Registers::default());
        let mut arena = Arena::new(&ram);
        let hal = Hal::new(&mut ram, &mut arena).unwrap();
        let dp = Dp::new(cfg, &mut Io::new(&hal, &mut regs, &mut ram), &mut arena).unwrap();
        // The firmware rings have no registers to learn them from.
        let firmware = [
            (Which::RxRefill, &dp.rings.refill),
            (Which::RxdmaError(0), &dp.rings.rxdma_error[0]),
            (Which::RxdmaError(1), &dp.rings.rxdma_error[1]),
        ]
        .map(|(which, ring)| (which, ring.base(), ring.entries()));
        let chip = Chip::new(regs, &firmware);
        Rig {
            ram,
            hal,
            htt: VecDeque::new(),
            dp,
            chip,
        }
    }

    fn poll(&mut self) {
        self.dp.poll(io!(self));
        while let Some(message) = self.dp.htt_pending() {
            self.htt.push_back(message.to_vec());
            self.dp.htt_sent();
        }
    }

    /// Started, ready and with the access point as peer.
    fn up(cfg: Config) -> Rig {
        let mut rig = Rig::new(cfg);
        rig.dp.start();
        rig.poll();
        rig.dp.htt_receive(&(3u32 << 16).to_le_bytes());
        rig.poll();
        assert!(rig.dp.ready());
        let setups = rig.dp.add_peer(io!(rig), 0, OWN, AP).unwrap();
        assert_eq!(setups.len(), 17);
        rig.chip.collect(&mut rig.ram);
        rig
    }

    fn send(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.dp.send(io!(self), bytes)
    }

    /// Polls until the chip and the host have nothing more to tell each other.
    fn settle(&mut self) -> Vec<Frame> {
        let mut out = Vec::new();
        for _ in 0..64 {
            self.poll();
            while let Some(frame) = self.dp.receive() {
                out.push(frame);
            }
            self.chip.collect(&mut self.ram);
            self.chip.serve_reo(&mut self.ram);
        }
        out
    }

    /// Every rx buffer is free, with the chip, or in an unfinished chain; the
    /// chip has exactly those the host says; every link descriptor is idle.
    fn accounted(&mut self) {
        let _ = self.settle();
        let (chip, free, held) = self.dp.rx_buffers();
        assert_eq!(chip + free + held, self.dp.cfg.rx_buffers as usize);
        assert_eq!((chip, free, held), (self.chip.empty.len(), free, 0));
        let cookies: std::collections::BTreeSet<u32> =
            self.chip.empty.iter().map(|b| b.cookie).collect();
        assert_eq!(cookies.len(), chip, "a buffer given twice");
        assert_eq!(self.chip.idle.len(), self.dp.cfg.link_descriptors as usize);
        assert_eq!(self.ram.stray, 0);
    }
}

fn small() -> Config {
    Config {
        rx_buffers: 64,
        tx_buffers: 16,
        link_descriptors: 32,
        ..Config::default()
    }
}

#[test]
fn the_start() {
    let mut rig = Rig::new(Config::default());
    assert!(!rig.dp.ready());
    assert_eq!(rig.send(&[0; 60]), Err(Error::State("data path not up")));
    rig.dp.start();
    rig.poll();
    assert_eq!(rig.htt.pop_front(), Some([0; 4].to_vec()));
    rig.dp.htt_receive(&(3u32 << 16 | 1 << 8).to_le_bytes());
    assert!(!rig.dp.ready(), "the ring set-up still waits");
    rig.poll();
    assert!(rig.dp.ready());
    let sent: Vec<_> = rig.htt.drain(..).collect();
    assert_eq!(sent.len(), 7);
    // Message type, pdev, ring id, direction.
    let heads: Vec<[u8; 4]> = sent[..5]
        .iter()
        .map(|m| m[..4].try_into().unwrap())
        .collect();
    assert_eq!(
        heads,
        [
            [0xb, 0, 5, 2],
            [0xb, 1, 0, 1],
            [0xb, 2, 0, 1],
            [0xb, 1, 7, 0],
            [0xb, 2, 7, 0]
        ]
    );
    assert_eq!(sent[5], [0x11, 2, 0, 0]);
    assert_eq!(sent[6], [0x11, 4, 0, 0]);
    assert_eq!(sent[0][4..8], rig.dp.rings.refill.base().to_le_bytes());
    let regs = &rig.chip.regs.0;
    assert_eq!(
        regs[&0x00a3_8004],
        (1 | 2 << 3 | 3 << 6 | 4 << 9 | 1 << 12 | 2 << 15 | 3 << 18 | 4 << 21) << 8
    );
    assert_eq!(regs[&0x00a3_850c], 40_000);
    rig.chip.collect(&mut rig.ram);
    assert_eq!((rig.chip.empty.len(), rig.chip.idle.len()), (512, 2048));
    let need = rig.dp.cfg.arena_need();
    assert_eq!(
        need,
        512 * 2048 + 64 * 2048 + 2048 * 128 + 17 * 512 + 3 * 2048
    );
}

#[test]
fn the_arena_it_takes() {
    let mut ram = Ram::new();
    let mut regs = Registers::default();
    let mut arena = Arena::new(&ram);
    let hal = Hal::new(&mut ram, &mut arena).unwrap();
    let before = arena.left();
    let cfg = Config::default();
    Dp::new(cfg, &mut Io::new(&hal, &mut regs, &mut ram), &mut arena).unwrap();
    let taken = before - arena.left();
    let need = cfg.arena_need() + RING_BYTES + cfg.idle_entries() * 8;
    assert!(
        taken <= need && need - taken < 16 * 1024,
        "{taken} of {need}"
    );
}

#[test]
fn a_ring_pointer_out_of_the_ring_is_counted() {
    let mut rig = Rig::up(small());
    let at = rig.chip.end(Which::ReoDest(2)).at;
    rig.ram.write32(at, 0xffff_fff0);
    rig.poll();
    assert!(rig.dp.stats().ring_faults > 0);
}

#[test]
fn a_wrong_version_stays_down() {
    let mut rig = Rig::new(small());
    rig.dp.start();
    rig.poll();
    rig.dp.htt_receive(&(2u32 << 16).to_le_bytes());
    rig.poll();
    assert!(!rig.dp.ready());
    assert_eq!(rig.dp.next_event(), Some(Event::BadVersion { major: 2 }));
}

#[test]
fn a_hundred_thousand_frames_out() {
    let mut rig = Rig::up(Config::default());
    let mut rng = Rng(7);
    let mut expected = VecDeque::new();
    let (mut sent, mut checked, mut full) = (0u32, 0u32, 0u32);
    while checked < 100_000 {
        for _ in 0..rng.below(100) {
            if sent == 100_000 {
                break;
            }
            let bytes = frame(sent, 14 + rng.below(FRAME_MAX - 13), AP.0, OWN.0);
            match rig.send(&bytes) {
                Ok(()) => {
                    expected.push_back(bytes);
                    sent += 1;
                }
                Err(Error::Full) => {
                    full += 1;
                    break;
                }
                Err(e) => panic!("{e:?}"),
            }
        }
        let before = rig.chip.tx.len();
        rig.chip.take_tx(&mut rig.ram);
        for new in &rig.chip.tx[before..] {
            assert_eq!(new.encap, 2);
            assert_eq!(new.info0 >> 16, 1);
            assert_eq!(new.bytes, expected.pop_front().unwrap());
            checked += 1;
        }
        let (chip, free) = rig.dp.tx_buffers();
        assert_eq!(chip + free, 64);
        for _ in 0..rng.below(80) {
            if rig.chip.tx.is_empty() {
                break;
            }
            let which = rng.below(rig.chip.tx.len());
            let (firmware, acked) = (rng.below(2) == 0, rng.below(10) != 0);
            rig.chip.complete(&mut rig.ram, which, firmware, acked);
        }
        rig.poll();
    }
    while !rig.chip.tx.is_empty() {
        rig.chip.complete(&mut rig.ram, 0, false, true);
        rig.poll();
    }
    rig.poll();
    let stats = rig.dp.stats();
    assert!(full > 0, "the pool never filled");
    assert_eq!(stats.tx_acked + stats.tx_failed, 100_000);
    assert_eq!((stats.bad_cookie, rig.dp.tx_buffers()), (0, (0, 64)));
    assert_eq!(rig.ram.stray, 0);
}

#[test]
fn a_hundred_thousand_frames_in() {
    let mut rig = Rig::up(Config {
        rx_buffers: 128,
        link_descriptors: 64,
        receive_queue: 40,
        ..Config::default()
    });
    let mut rng = Rng(11);
    let mut expected: [VecDeque<Vec<u8>>; 4] = Default::default();
    let (mut made, mut delivered, mut rejected, mut stalls) = (0u32, 0u32, 0u32, 0u32);
    let mut null_queue: VecDeque<Vec<u8>> = VecDeque::new();
    while made < 100_000 {
        for _ in 0..rng.below(60) {
            if made == 100_000 {
                break;
            }
            // Mostly one buffer, some chains.
            let len = if rng.below(10) == 0 {
                1600 + rng.below(8000)
            } else {
                18 + rng.below(1500)
            };
            let group = rng.below(8) == 0;
            let to = if group { [0xff; 6] } else { OWN.0 };
            let bytes = frame(made, len, to, [4; 6]);
            let encap = if rng.below(2) == 0 {
                Encap::Ethernet
            } else {
                Encap::NativeWifi
            };
            let data = match encap {
                Encap::Ethernet => bytes.clone(),
                Encap::NativeWifi => as_native_wifi(&bytes),
            };
            let mut descriptor = good(encap);
            descriptor.group = group;
            descriptor.l3_pad = rng.below(4);
            let kind = rng.below(20);
            if kind == 3 {
                descriptor.error = true;
            }
            let Some(buffers) = rig.chip.write_frame(&mut rig.ram, &data, descriptor) else {
                stalls += 1;
                break;
            };
            let how = match kind {
                0 => Some(Reject::Release { code: 7 }),
                1 if buffers.len() <= 6 => Some(Reject::Exception),
                2 if buffers.len() <= 6 => Some(Reject::Rxdma(rng.below(2))),
                4 if buffers.len() == 1 => Some(Reject::Release { code: 0 }),
                _ => None,
            };
            let ring = rng.below(4);
            let ok = match how {
                Some(how) => rig.chip.reject(&mut rig.ram, how, &buffers),
                None => rig.chip.route(&mut rig.ram, ring as u8, &buffers),
            };
            if !ok {
                // No room: the chip keeps them and tries later.
                rig.chip.empty.extend(buffers);
                stalls += 1;
                break;
            }
            made += 1;
            match how {
                Some(Reject::Release { code: 0 }) if kind == 4 => null_queue.push_back(bytes),
                Some(_) => rejected += 1,
                None if kind == 3 => rejected += 1,
                None => expected[ring].push_back(bytes),
            }
        }
        rig.poll();
        for _ in 0..rng.below(50) {
            let Some(got) = rig.dp.receive() else { break };
            // In order within each ring, and the release ring its own.
            let queue = expected
                .iter_mut()
                .chain(core::iter::once(&mut null_queue))
                .find(|q| q.front() == Some(&got.ethernet))
                .expect("a frame that was not sent");
            queue.pop_front();
            delivered += 1;
        }
        rig.chip.collect(&mut rig.ram);
        let (chip, free, held) = rig.dp.rx_buffers();
        assert_eq!(chip + free + held, 128);
    }
    for got in rig.settle() {
        let queue = expected
            .iter_mut()
            .chain(core::iter::once(&mut null_queue))
            .find(|q| q.front() == Some(&got.ethernet))
            .expect("a frame that was not sent");
        queue.pop_front();
        delivered += 1;
    }
    assert_eq!(delivered + rejected, 100_000);
    assert!(expected.iter().all(VecDeque::is_empty) && null_queue.is_empty());
    assert!(stalls > 0);
    assert_eq!(rig.dp.stats().bad_cookie, 0);
    rig.accounted();
}

#[test]
fn a_chip_that_lies_loses_nothing() {
    let mut rig = Rig::up(small());
    let mut rng = Rng(0x5eed);
    for round in 0..20_000u32 {
        match rng.below(6) {
            // Entries of noise in every ring the host reads.
            0 => {
                let which = [
                    Which::ReoDest(rng.below(4) as u8),
                    Which::ReoException,
                    Which::RxRelease,
                    Which::RxdmaError(rng.below(2) as u8),
                    Which::TxDone,
                    Which::ReoStatus,
                ][rng.below(6)];
                let mut words = [0; 8];
                for word in &mut words {
                    *word = rng.next() as u32;
                }
                // Link addresses near and in the bank, too.
                if rng.below(2) == 0 {
                    words[0] = rig.dp.links.base.wrapping_add(rng.below(8192) as u32);
                    words[1] = 0;
                }
                rig.chip.push(&mut rig.ram, which, &words);
            }
            // Real buffers with invented descriptors, chains without end.
            1 | 2 => {
                let count = 1 + rng.below(12).min(rig.chip.empty.len().saturating_sub(1));
                if rig.chip.empty.len() >= count
                    && rig.chip.room(&mut rig.ram, Which::ReoDest(0)) >= count
                {
                    let buffers: Vec<_> = rig.chip.empty.drain(..count).collect();
                    for buffer in &buffers {
                        for at in (0..384).step_by(4) {
                            rig.ram.write32(buffer.addr + at, rng.next() as u32);
                        }
                    }
                    rig.chip.route(&mut rig.ram, 0, &buffers);
                }
            }
            // Pointers out of every ring.
            3 => {
                let which = [
                    Which::ReoDest(1),
                    Which::RxRefill,
                    Which::TclData,
                    Which::TxDone,
                ][rng.below(4)];
                let (at, entries) = {
                    let end = rig.chip.end(which);
                    (end.at, end.entries)
                };
                let honest = rig.ram.read32(at);
                rig.ram.write32(at, entries * 32 + rng.next() as u32 % 1000);
                rig.poll();
                let _ = rig.send(&frame(round, 64, AP.0, OWN.0));
                rig.ram.write32(at, honest);
            }
            4 => {
                let _ = rig.send(&frame(round, 100, AP.0, OWN.0));
                rig.chip.take_tx(&mut rig.ram);
                if !rig.chip.tx.is_empty() {
                    let which = rng.below(rig.chip.tx.len());
                    // The same completion twice.
                    let again = rig.chip.tx[which].buffer;
                    if rig.chip.complete(&mut rig.ram, which, false, true) && rng.below(3) == 0 {
                        let [a0, a1] = again.words();
                        rig.chip.push(&mut rig.ram, Which::TxDone, &[a0, a1, 0]);
                    }
                }
            }
            _ => {
                let mut message = [0u8; 20];
                message.iter_mut().for_each(|b| *b = rng.next() as u8);
                rig.dp.htt_receive(&message[..rng.below(21)]);
                let len = rng.below(3000);
                let _ = rig.send(&vec![0; len]);
            }
        }
        rig.poll();
        while rig.dp.receive().is_some() {}
        rig.chip.collect(&mut rig.ram);
        let (chip, free, held) = rig.dp.rx_buffers();
        assert_eq!(chip + free + held, 64);
        let (chip, free) = rig.dp.tx_buffers();
        assert_eq!(chip + free, 16);
    }
    // Close every open chain, then count: nothing may be missing.
    for ring in 0..4 {
        let buffer = rig.chip.empty.pop_front().unwrap();
        rig.chip.route(&mut rig.ram, ring, &[buffer]);
        rig.settle();
    }
    rig.chip.take_tx(&mut rig.ram);
    while !rig.chip.tx.is_empty() {
        rig.chip.complete(&mut rig.ram, 0, false, true);
        rig.settle();
    }
    rig.settle();
    assert_eq!(rig.dp.tx_buffers(), (0, 16));
    let (chip, free, held) = rig.dp.rx_buffers();
    assert_eq!((chip + free, held, chip), (64, 0, rig.chip.empty.len()));
    assert!(rig.dp.stats().bad_cookie > 0 && rig.dp.stats().bad_link > 0);
}

#[test]
fn a_full_receive_queue_holds_the_rings_back() {
    let mut rig = Rig::up(Config {
        receive_queue: 4,
        ..small()
    });
    for n in 0..20 {
        let buffers = rig
            .chip
            .write_frame(
                &mut rig.ram,
                &frame(n, 60, OWN.0, [4; 6]),
                good(Encap::Ethernet),
            )
            .unwrap();
        assert!(rig.chip.route(&mut rig.ram, 2, &buffers));
    }
    rig.poll();
    assert_eq!(rig.dp.frames.len(), 4);
    assert_eq!(rig.settle().len(), 20);
    rig.accounted();
}

#[test]
fn after_the_keys_only_the_handshake_comes_in_clear() {
    let mut rig = Rig::up(small());
    let mut eapol = frame(1, 100, OWN.0, AP.0);
    eapol[12..14].copy_from_slice(&[0x88, 0x8e]);
    let plain = frame(2, 100, OWN.0, AP.0);
    let mut clear = good(Encap::Ethernet);
    clear.deciphered = false;
    let deliver = |rig: &mut Rig, bytes: &[u8], descriptor| {
        let buffers = rig
            .chip
            .write_frame(&mut rig.ram, bytes, descriptor)
            .unwrap();
        assert!(rig.chip.route(&mut rig.ram, 0, &buffers));
        rig.settle()
    };
    assert_eq!(deliver(&mut rig, &plain, clear).len(), 1);
    rig.dp.keys_installed().unwrap();
    assert!(deliver(&mut rig, &plain, clear).is_empty());
    assert_eq!(rig.dp.stats().rx_unprotected, 1);
    let got = deliver(&mut rig, &eapol, clear);
    assert!(got[0].eapol);
    assert_eq!(
        deliver(&mut rig, &plain, good(Encap::Ethernet))[0].ethernet,
        plain
    );
    // Our own group frame, sent back by the access point.
    let echo = frame(3, 60, [0xff; 6], OWN.0);
    assert!(deliver(&mut rig, &echo, good(Encap::Ethernet)).is_empty());
    // Not finished by the hardware, too long, another shape.
    let mut bad = good(Encap::Ethernet);
    bad.done = false;
    assert!(deliver(&mut rig, &plain, bad).is_empty());
    bad = good(Encap::Ethernet);
    bad.decap = 0;
    assert!(deliver(&mut rig, &plain, bad).is_empty());
    assert_eq!(
        (rig.dp.stats().rx_not_done, rig.dp.stats().rx_bad_frame),
        (1, 1)
    );
    rig.accounted();
}

#[test]
fn native_wifi_protects_as_asked() {
    let mut rig = Rig::up(Config {
        encap: Encap::NativeWifi,
        ..small()
    });
    let mut eapol = frame(1, 100, AP.0, OWN.0);
    eapol[12..14].copy_from_slice(&[0x88, 0x8e]);
    let protected = |rig: &mut Rig| {
        rig.chip.take_tx(&mut rig.ram);
        let sent = rig.chip.tx.remove(0);
        assert_eq!((sent.encap, sent.bytes[0]), (1, 0x08));
        sent.bytes[1] & 0x40 != 0
    };
    rig.dp.send_eapol(io!(rig), &eapol, false).unwrap();
    assert!(!protected(&mut rig));
    rig.dp.keys_installed().unwrap();
    rig.send(&frame(2, 100, AP.0, OWN.0)).unwrap();
    assert!(protected(&mut rig));
    rig.dp.send_eapol(io!(rig), &eapol, false).unwrap();
    assert!(!protected(&mut rig));
    rig.dp.send_eapol(io!(rig), &eapol, true).unwrap();
    assert!(protected(&mut rig));
    assert_eq!(
        rig.dp
            .send_eapol(io!(rig), &frame(3, 100, AP.0, OWN.0), true),
        Err(Error::Malformed("eapol"))
    );
}

#[test]
fn the_fate_of_a_handshake_frame_is_told() {
    let mut rig = Rig::up(small());
    let mut eapol = frame(1, 100, AP.0, OWN.0);
    eapol[12..14].copy_from_slice(&[0x88, 0x8e]);
    rig.send(&eapol).unwrap();
    rig.chip.take_tx(&mut rig.ram);
    rig.chip.complete(&mut rig.ram, 0, false, false);
    rig.poll();
    assert_eq!(rig.dp.next_event(), Some(Event::EapolSent { acked: false }));
}

#[test]
fn a_peer_comes_and_goes() {
    let mut rig = Rig::up(small());
    assert!(rig.dp.add_peer(io!(rig), 0, OWN, AP).is_err());
    rig.dp.htt_receive(&desc::le::<4, 16>([
        0x1e | 3 << 16,
        u32::from_le_bytes([2, 0, 0, 0]),
        0x0100 | 9 << 16,
        5,
    ]));
    assert_eq!(rig.dp.next_event(), Some(Event::PeerMapped));
    rig.send(&frame(1, 60, AP.0, OWN.0)).unwrap();
    rig.chip.take_tx(&mut rig.ram);
    // Block ack: the window is cut to what the configuration allows.
    let setup = rig.dp.block_ack_start(0, 100, 256).unwrap();
    assert_eq!((setup.tid, setup.window, setup.peer), (0, 64, AP));
    assert_eq!(rig.dp.block_ack_stop(0).unwrap().window, 1);
    assert!(rig.dp.block_ack_start(16, 0, 8).is_err());
    let mut flood = 0;
    while rig.dp.block_ack_start(1, 0, 8).is_ok() {
        flood += 1;
    }
    assert!(flood < 40);
    rig.settle();
    assert!(rig.chip.reo.len() >= flood + 2);
    rig.chip.reo.clear();
    rig.dp.remove_peer();
    assert_eq!(
        rig.dp.add_peer(io!(rig), 0, OWN, AP),
        Err(Error::State("queues still flushing"))
    );
    rig.settle();
    // For each of 17 queues: invalidate, then four flushes.
    assert_eq!(rig.chip.reo.len(), 17 * 5);
    assert_eq!(rig.chip.reo[0].0, desc::TLV_REO_UPDATE_RX_QUEUE);
    assert_eq!(rig.chip.reo[1].0, desc::TLV_REO_FLUSH_CACHE);
    assert!(rig.dp.add_peer(io!(rig), 0, OWN, AP).is_ok());
    assert_eq!(rig.ram.stray, 0);
}

#[test]
fn a_group_frame_is_taken_once_and_never_an_old_one() {
    let mut rig = Rig::up(small());
    rig.dp.group_key(1, 100);
    rig.dp.keys_installed().unwrap();
    let bytes = frame(1, 100, [0xff; 6], AP.0);
    let deliver = |rig: &mut Rig, number| {
        let mut descriptor = good(Encap::Ethernet);
        descriptor.group = true;
        descriptor.group_pn = number;
        let buffers = rig
            .chip
            .write_frame(&mut rig.ram, &bytes, descriptor)
            .unwrap();
        assert!(rig.chip.route(&mut rig.ram, 0, &buffers));
        rig.settle().len()
    };
    // Up to message 3's counter is old; then each number once.
    assert_eq!(deliver(&mut rig, Some((1, 100))), 0);
    assert_eq!(deliver(&mut rig, Some((1, 101))), 1);
    assert_eq!(deliver(&mut rig, Some((1, 101))), 0);
    // A key id without a key, and no number at all.
    assert_eq!(deliver(&mut rig, Some((2, 500))), 0);
    assert_eq!(deliver(&mut rig, None), 0);
    assert_eq!(rig.dp.next_event(), Some(Event::NoPacketNumber));
    // The next key has its own counter.
    rig.dp.group_key(2, 7);
    assert_eq!(deliver(&mut rig, Some((2, 8))), 1);
    let stats = rig.dp.stats();
    assert_eq!((stats.rx_replayed, stats.rx_no_number), (3, 1));
}

#[test]
fn a_made_up_subframe_and_a_handshake_for_another_are_dropped() {
    let mut rig = Rig::up(small());
    let amsdu = frame(1, 100, [0xaa, 0xaa, 0x03, 0, 0, 0], AP.0);
    let mut other = frame(2, 100, [2, 0, 0, 0, 0, 9], AP.0);
    other[12..14].copy_from_slice(&[0x88, 0x8e]);
    for bytes in [amsdu, other] {
        let buffers = rig
            .chip
            .write_frame(&mut rig.ram, &bytes, good(Encap::Ethernet))
            .unwrap();
        assert!(rig.chip.route(&mut rig.ram, 0, &buffers));
    }
    assert!(rig.settle().is_empty());
    assert_eq!(rig.dp.stats().rx_bad_frame, 2);
}

#[test]
fn a_frame_the_chip_was_not_told_of_goes_at_the_next_reminder() {
    let mut rig = Rig::up(small());
    let _ = rig.settle();
    rig.chip.take_tx(&mut rig.ram);
    let before = rig.chip.regs.0.clone();
    let bytes = frame(1, 400, AP.0, OWN.0);
    rig.send(&bytes).unwrap();
    // The write to the register is lost.
    rig.chip.regs.0 = before.clone();
    rig.poll();
    rig.chip.take_tx(&mut rig.ram);
    assert!(rig.chip.tx.is_empty());
    rig.dp.remind(io!(rig));
    rig.chip.take_tx(&mut rig.ram);
    assert_eq!(rig.chip.tx.len(), 1);
    assert_eq!(rig.chip.tx[0].bytes, bytes);
    // Nothing is written while the chip is up to date.
    let quiet = rig.chip.regs.0.clone();
    rig.chip.regs.0.values_mut().for_each(|v| *v ^= 1 << 30);
    let marked = rig.chip.regs.0.clone();
    rig.dp.remind(io!(rig));
    assert_eq!(rig.chip.regs.0, marked);
    rig.chip.regs.0 = quiet;
}
