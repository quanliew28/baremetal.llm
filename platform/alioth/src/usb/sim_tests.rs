//! Lifecycle tests of the driver against the simulated controller.

extern crate std;

use usb_acm::descriptors::NET_DATA_INTERFACE;
use usb_acm::{DeviceEventKind, EndpointEventKind};

use super::dwc3::Dwc3;
use super::sim::{self, device, enumerate, read_console, request, run};

const DWC31: u32 = 0x3331_0000;
const DWC3: u32 = 0x5533_0000;

fn no_violations() {
    sim::with(|s| assert!(s.violations.is_empty(), "{:?}", s.violations));
}

#[test]
fn a_host_enumerates_and_both_directions_of_the_console_work() {
    for id in [DWC3, DWC31] {
        let mut d = device(id);
        enumerate(&mut d);
        assert!(d.is_configured() && d.net().is_some());
        d.tx_push(b"hello\n");
        assert_eq!(read_console(&mut d), b"hello\n");
        sim::with(|s| s.complete(4, b"x"));
        run(&mut d);
        assert_eq!(d.rx_pop(), Some(b'x'));
        no_violations();
    }
}

#[test]
fn an_event_of_an_older_transfer_does_not_complete_the_one_under_way() {
    let mut d = device(DWC3);
    enumerate(&mut d);
    for ep in [4, 6] {
        // The controller still owns the TRB: this is not about it.
        sim::with(|s| s.endpoint(ep, EndpointEventKind::XferComplete, 0));
        run(&mut d);
    }
    assert_eq!(d.rx_pop(), None);
    assert!(d.net().is_some_and(|n| n.rx.is_empty()));
    no_violations();
}

#[test]
fn configuring_again_loses_no_console_text() {
    let mut d = device(DWC3);
    enumerate(&mut d);
    d.tx_push(b"not yet read\n");
    run(&mut d);
    request(&mut d, 0x00, 9, 1, 0);
    request(&mut d, 0x21, 0x22, 3, 0);
    let got = read_console(&mut d);
    assert_eq!(
        got,
        b"not yet read\n",
        "{:?}",
        std::string::String::from_utf8_lossy(&got)
    );
    no_violations();
}

#[test]
fn off_the_bus_there_is_no_network() {
    let mut d = device(DWC3);
    enumerate(&mut d);
    d.detach(10);
    assert!(d.net().is_none());
    assert!(!d.is_configured());
    no_violations();
}

#[test]
fn a_controller_that_stops_answering_does_not_hold_up_a_console_write() {
    let mut d = device(DWC3);
    enumerate(&mut d);
    // Full output, so that the writer waits for room, and no command ends.
    d.tx_push(&[b'a'; 16 * 1024]);
    sim::with(|s| {
        s.stuck = true;
        s.complete(5, &[]);
    });
    let start = std::time::Instant::now();
    d.write_console(b"more\n");
    let took = start.elapsed();
    assert!(took.as_millis() < 1_000, "{took:?}");
}

#[test]
fn a_fatal_report_is_not_stopped_by_the_lock_its_own_core_holds() {
    super::LOCK.store(true, core::sync::atomic::Ordering::Release);
    super::ACTIVE.store(true, core::sync::atomic::Ordering::Release);
    super::fatal();
    let start = std::time::Instant::now();
    // Without the bound this never returns.
    super::write_str("BMLLM: PANIC\n");
    assert!(start.elapsed().as_millis() < 1_000);
    super::ACTIVE.store(false, core::sync::atomic::Ordering::Release);
    super::LOCK.store(false, core::sync::atomic::Ordering::Release);
}

/// The interface number of the disk beside the serial port and the network.
const DISK_INTERFACE: u16 = 4;
const BULK: [usize; 7] = [4, 5, 6, 7, 9, 10, 11];

/// A command of the computer to its disk.
fn command(opcode: u8, length: u32, blocks: u8) -> [u8; 31] {
    let mut cbw = [0u8; 31];
    cbw[..4].copy_from_slice(b"USBC");
    cbw[4] = 1;
    cbw[8..12].copy_from_slice(&length.to_le_bytes());
    cbw[12] = if opcode == 0x2a { 0 } else { 0x80 };
    cbw[14] = 10;
    cbw[15] = opcode;
    cbw[23] = blocks;
    cbw
}

const STEPS: usize = 14;

/// One thing a computer or the phone does on a working link.
fn work(d: &mut Dwc3, step: usize) {
    match step % STEPS {
        0 => {
            d.write_console(b"a line of the log\n");
        }
        1 => drop(sim::with(|s| s.complete(5, &[]))),
        2 => drop(sim::with(|s| s.complete(4, b"status\n"))),
        3 => drop(sim::with(|s| s.complete(6, &[0x5a; 600]))),
        4 => {
            if let Some(net) = d.net() {
                net.tx.push_with(512, |to| to.fill(1));
            }
        }
        5 => drop(sim::with(|s| s.complete(7, &[]))),
        // A write of one block: command, data, status.
        6 => drop(sim::with(|s| s.complete(10, &command(0x2a, 512, 1)))),
        7 => drop(sim::with(|s| s.complete(10, &[7; 512]))),
        8 => drop(sim::with(|s| s.complete(11, &[]))),
        // A read of it.
        9 => drop(sim::with(|s| s.complete(10, &command(0x28, 512, 1)))),
        10 => drop(sim::with(|s| s.complete(11, &[]))),
        11 => drop(sim::with(|s| s.complete(11, &[]))),
        12 => drop(sim::with(|s| s.complete(9, &[]))),
        _ => {
            d.rx_pop();
        }
    }
}

const FAULTS: usize = 16;

/// Something that breaks in on the work.
fn fault(d: &mut Dwc3, which: usize, random: u64) {
    let ep = BULK[random as usize % BULK.len()];
    match which % FAULTS {
        0 => {
            sim::with(|s| s.device(DeviceEventKind::Reset));
            run(d);
            enumerate(d);
        }
        // The cable out: nothing may tell, or a disconnect does.
        1 => {
            sim::with(|s| {
                s.link(3);
                s.device(DeviceEventKind::Disconnect);
            });
            run(d);
            enumerate(d);
        }
        // The computer sleeps, the phone goes on printing, and it wakes.
        2 => {
            sim::with(|s| s.link(3));
            d.write_console(b"nobody reads this now\n");
            run(d);
            sim::with(|s| s.link(0));
        }
        3 => {
            d.detach(0);
            d.care_at_once();
            d.care();
            enumerate(d);
        }
        4 => {
            let mut medium = d.disk_detach(true);
            assert!(medium.is_some());
            d.disk_attach(&mut medium);
        }
        5 => request(d, 0x02, 1, 0, [0x05, 0x85, 0x81, 0x02, 0x83, 0x03][ep % 6]),
        6 => request(d, 0x01, 11, 0, DISK_INTERFACE),
        7 => request(d, 0x21, 0xff, 0, DISK_INTERFACE),
        8 => {
            request(d, 0x00, 9, 0, 0);
            request(d, 0x00, 9, 1, 0);
            request(d, 0x21, 0x22, 3, 0);
            request(d, 0x01, 11, 1, u16::from(NET_DATA_INTERFACE));
        }
        9 => request(d, 0x00, 9, 1, 0),
        10 => {
            request(d, 0x21, 0x22, 0, 0);
            request(d, 0x21, 0x22, 3, 0);
        }
        // A completion that is about no transfer under way.
        11 => sim::with(|s| s.endpoint(ep, EndpointEventKind::XferComplete, 0)),
        12 => sim::with(|s| s.bus_error(ep)),
        // A control request that the next reset cuts off.
        13 => {
            sim::with(|s| s.complete(0, &[0x80, 6, 0, 1, 0, 0, 18, 0]));
            run(d);
            sim::with(|s| s.device(DeviceEventKind::Reset));
            run(d);
            enumerate(d);
        }
        14 => sim::with(|s| {
            s.device(DeviceEventKind::Overflow);
            s.device(DeviceEventKind::Suspend);
            s.device(DeviceEventKind::Wakeup);
        }),
        // The computer starts the network anew.
        _ => {
            request(d, 0x01, 11, 0, u16::from(NET_DATA_INTERFACE));
            request(d, 0x01, 11, 1, u16::from(NET_DATA_INTERFACE));
        }
    }
}

/// The driver and the controller agree on what is under way.
fn agree(d: &mut Dwc3, context: &str) {
    run(d);
    sim::with(|s| {
        assert!(s.violations.is_empty(), "{context}: {:?}", s.violations);
        for ep in BULK {
            let driver = d.endpoints_busy() & (1 << ep) != 0;
            assert_eq!(driver, s.active[ep].is_some(), "{context}: endpoint {ep}");
        }
    });
}

/// Whatever happened, a fresh start by the computer gives a working link.
fn works_again(d: &mut Dwc3, context: &str) {
    sim::with(|s| {
        s.link(0);
        s.device(DeviceEventKind::Reset);
    });
    run(d);
    enumerate(d);
    read_console(d);
    d.write_console(b"back\n");
    assert!(read_console(d).ends_with(b"back\n"), "{context}: output");
    while d.rx_pop().is_some() {}
    assert!(sim::with(|s| s.complete(4, b"ok")).is_some(), "{context}");
    run(d);
    let got: std::vec::Vec<u8> = core::iter::from_fn(|| d.rx_pop()).collect();
    assert!(got.ends_with(b"ok"), "{context}: input {got:?}");
    // The disk answers a command and takes the next.
    assert!(
        sim::with(|s| s.complete(10, &command(0, 0, 0))).is_some(),
        "{context}: disk takes a command"
    );
    run(d);
    assert!(
        sim::with(|s| s.complete(11, &[])).is_some(),
        "{context}: status"
    );
    agree(d, context);
}

#[test]
fn every_fault_at_every_step_leaves_a_link_that_recovers() {
    for which in 0..FAULTS {
        for at in 0..STEPS {
            let context = std::format!("fault {which} after step {at}");
            let mut d = device(DWC3);
            enumerate(&mut d);
            for step in 0..STEPS {
                work(&mut d, step);
                agree(&mut d, &context);
                if step == at {
                    fault(&mut d, which, at as u64);
                    agree(&mut d, &context);
                }
            }
            works_again(&mut d, &context);
        }
    }
}

#[test]
fn a_thousand_random_sequences_leave_a_link_that_recovers() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for sequence in 0..1000 {
        let mut d = device(DWC3);
        enumerate(&mut d);
        let mut step = 0;
        for n in 0..40 {
            let context = std::format!("sequence {sequence} operation {n}");
            let r = random();
            if r.is_multiple_of(4) {
                fault(&mut d, (r >> 8) as usize, r >> 16);
            } else {
                // Mostly in order, so that commands get to their data.
                step += if r % 4 == 1 { (r >> 8) as usize } else { 1 };
                work(&mut d, step % STEPS);
            }
            agree(&mut d, &context);
        }
        works_again(&mut d, &std::format!("sequence {sequence}"));
    }
}
