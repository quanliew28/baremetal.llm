//! `bmllm.wifi_step=5`: the radio on, the country set, and one round of
//! listening. Nothing is transmitted: the scan only listens and no network is
//! joined. Names and addresses of networks are never said, only their number.

use crate::start::{Chip, Control};
use crate::wmi::{self, Event, Io, ScanKind};
use crate::{Bar, Bus, Error, LinkRegs, Memory, Say};

use wlan::{Abilities, Input, Station};

pub(crate) const RUNNING_MS: u64 = 15_000;
pub(crate) const COUNTRY_MS: u64 = 5_000;
/// Longer than the scan's own limit of 20 s.
const SCAN_MS: u64 = 25_000;

/// One turn of everything: the firmware's services, then its commands.
pub(crate) fn turn(
    chip: &mut Chip<'_, '_, impl Bus, impl Memory, impl LinkRegs>,
    control: &mut Control,
    radio: &mut wmi::Control,
    say: &mut Say<'_>,
) -> Result<(), Error> {
    control.poll(
        chip.bus,
        chip.mem,
        chip.arena,
        chip.link,
        chip.firmware,
        say,
    )?;
    let now_ms = chip.bus.now_us() / 1000;
    radio.poll(
        &mut Io {
            regs: &mut Bar {
                bus: &mut *chip.bus,
                link: &mut *chip.link,
            },
            memory: &mut *chip.mem,
        },
        now_ms,
    )?;
    chip.bus.delay_us(200);
    Ok(())
}

/// Does one thing with the radio.
macro_rules! with {
    ($chip:ident, $io:ident => $what:expr) => {{
        let mut regs = Bar {
            bus: &mut *$chip.bus,
            link: &mut *$chip.link,
        };
        let $io = &mut Io {
            regs: &mut regs,
            memory: &mut *$chip.mem,
        };
        $what
    }};
}

pub fn listen(
    chip: &mut Chip<'_, '_, impl Bus, impl Memory>,
    control: &mut Control,
    country: [u8; 2],
    say: &mut Say<'_>,
) -> Result<(), Error> {
    let now_ms = chip.bus.now_us() / 1000;
    let mut radio = with!(chip, io => wmi::Control::start(io, chip.arena, now_ms))?;
    say(format_args!(
        "rings set up, {} shadowed",
        radio.hal().shadow_targets().len()
    ));
    let shadow = radio.hal().shadow_targets().to_vec();
    control.run(chip, &shadow, say)?;
    let result = heard(chip, control, &mut radio, country, say);
    say(format_args!("events not known: {:x?}", radio.unknown()));
    say(format_args!(
        "counts: {:?}, state {:?}",
        radio.counts,
        radio.state()
    ));
    if radio.ready() {
        with!(chip, io => radio.shut_down(io))?;
        for _ in 0..500 {
            turn(chip, control, &mut radio, say)?;
        }
    }
    result
}

fn heard(
    chip: &mut Chip<'_, '_, impl Bus, impl Memory>,
    control: &mut Control,
    radio: &mut wmi::Control,
    country: [u8; 2],
    say: &mut Say<'_>,
) -> Result<(), Error> {
    let end = chip.bus.now_us() + RUNNING_MS * 1000;
    let mut last = radio.state();
    while !(control.wlfw.running() && radio.ready()) {
        turn(chip, control, radio, say)?;
        if radio.state() != last {
            last = radio.state();
            say(format_args!("radio: {last:?}"));
        }
        if chip.bus.now_us() >= end {
            return Err(Error::Timeout("the radio"));
        }
    }
    with!(chip, io => radio.set_country(io, country))?;
    // Nothing here sends, so no random numbers are needed.
    let mut station = Station::new(radio.mac(), Abilities::default(), |_: &mut [u8]| false);
    let end = chip.bus.now_us() + COUNTRY_MS * 1000;
    loop {
        turn(chip, control, radio, say)?;
        while let Some(event) = radio.next_event() {
            if let Event::Channels(list) = event {
                say(format_args!(
                    "channels: {} for {}{}, {} of them to listen on only",
                    list.channels.len(),
                    char::from(list.alpha2[0]),
                    char::from(list.alpha2[1]),
                    list.channels.iter().filter(|c| c.passive).count()
                ));
                for c in &list.channels {
                    say(format_args!(
                        "channel {} MHz, at most {} dBm",
                        c.mhz, c.max_dbm
                    ));
                }
                if list.alpha2 == country {
                    let _ = station.handle(
                        Input::Country {
                            code: Some(country),
                            channels: &list.channels,
                        },
                        chip.bus.now_us() / 1000,
                    );
                    return scan(chip, control, radio, &mut station, say);
                }
            }
        }
        if chip.bus.now_us() >= end {
            return Err(Error::Timeout("the country's channels"));
        }
    }
}

/// The reason of a scan the firmware broke off itself.
pub(crate) const CANCELLED: u32 = 1;
pub(crate) const SETTLE_MS: u64 = 500;

fn settle(
    chip: &mut Chip<'_, '_, impl Bus, impl Memory>,
    control: &mut Control,
    radio: &mut wmi::Control,
    say: &mut Say<'_>,
) -> Result<(), Error> {
    let end = chip.bus.now_us() + SETTLE_MS * 1000;
    while chip.bus.now_us() < end {
        turn(chip, control, radio, say)?;
    }
    Ok(())
}

fn scan<R: FnMut(&mut [u8]) -> bool>(
    chip: &mut Chip<'_, '_, impl Bus, impl Memory>,
    control: &mut Control,
    radio: &mut wmi::Control,
    station: &mut Station<R>,
    say: &mut Say<'_>,
) -> Result<(), Error> {
    say(format_args!("listening on every channel; nothing is sent"));
    // The firmware takes a moment to apply a new channel list and cancels a
    // scan begun meanwhile.
    settle(chip, control, radio, say)?;
    with!(chip, io => radio.scan(io, &[], false))?;
    let mut cancelled = 0;
    let end = chip.bus.now_us() + SCAN_MS * 1000;
    let mut frames = 0u32;
    let mut channels = 0u32;
    let begun = chip.bus.now_us();
    loop {
        turn(chip, control, radio, say)?;
        while let Some(event) = radio.next_event() {
            match event {
                Event::Management { frame, mhz, dbm } => {
                    frames += 1;
                    let now_ms = chip.bus.now_us() / 1000;
                    let bytes = &frame.0;
                    // It asks for nothing and joins nothing: no action to take.
                    let _ = station.handle(
                        Input::Frame {
                            bytes,
                            mhz,
                            dbm,
                            decrypted: false,
                        },
                        now_ms,
                    );
                }
                Event::Scan { kind, reason, .. } => match kind {
                    ScanKind::OnChannel => channels += 1,
                    ScanKind::Completed => {
                        say(format_args!(
                            "scan over, reason {reason}, {channels} channels in {} ms",
                            (chip.bus.now_us() - begun) / 1000
                        ));
                        if reason == CANCELLED && cancelled < 3 {
                            cancelled += 1;
                            settle(chip, control, radio, say)?;
                            with!(chip, io => radio.scan(io, &[], false))?;
                            continue;
                        }
                        report(station, frames, say);
                        return Ok(());
                    }
                    ScanKind::StartFailed | ScanKind::Dequeued => {
                        return Err(Error::Refused {
                            what: "the scan",
                            code: reason,
                        });
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        if chip.bus.now_us() >= end {
            report(station, frames, say);
            return Err(Error::Timeout("the scan"));
        }
    }
}

fn report<R: FnMut(&mut [u8]) -> bool>(station: &Station<R>, frames: u32, say: &mut Say<'_>) {
    let networks = station.networks();
    let five = networks.iter().filter(|n| n.mhz > 4000).count();
    say(format_args!(
        "heard {frames} frames of {} networks, {five} of them on 5 GHz",
        networks.len()
    ));
    for n in networks.iter() {
        say(format_args!(
            "a network: {} MHz, {} dBm, {:?}",
            n.mhz, n.dbm, n.security
        ));
    }
}
