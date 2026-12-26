//! Loading the firmware: the offsets, the first image over BHI, the whole image
//! over BHIE, and the waits between.

use super::regs::*;
use super::ring::write64;
use super::Mhi;
use alloc::string::String;
use alloc::vec::Vec;

use crate::{Arena, Bus, Error, LinkRegs, Memory, Say};

/// The first part of the image goes over BHI.
const SBL_LEN: u32 = 512 * 1024;
const SEGMENT: u32 = 512 * 1024;
/// Larger than this is not this chip's firmware.
const IMAGE_MAX: usize = 16 * 1024 * 1024;

pub(super) const TRANSFER_MS: u64 = 5_000;
pub(super) const READY_MS: u64 = 5_000;
pub(super) const MISSION_MS: u64 = 10_000;
pub(super) const COMMAND_MS: u64 = 2_000;

/// ath11k's size of the dump for this chip.
const DUMP_LEN: u32 = 0x42_0000;
const DUMP_LINES: u32 = 40;

/// Where the chip leaves its memory after a crash.
#[derive(Clone, Copy, Debug)]
pub struct CrashDump {
    at: u32,
}

/// Where the blocks of the register file are.
#[derive(Clone, Copy, Debug)]
pub(super) struct Offsets {
    pub bhi: u32,
    pub bhie: u32,
    pub chdb: u32,
    pub erdb: u32,
}

impl Offsets {
    pub fn read(
        bus: &mut impl Bus,
        link: &mut impl LinkRegs,
        say: &mut Say<'_>,
    ) -> Result<Offsets, Error> {
        let mut at = |offset, what, len: u32| {
            let v = link.read(bus, offset);
            if v % 4 != 0 || v.checked_add(len).is_none_or(|end| end > BAR_LEN) || v == 0 {
                return Err(Error::Surprise { what, found: v });
            }
            Ok(v)
        };
        let offsets = Offsets {
            bhi: at(BHIOFF, "BHI offset", BHI_LEN)?,
            bhie: at(BHIEOFF, "BHIE offset", BHIE_LEN)?,
            chdb: at(CHDBOFF, "channel doorbells", 128 * 8)?,
            erdb: at(ERDBOFF, "event doorbells", 8 * 8)?,
        };
        let version = link.read(bus, VERSION);
        let len = link.read(bus, REG_LEN);
        say(format_args!(
            "wifi: mhi version {version:#x} len {len:#x} bhi {:#x} bhie {:#x} chdb {:#x} erdb {:#x}",
            offsets.bhi, offsets.bhie, offsets.chdb, offsets.erdb
        ));
        let major = link.read(bus, offsets.bhi + BHI_VERSION_MAJOR);
        if major != 1 {
            return Err(Error::Surprise {
                what: "BHI version",
                found: major,
            });
        }
        Ok(offsets)
    }
}

/// The image laid out for the chip: the whole image in segments, and the table
/// that lists them. The chip reads it; the host does not change it again.
pub(super) struct Image {
    pub at: u32,
    pub len: u32,
    table: u32,
    table_len: u32,
}

impl Image {
    pub fn new(mem: &mut impl Memory, arena: &mut Arena, image: &[u8]) -> Result<Image, Error> {
        if image.is_empty() || image.len() > IMAGE_MAX {
            return Err(Error::Malformed("firmware size"));
        }
        let len = image.len() as u32;
        let at = arena.take(len, 4096)?;
        mem.write(at, image);
        let segments = len.div_ceil(SEGMENT);
        let table_len = segments * 16;
        let table = arena.take(table_len, 4096)?;
        for i in 0..segments {
            let offset = i * SEGMENT;
            write64(mem, table + i * 16, u64::from(at + offset));
            write64(
                mem,
                table + i * 16 + 8,
                u64::from((len - offset).min(SEGMENT)),
            );
        }
        Ok(Image {
            at,
            len,
            table,
            table_len,
        })
    }
}

impl Mhi {
    /// Reads the execution environment, or `FirmwareGone` for a dead link or a
    /// chip that says it crashed.
    pub(super) fn environment(
        &self,
        bus: &mut impl Bus,
        link: &mut impl LinkRegs,
    ) -> Result<u32, Error> {
        let ee = link.read(bus, self.offsets.bhi + BHI_EXECENV);
        match ee {
            u32::MAX | EE_RDDM => Err(Error::FirmwareGone),
            ee if ee >= EE_MAX => Err(Error::Surprise {
                what: "execution environment",
                found: ee,
            }),
            ee => Ok(ee),
        }
    }

    /// `FirmwareGone` for a dead link, SYS_ERR or RDDM; `Fault` for the SMMU's.
    pub(super) fn healthy(
        &self,
        bus: &mut impl Bus,
        link: &mut impl LinkRegs,
    ) -> Result<(), Error> {
        if let Some((status, address)) = bus.fault() {
            return Err(Error::Fault { status, address });
        }
        let status = link.read(bus, STATUS);
        if status == u32::MAX
            || status & STATUS_SYSERR != 0
            || (status & CTRL_STATE) >> 8 == STATE_SYS_ERR
        {
            return Err(Error::FirmwareGone);
        }
        self.environment(bus, link).map(|_| ())
    }

    /// The first image over BHI: the chip's ROM takes it.
    pub(super) fn send_first(
        &mut self,
        bus: &mut impl Bus,
        link: &mut impl LinkRegs,
        image: &Image,
    ) -> Result<(), Error> {
        let bhi = self.offsets.bhi;
        let ee = self.environment(bus, link)?;
        if ee != EE_PBL {
            return Err(Error::Surprise {
                what: "environment before loading",
                found: ee,
            });
        }
        let session = self.sequence(bus);
        link.write(bus, bhi + BHI_INTVEC, 0);
        link.write(bus, bhi + BHI_STATUS, 0);
        link.write(bus, bhi + BHI_IMGADDR + 4, 0);
        link.write(bus, bhi + BHI_IMGADDR, image.at);
        link.write(bus, bhi + BHI_IMGSIZE, image.len.min(SBL_LEN));
        link.write(bus, bhi + BHI_IMGTXDB, session);
        let end = deadline(bus, TRANSFER_MS);
        loop {
            let status = link.read(bus, bhi + BHI_STATUS);
            if status == u32::MAX {
                return Err(Error::FirmwareGone);
            }
            match status >> 30 {
                2 => return Ok(()),
                3 => {
                    return Err(Error::Refused {
                        what: "first firmware image",
                        code: link.read(bus, bhi + BHI_ERRCODE),
                    })
                }
                _ => wait(bus, end, "first firmware image")?,
            }
        }
    }

    /// The whole image over BHIE: the second-stage loader takes it.
    pub(super) fn send_whole(
        &mut self,
        bus: &mut impl Bus,
        link: &mut impl LinkRegs,
        image: &Image,
    ) -> Result<(), Error> {
        let bhie = self.offsets.bhie;
        let sequence = self.sequence(bus);
        link.write(bus, bhie + BHIE_TXVECADDR + 4, 0);
        link.write(bus, bhie + BHIE_TXVECADDR, image.table);
        link.write(bus, bhie + BHIE_TXVECSIZE, image.table_len);
        link.write(bus, bhie + BHIE_TXVECDB, sequence);
        let end = deadline(bus, TRANSFER_MS);
        loop {
            let status = link.read(bus, bhie + BHIE_TXVECSTATUS);
            if status == u32::MAX {
                return Err(Error::FirmwareGone);
            }
            match status >> 30 {
                2 if status & SEQUENCE_MASK == sequence => return Ok(()),
                3 => {
                    return Err(Error::Refused {
                        what: "whole firmware image",
                        code: status,
                    })
                }
                _ => wait(bus, end, "whole firmware image")?,
            }
        }
    }

    /// Gives the chip a place to leave its memory in when it crashes.
    pub fn watch_crash(
        &mut self,
        bus: &mut impl Bus,
        mem: &mut impl Memory,
        arena: &mut Arena,
        link: &mut impl LinkRegs,
    ) -> Result<CrashDump, Error> {
        let at = arena.take(DUMP_LEN, 4096)?;
        let segments = DUMP_LEN.div_ceil(SEGMENT);
        let table = arena.take(segments * 16, 4096)?;
        for i in 0..segments {
            let offset = i * SEGMENT;
            write64(mem, table + i * 16, u64::from(at + offset));
            write64(
                mem,
                table + i * 16 + 8,
                u64::from((DUMP_LEN - offset).min(SEGMENT)),
            );
        }
        let bhie = self.offsets.bhie;
        let sequence = self.sequence(bus);
        link.write(bus, bhie + BHIE_RXVECADDR + 4, 0);
        link.write(bus, bhie + BHIE_RXVECADDR, table);
        link.write(bus, bhie + BHIE_RXVECSIZE, segments * 16);
        link.write(bus, bhie + BHIE_RXVECDB, sequence);
        Ok(CrashDump { at })
    }

    /// After a crash: waits for the dump and says where the firmware stopped.
    /// Only lines naming a source file and line are said; the rest of the dump
    /// can hold names and addresses and goes nowhere.
    pub fn say_crash(
        &self,
        bus: &mut impl Bus,
        mem: &mut impl Memory,
        link: &mut impl LinkRegs,
        dump: CrashDump,
        say: &mut Say<'_>,
    ) {
        let bhi = self.offsets.bhi;
        let [ee, code, a, b, c] = [
            BHI_EXECENV,
            BHI_ERRCODE,
            BHI_ERRCODE + 4,
            BHI_ERRCODE + 8,
            BHI_ERRCODE + 12,
        ]
        .map(|at| link.read(bus, bhi + at));
        say(format_args!(
            "crash: environment {ee}, code {code:#x} {a:#x} {b:#x} {c:#x}"
        ));
        let end = deadline(bus, TRANSFER_MS);
        let status = loop {
            let status = link.read(bus, self.offsets.bhie + BHIE_RXVECSTATUS);
            if status >> 30 != 0 || wait(bus, end, "crash dump").is_err() {
                break status;
            }
        };
        say(format_args!("crash: dump status {status:#x}"));
        let mut said = 0;
        let mut run = Vec::new();
        let mut block = [0; 4096];
        for page in 0..DUMP_LEN / 4096 {
            mem.read(dump.at + page * 4096, &mut block);
            for &byte in &block {
                if (b' '..=b'~').contains(&byte) {
                    if run.len() < 160 {
                        run.push(byte);
                    }
                    continue;
                }
                if said < DUMP_LINES {
                    if let Some(line) = what_failed(&run) {
                        said += 1;
                        say(format_args!("crash: {:#x}: {line}", page * 4096));
                    }
                }
                run.clear();
            }
        }
        say(format_args!("crash: {said} lines"));
    }

    fn sequence(&mut self, bus: &mut impl Bus) -> u32 {
        self.sequence = (self.sequence.wrapping_add(bus.now_us() as u32 | 1)) & SEQUENCE_MASK;
        self.sequence.max(1)
    }
}

/// What a run of the firmware's memory says about a crash, and nothing else
/// of it, as it may hold anything: places as `file.c:123`, "Asserted in" with
/// the hexadecimal numbers beside it, and "DOG BARK".
fn what_failed(run: &[u8]) -> Option<String> {
    let has = |words: &[u8]| run.windows(words.len()).any(|w| w == words);
    let mut found = String::new();
    let mut put = |part: &[u8]| {
        if !found.is_empty() {
            found.push(' ');
        }
        found.extend(part.iter().map(|&b| char::from(b)));
    };
    let asserted = has(b"Asserted in");
    if asserted {
        put(b"Asserted in");
    }
    if has(b"DOG BARK") {
        put(b"DOG BARK");
    }
    let path = |b: &u8| b.is_ascii_alphanumeric() || b"_/.".contains(b);
    let mut at = 0;
    while at < run.len() {
        let rest = &run[at..];
        let named = rest.iter().take_while(|b| path(b)).count();
        if named > 2 && rest[..named].ends_with(b".c") && rest.get(named) == Some(&b':') {
            let digits = rest[named + 1..]
                .iter()
                .take_while(|b| b.is_ascii_digit())
                .count();
            if digits > 0 {
                put(&rest[..named + 1 + digits]);
                at += named + 1 + digits;
                continue;
            }
        }
        if asserted && rest.starts_with(b"0x") {
            let digits = rest[2..]
                .iter()
                .take_while(|b| b.is_ascii_hexdigit())
                .count();
            // A word at most: longer could be anything.
            if (1..=8).contains(&digits) {
                put(&rest[..2 + digits]);
            }
            at += 2 + digits;
            continue;
        }
        at += named.max(1);
    }
    (!found.is_empty()).then_some(found)
}

pub(super) fn deadline(bus: &mut impl Bus, ms: u64) -> u64 {
    bus.now_us().saturating_add(ms * 1000)
}

/// One turn of a bounded wait.
pub(super) fn wait(bus: &mut impl Bus, end: u64, what: &'static str) -> Result<(), Error> {
    if bus.now_us() >= end {
        return Err(Error::Timeout(what));
    }
    bus.delay_us(1000);
    Ok(())
}

#[cfg(test)]
mod what_is_said {
    use super::what_failed;

    #[test]
    fn only_places_asserts_and_the_watchdog() {
        for (run, said) in [
            (
                &b"ssid=home pass=x wlan/core/peer.c:123 aa:bb:cc"[..],
                Some("wlan/core/peer.c:123"),
            ),
            (
                b"Asserted in copy_engine.c:9 (0xb0f1 0x0123456789) name",
                Some("Asserted in copy_engine.c:9 0xb0f1"),
            ),
            (b"x DOG BARK y", Some("DOG BARK")),
            (b"a.c:x .c:5 0x1234 secret", None),
        ] {
            assert_eq!(what_failed(run).as_deref(), said);
        }
    }
}
