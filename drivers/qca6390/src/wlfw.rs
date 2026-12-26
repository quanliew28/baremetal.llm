// SPDX-License-Identifier: BSD-3-Clause-Clear
// Copyright (c) 2018-2019 The Linux Foundation. All rights reserved.
// Copyright (c) 2021-2023 Qualcomm Innovation Center, Inc. All rights reserved.
// Ported from Linux 6.12 drivers/net/wireless/ath/ath11k/{qmi.c,qmi.h,hw.c}.
//! WLFW (QMI service 69): how the host tells the firmware about itself, gives
//! it memory and files, and turns it on. A state machine from messages: the
//! caller brings what arrived and sends what it returns.

pub mod tlv;

use alloc::vec::Vec;

use crate::{Arena, Error, Memory, Say};
use tlv::{Message, Reader, Writer, INDICATION, REQUEST, RESPONSE};

pub const SERVICE: u32 = 69;
/// Version 1, instance 1 (QCA6390).
pub const INSTANCE: u32 = 0x101;

pub(crate) const IND_REGISTER: u16 = 0x20;
pub(crate) const WLAN_MODE: u16 = 0x22;
pub(crate) const WLAN_CFG: u16 = 0x23;
pub(crate) const CAP: u16 = 0x24;
pub(crate) const FILE: u16 = 0x25;
pub(crate) const WLAN_INI: u16 = 0x2f;
pub(crate) const HOST_CAP: u16 = 0x34;
pub(crate) const REQUEST_MEM: u16 = 0x35;
pub(crate) const RESPOND_MEM: u16 = 0x36;
pub(crate) const MEM_READY: u16 = 0x37;
pub(crate) const INIT_DONE: u16 = 0x38;
pub(crate) const M3_INFO: u16 = 0x3c;
pub(crate) const CAL_DONE: u16 = 0x3e;
pub(crate) const FW_READY: u16 = 0x21;

const MODE_MISSION: u32 = 0;
const MODE_OFF: u32 = 4;
const MODE_CALIBRATION: u32 = 7;

const TYPE_ELF: u8 = 1;
const TYPE_BIN: u8 = 0;
const TYPE_REGDB: u8 = 4;

/// Bytes of a file in one request.
const PIECE: usize = 6144;
const BOARD_MAX: usize = 256 * 1024;
const M3_MAX: usize = 2 * 1024 * 1024;
/// More than this is not what this chip asks for (it asked for 6.9 MiB).
const SEGMENTS_MAX: usize = 52;
const SEGMENT_ALIGN: u32 = 1 << 20;
const SHADOW_MAX: usize = 36;

const REPLY_MS: u64 = 10_000;
const STEP_MS: u64 = 30_000;
const CALIBRATION_MS: u64 = 60_000;
/// The firmware does not always answer mode "off".
const OFF_MS: u64 = 1_000;

/// The files, as bytes. `board` picks the board file for the board id the
/// firmware reports (on this phone it reports 0xff: choose by the model).
pub struct Firmware<'a> {
    pub amss: &'a [u8],
    pub m3: &'a [u8],
    pub board: &'a dyn Fn(u32) -> Option<&'a [u8]>,
    pub regdb: Option<&'a [u8]>,
}

impl core::fmt::Debug for Firmware<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Firmware")
            .field("amss", &self.amss.len())
            .field("m3", &self.m3.len())
            .field("regdb", &self.regdb.map(<[u8]>::len))
            .finish_non_exhaustive()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Target {
    pub chip_id: u32,
    pub chip_family: u32,
    pub board_id: u32,
    pub soc_id: u32,
    pub fw_version: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum State {
    /// Waiting for the service to appear.
    Idle,
    IndRegister,
    HostCap,
    WaitMemRequest,
    RespondMem,
    WaitMemReady,
    Cap,
    Regdb,
    Board,
    M3,
    WaitFirmware,
    /// Firmware ready: the copy engine rings may be set up, then `run`.
    Ready,
    Calibrate,
    WaitCalibration,
    Calibrated,
    Ini,
    Config,
    Mode,
    Running,
    Off,
    Stopped,
}

#[derive(Debug)]
pub struct Wlfw {
    state: State,
    /// Id and message of the request waiting for its response.
    pending: Option<(u16, u16)>,
    txn: u16,
    deadline: u64,
    calibrated: bool,
    /// `(size, type)` of each segment asked for, and its address once taken.
    segments: Vec<(u32, u32, u32)>,
    mem_asked: bool,
    mem_ready: bool,
    fw_ready: bool,
    cal_done: bool,
    target: Target,
    /// Bytes of the file being sent that the firmware has.
    sent: usize,
    piece: u32,
    shadow: Vec<u32>,
}

/// What `run` and the steps send, and where the files come from.
pub struct Host<'a, 'f, 's, M: Memory> {
    pub mem: &'a mut M,
    pub arena: &'a mut Arena,
    pub firmware: &'a Firmware<'f>,
    pub say: &'a mut Say<'s>,
    pub now_us: u64,
}

impl<M: Memory> core::fmt::Debug for Host<'_, '_, '_, M> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Host")
            .field("now_us", &self.now_us)
            .finish_non_exhaustive()
    }
}

impl Wlfw {
    /// `calibrated`: a calibration was done since the chip was powered.
    pub fn new(calibrated: bool) -> Wlfw {
        Wlfw {
            state: State::Idle,
            pending: None,
            txn: 0,
            deadline: u64::MAX,
            calibrated,
            segments: Vec::new(),
            mem_asked: false,
            mem_ready: false,
            fw_ready: false,
            cal_done: false,
            target: Target::default(),
            sent: 0,
            piece: 0,
            shadow: Vec::new(),
        }
    }

    /// The firmware is up and waits for `run` or `calibrate`.
    pub fn ready(&self) -> bool {
        self.state == State::Ready
    }

    pub fn running(&self) -> bool {
        self.state == State::Running
    }

    /// Calibration ended. Android then starts the firmware again from the
    /// beginning with `Wlfw::new(true)`.
    pub fn calibration_done(&self) -> bool {
        self.state == State::Calibrated
    }

    pub fn stopped(&self) -> bool {
        self.state == State::Stopped
    }

    pub fn target(&self) -> Target {
        self.target
    }

    /// The memory the firmware was given: `(address, size, type)`.
    pub fn segments(&self) -> impl Iterator<Item = (u32, u32, u32)> + '_ {
        self.segments
            .iter()
            .map(|&(size, kind, at)| (at, size, kind))
    }

    /// The service appeared: the first request.
    pub fn start<M: Memory>(&mut self, host: &mut Host<'_, '_, '_, M>) -> Result<Vec<u8>, Error> {
        if self.state != State::Idle {
            return Err(Error::State("WLFW already started"));
        }
        self.state = State::IndRegister;
        let w = self
            .request(IND_REGISTER, host.now_us)
            .u8(0x10, 1) // firmware ready
            .u32(0x15, 0x4b4e_454c) // client id
            .u8(0x16, 1) // request memory
            .u8(0x17, 1) // firmware memory ready
            .u8(0x18, 1) // firmware init done
            .u8(0x1b, 1); // calibration done
        Ok(w.finish())
    }

    /// Turns the firmware on in mission mode. `shadow` are the registers the
    /// rings shadow (from `hal`), at most 36.
    pub fn run<M: Memory>(
        &mut self,
        host: &mut Host<'_, '_, '_, M>,
        shadow: &[u32],
    ) -> Result<Vec<u8>, Error> {
        if self.state != State::Ready {
            return Err(Error::State("firmware not ready"));
        }
        if shadow.len() > SHADOW_MAX {
            return Err(Error::Malformed("shadow registers"));
        }
        self.shadow = shadow.into();
        self.state = State::Ini;
        Ok(self.request(WLAN_INI, host.now_us).u8(0x10, 1).finish())
    }

    /// Asks for a cold calibration instead of `run`.
    pub fn calibrate<M: Memory>(
        &mut self,
        host: &mut Host<'_, '_, '_, M>,
    ) -> Result<Vec<u8>, Error> {
        if self.state != State::Ready {
            return Err(Error::State("firmware not ready"));
        }
        self.state = State::Calibrate;
        Ok(self.mode(MODE_CALIBRATION, host.now_us))
    }

    /// Mode "off", before the chip is reset.
    pub fn stop<M: Memory>(&mut self, host: &mut Host<'_, '_, '_, M>) -> Vec<u8> {
        self.state = State::Off;
        let m = self.mode(MODE_OFF, host.now_us);
        self.deadline = host.now_us.saturating_add(OFF_MS * 1000);
        m
    }

    /// `Timeout` if the step in progress took too long. An unanswered "off"
    /// counts as done.
    pub fn tick(&mut self, now_us: u64) -> Result<(), Error> {
        if now_us < self.deadline {
            return Ok(());
        }
        self.deadline = u64::MAX;
        if self.state == State::Off {
            self.state = State::Stopped;
            self.pending = None;
            return Ok(());
        }
        Err(Error::Timeout(self.step_name()))
    }

    /// For the log: the step, bytes and pieces of the file under way, and the
    /// request not answered.
    pub fn progress(&self) -> impl core::fmt::Display + '_ {
        struct P<'a>(&'a Wlfw);
        impl core::fmt::Display for P<'_> {
            fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                let w = self.0;
                write!(
                    f,
                    "{:?}, {} bytes in {} pieces, unanswered {:x?}",
                    w.state, w.sent, w.piece, w.pending
                )
            }
        }
        P(self)
    }

    fn step_name(&self) -> &'static str {
        match self.state {
            State::IndRegister => "indication register",
            State::HostCap => "host capability",
            State::WaitMemRequest => "memory request",
            State::RespondMem => "memory answer",
            State::WaitMemReady => "memory ready",
            State::Cap => "capability",
            State::Regdb => "regulatory database",
            State::Board => "board file",
            State::M3 => "M3 file",
            State::WaitFirmware => "firmware ready",
            State::Calibrate | State::WaitCalibration => "calibration",
            State::Ini => "firmware log setting",
            State::Config => "WLAN configuration",
            State::Mode => "mission mode",
            _ => "WLFW",
        }
    }

    fn request(&mut self, id: u16, now_us: u64) -> Writer {
        self.txn = self.txn.checked_add(1).unwrap_or(1);
        self.pending = Some((self.txn, id));
        self.deadline = now_us.saturating_add(REPLY_MS * 1000);
        Writer::new(REQUEST, self.txn, id)
    }

    fn wait_for(&mut self, state: State, now_us: u64, ms: u64) {
        self.state = state;
        self.deadline = now_us.saturating_add(ms * 1000);
    }

    fn mode(&mut self, mode: u32, now_us: u64) -> Vec<u8> {
        self.request(WLAN_MODE, now_us)
            .u32(0x01, mode)
            .u8(0x10, 0) // no hardware debug
            .finish()
    }

    /// One message from the service. Returns the next request, if any.
    pub fn handle<M: Memory>(
        &mut self,
        host: &mut Host<'_, '_, '_, M>,
        bytes: &[u8],
    ) -> Result<Option<Vec<u8>>, Error> {
        let message = Message::parse(bytes)?;
        match message.kind {
            INDICATION => {
                self.indication(&message)?;
                self.advance(host)
            }
            RESPONSE => {
                // A response to something else is stale.
                if self.pending != Some((message.txn, message.id)) {
                    return Ok(None);
                }
                self.pending = None;
                self.response(host, &message)
            }
            _ => Ok(None),
        }
    }

    fn indication(&mut self, m: &Message<'_>) -> Result<(), Error> {
        match m.id {
            REQUEST_MEM => {
                let asked = parse_memory_request(m)?;
                let same = asked.len() == self.segments.len()
                    && asked
                        .iter()
                        .zip(&self.segments)
                        .all(|(a, b)| (a.0, a.1) == (b.0, b.1));
                if !self.mem_asked {
                    self.segments = asked;
                    self.mem_asked = true;
                } else if !same {
                    return Err(Error::Malformed("second memory request"));
                }
            }
            MEM_READY => self.mem_ready = true,
            FW_READY | INIT_DONE => self.fw_ready = true,
            CAL_DONE => self.cal_done = true,
            _ => {}
        }
        Ok(())
    }

    /// Moves on from a wait whose indication has arrived.
    fn advance<M: Memory>(
        &mut self,
        host: &mut Host<'_, '_, '_, M>,
    ) -> Result<Option<Vec<u8>>, Error> {
        match self.state {
            State::WaitMemRequest if self.mem_asked => self.answer_memory(host).map(Some),
            State::WaitMemReady if self.mem_ready => {
                self.state = State::Cap;
                Ok(Some(self.request(CAP, host.now_us).finish()))
            }
            State::WaitFirmware if self.fw_ready => {
                self.state = State::Ready;
                self.deadline = u64::MAX;
                (host.say)(format_args!("wifi: firmware ready"));
                Ok(None)
            }
            State::WaitCalibration if self.cal_done => {
                self.state = State::Calibrated;
                self.deadline = u64::MAX;
                (host.say)(format_args!("wifi: calibration done"));
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    fn response<M: Memory>(
        &mut self,
        host: &mut Host<'_, '_, '_, M>,
        m: &Message<'_>,
    ) -> Result<Option<Vec<u8>>, Error> {
        let (result, error) = m.result()?;
        if result != 0 {
            // ath11k goes on without a regulatory database the chip refuses.
            if self.state == State::Regdb {
                (host.say)(format_args!("wifi: regdb refused, error {error}"));
                return self.begin_board(host).map(Some);
            }
            if self.state == State::Off {
                self.state = State::Stopped;
                return Ok(None);
            }
            return Err(Error::Refused {
                what: self.step_name(),
                code: error.into(),
            });
        }
        let now = host.now_us;
        match self.state {
            State::IndRegister => {
                self.state = State::HostCap;
                Ok(Some(self.host_capability(now)))
            }
            State::HostCap => {
                self.wait_for(State::WaitMemRequest, now, STEP_MS);
                self.advance(host)
            }
            State::RespondMem => {
                self.wait_for(State::WaitMemReady, now, STEP_MS);
                self.advance(host)
            }
            State::Cap => {
                self.capability(host, m)?;
                self.sent = 0;
                self.piece = 0;
                match host.firmware.regdb {
                    Some(db) if !db.is_empty() => {
                        self.state = State::Regdb;
                        self.file_piece(host.now_us, db, TYPE_REGDB).map(Some)
                    }
                    _ => self.begin_board(host).map(Some),
                }
            }
            State::Regdb => {
                let db = host.firmware.regdb.unwrap_or_default();
                if self.sent < db.len() {
                    self.file_piece(now, db, TYPE_REGDB).map(Some)
                } else {
                    (host.say)(format_args!("wifi: regdb sent, {} bytes", db.len()));
                    self.begin_board(host).map(Some)
                }
            }
            State::Board => {
                let (file, kind) = self.board_file(host.firmware)?;
                if self.sent < file.len() {
                    self.file_piece(now, file, kind).map(Some)
                } else {
                    (host.say)(format_args!(
                        "wifi: board file sent, {} bytes, type {kind}",
                        file.len()
                    ));
                    self.m3(host).map(Some)
                }
            }
            State::M3 => {
                self.wait_for(State::WaitFirmware, now, STEP_MS);
                self.advance(host)
            }
            State::Calibrate => {
                self.wait_for(State::WaitCalibration, now, CALIBRATION_MS);
                self.advance(host)
            }
            State::Ini => {
                self.state = State::Config;
                Ok(Some(self.config(now)))
            }
            State::Config => {
                self.state = State::Mode;
                Ok(Some(self.mode(MODE_MISSION, now)))
            }
            State::Mode => {
                self.state = State::Running;
                self.deadline = u64::MAX;
                (host.say)(format_args!("wifi: mission mode on"));
                Ok(None)
            }
            State::Off => {
                self.state = State::Stopped;
                self.deadline = u64::MAX;
                Ok(None)
            }
            _ => Ok(None),
        }
    }

    fn host_capability(&mut self, now_us: u64) -> Vec<u8> {
        let calibrated = u8::from(self.calibrated);
        self.request(HOST_CAP, now_us)
            .u32(0x10, 1) // one client
            // Not a Qualcomm platform's clock: host C-state, internal sleep
            // clock, global reset and PME from D3cold.
            .u8(0x13, 0x04 | 0x02 | 0x08 | 0x10)
            .u8(0x14, 1) // board file over QMI
            .u8(0x16, 1) // M3 over QMI
            .u8(0x17, 1)
            .u8(0x1a, calibrated)
            .u8(0x1c, 0) // memory mode 0
            .finish()
    }

    /// Takes the segments from the arena, wiped, and tells the addresses.
    fn answer_memory<M: Memory>(
        &mut self,
        host: &mut Host<'_, '_, '_, M>,
    ) -> Result<Vec<u8>, Error> {
        let total: u64 = self.segments.iter().map(|s| u64::from(s.0)).sum();
        (host.say)(format_args!(
            "wifi: firmware asks for {} segments, {total} bytes",
            self.segments.len()
        ));
        if total > u64::from(host.arena.left()) {
            return Err(Error::ArenaFull);
        }
        let mut list = Vec::new();
        list.push(self.segments.len() as u8);
        for (size, kind, at) in &mut self.segments {
            *at = host.arena.take(*size, SEGMENT_ALIGN)?;
            zero(host.mem, *at, *size);
            (host.say)(format_args!(
                "wifi:   segment of type {kind}, {size:#x} bytes"
            ));
            list.extend_from_slice(&u64::from(*at).to_le_bytes());
            list.extend_from_slice(&size.to_le_bytes());
            list.extend_from_slice(&kind.to_le_bytes());
            list.push(0); // not restored
        }
        self.state = State::RespondMem;
        Ok(self
            .request(RESPOND_MEM, host.now_us)
            .item(0x01, &list)
            .finish())
    }

    fn capability<M: Memory>(
        &mut self,
        host: &mut Host<'_, '_, '_, M>,
        m: &Message<'_>,
    ) -> Result<(), Error> {
        let mut t = Target {
            board_id: 0xff,
            ..Target::default()
        };
        if let Some(mut r) = m.get(0x10) {
            t.chip_id = r.u32()?;
            t.chip_family = r.u32()?;
        }
        if let Some(mut r) = m.get(0x11) {
            t.board_id = r.u32()?;
        }
        if let Some(mut r) = m.get(0x12) {
            t.soc_id = r.u32()?;
        }
        if let Some(mut r) = m.get(0x13) {
            t.fw_version = r.u32()?;
        }
        self.target = t;
        (host.say)(format_args!(
            "wifi: chip id {:#x} family {:#x}, board id {:#x}, soc {:#x}, firmware {:#010x}",
            t.chip_id, t.chip_family, t.board_id, t.soc_id, t.fw_version
        ));
        Ok(())
    }

    fn board_file<'f>(&self, firmware: &Firmware<'f>) -> Result<(&'f [u8], u8), Error> {
        let file = (firmware.board)(self.target.board_id)
            .filter(|f| !f.is_empty() && f.len() <= BOARD_MAX)
            .ok_or(Error::Malformed("no board file for this board id"))?;
        // A plain `board.bin` also wants calibration data, which this chip's
        // driver does not send.
        let kind = if file.starts_with(b"\x7fELF") {
            TYPE_ELF
        } else {
            TYPE_BIN
        };
        Ok((file, kind))
    }

    fn begin_board<M: Memory>(&mut self, host: &mut Host<'_, '_, '_, M>) -> Result<Vec<u8>, Error> {
        let (file, kind) = self.board_file(host.firmware)?;
        self.state = State::Board;
        self.sent = 0;
        self.piece = 0;
        self.file_piece(host.now_us, file, kind)
    }

    /// The next piece of a file. The total is what is left, as `ath11k` has it.
    fn file_piece(&mut self, now_us: u64, file: &[u8], kind: u8) -> Result<Vec<u8>, Error> {
        let rest = file.get(self.sent..).ok_or(Error::State("file offset"))?;
        let piece = rest.get(..rest.len().min(PIECE)).unwrap_or(rest);
        let mut data = Vec::with_capacity(piece.len() + 2);
        data.extend_from_slice(&(piece.len() as u16).to_le_bytes());
        data.extend_from_slice(piece);
        let board_id = self.target.board_id;
        let total = rest.len() as u32;
        let seg = self.piece;
        let end = u8::from(piece.len() == rest.len());
        self.piece += 1;
        self.sent += piece.len();
        Ok(self
            .request(FILE, now_us)
            .u8(0x01, 1)
            .u32(0x10, board_id)
            .u32(0x11, total)
            .u32(0x12, seg)
            .item(0x13, &data)
            .u8(0x14, end)
            .u8(0x15, kind)
            .finish())
    }

    fn m3<M: Memory>(&mut self, host: &mut Host<'_, '_, '_, M>) -> Result<Vec<u8>, Error> {
        let m3 = host.firmware.m3;
        if m3.is_empty() || m3.len() > M3_MAX {
            return Err(Error::Malformed("M3 size"));
        }
        let at = host.arena.take(m3.len() as u32, 4096)?;
        host.mem.write(at, m3);
        self.state = State::M3;
        Ok(self
            .request(M3_INFO, host.now_us)
            .u64(0x01, at.into())
            .u32(0x02, m3.len() as u32)
            .finish())
    }

    fn config(&mut self, now_us: u64) -> Vec<u8> {
        let pipes = config::pipes();
        let services = config::services();
        let mut shadow = Vec::new();
        shadow.push(self.shadow.len() as u8);
        for r in &self.shadow {
            shadow.extend_from_slice(&r.to_le_bytes());
        }
        let w = self
            .request(WLAN_CFG, now_us)
            .item(0x10, b"WIN")
            .item(0x11, &pipes)
            .item(0x12, &services);
        if self.shadow.is_empty() {
            w.finish()
        } else {
            w.item(0x14, &shadow).finish()
        }
    }
}

fn zero(mem: &mut impl Memory, at: u32, len: u32) {
    const ZEROS: [u8; 4096] = [0; 4096];
    let mut done = 0;
    while done < len {
        let n = (len - done).min(4096);
        mem.write(at + done, &ZEROS[..n as usize]);
        done += n;
    }
}

/// The segments of a memory request, each with no address yet.
fn parse_memory_request(m: &Message<'_>) -> Result<Vec<(u32, u32, u32)>, Error> {
    let bad = Error::Malformed("memory request");
    let mut r: Reader<'_> = m.get(0x01).ok_or(bad)?;
    let n = usize::from(r.u8()?);
    if n == 0 || n > SEGMENTS_MAX {
        return Err(bad);
    }
    let mut segments = Vec::with_capacity(n);
    for _ in 0..n {
        let size = r.u32()?;
        let kind = r.u32()?;
        let configs = r.u8()?;
        if size == 0 || configs > 2 {
            return Err(bad);
        }
        // offset u64, size u32, secure u8: not needed.
        r.take(usize::from(configs) * 13)?;
        segments.push((size, kind, 0));
    }
    r.done()?;
    Ok(segments)
}

/// The copy engine tables the firmware is told (`ath11k`'s for QCA6390).
mod config {
    use alloc::vec::Vec;

    const IN: u32 = 1;
    const OUT: u32 = 2;
    const INOUT: u32 = 3;
    const HOST_TO_HOST: u32 = 4;
    const NO_INTERRUPT: u32 = 8;

    /// `(pipe, direction, entries, largest, flags)` for CE0 to CE8.
    const PIPES: [(u32, u32, u32, u32, u32); 9] = [
        (0, OUT, 32, 2048, 0),
        (1, IN, 32, 2048, 0),
        (2, IN, 32, 2048, 0),
        (3, OUT, 32, 2048, 0),
        (4, OUT, 256, 256, NO_INTERRUPT),
        (5, IN, 32, 2048, 0),
        (6, INOUT, 32, 16384, 0),
        (7, HOST_TO_HOST, 0, 0, NO_INTERRUPT),
        (8, INOUT, 32, 16384, 0),
    ];

    /// `(service, direction, pipe)`: WMI data and control, the reserved
    /// control, and the data path's messages.
    const SERVICES: [(u32, u32, u32); 14] = [
        (0x104, OUT, 3),
        (0x104, IN, 2),
        (0x102, OUT, 3),
        (0x102, IN, 2),
        (0x101, OUT, 3),
        (0x101, IN, 2),
        (0x103, OUT, 3),
        (0x103, IN, 2),
        (0x100, OUT, 3),
        (0x100, IN, 2),
        (0x001, OUT, 0),
        (0x001, IN, 2),
        (0x300, OUT, 4),
        (0x300, IN, 1),
    ];

    fn list<'a>(count: usize, words: impl Iterator<Item = u32> + 'a) -> Vec<u8> {
        let mut v = Vec::new();
        v.push(count as u8);
        v.extend(words.flat_map(u32::to_le_bytes));
        v
    }

    pub fn pipes() -> Vec<u8> {
        list(
            PIPES.len(),
            PIPES.iter().flat_map(|p| [p.0, p.1, p.2, p.3, p.4]),
        )
    }

    pub fn services() -> Vec<u8> {
        list(
            SERVICES.len(),
            SERVICES.iter().flat_map(|s| [s.0, s.1, s.2]),
        )
    }
}
