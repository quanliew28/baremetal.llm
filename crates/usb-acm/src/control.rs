//! EP0 control-transfer state machine with standard + CDC-ACM requests.
//!
//! The hardware layer feeds in each 8-byte SETUP packet, copies the reply
//! bytes for IN data stages out of [`ControlPipe::reply`], feeds OUT data
//! bytes back with [`ControlPipe::data_out`], and reports completion of the
//! data and status stages. The pipe returns an outcome the DWC3 layer maps to
//! TRB/endpoint commands (stall -> `DEPCSTALL`, SET_ADDRESS -> `DCFG`,
//! SET_CONFIGURATION -> endpoint re-init, CLEAR_FEATURE -> `DEPCLRSTALL`).

use crate::descriptors::{
    Descriptors, Speed, DT_CONFIGURATION, DT_DEVICE, DT_DEVICE_QUALIFIER,
    DT_OTHER_SPEED_CONFIGURATION, DT_STRING, LANGID_EN_US, NET_COMM_INTERFACE, NET_DATA_INTERFACE,
    NET_IN, NET_NOTIFY, NET_OUT,
};
use crate::descriptors::{DISK_IN, DISK_OUT};
use crate::event::DeviceEventKind;
use crate::setup::{Recipient, RequestType, SetupPacket};

/// Maximum reply/rep data size for a control IN transfer (the largest
/// descriptor we return is the 177-byte configuration descriptor with the
/// network and the disk; strings are smaller).
pub const MAX_REPLY: usize = 256;

/// CDC line-coding structure (7 bytes on the wire).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineCoding {
    /// `dwDTERate` bits per second.
    pub baud: u32,
    /// `bCharFormat`: 0 = 1 stop, 1 = 1.5 stop, 2 = 2 stop.
    pub char_format: u8,
    /// `bParityType`: 0 none, 1 odd, 2 even, 3 mark, 4 space.
    pub parity: u8,
    /// `bDataBits`: 5..=8.
    pub data_bits: u8,
}

impl LineCoding {
    /// 115200 8N1 default.
    pub const DEFAULT: Self = Self {
        baud: 115_200,
        char_format: 0,
        parity: 0,
        data_bits: 8,
    };

    pub const fn to_bytes(&self) -> [u8; 7] {
        let b = self.baud.to_le_bytes();
        [
            b[0],
            b[1],
            b[2],
            b[3],
            self.char_format,
            self.parity,
            self.data_bits,
        ]
    }

    pub const fn from_bytes(bytes: &[u8; 7]) -> Self {
        Self {
            baud: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            char_format: bytes[4],
            parity: bytes[5],
            data_bits: bytes[6],
        }
    }

    /// Reject impossible line-coding values (the host always sends valid 8N1;
    /// malformed values stall the control transfer).
    pub const fn is_valid(&self) -> bool {
        self.char_format <= 2 && self.parity <= 4 && self.data_bits >= 5 && self.data_bits <= 8
    }
}

/// `SET_CONTROL_LINE_STATE` bits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ControlLineState {
    pub dtr: bool,
    pub rts: bool,
}

/// Outcome of [`ControlPipe::on_setup`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SetupOutcome {
    /// Arm a CONTROL_DATA IN TRB on EP1 with `len` bytes from
    /// [`ControlPipe::reply`]; the status stage will be OUT on EP0.
    DataIn { len: u16 },
    /// Arm a CONTROL_DATA OUT TRB on EP0 (maxpacket-sized) expecting `len`
    /// bytes; the status stage will be IN on EP1.
    DataOut { len: u16 },
    /// No data stage: wait for the control STATUS XferNotReady and arm a
    /// 2-stage CONTROL_STATUS2 TRB on EP1.
    StatusIn,
    /// Request rejected: issue `DEPCSTALL` on EP0 and re-arm SETUP.
    Stall,
    /// Write `DCFG.DEVADDR = address << 3`, then 2-stage status IN.
    SetAddress(u8),
    /// Reconfigure endpoints for configuration `value` (0 = unconfigured),
    /// then 2-stage status IN.
    SetConfiguration(u8),
    /// Issue `DEPCLRSTALL` for the endpoint address in `u8`, then 2-stage
    /// status IN.
    ClearEndpointHalt(u8),
    /// The host started (`true`) or stopped the network, then 2-stage status
    /// IN.
    SetNetwork(bool),
    /// Bulk-Only Mass Storage Reset: the transport starts over. Halts and data
    /// toggles stay as they are. Then 2-stage status IN.
    ResetStorage,
    /// SET_INTERFACE on the disk: clear its halts and data toggles, then
    /// 2-stage status IN.
    SetStorageInterface,
}

/// What the hardware layer should do after a data/status-stage completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    /// Wait for control STATUS IN (EP1 `XferNotReady`), arm STATUS3.
    StatusIn,
    /// Wait for control STATUS OUT (EP0 `XferNotReady`), arm STATUS3.
    StatusOut,
    /// Protocol error: stall EP0 and re-arm SETUP.
    Stall,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Setup,
    DataIn,
    DataOut,
    StatusIn,
    StatusOut,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutRequest {
    None,
    SetLineCoding,
}

/// EP0 control pipe state.
#[derive(Clone, Debug)]
pub struct ControlPipe {
    descriptors: Descriptors,
    line_coding: LineCoding,
    control_line: ControlLineState,
    configured: u8,
    address: u8,
    /// Setting 1 of the network's data interface is chosen.
    network_on: bool,
    /// The disk's OUT and IN endpoints are halted.
    disk_halted: [bool; 2],
    phase: Phase,
    out_request: OutRequest,
    reply: [u8; MAX_REPLY],
    reply_len: usize,
}

impl Default for ControlPipe {
    fn default() -> Self {
        Self::new(Descriptors::test_device())
    }
}

impl ControlPipe {
    pub fn new(descriptors: Descriptors) -> Self {
        Self {
            descriptors,
            line_coding: LineCoding::DEFAULT,
            control_line: ControlLineState::default(),
            configured: 0,
            address: 0,
            network_on: false,
            disk_halted: [false; 2],
            phase: Phase::Setup,
            out_request: OutRequest::None,
            reply: [0u8; MAX_REPLY],
            reply_len: 0,
        }
    }

    pub fn descriptors(&self) -> &Descriptors {
        &self.descriptors
    }

    pub fn line_coding(&self) -> LineCoding {
        self.line_coding
    }

    pub fn control_line(&self) -> ControlLineState {
        self.control_line
    }

    /// Active configuration value (0 = not configured, 1 = configured).
    pub fn configured(&self) -> u8 {
        self.configured
    }

    /// Device address set by the most recent `SET_ADDRESS`.
    pub fn address(&self) -> u8 {
        self.address
    }

    /// The driver stalled a disk endpoint; GET_STATUS says so until the halt
    /// is cleared.
    pub fn disk_halted(&mut self, input: bool) {
        self.disk_halted[usize::from(input)] = true;
    }

    /// Reply bytes for a `DataIn { len }` outcome.
    pub fn reply(&self) -> &[u8] {
        &self.reply[..self.reply_len]
    }

    fn clear_transfer(&mut self) {
        self.phase = Phase::Setup;
        self.out_request = OutRequest::None;
        self.reply_len = 0;
    }

    fn stall(&mut self) -> SetupOutcome {
        self.clear_transfer();
        SetupOutcome::Stall
    }

    fn stall_next(&mut self) -> Next {
        self.clear_transfer();
        Next::Stall
    }

    fn finish_in(&mut self, actual_len: usize, requested: u16) -> SetupOutcome {
        if requested == 0 {
            self.clear_transfer();
            self.phase = Phase::StatusIn;
            return SetupOutcome::StatusIn;
        }
        let len = actual_len.min(requested as usize).min(MAX_REPLY);
        if len == 0 {
            return self.stall();
        }
        self.reply_len = len;
        self.phase = Phase::DataIn;
        SetupOutcome::DataIn { len: len as u16 }
    }

    /// Handle a fresh SETUP packet. Any previous in-flight control state is
    /// abandoned (the host aborted it).
    pub fn on_setup(&mut self, bytes: &[u8; 8]) -> SetupOutcome {
        self.clear_transfer();
        let setup = SetupPacket::parse(bytes);
        match setup.request_type() {
            RequestType::Standard => self.handle_standard(setup),
            RequestType::Class => self.handle_class(setup),
            RequestType::Vendor | RequestType::Reserved => self.stall(),
        }
    }

    fn handle_standard(&mut self, setup: SetupPacket) -> SetupOutcome {
        match (setup.recipient(), setup.b_request) {
            (Recipient::Device, 0) => self.get_status_device(setup),
            (Recipient::Device, 5) => self.set_address(setup),
            (Recipient::Device, 6) => self.get_descriptor(setup),
            (Recipient::Device, 8) => self.get_configuration(setup),
            (Recipient::Device, 9) => self.set_configuration(setup),
            (Recipient::Interface, 0) => self.get_status_interface(setup),
            (Recipient::Interface, 10) => self.get_interface(setup),
            (Recipient::Interface, 11) => self.set_interface(setup),
            (Recipient::Endpoint, 0) => self.get_status_endpoint(setup),
            (Recipient::Endpoint, 1) => self.clear_feature_endpoint(setup),
            _ => self.stall(),
        }
    }

    fn get_status_device(&mut self, setup: SetupPacket) -> SetupOutcome {
        if setup.bm_request_type != 0x80
            || setup.b_request != 0
            || setup.w_value != 0
            || setup.w_index != 0
            || setup.w_length != 2
        {
            return self.stall();
        }
        self.reply[0] = 0;
        self.reply[1] = 0; // bus powered, not remote-wakeup capable
        self.finish_in(2, 2)
    }

    fn get_status_interface(&mut self, setup: SetupPacket) -> SetupOutcome {
        if setup.bm_request_type != 0x81
            || setup.b_request != 0
            || setup.w_value != 0
            || setup.w_index >= u16::from(self.descriptors.interfaces())
            || setup.w_length != 2
        {
            return self.stall();
        }
        self.reply[0] = 0;
        self.reply[1] = 0;
        self.finish_in(2, 2)
    }

    fn get_status_endpoint(&mut self, setup: SetupPacket) -> SetupOutcome {
        if setup.bm_request_type != 0x82
            || setup.b_request != 0
            || setup.w_value != 0
            || setup.w_length != 2
            || !self.has_endpoint(setup.w_index)
        {
            return self.stall();
        }
        self.reply[0] = match self.disk_endpoint(setup.w_index) {
            Some(input) => u8::from(self.disk_halted[input]),
            None => 0,
        };
        self.reply[1] = 0;
        self.finish_in(2, 2)
    }

    fn clear_feature_endpoint(&mut self, setup: SetupPacket) -> SetupOutcome {
        if setup.bm_request_type != 0x02
            || setup.b_request != 1
            || setup.w_value != 0
            || setup.w_length != 0
            || setup.w_index & 0x7f == 0
            || !self.has_endpoint(setup.w_index)
        {
            return self.stall();
        }
        if let Some(input) = self.disk_endpoint(setup.w_index) {
            self.disk_halted[input] = false;
        }
        self.clear_transfer();
        self.phase = Phase::StatusIn;
        SetupOutcome::ClearEndpointHalt(setup.w_index as u8)
    }

    fn set_address(&mut self, setup: SetupPacket) -> SetupOutcome {
        if setup.bm_request_type != 0x00
            || setup.b_request != 5
            || setup.w_index != 0
            || setup.w_length != 0
            || setup.w_value > 127
        {
            return self.stall();
        }
        let address = setup.w_value as u8;
        self.address = address;
        self.clear_transfer();
        self.phase = Phase::StatusIn;
        SetupOutcome::SetAddress(address)
    }

    fn get_descriptor(&mut self, setup: SetupPacket) -> SetupOutcome {
        if setup.bm_request_type != 0x80 || setup.b_request != 6 {
            return self.stall();
        }
        let dtype = setup.descriptor_type();
        let index = setup.descriptor_index();
        let desc = self.descriptors;
        let actual_len = match dtype {
            DT_DEVICE if index == 0 && setup.w_index == 0 => {
                let d = desc.device();
                self.reply[..18].copy_from_slice(&d);
                18
            }
            DT_CONFIGURATION if index == 0 && setup.w_index == 0 => {
                let (d, len) = desc.config(Speed::High);
                self.reply[..len].copy_from_slice(&d[..len]);
                len
            }
            DT_STRING => {
                if setup.w_index != 0 && setup.w_index != LANGID_EN_US {
                    return self.stall();
                }
                match desc.string(index, &mut self.reply) {
                    Some(len) => len,
                    None => return self.stall(),
                }
            }
            DT_DEVICE_QUALIFIER if index == 0 && setup.w_index == 0 => {
                let q = desc.device_qualifier();
                self.reply[..10].copy_from_slice(&q);
                10
            }
            DT_OTHER_SPEED_CONFIGURATION if index == 0 && setup.w_index == 0 => {
                let (d, len) = desc.other_speed_config();
                self.reply[..len].copy_from_slice(&d[..len]);
                len
            }
            _ => return self.stall(),
        };
        self.finish_in(actual_len, setup.w_length)
    }

    fn get_configuration(&mut self, setup: SetupPacket) -> SetupOutcome {
        if setup.bm_request_type != 0x80
            || setup.b_request != 8
            || setup.w_value != 0
            || setup.w_index != 0
            || setup.w_length != 1
        {
            return self.stall();
        }
        self.reply[0] = self.configured;
        self.finish_in(1, 1)
    }

    fn set_configuration(&mut self, setup: SetupPacket) -> SetupOutcome {
        if setup.bm_request_type != 0x00
            || setup.b_request != 9
            || setup.w_index != 0
            || setup.w_length != 0
            || setup.w_value > 1
        {
            return self.stall();
        }
        let value = setup.w_value as u8;
        self.configured = value;
        self.network_on = false;
        self.disk_halted = [false; 2];
        if value == 0 {
            self.control_line = ControlLineState::default();
        }
        self.clear_transfer();
        self.phase = Phase::StatusIn;
        SetupOutcome::SetConfiguration(value)
    }

    fn get_interface(&mut self, setup: SetupPacket) -> SetupOutcome {
        if setup.bm_request_type != 0x81
            || setup.b_request != 10
            || setup.w_value != 0
            || setup.w_index >= u16::from(self.descriptors.interfaces())
            || setup.w_length != 1
        {
            return self.stall();
        }
        self.reply[0] = u8::from(self.network_on && setup.w_index == u16::from(NET_DATA_INTERFACE));
        self.finish_in(1, 1)
    }

    fn set_interface(&mut self, setup: SetupPacket) -> SetupOutcome {
        let network = setup.w_index == u16::from(NET_DATA_INTERFACE);
        if setup.bm_request_type != 0x01
            || setup.b_request != 11
            || setup.w_value > u16::from(network)
            || setup.w_index >= u16::from(self.descriptors.interfaces())
            || setup.w_length != 0
        {
            return self.stall();
        }
        self.clear_transfer();
        self.phase = Phase::StatusIn;
        if network {
            self.network_on = setup.w_value == 1;
            return SetupOutcome::SetNetwork(self.network_on);
        }
        if self.is_disk_interface(setup.w_index) {
            self.disk_halted = [false; 2];
            return SetupOutcome::SetStorageInterface;
        }
        SetupOutcome::StatusIn
    }

    /// Whether this configuration has the endpoint of a request's `wIndex`.
    fn has_endpoint(&self, index: u16) -> bool {
        let net = [NET_OUT, NET_IN, NET_NOTIFY].map(u16::from);
        matches!(index, 0x00 | 0x80 | 0x02 | 0x81)
            || index == u16::from(self.descriptors.bulk_in)
            || (self.descriptors.network.is_some() && net.contains(&index))
            || self.disk_endpoint(index).is_some()
    }

    /// 0 for the disk's OUT endpoint and 1 for its IN endpoint.
    fn disk_endpoint(&self, index: u16) -> Option<usize> {
        if !self.descriptors.storage {
            None
        } else if index == u16::from(DISK_OUT) {
            Some(0)
        } else if index == u16::from(DISK_IN) {
            Some(1)
        } else {
            None
        }
    }

    fn is_disk_interface(&self, index: u16) -> bool {
        self.descriptors
            .storage_interface()
            .is_some_and(|n| index == u16::from(n))
    }

    fn handle_class(&mut self, setup: SetupPacket) -> SetupOutcome {
        // Bulk-Only Transport: GET_MAX_LUN and the reset, to the disk only.
        if setup.recipient() == Recipient::Interface && self.is_disk_interface(setup.w_index) {
            return match (setup.bm_request_type, setup.b_request, setup.w_length) {
                (0xa1, 0xfe, 1) if setup.w_value == 0 && self.configured != 0 => {
                    self.reply[0] = 0;
                    self.finish_in(1, 1)
                }
                (0x21, 0xff, 0) if setup.w_value == 0 && self.configured != 0 => {
                    self.phase = Phase::StatusIn;
                    SetupOutcome::ResetStorage
                }
                _ => self.stall(),
            };
        }
        // SET_ETHERNET_PACKET_FILTER: all frames go to the stack, which
        // drops what is not for it.
        if self.descriptors.network.is_some()
            && (setup.bm_request_type, setup.b_request) == (0x21, 0x43)
            && setup.w_index == u16::from(NET_COMM_INTERFACE)
            && setup.w_length == 0
        {
            self.phase = Phase::StatusIn;
            return SetupOutcome::StatusIn;
        }
        // All CDC-ACM class requests target the communication interface (0).
        if setup.recipient() != Recipient::Interface || setup.w_index != 0 {
            return self.stall();
        }
        match (setup.bm_request_type, setup.b_request) {
            // SET_LINE_CODING: 0x21, 0x20, wValue=0, wLength=7, OUT data.
            (0x21, 0x20) => {
                if setup.w_value != 0 || setup.w_length != 7 {
                    return self.stall();
                }
                self.out_request = OutRequest::SetLineCoding;
                self.phase = Phase::DataOut;
                SetupOutcome::DataOut { len: 7 }
            }
            // GET_LINE_CODING: 0xA1, 0x21, wValue=0, wLength=7, IN data.
            (0xA1, 0x21) => {
                if setup.w_value != 0 || setup.w_length != 7 {
                    return self.stall();
                }
                let bytes = self.line_coding.to_bytes();
                self.reply[..7].copy_from_slice(&bytes);
                self.phase = Phase::DataIn;
                self.reply_len = 7;
                SetupOutcome::DataIn { len: 7 }
            }
            // SET_CONTROL_LINE_STATE: 0x21, 0x22, wValue=DTR/RTS, wLength=0.
            (0x21, 0x22) => {
                if setup.w_length != 0 || setup.w_value > 3 {
                    return self.stall();
                }
                self.control_line = ControlLineState {
                    dtr: setup.w_value & 1 != 0,
                    rts: setup.w_value & 2 != 0,
                };
                self.clear_transfer();
                self.phase = Phase::StatusIn;
                SetupOutcome::StatusIn
            }
            // SEND_BREAK: 0x21, 0x23, wValue=duration, wIndex=0, wLength=0.
            (0x21, 0x23) => {
                if setup.w_index != 0 || setup.w_length != 0 {
                    return self.stall();
                }
                self.clear_transfer();
                self.phase = Phase::StatusIn;
                SetupOutcome::StatusIn
            }
            _ => self.stall(),
        }
    }

    /// Feed the OUT data stage of the current `DataOut` request.
    pub fn data_out(&mut self, data: &[u8]) -> Next {
        if self.phase != Phase::DataOut {
            return self.stall_next();
        }
        match self.out_request {
            OutRequest::SetLineCoding => {
                if data.len() != 7 {
                    return self.stall_next();
                }
                let bytes: [u8; 7] = [
                    data[0], data[1], data[2], data[3], data[4], data[5], data[6],
                ];
                let coding = LineCoding::from_bytes(&bytes);
                if !coding.is_valid() {
                    return self.stall_next();
                }
                self.line_coding = coding;
                self.out_request = OutRequest::None;
                self.phase = Phase::StatusIn;
                Next::StatusIn
            }
            OutRequest::None => self.stall_next(),
        }
    }

    /// Report completion of the control IN data stage.
    pub fn data_in_done(&mut self) -> Next {
        if self.phase != Phase::DataIn {
            return self.stall_next();
        }
        self.phase = Phase::StatusOut;
        Next::StatusOut
    }

    /// Report completion of the status stage: ready for the next SETUP.
    pub fn status_complete(&mut self) {
        self.clear_transfer();
    }

    /// Abandon any in-flight control transfer (stall / protocol error).
    pub fn abort(&mut self) {
        self.clear_transfer();
    }

    /// Apply the control-pipe portion of a device event. Returns `true` if
    /// the caller also needs to reset the controller's endpoint state.
    pub fn reset_on_event(&mut self, kind: DeviceEventKind) -> bool {
        if matches!(kind, DeviceEventKind::Disconnect | DeviceEventKind::Reset) {
            self.bus_reset();
            true
        } else {
            false
        }
    }

    /// USB bus reset: drop address, configuration, DTR/RTS and any in-flight
    /// transfer. Line coding (baud/format) is retained.
    pub fn bus_reset(&mut self) {
        self.clear_transfer();
        self.address = 0;
        self.configured = 0;
        self.network_on = false;
        self.disk_halted = [false; 2];
        self.control_line = ControlLineState::default();
    }

    /// Test/diagnostic: whether the pipe is waiting for the next SETUP.
    pub fn in_setup_phase(&self) -> bool {
        self.phase == Phase::Setup
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::descriptors::{TEST_PID, TEST_VID};

    fn setup(bm: u8, req: u8, value: u16, index: u16, length: u16) -> [u8; 8] {
        SetupPacket {
            bm_request_type: bm,
            b_request: req,
            w_value: value,
            w_index: index,
            w_length: length,
        }
        .to_bytes()
    }

    #[test]
    fn get_device_descriptor() {
        let mut pipe = ControlPipe::default();
        let out = pipe.on_setup(&setup(0x80, 6, 0x0100, 0, 64));
        assert_eq!(out, SetupOutcome::DataIn { len: 18 });
        let reply = pipe.reply();
        assert_eq!(reply.len(), 18);
        assert_eq!((reply[0], reply[1]), (18, 1));
        assert_eq!(u16::from_le_bytes([reply[8], reply[9]]), TEST_VID);
        assert_eq!(u16::from_le_bytes([reply[10], reply[11]]), TEST_PID);
        // Short GET_DESCRIPTOR (first 8 bytes) is truncated, not stalled.
        let out = pipe.on_setup(&setup(0x80, 6, 0x0100, 0, 8));
        assert_eq!(out, SetupOutcome::DataIn { len: 8 });
        assert_eq!(pipe.reply().len(), 8);
        assert_eq!(pipe.data_in_done(), Next::StatusOut);
        pipe.status_complete();
        assert!(pipe.in_setup_phase());
    }

    #[test]
    fn get_config_descriptor_iad_cdc_acm() {
        let mut pipe = ControlPipe::default();
        let out = pipe.on_setup(&setup(0x80, 6, 0x0200, 0, 255));
        assert_eq!(out, SetupOutcome::DataIn { len: 75 });
        let reply = pipe.reply();
        assert_eq!(u16::from_le_bytes([reply[2], reply[3]]), 75);
        assert_eq!(reply[1], 2);
        // IAD at offset 9.
        assert_eq!(reply[9], 8);
        assert_eq!(reply[10], 0x0b);
        assert_eq!(&reply[13..16], &[0x02, 0x02, 0x01]);
        // comm interface class at offset 17+5 = 22.
        assert_eq!(reply[22], 0x02);
        assert_eq!(reply[23], 0x02);
        // HS bulk max packet 512 at offsets 65/72.
        assert_eq!(u16::from_le_bytes([reply[65], reply[66]]), 512);
        assert_eq!(u16::from_le_bytes([reply[72], reply[73]]), 512);
    }

    #[test]
    fn get_string_and_qualifier_and_other_speed() {
        let mut pipe = ControlPipe::default();
        let out = pipe.on_setup(&setup(0x80, 6, 0x0300, 0x0409, 255));
        assert_eq!(out, SetupOutcome::DataIn { len: 4 });
        assert_eq!(pipe.reply(), &[4, 3, 0x09, 0x04]);
        let out = pipe.on_setup(&setup(0x80, 6, 0x0302, 0x0409, 255));
        match out {
            SetupOutcome::DataIn { len } => {
                assert!(len > 2);
                assert_eq!(pipe.reply()[1], 3);
                assert_eq!(pipe.reply()[0] as usize, len as usize);
            }
            other => panic!("unexpected {other:?}"),
        }
        let out = pipe.on_setup(&setup(0x80, 6, 0x0600, 0, 10));
        assert_eq!(out, SetupOutcome::DataIn { len: 10 });
        let out = pipe.on_setup(&setup(0x80, 6, 0x0700, 0, 75));
        assert_eq!(out, SetupOutcome::DataIn { len: 75 });
        // Missing string index / wrong language stalls.
        assert_eq!(
            pipe.on_setup(&setup(0x80, 6, 0x0309, 0x0409, 255)),
            SetupOutcome::Stall
        );
        assert_eq!(
            pipe.on_setup(&setup(0x80, 6, 0x0301, 0x0407, 255)),
            SetupOutcome::Stall
        );
    }

    #[test]
    fn set_address_and_reset_clears_nothing_core_side() {
        let mut pipe = ControlPipe::default();
        let out = pipe.on_setup(&setup(0x00, 5, 0x002a, 0, 0));
        assert_eq!(out, SetupOutcome::SetAddress(0x2a));
        assert_eq!(pipe.address(), 0x2a);
        assert!(!pipe.in_setup_phase());
        pipe.status_complete();
        assert!(pipe.in_setup_phase());
        // Out-of-range address stalls and does not change the address.
        assert_eq!(
            pipe.on_setup(&setup(0x00, 5, 0x0080, 0, 0)),
            SetupOutcome::Stall
        );
        assert_eq!(pipe.address(), 0x2a);
    }

    #[test]
    fn set_configuration_and_get_configuration() {
        let mut pipe = ControlPipe::default();
        assert_eq!(
            pipe.on_setup(&setup(0x00, 9, 1, 0, 0)),
            SetupOutcome::SetConfiguration(1)
        );
        assert_eq!(pipe.configured(), 1);
        pipe.status_complete();
        let out = pipe.on_setup(&setup(0x80, 8, 0, 0, 1));
        assert_eq!(out, SetupOutcome::DataIn { len: 1 });
        assert_eq!(pipe.reply(), &[1]);
        assert_eq!(pipe.on_setup(&setup(0x00, 9, 2, 0, 0)), SetupOutcome::Stall);
        assert_eq!(pipe.configured(), 1);
        assert_eq!(
            pipe.on_setup(&setup(0x00, 9, 0, 0, 0)),
            SetupOutcome::SetConfiguration(0)
        );
        assert_eq!(pipe.configured(), 0);
    }

    #[test]
    fn line_coding_round_trip() {
        let mut pipe = ControlPipe::default();
        assert_eq!(
            pipe.on_setup(&setup(0x00, 9, 1, 0, 0)),
            SetupOutcome::SetConfiguration(1)
        );
        pipe.status_complete();
        // SET_LINE_CODING 9600 7E2 (2 stop bits, even parity).
        let coding = LineCoding {
            baud: 9600,
            char_format: 2,
            parity: 2,
            data_bits: 7,
        };
        let out = pipe.on_setup(&setup(0x21, 0x20, 0, 0, 7));
        assert_eq!(out, SetupOutcome::DataOut { len: 7 });
        let bytes = coding.to_bytes();
        assert_eq!(pipe.data_out(&bytes), Next::StatusIn);
        assert_eq!(pipe.line_coding(), coding);
        pipe.status_complete();
        let out = pipe.on_setup(&setup(0xA1, 0x21, 0, 0, 7));
        assert_eq!(out, SetupOutcome::DataIn { len: 7 });
        assert_eq!(pipe.reply(), &bytes);
        assert_eq!(pipe.data_in_done(), Next::StatusOut);
        pipe.status_complete();
        // Default was 115200 8N1 before the SET.
        let mut fresh = ControlPipe::default();
        fresh.on_setup(&setup(0xA1, 0x21, 0, 0, 7));
        assert_eq!(fresh.reply(), &[0x00, 0xc2, 0x01, 0x00, 0x00, 0x00, 8]);
    }

    #[test]
    fn control_line_state_and_break() {
        let mut pipe = ControlPipe::default();
        assert_eq!(
            pipe.on_setup(&setup(0x21, 0x22, 3, 0, 0)),
            SetupOutcome::StatusIn
        );
        assert_eq!(
            pipe.control_line(),
            ControlLineState {
                dtr: true,
                rts: true
            }
        );
        pipe.status_complete();
        assert_eq!(
            pipe.on_setup(&setup(0x21, 0x22, 1, 0, 0)),
            SetupOutcome::StatusIn
        );
        assert_eq!(
            pipe.control_line(),
            ControlLineState {
                dtr: true,
                rts: false
            }
        );
        pipe.status_complete();
        assert_eq!(
            pipe.on_setup(&setup(0x21, 0x23, 100, 0, 0)),
            SetupOutcome::StatusIn
        );
    }

    #[test]
    fn malformed_requests_stall() {
        let mut pipe = ControlPipe::default();
        // Unknown request.
        assert_eq!(
            pipe.on_setup(&setup(0x80, 0x55, 0, 0, 1)),
            SetupOutcome::Stall
        );
        // Wrong direction GET_DESCRIPTOR.
        assert_eq!(
            pipe.on_setup(&setup(0x00, 6, 0x0100, 0, 18)),
            SetupOutcome::Stall
        );
        // Unknown descriptor type.
        assert_eq!(
            pipe.on_setup(&setup(0x80, 6, 0x1200, 0, 18)),
            SetupOutcome::Stall
        );
        // Wrong length SET_LINE_CODING.
        assert_eq!(
            pipe.on_setup(&setup(0x21, 0x20, 0, 0, 6)),
            SetupOutcome::Stall
        );
        // Wrong wIndex for class request.
        assert_eq!(
            pipe.on_setup(&setup(0x21, 0x22, 1, 1, 0)),
            SetupOutcome::Stall
        );
        // SET_CONTROL_LINE_STATE with reserved bits.
        assert_eq!(
            pipe.on_setup(&setup(0x21, 0x22, 4, 0, 0)),
            SetupOutcome::Stall
        );
        // SET_ADDRESS wrong length and wrong direction.
        assert_eq!(pipe.on_setup(&setup(0x00, 5, 5, 0, 1)), SetupOutcome::Stall);
        assert_eq!(pipe.on_setup(&setup(0x80, 5, 5, 0, 0)), SetupOutcome::Stall);
        // SET_CONFIGURATION with wLength non-zero.
        assert_eq!(pipe.on_setup(&setup(0x00, 9, 1, 0, 2)), SetupOutcome::Stall);
        // GET_DESCRIPTOR wLength=0 is a valid no-data control transfer.
        assert_eq!(
            pipe.on_setup(&setup(0x80, 6, 0x0100, 0, 0)),
            SetupOutcome::StatusIn
        );
        // BAD line coding data stalls after the OUT stage.
        assert_eq!(
            pipe.on_setup(&setup(0x21, 0x20, 0, 0, 7)),
            SetupOutcome::DataOut { len: 7 }
        );
        assert_eq!(pipe.data_out(&[0, 0, 0, 0, 9, 0, 8]), Next::Stall);
        assert!(pipe.in_setup_phase());
        // Data OUT in the wrong phase stalls too.
        assert_eq!(pipe.data_out(&[0; 7]), Next::Stall);
        // GET_STATUS endpoint with an invalid endpoint address stalls.
        assert_eq!(
            pipe.on_setup(&setup(0x82, 0, 0, 0x03, 2)),
            SetupOutcome::Stall
        );
    }

    #[test]
    fn bus_reset_clears_enumeration_state_only() {
        let mut pipe = ControlPipe::default();
        pipe.on_setup(&setup(0x00, 9, 1, 0, 0));
        pipe.status_complete();
        pipe.on_setup(&setup(0x21, 0x22, 3, 0, 0));
        pipe.status_complete();
        let coding = LineCoding {
            baud: 1200,
            char_format: 0,
            parity: 0,
            data_bits: 8,
        };
        pipe.on_setup(&setup(0x21, 0x20, 0, 0, 7));
        assert_eq!(pipe.data_out(&coding.to_bytes()), Next::StatusIn);
        pipe.status_complete();
        let _ = pipe.on_setup(&setup(0x00, 5, 7, 0, 0));
        pipe.bus_reset();
        assert_eq!(pipe.address(), 0);
        assert_eq!(pipe.configured(), 0);
        assert_eq!(pipe.control_line(), ControlLineState::default());
        assert_eq!(pipe.line_coding(), coding);
        assert!(pipe.in_setup_phase());
    }

    #[test]
    fn get_status_interface_and_clear_halt() {
        let mut pipe = ControlPipe::default();
        assert_eq!(
            pipe.on_setup(&setup(0x81, 0, 0, 1, 2)),
            SetupOutcome::DataIn { len: 2 }
        );
        assert_eq!(pipe.reply(), &[0, 0]);
        pipe.status_complete();
        assert_eq!(
            pipe.on_setup(&setup(0x02, 1, 0, 0x82, 0)),
            SetupOutcome::ClearEndpointHalt(0x82)
        );
        assert_eq!(
            pipe.on_setup(&setup(0x02, 1, 1, 0x82, 0)),
            SetupOutcome::Stall
        );
        assert_eq!(
            pipe.on_setup(&setup(0x01, 11, 0, 1, 0)),
            SetupOutcome::StatusIn
        );
        assert_eq!(
            pipe.on_setup(&setup(0x81, 10, 0, 0, 1)),
            SetupOutcome::DataIn { len: 1 }
        );
        assert_eq!(pipe.reply(), &[0]);
    }

    #[test]
    fn disk_requests_use_the_interface_number_of_the_layout() {
        let serial = Descriptors::test_device().with_storage();
        let all = serial.with_network("02424D4C4C01");
        for (desc, itf, len) in [(serial, 2, 98), (all, 4, 177)] {
            let mut pipe = ControlPipe::new(desc);
            assert_eq!(
                pipe.on_setup(&setup(0x80, 6, 0x0200, 0, 255)),
                SetupOutcome::DataIn { len }
            );
            let max_lun = setup(0xa1, 0xfe, 0, itf, 1);
            let reset = setup(0x21, 0xff, 0, itf, 0);
            // Not before the device is configured.
            assert_eq!(pipe.on_setup(&max_lun), SetupOutcome::Stall);
            pipe.on_setup(&setup(0, 9, 1, 0, 0));
            assert_eq!(pipe.on_setup(&max_lun), SetupOutcome::DataIn { len: 1 });
            assert_eq!(pipe.reply(), &[0]);
            assert_eq!(pipe.on_setup(&reset), SetupOutcome::ResetStorage);
            // Another interface, a value, or a length is not the disk's.
            for bytes in [
                setup(0x21, 0xff, 0, itf - 1, 0),
                setup(0x21, 0xff, 1, itf, 0),
                setup(0xa1, 0xfe, 0, itf, 2),
                setup(0x01, 11, 1, itf, 0),
                setup(0x01, 11, 0, itf + 1, 0),
            ] {
                assert_eq!(pipe.on_setup(&bytes), SetupOutcome::Stall);
            }
            assert_eq!(
                pipe.on_setup(&setup(0x01, 11, 0, itf, 0)),
                SetupOutcome::SetStorageInterface
            );
            assert_eq!(
                pipe.on_setup(&setup(0x81, 10, 0, itf, 1)),
                SetupOutcome::DataIn { len: 1 }
            );
            assert_eq!(pipe.reply(), &[0]);
        }
    }

    #[test]
    fn disk_endpoint_halts_are_reported_until_cleared() {
        let mut pipe = ControlPipe::new(Descriptors::test_device().with_storage());
        pipe.on_setup(&setup(0, 9, 1, 0, 0));
        let status = |pipe: &mut ControlPipe, ep| {
            assert_eq!(
                pipe.on_setup(&setup(0x82, 0, 0, ep, 2)),
                SetupOutcome::DataIn { len: 2 }
            );
            pipe.reply()[0]
        };
        pipe.disk_halted(true);
        assert_eq!((status(&mut pipe, 0x05), status(&mut pipe, 0x85)), (0, 1));
        assert_eq!(
            pipe.on_setup(&setup(0x02, 1, 0, 0x85, 0)),
            SetupOutcome::ClearEndpointHalt(0x85)
        );
        assert_eq!(status(&mut pipe, 0x85), 0);
        pipe.disk_halted(false);
        pipe.bus_reset();
        assert_eq!(status(&mut pipe, 0x05), 0);
        // The network's old place for the disk is not an endpoint here.
        assert_eq!(
            pipe.on_setup(&setup(0x02, 1, 0, 0x83, 0)),
            SetupOutcome::Stall
        );
    }

    #[test]
    fn network_requests_need_the_network_function() {
        let start = setup(0x01, 11, 1, 3, 0);
        let filter = setup(0x21, 0x43, 0x0f, 2, 0);
        let mut plain = ControlPipe::default();
        for bytes in [&start, &filter, &setup(0x82, 0, 0, 0x83, 2)] {
            assert_eq!(plain.on_setup(bytes), SetupOutcome::Stall);
        }
        let mut net = ControlPipe::new(Descriptors::test_device().with_network("02424D4C4C01"));
        assert_eq!(
            net.on_setup(&setup(0x80, 6, 0x0200, 0, 255)),
            SetupOutcome::DataIn { len: 154 }
        );
        assert_eq!(
            net.on_setup(&setup(0x00, 9, 1, 0, 0)),
            SetupOutcome::SetConfiguration(1)
        );
        assert_eq!(net.on_setup(&start), SetupOutcome::SetNetwork(true));
        assert_eq!(
            net.on_setup(&setup(0x81, 10, 0, 3, 1)),
            SetupOutcome::DataIn { len: 1 }
        );
        assert_eq!(net.reply(), &[1]);
        assert_eq!(net.on_setup(&filter), SetupOutcome::StatusIn);
        assert_eq!(
            net.on_setup(&setup(0x02, 1, 0, 0x83, 0)),
            SetupOutcome::ClearEndpointHalt(0x83)
        );
        // No such setting, interface or endpoint; multicast lists have data.
        for bytes in [
            setup(0x01, 11, 2, 3, 0),
            setup(0x01, 11, 1, 2, 0),
            setup(0x01, 11, 0, 4, 0),
            setup(0x02, 1, 0, 0x04, 0),
            setup(0x02, 1, 0, 0x80, 0),
            setup(0x21, 0x40, 1, 2, 6),
        ] {
            assert_eq!(net.on_setup(&bytes), SetupOutcome::Stall);
        }
        // A reset stops the network.
        net.bus_reset();
        net.on_setup(&setup(0x81, 10, 0, 3, 1));
        assert_eq!(net.reply(), &[0]);
    }
}
