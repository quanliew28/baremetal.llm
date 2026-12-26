//! The commands of the DSP's audio services (core, AFE, ADM, ASM) and their
//! payloads. Numbers and layouts: see `docs/provenance.md`.

use alloc::vec::Vec;

use crate::audio::{CaptureConfig, Clock, DataLine, PlaybackConfig, RATE};

pub const CORE_GET_STATE: u32 = 0x0001_290c;
pub const CORE_GET_STATE_RSP: u32 = 0x0001_290d;
pub const CORE_GET_VERSIONS: u32 = 0x0001_2905;
pub const CORE_GET_VERSIONS_RSP: u32 = 0x0001_2906;

pub const AFE_PORT_START: u32 = 0x0001_00e5;
pub const AFE_PORT_STOP: u32 = 0x0001_00e6;
pub const AFE_PORT_SET_PARAM: u32 = 0x0001_00ef;
pub const AFE_SVC_SET_PARAM: u32 = 0x0001_00f3;
pub const AFE_VOTE: u32 = 0x0001_00f4;
pub const AFE_VOTE_RSP: u32 = 0x0001_00f5;
pub const AFE_DEVOTE: u32 = 0x0001_00f6;
const MODULE_DEV_INTERFACE: u32 = 0x0001_020c;
const PARAM_I2S: u32 = 0x0001_020d;
const PARAM_CODEC_DMA: u32 = 0x0001_02b8;
const MODULE_CLOCK: u32 = 0x0001_028f;
const PARAM_CLOCK: u32 = 0x0001_0290;

pub const ADM_OPEN: u32 = 0x0001_0326;
pub const ADM_OPEN_RSP: u32 = 0x0001_0329;
pub const ADM_CLOSE: u32 = 0x0001_0327;
pub const ADM_ROUTE: u32 = 0x0001_0325;
const ADM_TOPOLOGY_NONE: u32 = 0x0001_0312;

pub const ASM_MAP: u32 = 0x0001_0d92;
pub const ASM_MAP_RSP: u32 = 0x0001_0d93;
pub const ASM_UNMAP: u32 = 0x0001_0d94;
pub const ASM_OPEN_WRITE: u32 = 0x0001_0db3;
pub const ASM_OPEN_READ: u32 = 0x0001_0db4;
pub const ASM_MEDIA_FORMAT: u32 = 0x0001_0d98;
pub const ASM_ENCDEC_PARAM: u32 = 0x0001_0c10;
pub const ASM_RUN: u32 = 0x0001_0daa;
pub const ASM_WRITE: u32 = 0x0001_0dab;
pub const ASM_WRITE_DONE: u32 = 0x0001_0d99;
pub const ASM_READ: u32 = 0x0001_0dac;
pub const ASM_READ_DONE: u32 = 0x0001_0d9a;
pub const ASM_UNDERFLOW: u32 = 0x0001_0c17;
pub const ASM_CLOSE: u32 = 0x0001_0bcd;
const ASM_TOPOLOGY_NONE: u32 = 0x0001_0c68;
const ASM_PCM: u32 = 0x0001_0da5;
const ASM_PCM_ENC_CFG: u32 = 0x0001_0da3;

/// The ASM sessions we use, and their ports (session in the high byte).
pub const PLAY_SESSION: u16 = 1;
pub const RECORD_SESSION: u16 = 2;
pub const PLAY_PORT: u16 = PLAY_SESSION << 8 | 1;
pub const RECORD_PORT: u16 = RECORD_SESSION << 8 | 1;

/// The bits the device path carries.
const COPP_PLAY_BITS: u16 = 24;

struct Out(Vec<u8>);

impl Out {
    fn new() -> Out {
        Out(Vec::with_capacity(64))
    }
    fn h(mut self, v: u16) -> Out {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn w(mut self, v: u32) -> Out {
        self.0.extend_from_slice(&v.to_le_bytes());
        self
    }
    fn b(mut self, v: &[u8]) -> Out {
        self.0.extend_from_slice(v);
        self
    }
}

/// The DSP's names of the channels: front left and right, or front centre.
fn channel_map(channels: u8) -> [u8; 8] {
    let mut map = [0; 8];
    if channels == 2 {
        map[..2].copy_from_slice(&[1, 2]);
    } else {
        map[0] = 3;
    }
    map
}

/// A parameter for the AFE as a whole, carried in the packet.
fn service_param(module: u32, param: u32, data: &[u8]) -> Vec<u8> {
    let size = data.len() as u16;
    Out::new()
        .w(12 + u32::from(size))
        .w(0)
        .w(0)
        .w(0)
        .w(module)
        .w(param)
        .h(size)
        .h(0)
        .b(data)
        .0
}

/// A parameter of one port.
fn port_param(port: u16, module: u32, param: u32, data: &[u8]) -> Vec<u8> {
    let size = data.len() as u16;
    Out::new()
        .h(port)
        .h(12 + size)
        .w(0)
        .w(0)
        .w(0)
        .w(module)
        .w(param)
        .h(size)
        .h(0)
        .b(data)
        .0
}

pub fn clock_set(clock: Clock, on: bool) -> Vec<u8> {
    let data = Out::new()
        .w(1)
        .w(clock.id)
        .w(clock.hz)
        .h(clock.attribute)
        .h(0)
        .w(on.into())
        .0;
    service_param(MODULE_CLOCK, PARAM_CLOCK, &data)
}

/// The block's number and name, as the DSP takes a vote.
pub fn vote(block: u32, client: &[u8]) -> Vec<u8> {
    let mut name = [0; 8];
    let n = client.len().min(7);
    name[..n].copy_from_slice(&client[..n]);
    Out::new().w(block).b(&name).0
}

pub fn devote(block: u32, handle: u32) -> Vec<u8> {
    Out::new().w(block).w(handle).0
}

pub fn i2s_config(c: &PlaybackConfig) -> Vec<u8> {
    let line: u16 = match c.line {
        DataLine::Sd0 => 1,
        DataLine::Sd1 => 2,
        DataLine::Sd2 => 3,
        DataLine::Sd3 => 4,
    };
    let data = Out::new()
        .w(1)
        .h(16)
        .h(line)
        .h(u16::from(c.channels == 2))
        .h(1) // We make the word clock.
        .w(RATE)
        .h(0)
        .h(0)
        .0;
    port_param(c.port, MODULE_DEV_INTERFACE, PARAM_I2S, &data)
}

pub fn codec_dma_config(c: &CaptureConfig) -> Vec<u8> {
    let data = Out::new()
        .w(1)
        .w(RATE)
        .h(16)
        .h(0)
        .h(c.channels.into())
        .h(c.mask)
        .0;
    port_param(c.port, MODULE_DEV_INTERFACE, PARAM_CODEC_DMA, &data)
}

pub fn port_command(port: u16) -> Vec<u8> {
    Out::new().h(port).h(0).0
}

/// A device path to a port: `recording` picks the direction.
pub fn adm_open(port: u16, channels: u8, recording: bool) -> Vec<u8> {
    let (mode, bits) = if recording {
        (2, 16)
    } else {
        (1, COPP_PLAY_BITS)
    };
    Out::new()
        .h(0)
        .h(mode)
        .h(port)
        .h(0xffff)
        .w(ADM_TOPOLOGY_NONE)
        .h(channels.into())
        .h(bits)
        .w(RATE)
        .b(&channel_map(channels))
        .0
}

pub fn adm_route(session: u16, copp: u16, recording: bool) -> Vec<u8> {
    Out::new()
        .w(recording.into())
        .w(1)
        .h(session)
        .h(1)
        .h(copp)
        .h(0)
        .0
}

pub fn asm_map(address: u64, size: u32) -> Vec<u8> {
    Out::new()
        .h(3) // The 4 KiB pool.
        .h(1)
        .w(0)
        .w(address as u32)
        .w((address >> 32) as u32)
        .w(size)
        .0
}

pub fn asm_open_write() -> Vec<u8> {
    Out::new().w(0).h(0).h(16).w(ASM_TOPOLOGY_NONE).w(ASM_PCM).0
}

pub fn asm_open_read() -> Vec<u8> {
    Out::new()
        .w(0)
        .w(0)
        .w(ASM_TOPOLOGY_NONE)
        .w(ASM_PCM)
        .h(16)
        .h(0)
        .0
}

/// The format of what we write.
pub fn asm_media_format(channels: u8) -> Vec<u8> {
    Out::new()
        .w(20)
        .h(channels.into())
        .h(16)
        .w(RATE)
        .h(1)
        .h(0)
        .b(&channel_map(channels))
        .0
}

/// The format of what we want read.
pub fn asm_encoder(channels: u8) -> Vec<u8> {
    Out::new()
        .w(ASM_PCM_ENC_CFG)
        .w(28)
        .w(0)
        .w(20)
        .h(channels.into())
        .h(16)
        .w(RATE)
        .h(1)
        .h(0)
        .b(&channel_map(channels))
        .0
}

pub fn asm_run() -> Vec<u8> {
    Out::new().w(0).w(0).w(0).0
}

pub fn asm_write(address: u64, handle: u32, len: u32, sequence: u32) -> Vec<u8> {
    Out::new()
        .w(address as u32)
        .w((address >> 32) as u32)
        .w(handle)
        .w(len)
        .w(sequence)
        .w(0)
        .w(0)
        .w(0)
        .0
}

pub fn asm_read(address: u64, handle: u32, len: u32, sequence: u32) -> Vec<u8> {
    Out::new()
        .w(address as u32)
        .w((address >> 32) as u32)
        .w(handle)
        .w(len)
        .w(sequence)
        .0
}

pub fn handle(handle: u32) -> Vec<u8> {
    Out::new().w(handle).0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_have_the_sizes_the_dsp_takes() {
        let play = PlaybackConfig {
            port: PlaybackConfig::TERTIARY_MI2S,
            line: DataLine::Sd1,
            channels: 2,
        };
        assert_eq!(clock_set(Clock::TX_CORE, true).len(), 16 + 12 + 20);
        assert_eq!(i2s_config(&play).len(), 16 + 12 + 20);
        assert_eq!(adm_open(0x1004, 2, false).len(), 28);
        assert_eq!(adm_route(1, 7, false).len(), 16);
        assert_eq!(asm_map(0, 0).len(), 20);
        assert_eq!(asm_media_format(2).len(), 24);
        assert_eq!(asm_encoder(1).len(), 36);
        assert_eq!(asm_write(0, 0, 0, 0).len(), 32);
        assert_eq!(asm_read(0, 0, 0, 0).len(), 20);
        let i2s = i2s_config(&play);
        assert_eq!(&i2s[..4], &[4, 0x10, 32, 0]);
        assert_eq!(i2s[34], 2, "data line SD1");
        assert_eq!(&vote(3, b"LPASS_HW_MACRO")[4..], b"LPASS_H\0");
    }
}
