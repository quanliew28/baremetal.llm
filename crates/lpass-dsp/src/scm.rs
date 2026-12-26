//! The four secure-world calls for the DSP's image. Arguments only: the caller
//! makes the SMC. A refusal is final.

/// The DSP's number with the secure world (`qcom,pas-id`).
pub const PAS_ADSP: u64 = 1;
const INIT_IMAGE: u32 = 1;
const MEM_SETUP: u32 = 2;
const AUTH_AND_RESET: u32 = 5;
const SHUTDOWN: u32 = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PasCall {
    /// SMC64 yielding call of the SIP owner, service 2.
    pub function_id: u32,
    /// How many arguments, and which one is a buffer.
    pub arg_info: u64,
    pub args: [u64; 3],
}

fn call(command: u32, arg_info: u64, args: [u64; 3]) -> PasCall {
    PasCall {
        function_id: 0x4200_0200 | command,
        arg_info,
        args,
    }
}

/// `metadata` is the physical address of a copy of the image's header file.
pub fn init_image(metadata: u64) -> PasCall {
    // Two arguments, the second a buffer the secure world may write.
    call(INIT_IMAGE, 2 | 2 << 6, [PAS_ADSP, metadata, 0])
}

pub fn mem_setup(base: u64, size: u64) -> PasCall {
    call(MEM_SETUP, 3, [PAS_ADSP, base, size])
}

pub fn auth_and_reset() -> PasCall {
    call(AUTH_AND_RESET, 1, [PAS_ADSP, 0, 0])
}

pub fn shutdown() -> PasCall {
    call(SHUTDOWN, 1, [PAS_ADSP, 0, 0])
}
