//! Minimal bounded Flattened Device Tree (FDT / DTB) parser.
//!
//! No allocation: all results are copied into fixed-size arrays inside
//! [`FdtInfo`]. All reads are bounds-checked against `totalsize` before the
//! pointer is dereferenced. Supports both 32-bit and 64-bit address/size cells
//! (1 or 2 cells each) and handles the subset needed by the kernel: memory,
//! memreserve, `/reserved-memory`, CPUs and `enable-method`, `/psci`, GICv3,
//! architected timer, PL011 UART / `stdout-path` and `simple-framebuffer`.

use core::fmt;
use platform_api::{FramebufferInfo, PixelFormat};

pub const MAX_MEMORY_REGIONS: usize = 8;
pub const MAX_RESERVED_REGIONS: usize = 48;
pub const MAX_CPUS: usize = 8;
pub const MAX_STRING: usize = 128;
/// `/chosen/bootargs` capacity: ABL appends ~1.5 KiB of its own arguments.
pub const MAX_BOOTARGS: usize = 2048;
// 4 MiB: QEMU expands a supplied -dtb to ~1.7 MiB, and ABL may pad/overlay
// the appended DTB; the alioth vendor DTB itself is ~842 KiB.
const MAX_DTB_SIZE: usize = 4 << 20;
const MAX_DEPTH: usize = 10;

const FDT_MAGIC: u32 = 0xd00d_feed;
const FDT_BEGIN_NODE: u32 = 1;
const FDT_END_NODE: u32 = 2;
const FDT_PROP: u32 = 3;
const FDT_NOP: u32 = 4;
const FDT_END: u32 = 9;

/// Physical memory range discovered from the device tree.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryRegion {
    pub base: u64,
    pub size: u64,
}

/// PSCI conduit advertised by `/psci/method`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PsciMethod {
    Hvc,
    Smc,
}

/// GICv3 distributor and redistributor frame addresses.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GicInfo {
    pub dist_base: u64,
    pub dist_size: u64,
    pub redist_base: u64,
    pub redist_size: u64,
}

/// QEMU fw_cfg MMIO window from a `qemu,fw-cfg-mmio` node.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FwCfgInfo {
    pub base: u64,
    pub size: u64,
}

/// UART MMIO range from an `arm,pl011` node.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UartInfo {
    pub base: u64,
    pub size: u64,
}

/// A `simple-framebuffer` node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FramebufferRegion {
    pub base: u64,
    pub size: u64,
    pub info: FramebufferInfo,
}

/// Small NUL-free UTF-8 string copied out of the device tree.
#[derive(Clone, Copy)]
pub struct FixedStr<const N: usize = MAX_STRING> {
    bytes: [u8; N],
    len: usize,
}

impl<const N: usize> FixedStr<N> {
    pub const fn empty() -> Self {
        Self {
            bytes: [0; N],
            len: 0,
        }
    }

    fn set(&mut self, src: &[u8]) {
        let n = src.len().min(N - 1);
        self.bytes[..n].copy_from_slice(&src[..n]);
        self.len = n;
    }

    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..self.len]).unwrap_or("<invalid-utf8>")
    }
}

impl<const N: usize> fmt::Debug for FixedStr<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_str(), f)
    }
}

/// Parsed device tree data needed during boot and by `KernelPlatform`.
#[derive(Clone, Debug)]
pub struct FdtInfo {
    pub dtb_base: u64,
    pub dtb_size: u32,
    pub memory: [MemoryRegion; MAX_MEMORY_REGIONS],
    pub memory_count: usize,
    pub memreserve: [MemoryRegion; MAX_RESERVED_REGIONS],
    pub memreserve_count: usize,
    pub reserved: [MemoryRegion; MAX_RESERVED_REGIONS],
    pub reserved_count: usize,
    pub cpu_mpidr: [u64; MAX_CPUS],
    pub cpu_count: usize,
    pub psci_enable: bool,
    pub psci_method: PsciMethod,
    pub psci_cpu_on: u32,
    pub psci_cpu_off: u32,
    pub psci_migrate: u32,
    pub psci_system_off: u32,
    pub gic: Option<GicInfo>,
    pub timer_intid: u32,
    pub uart: Option<UartInfo>,
    pub stdout_path: Option<FixedStr>,
    pub bootargs: Option<FixedStr<MAX_BOOTARGS>>,
    pub serial_alias: Option<FixedStr>,
    pub fw_cfg: Option<FwCfgInfo>,
    pub framebuffer: Option<FramebufferRegion>,
    pub model: Option<FixedStr>,
    pub compatible: Option<FixedStr>,
}

impl FdtInfo {
    fn new(dtb_base: usize, dtb_size: u32) -> Self {
        Self {
            dtb_base: dtb_base as u64,
            dtb_size,
            memory: [MemoryRegion::default(); MAX_MEMORY_REGIONS],
            memory_count: 0,
            memreserve: [MemoryRegion::default(); MAX_RESERVED_REGIONS],
            memreserve_count: 0,
            reserved: [MemoryRegion::default(); MAX_RESERVED_REGIONS],
            reserved_count: 0,
            cpu_mpidr: [0; MAX_CPUS],
            cpu_count: 0,
            psci_enable: false,
            psci_method: PsciMethod::Hvc,
            psci_cpu_on: 0xc400_0003,
            psci_cpu_off: 0x8400_0002,
            psci_migrate: 0xc400_0005,
            psci_system_off: 0x8400_0008,
            gic: None,
            timer_intid: 27,
            uart: None,
            stdout_path: None,
            bootargs: None,
            serial_alias: None,
            fw_cfg: None,
            framebuffer: None,
            model: None,
            compatible: None,
        }
    }

    pub fn ram_total_bytes(&self) -> u64 {
        self.memory[..self.memory_count]
            .iter()
            .fold(0u64, |acc, r| acc.saturating_add(r.size))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FdtError {
    Null,
    BadMagic,
    TooSmall,
    TooLarge,
    BadHeader,
    Truncated,
    Malformed,
    UnsupportedCells,
    TooDeep,
    TooManyRegions,
}

impl fmt::Display for FdtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::Null => "null DTB pointer",
            Self::BadMagic => "bad FDT magic",
            Self::TooSmall => "DTB too small",
            Self::TooLarge => "DTB exceeds 1 MiB bound",
            Self::BadHeader => "unsupported FDT header",
            Self::Truncated => "DTB block truncated",
            Self::Malformed => "malformed DTB structure",
            Self::UnsupportedCells => "unsupported #address/#size cells",
            Self::TooDeep => "DTB nesting too deep",
            Self::TooManyRegions => "too many memory/reserved regions",
        };
        f.write_str(s)
    }
}

fn read_be32_raw(addr: usize, off: usize) -> u32 {
    // SAFETY: the boot protocol guarantees `addr` points at a DTB; the header
    // fields read before `totalsize` is known are at fixed offsets within the
    // 0x48-byte header. Unaligned reads are avoided by using byte reads.
    unsafe {
        let p = (addr as *const u8).add(off);
        u32::from_be_bytes([*p, *p.add(1), *p.add(2), *p.add(3)])
    }
}

fn be32(bytes: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn be64(bytes: &[u8], off: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&bytes[off..off + 8]);
    u64::from_be_bytes(b)
}

fn align4(value: usize) -> usize {
    (value + 3) & !3
}

fn first_cstr(bytes: &[u8]) -> &[u8] {
    match bytes.iter().position(|&b| b == 0) {
        Some(pos) => &bytes[..pos],
        None => bytes,
    }
}

fn before_at(name: &[u8]) -> &[u8] {
    match name.iter().position(|&b| b == b'@') {
        Some(pos) => &name[..pos],
        None => name,
    }
}

/// Bounds-checked view of DTB memory. The DTB memory stays reserved (never
/// handed to the heap or remapped) for the lifetime of the kernel.
fn dtb_slice(base: usize, total: usize, off: usize, len: usize) -> Result<&'static [u8], FdtError> {
    let end = off.checked_add(len).ok_or(FdtError::Truncated)?;
    if end > total {
        return Err(FdtError::Truncated);
    }
    // SAFETY: `base` is the bootloader-provided DTB pointer; `off..end` was
    // validated to lie inside the `totalsize` bytes of the DTB blob and the
    // kernel never reuses that memory.
    Ok(unsafe { core::slice::from_raw_parts((base as *const u8).add(off), len) })
}

#[derive(Clone, Copy, Default)]
struct Prop {
    off: usize,
    len: usize,
}

#[derive(Clone, Copy, Default)]
struct Temp {
    compatible: Option<Prop>,
    device_type: Option<Prop>,
    reg: Option<Prop>,
    interrupts: Option<Prop>,
    format: Option<Prop>,
    method: Option<Prop>,
    enable_method: Option<Prop>,
    width: Option<u32>,
    height: Option<u32>,
    stride: Option<u32>,
    cpu_on: Option<u32>,
    cpu_off: Option<u32>,
    migrate: Option<u32>,
    system_off: Option<u32>,
}

struct Parser {
    base: usize,
    total: usize,
    strings_off: usize,
    strings_size: usize,
    // Per-depth #address-cells/#size-cells inherited by children: a node at
    // depth d uses `addr_cells[d - 1]`/`size_cells[d - 1]` for its own reg.
    addr_cells: [u32; MAX_DEPTH + 2],
    size_cells: [u32; MAX_DEPTH + 2],
    names_off: [usize; MAX_DEPTH + 1],
    names_len: [usize; MAX_DEPTH + 1],
    temps: [Temp; MAX_DEPTH + 1],
    info: FdtInfo,
}

impl Parser {
    fn bytes(&self, off: usize, len: usize) -> Result<&'static [u8], FdtError> {
        dtb_slice(self.base, self.total, off, len)
    }

    fn prop_bytes(&self, prop: Prop) -> Result<&'static [u8], FdtError> {
        self.bytes(prop.off, prop.len)
    }

    fn prop_u32(&self, prop: Prop) -> Result<u32, FdtError> {
        let bytes = self.prop_bytes(prop)?;
        if bytes.len() < 4 {
            return Err(FdtError::Malformed);
        }
        Ok(be32(bytes, 0))
    }

    fn base_name_at(&self, depth: usize) -> Result<&'static [u8], FdtError> {
        let bytes = self.bytes(self.names_off[depth], self.names_len[depth])?;
        Ok(before_at(bytes))
    }

    fn compatible_has(&self, prop: Option<Prop>, needle: &str) -> bool {
        let Some(prop) = prop else { return false };
        let Ok(bytes) = self.prop_bytes(prop) else {
            return false;
        };
        bytes
            .split(|&b| b == 0)
            .any(|part| part == needle.as_bytes())
    }

    fn compatible_starts_with(&self, prop: Option<Prop>, prefix: &str) -> bool {
        let Some(prop) = prop else { return false };
        let Ok(bytes) = self.prop_bytes(prop) else {
            return false;
        };
        bytes
            .split(|&b| b == 0)
            .any(|part| part.starts_with(prefix.as_bytes()))
    }

    fn single_string_equals(&self, prop: Option<Prop>, needle: &str) -> bool {
        let Some(prop) = prop else { return false };
        let Ok(bytes) = self.prop_bytes(prop) else {
            return false;
        };
        first_cstr(bytes) == needle.as_bytes()
    }

    fn device_type_is(&self, prop: Option<Prop>, needle: &str) -> bool {
        self.single_string_equals(prop, needle)
    }

    fn handle_prop(&mut self, depth: usize, name: &[u8], prop: Prop) -> Result<(), FdtError> {
        if name == b"#address-cells" || name == b"#size-cells" {
            let value = self.prop_u32(prop)?.clamp(1, 2);
            if name == b"#address-cells" {
                self.addr_cells[depth] = value;
            } else {
                self.size_cells[depth] = value;
            }
            return Ok(());
        }

        // Root model/compatible strings and /chosen stdout-path are copied
        // immediately; everything else is collected in the per-node Temp.
        if depth == 1 && (name == b"model" || name == b"compatible") {
            let bytes = self.prop_bytes(prop)?;
            let mut s = FixedStr::empty();
            s.set(first_cstr(bytes));
            if name == b"model" {
                self.info.model = Some(s);
            } else {
                self.info.compatible = Some(s);
            }
            if name == b"compatible" {
                self.temps[1].compatible = Some(prop);
            }
            return Ok(());
        }
        if name == b"stdout-path" || name == b"linux,stdout-path" {
            let bytes = self.prop_bytes(prop)?;
            let mut s = FixedStr::empty();
            s.set(first_cstr(bytes));
            self.info.stdout_path = Some(s);
            return Ok(());
        }
        if depth == 2 {
            let top = self.base_name_at(2)?;
            if top == b"chosen" && name == b"bootargs" {
                let bytes = self.prop_bytes(prop)?;
                let mut s = FixedStr::<MAX_BOOTARGS>::empty();
                s.set(first_cstr(bytes));
                self.info.bootargs = Some(s);
                return Ok(());
            }
            if top == b"aliases" && name == b"serial0" {
                let bytes = self.prop_bytes(prop)?;
                let mut s = FixedStr::empty();
                s.set(first_cstr(bytes));
                self.info.serial_alias = Some(s);
                return Ok(());
            }
        }
        if depth > MAX_DEPTH {
            return Ok(());
        }
        let numeric = matches!(
            name,
            b"width" | b"height" | b"stride" | b"cpu_on" | b"cpu_off" | b"migrate" | b"system_off"
        );
        let value = if numeric {
            Some(self.prop_u32(prop)?)
        } else {
            None
        };
        let temp = &mut self.temps[depth];
        match name {
            b"compatible" => temp.compatible = Some(prop),
            b"device_type" => temp.device_type = Some(prop),
            b"reg" => temp.reg = Some(prop),
            b"interrupts" => temp.interrupts = Some(prop),
            b"format" => temp.format = Some(prop),
            b"method" => temp.method = Some(prop),
            b"enable-method" => temp.enable_method = Some(prop),
            b"width" => temp.width = value,
            b"height" => temp.height = value,
            b"stride" => temp.stride = value,
            b"cpu_on" => temp.cpu_on = value,
            b"cpu_off" => temp.cpu_off = value,
            b"migrate" => temp.migrate = value,
            b"system_off" => temp.system_off = value,
            _ => {}
        }
        Ok(())
    }

    fn finish_node(&mut self, depth: usize, temp: Temp) -> Result<(), FdtError> {
        if depth == 1 {
            return Ok(());
        }
        if self.compatible_has(temp.compatible, "simple-framebuffer") {
            self.commit_framebuffer(temp, depth)?;
        }
        let base = self.base_name_at(depth)?;
        // Device nodes may live directly under the root (QEMU virt) or under
        // a simple-bus such as `/soc` (alioth: GICv3/timer at depth 3).
        if self.compatible_has(temp.compatible, "arm,gic-v3") {
            if let Some(reg) = temp.reg {
                self.commit_gic(reg, depth)?;
            }
        }
        if self.compatible_has(temp.compatible, "arm,armv8-timer")
            || self.compatible_has(temp.compatible, "arm,armv7-timer")
        {
            if let Some(interrupts) = temp.interrupts {
                self.commit_timer(interrupts)?;
            }
        }
        if self.compatible_has(temp.compatible, "arm,pl011") {
            if let Some(reg) = temp.reg {
                self.commit_uart(reg, depth)?;
            }
        }
        if self.compatible_has(temp.compatible, "qemu,fw-cfg-mmio") {
            if let Some(reg) = temp.reg {
                self.commit_fw_cfg(reg, depth)?;
            }
        }
        if depth == 2 {
            let is_memory = base == b"memory"
                || self.device_type_is(temp.device_type, "memory")
                || self.compatible_has(temp.compatible, "memory");
            if is_memory {
                if let Some(reg) = temp.reg {
                    self.commit_memory(reg, depth)?;
                }
            }
            if base == b"cpus" && self.single_string_equals(temp.enable_method, "psci") {
                self.info.psci_enable = true;
            }
            if base == b"psci" || self.compatible_starts_with(temp.compatible, "arm,psci") {
                self.commit_psci(temp);
            }
            return Ok(());
        }
        if depth == 3 {
            let parent = self.base_name_at(2)?;
            if parent == b"cpus" && base == b"cpu" {
                if let Some(reg) = temp.reg {
                    let bytes = self.prop_bytes(reg)?;
                    let addr_cells = self.addr_cells[depth - 1];
                    if let Some(mpidr) = read_cells(bytes, 0, addr_cells)? {
                        if self.info.cpu_count >= MAX_CPUS {
                            return Err(FdtError::TooManyRegions);
                        }
                        self.info.cpu_mpidr[self.info.cpu_count] = mpidr;
                        self.info.cpu_count += 1;
                    }
                }
                if self.single_string_equals(temp.enable_method, "psci") {
                    self.info.psci_enable = true;
                }
            } else if parent == b"reserved-memory" {
                if let Some(reg) = temp.reg {
                    self.commit_reserved(reg, depth)?;
                }
            }
        }
        Ok(())
    }

    fn commit_memory(&mut self, reg: Prop, depth: usize) -> Result<(), FdtError> {
        let bytes = self.prop_bytes(reg)?;
        let mut regs = [(0u64, 0u64); 8];
        let n = read_regs(
            bytes,
            self.addr_cells[depth - 1],
            self.size_cells[depth - 1],
            &mut regs,
        )?;
        for &(base, size) in &regs[..n] {
            if size == 0 {
                continue;
            }
            if self.info.memory_count >= MAX_MEMORY_REGIONS {
                return Err(FdtError::TooManyRegions);
            }
            self.info.memory[self.info.memory_count] = MemoryRegion { base, size };
            self.info.memory_count += 1;
        }
        Ok(())
    }

    fn commit_reserved(&mut self, reg: Prop, depth: usize) -> Result<(), FdtError> {
        let bytes = self.prop_bytes(reg)?;
        let mut regs = [(0u64, 0u64); 8];
        let n = read_regs(
            bytes,
            self.addr_cells[depth - 1],
            self.size_cells[depth - 1],
            &mut regs,
        )?;
        for &(base, size) in &regs[..n] {
            if size == 0 {
                continue;
            }
            if self.info.reserved_count >= MAX_RESERVED_REGIONS {
                return Err(FdtError::TooManyRegions);
            }
            self.info.reserved[self.info.reserved_count] = MemoryRegion { base, size };
            self.info.reserved_count += 1;
        }
        Ok(())
    }

    fn commit_gic(&mut self, reg: Prop, depth: usize) -> Result<(), FdtError> {
        let bytes = self.prop_bytes(reg)?;
        let mut regs = [(0u64, 0u64); 8];
        let n = read_regs(
            bytes,
            self.addr_cells[depth - 1],
            self.size_cells[depth - 1],
            &mut regs,
        )?;
        if n >= 2 {
            self.info.gic = Some(GicInfo {
                dist_base: regs[0].0,
                dist_size: regs[0].1,
                redist_base: regs[1].0,
                redist_size: regs[1].1,
            });
        }
        Ok(())
    }

    fn commit_uart(&mut self, reg: Prop, depth: usize) -> Result<(), FdtError> {
        let bytes = self.prop_bytes(reg)?;
        let mut regs = [(0u64, 0u64); 8];
        let n = read_regs(
            bytes,
            self.addr_cells[depth - 1],
            self.size_cells[depth - 1],
            &mut regs,
        )?;
        if n >= 1 {
            self.info.uart = Some(UartInfo {
                base: regs[0].0,
                size: regs[0].1,
            });
        }
        Ok(())
    }

    fn commit_fw_cfg(&mut self, reg: Prop, depth: usize) -> Result<(), FdtError> {
        let bytes = self.prop_bytes(reg)?;
        let mut regs = [(0u64, 0u64); 8];
        let n = read_regs(
            bytes,
            self.addr_cells[depth - 1],
            self.size_cells[depth - 1],
            &mut regs,
        )?;
        if n >= 1 {
            self.info.fw_cfg = Some(FwCfgInfo {
                base: regs[0].0,
                size: regs[0].1,
            });
        }
        Ok(())
    }

    fn commit_timer(&mut self, interrupts: Prop) -> Result<(), FdtError> {
        let bytes = self.prop_bytes(interrupts)?;
        if bytes.len() < 12 || bytes.len() % 12 != 0 {
            return Err(FdtError::Malformed);
        }
        let groups = bytes.len() / 12;
        // Binding order: secure-phys, non-secure-phys, virtual, hypervisor.
        // Prefer the virtual timer PPI (index 2) and fall back to NS-phys.
        let group = if groups >= 3 { 2 } else { groups - 1 };
        let ty = be32(bytes, group * 12);
        let number = be32(bytes, group * 12 + 4) & 0xf;
        let intid = if ty == 1 { 16 + number } else { number };
        self.info.timer_intid = intid;
        Ok(())
    }

    fn commit_psci(&mut self, temp: Temp) {
        if let Some(method) = temp.method {
            if let Ok(bytes) = self.prop_bytes(method) {
                if first_cstr(bytes) == b"smc" {
                    self.info.psci_method = PsciMethod::Smc;
                } else {
                    self.info.psci_method = PsciMethod::Hvc;
                }
            }
        }
        if let Some(v) = temp.cpu_on {
            self.info.psci_cpu_on = v;
        }
        if let Some(v) = temp.cpu_off {
            self.info.psci_cpu_off = v;
        }
        if let Some(v) = temp.migrate {
            self.info.psci_migrate = v;
        }
        if let Some(v) = temp.system_off {
            self.info.psci_system_off = v;
        }
        self.info.psci_enable = true;
    }

    fn commit_framebuffer(&mut self, temp: Temp, depth: usize) -> Result<(), FdtError> {
        let (Some(width), Some(height), Some(stride)) = (temp.width, temp.height, temp.stride)
        else {
            return Ok(());
        };
        let Some(reg) = temp.reg else { return Ok(()) };
        let bytes = self.prop_bytes(reg)?;
        let mut regs = [(0u64, 0u64); 8];
        let n = read_regs(
            bytes,
            self.addr_cells[depth - 1],
            self.size_cells[depth - 1],
            &mut regs,
        )?;
        if n == 0 || regs[0].1 == 0 {
            return Ok(());
        }
        let format = if let Some(fmt) = temp.format {
            let bytes = self.prop_bytes(fmt)?;
            match first_cstr(bytes) {
                b"x8b8g8r8" => PixelFormat::Xbgr8888,
                b"r5g6b5" => PixelFormat::Rgb565,
                b"x2r10g10b10" => PixelFormat::Xrgb2101010,
                b"a8r8g8b8" | b"x8r8g8b8" => PixelFormat::Xrgb8888,
                _ => PixelFormat::Xrgb8888,
            }
        } else {
            PixelFormat::Xrgb8888
        };
        self.info.framebuffer = Some(FramebufferRegion {
            base: regs[0].0,
            size: regs[0].1,
            info: FramebufferInfo {
                width,
                height,
                stride_bytes: stride,
                format,
            },
        });
        Ok(())
    }

    fn parse_structure(&mut self, off_struct: usize, size_struct: usize) -> Result<(), FdtError> {
        let end = off_struct
            .checked_add(size_struct)
            .ok_or(FdtError::Truncated)?;
        if end > self.total || !off_struct.is_multiple_of(4) {
            return Err(FdtError::Malformed);
        }
        let mut off = off_struct;
        let mut depth = 0usize;
        while off + 4 <= end {
            let token = be32(self.bytes(off, 4)?, 0);
            off += 4;
            match token {
                FDT_BEGIN_NODE => {
                    let name_off = off;
                    let mut nul = None;
                    while off < end {
                        if *self.bytes(off, 1)?.first().unwrap_or(&1) == 0 {
                            nul = Some(off);
                            break;
                        }
                        off += 1;
                    }
                    let nul = nul.ok_or(FdtError::Malformed)?;
                    let name_len = nul - name_off;
                    off = align4(nul + 1);
                    if off > end {
                        return Err(FdtError::Truncated);
                    }
                    depth += 1;
                    if depth > MAX_DEPTH {
                        return Err(FdtError::TooDeep);
                    }
                    self.names_off[depth] = name_off;
                    self.names_len[depth] = name_len;
                    self.temps[depth] = Temp::default();
                    self.addr_cells[depth] = self.addr_cells[depth - 1];
                    self.size_cells[depth] = self.size_cells[depth - 1];
                }
                FDT_END_NODE => {
                    if depth == 0 {
                        return Err(FdtError::Malformed);
                    }
                    let temp = self.temps[depth];
                    self.finish_node(depth, temp)?;
                    depth -= 1;
                }
                FDT_PROP => {
                    if off + 8 > end {
                        return Err(FdtError::Truncated);
                    }
                    let hdr = self.bytes(off, 8)?;
                    let len = be32(hdr, 0) as usize;
                    let nameoff = be32(hdr, 4) as usize;
                    off += 8;
                    let value_end = off.checked_add(len).ok_or(FdtError::Truncated)?;
                    if value_end > end {
                        return Err(FdtError::Truncated);
                    }
                    let next = align4(value_end);
                    if next > end {
                        return Err(FdtError::Truncated);
                    }
                    if nameoff >= self.strings_size {
                        return Err(FdtError::Malformed);
                    }
                    let name_off = self.strings_off + nameoff;
                    let avail = self.strings_size - nameoff;
                    let bytes = self.bytes(name_off, avail)?;
                    let nul = bytes
                        .iter()
                        .position(|&b| b == 0)
                        .ok_or(FdtError::Malformed)?;
                    let name = &bytes[..nul];
                    let prop = Prop { off, len };
                    if depth >= 1 {
                        self.handle_prop(depth, name, prop)?;
                    }
                    off = next;
                }
                FDT_NOP => {}
                FDT_END => break,
                _ => return Err(FdtError::Malformed),
            }
        }
        if depth != 0 {
            return Err(FdtError::Malformed);
        }
        Ok(())
    }
}

fn read_cells(bytes: &[u8], off: usize, cells: u32) -> Result<Option<u64>, FdtError> {
    match cells {
        0 => Ok(None),
        1 => {
            if off + 4 > bytes.len() {
                return Err(FdtError::Truncated);
            }
            Ok(Some(u64::from(be32(bytes, off))))
        }
        2 => {
            if off + 8 > bytes.len() {
                return Err(FdtError::Truncated);
            }
            Ok(Some(be64(bytes, off)))
        }
        _ => Err(FdtError::UnsupportedCells),
    }
}

fn read_regs(
    bytes: &[u8],
    addr_cells: u32,
    size_cells: u32,
    out: &mut [(u64, u64)],
) -> Result<usize, FdtError> {
    if addr_cells == 0 || size_cells == 0 || addr_cells > 2 || size_cells > 2 {
        return Err(FdtError::UnsupportedCells);
    }
    let stride = ((addr_cells + size_cells) as usize) * 4;
    if bytes.is_empty() {
        return Ok(0);
    }
    if !bytes.len().is_multiple_of(stride) {
        return Err(FdtError::Malformed);
    }
    let count = bytes.len() / stride;
    if count > out.len() {
        return Err(FdtError::TooManyRegions);
    }
    for (i, slot) in out.iter_mut().take(count).enumerate() {
        let chunk = &bytes[i * stride..];
        let addr = read_cells(chunk, 0, addr_cells)?.unwrap_or(0);
        let size = read_cells(chunk, addr_cells as usize * 4, size_cells)?.unwrap_or(0);
        *slot = (addr, size);
    }
    Ok(count)
}

fn parse_memreserve(
    info: &mut FdtInfo,
    base: usize,
    total: usize,
    off: usize,
) -> Result<(), FdtError> {
    if off.checked_add(16).is_none_or(|e| e > total) {
        return Err(FdtError::Truncated);
    }
    let mut cursor = off;
    loop {
        if cursor.checked_add(16).is_none_or(|e| e > total) {
            return Err(FdtError::Truncated);
        }
        let bytes = dtb_slice(base, total, cursor, 16)?;
        let addr = be64(bytes, 0);
        let size = be64(bytes, 8);
        if addr == 0 && size == 0 {
            break;
        }
        if size != 0 {
            if info.memreserve_count >= MAX_RESERVED_REGIONS {
                return Err(FdtError::TooManyRegions);
            }
            info.memreserve[info.memreserve_count] = MemoryRegion { base: addr, size };
            info.memreserve_count += 1;
        }
        cursor += 16;
    }
    Ok(())
}

/// Parses a DTB at physical address `dtb`.
///
/// # Safety
///
/// The caller must guarantee that `dtb..dtb + totalsize` (where the header
/// at `dtb` supplies `totalsize`, at least the 0x48-byte header and at most
/// `MAX_DTB_SIZE` bytes) is readable, identity-mapped memory containing a
/// valid FDT blob for the whole duration of the parse. The parser reads the
/// 0x48-byte header before `totalsize` is known, so at least those header
/// bytes must be backed even if the header is malformed. The bootloader
/// protocol supplies `dtb` in `x0`; callers resolving a pointer from
/// untrusted input must validate it against a known RAM/DTB region first.
pub unsafe fn parse(dtb: usize) -> Result<FdtInfo, FdtError> {
    if dtb == 0 {
        return Err(FdtError::Null);
    }
    if read_be32_raw(dtb, 0) != FDT_MAGIC {
        return Err(FdtError::BadMagic);
    }
    let total = read_be32_raw(dtb, 4) as usize;
    if total < 0x48 {
        return Err(FdtError::TooSmall);
    }
    if total > MAX_DTB_SIZE {
        return Err(FdtError::TooLarge);
    }
    let off_struct = read_be32_raw(dtb, 8) as usize;
    let off_strings = read_be32_raw(dtb, 12) as usize;
    let off_rsvmap = read_be32_raw(dtb, 16) as usize;
    let version = read_be32_raw(dtb, 20);
    if version < 16 {
        return Err(FdtError::BadHeader);
    }
    let size_strings = read_be32_raw(dtb, 32) as usize;
    let size_struct = read_be32_raw(dtb, 36) as usize;
    if off_struct
        .checked_add(size_struct)
        .is_none_or(|e| e > total)
        || off_strings
            .checked_add(size_strings)
            .is_none_or(|e| e > total)
    {
        return Err(FdtError::Malformed);
    }
    if off_strings < 0x28 || off_struct < 0x28 {
        return Err(FdtError::Malformed);
    }

    let mut info = FdtInfo::new(dtb, total as u32);
    parse_memreserve(&mut info, dtb, total, off_rsvmap)?;

    let mut parser = Parser {
        base: dtb,
        total,
        strings_off: off_strings,
        strings_size: size_strings,
        addr_cells: [2; MAX_DEPTH + 2],
        size_cells: [2; MAX_DEPTH + 2],
        names_off: [0; MAX_DEPTH + 1],
        names_len: [0; MAX_DEPTH + 1],
        temps: [Temp::default(); MAX_DEPTH + 1],
        info,
    };
    parser.parse_structure(off_struct, size_struct)?;
    info = parser.info;
    if info.cpu_count == 0 {
        // Single-core DTBs may omit cpu nodes in malformed trees; core 0 is
        // always present on the boot path.
        info.cpu_mpidr[0] = 0;
        info.cpu_count = 1;
    }
    Ok(info)
}
