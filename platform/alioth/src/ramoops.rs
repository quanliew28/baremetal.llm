//! Ramoops / pstore console log in the Linux `persistent_ram` console format
//! at the reserved `0xB000_0000` region on alioth (4 MiB total; Android module
//! parameters: console_size=2 MiB, pmsg_size=2 MiB, ecc=0, record_size=0).
//!
//! Console zone layout (offset 0 of `0xB000_0000`, size 2 MiB; little-endian):
//!
//! ```text
//! offset  size  field
//! 0x00    4     sig = 0x43474244 ("DBGC", PERSISTENT_RAM_SIG ^ 0)
//! 0x04    4     start = 0 (first valid byte in the data area)
//! 0x08    4     size = number of valid log bytes (0..=capacity)
//! 0x0c    ...   UTF-8 console log bytes
//! ```
//!
//! `capacity = 2 MiB - 12`. This matches `struct persistent_ram_buffer` and
//! `sig = PERSISTENT_RAM_SIG ^ 0` used by Linux `fs/pstore/ram.c` for the
//! console zone (`ramoops_init_prz("console", ..., console_size, 0)`), so the
//! next Android boot's pstore driver can expose the old console log via
//! `/sys/fs/pstore/` (`su -c 'cat /sys/fs/pstore/*'`).
//!
//! Persistence across a forced reboot is speculative on alioth: the hardware
//! audit notes XBL DDR training can clear this region on non-Android reset
//! paths, so this remains a secondary debug channel.

use core::fmt;
use core::ptr;
use core::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

/// Reserved ramoops/pstore RAM region reported by Android on this unit.
pub const RAMOOPS_BASE: u64 = 0xB000_0000;
pub const RAMOOPS_SIZE: usize = 4 * 1024 * 1024;
/// Android's `ramoops.console_size` (first zone inside the 4 MiB region).
pub const RAMOOPS_CONSOLE_SIZE: usize = 2 * 1024 * 1024;
/// `PERSISTENT_RAM_SIG` from Linux `fs/pstore/ram_core.c`.
pub const MAGIC: u32 = 0x4347_4244;
pub const HEADER_SIZE: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub sig: u32,
    pub start: u32,
    pub size: u32,
}

/// What starts a line of the flight record.
const RECORD: &[u8] = b"BMLLM: REC ";
/// Bytes of the last start's record that are kept.
const KEPT: usize = 2048;
static LAST: [AtomicU8; KEPT] = [const { AtomicU8::new(0) }; KEPT];
static LAST_LEN: AtomicUsize = AtomicUsize::new(0);

/// The newest lines of the flight record that the last start left in the
/// console zone, if any: they are there only if the memory kept them over the
/// reset and nothing else (Android) ran in between.
pub fn last_boot(mut line: impl FnMut(&str)) {
    let len = LAST_LEN.load(Ordering::Acquire);
    let mut text = [0u8; KEPT];
    for (to, from) in text.iter_mut().zip(&LAST) {
        *to = from.load(Ordering::Relaxed);
    }
    for part in text[..len].split(|&b| b == b'\n') {
        if let Ok(part) = core::str::from_utf8(part) {
            if !part.is_empty() {
                line(part);
            }
        }
    }
}

/// Encodes the 12-byte Linux `persistent_ram_buffer` header (pure function).
pub fn encode_header(capacity: u32, size: u32) -> [u8; HEADER_SIZE] {
    let mut out = [0u8; HEADER_SIZE];
    out[0..4].copy_from_slice(&MAGIC.to_le_bytes());
    out[4..8].copy_from_slice(&0u32.to_le_bytes());
    out[8..12].copy_from_slice(&size.min(capacity).to_le_bytes());
    out
}

/// Decodes and validates a header buffer.
pub fn decode_header(bytes: &[u8]) -> Option<Header> {
    if bytes.len() < HEADER_SIZE {
        return None;
    }
    let u32_at = |off: usize| -> u32 {
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    let header = Header {
        sig: u32_at(0),
        start: u32_at(4),
        size: u32_at(8),
    };
    if header.sig != MAGIC || header.start != 0 {
        return None;
    }
    Some(header)
}

fn flush_range(start: usize, len: usize) {
    if len == 0 {
        return;
    }
    #[cfg(all(target_arch = "aarch64", target_os = "none"))]
    {
        // SAFETY: cache maintenance by VA to PoC is safe for any mapped normal
        // RAM range owned by this log; 64-byte lines over-maintain harmlessly
        // if the CPU uses smaller lines.
        unsafe {
            let mut addr = start & !63;
            let end = start.saturating_add(len);
            while addr < end {
                core::arch::asm!("dc cvac, {}", in(reg) addr, options(nostack));
                addr += 64;
            }
            core::arch::asm!("dsb ish", options(nostack));
            core::arch::asm!("isb", options(nostack));
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_os = "none")))]
    {
        let _ = (start, len);
    }
}

/// Writer for the ramoops console log zone (2 MiB Linux persistent_ram region).
pub struct RamoopsLog {
    base: usize,
    capacity: u32,
    length: u32,
    writable: bool,
    cache_maintenance: bool,
}

impl fmt::Debug for RamoopsLog {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RamoopsLog")
            .field("base", &format_args!("{:#x}", self.base))
            .field("capacity", &self.capacity)
            .field("length", &self.length)
            .field("cache_maintenance", &self.cache_maintenance)
            .finish()
    }
}

impl RamoopsLog {
    /// Wraps the ramoops console zone at `base` with a maximum of
    /// `zone_size` bytes (clamped to `RAMOOPS_CONSOLE_SIZE`).
    ///
    /// # Safety
    ///
    /// `base..base + zone_size` must be a reserved, identity-mapped normal
    /// memory region owned by this log for the lifetime of the value.
    pub unsafe fn new(base: usize, zone_size: usize) -> Option<Self> {
        let zone_size = zone_size.min(RAMOOPS_CONSOLE_SIZE);
        if zone_size <= HEADER_SIZE {
            return None;
        }
        let capacity = u32::try_from(zone_size - HEADER_SIZE).ok()?;
        Some(Self {
            base,
            capacity,
            length: 0,
            writable: false,
            cache_maintenance: true,
        })
    }

    /// Wraps the ramoops console zone for use with the MMU off (stage 1):
    /// data accesses are Device-nGnRnE/non-cacheable, so the `dc cvac` flush
    /// is skipped (cache maintenance by VA with the MMU off is not used).
    ///
    /// # Safety
    ///
    /// Same contract as [`RamoopsLog::new`]; additionally the caller must
    /// guarantee the MMU is off or the region is mapped non-cacheable, and
    /// that writes are completed with a barrier by the caller.
    pub unsafe fn new_direct(base: usize, zone_size: usize) -> Option<Self> {
        let zone_size = zone_size.min(RAMOOPS_CONSOLE_SIZE);
        if zone_size <= HEADER_SIZE {
            return None;
        }
        let capacity = u32::try_from(zone_size - HEADER_SIZE).ok()?;
        Some(Self {
            base,
            capacity,
            length: 0,
            writable: false,
            cache_maintenance: false,
        })
    }

    pub fn base(&self) -> usize {
        self.base
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    pub fn length(&self) -> u32 {
        self.length
    }

    fn read_header(&self) -> Option<Header> {
        let mut bytes = [0u8; HEADER_SIZE];
        for (i, byte) in bytes.iter_mut().enumerate() {
            // SAFETY: constructor contract guarantees the header lies inside
            // the reserved, identity-mapped console zone.
            *byte = unsafe { ptr::read_volatile((self.base + i) as *const u8) };
        }
        let u32_at = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let header = Header {
            sig: u32_at(0),
            start: u32_at(4),
            size: u32_at(8),
        };
        // Validate the signature but keep `start`/`size` visible so open()
        // can preserve a wrapped record read-only instead of overwriting it.
        (header.sig == MAGIC).then_some(header)
    }

    /// Opens the console zone without clearing Android's records.
    ///
    /// If a valid `persistent_ram` header (`start == 0`) already exists, its
    /// current `size` is adopted and the old bytes are preserved; subsequent
    /// `write_str` calls append after them and update only the header/size.
    /// A valid wrapped record (`start != 0`) is preserved read-only and no
    /// writes happen. Only when no valid header exists (no Android record) is
    /// a fresh zero-length header installed. Returns true when an existing
    /// record was preserved (valid header), false when a new header was made.
    pub fn open(&mut self) -> bool {
        match self.read_header() {
            Some(header) if header.start == 0 && header.size <= self.capacity => {
                self.length = header.size;
                self.writable = true;
                true
            }
            Some(_) => {
                // Wrapped or otherwise unusual Android record: preserve it
                // completely and do not append over it.
                self.length = 0;
                self.writable = false;
                true
            }
            None => {
                self.length = 0;
                self.writable = true;
                self.write_header();
                self.flush(0, HEADER_SIZE);
                false
            }
        }
    }

    /// Discards any existing record and starts an empty console log. Used
    /// only when the boot explicitly asks for it (`bmllm.ramoops=1`), so a
    /// stage-2 run that resets the phone leaves its own log for the next
    /// Android boot's `/sys/fs/pstore/console-ramoops-0`.
    pub fn open_fresh(&mut self) {
        self.keep_record();
        self.length = 0;
        self.writable = true;
        self.write_header();
        self.flush(0, HEADER_SIZE);
    }

    fn read_byte(&self, at: usize) -> u8 {
        // SAFETY: callers stay inside the zone of the constructor's contract.
        unsafe { ptr::read_volatile((self.base + HEADER_SIZE + at) as *const u8) }
    }

    /// Copies the last record lines of the old log to ordinary memory, the
    /// newest that fit.
    fn keep_record(&self) {
        let Some(header) = self.read_header() else {
            return;
        };
        if header.start != 0 || header.size > self.capacity {
            return;
        }
        let size = header.size as usize;
        let starts = |at: usize| {
            at + RECORD.len() <= size
                && (at == 0 || self.read_byte(at - 1) == b'\n')
                && RECORD
                    .iter()
                    .enumerate()
                    .all(|(i, &b)| self.read_byte(at + i) == b)
        };
        let end = |at: usize| {
            (at..size)
                .find(|&i| self.read_byte(i) == b'\n')
                .map_or(size, |i| i + 1)
        };
        // Backwards, until the buffer is full.
        let mut room = KEPT;
        let mut first = size;
        for at in (0..size).rev() {
            if starts(at) {
                let len = end(at) - at;
                if len > room {
                    break;
                }
                room -= len;
                first = at;
            }
        }
        let mut len = 0;
        let mut at = first;
        while at < size {
            let next = end(at);
            if starts(at) && len + next - at <= KEPT {
                for i in at..next {
                    LAST[len].store(self.read_byte(i), Ordering::Relaxed);
                    len += 1;
                }
            }
            at = next;
        }
        LAST_LEN.store(len, Ordering::Release);
    }

    fn write_bytes(&mut self, offset: usize, bytes: &[u8]) {
        debug_assert!(offset.saturating_add(bytes.len()) <= HEADER_SIZE + self.capacity as usize);
        for (i, &b) in bytes.iter().enumerate() {
            // SAFETY: the constructor contract guarantees the region is valid
            // writable memory; `offset + i` is bounds-checked by callers.
            unsafe {
                ptr::write_volatile((self.base + offset + i) as *mut u8, b);
            }
        }
    }

    fn flush(&self, offset: usize, len: usize) {
        if !self.cache_maintenance {
            return;
        }
        if offset.saturating_add(len) <= HEADER_SIZE + self.capacity as usize {
            flush_range(self.base + offset, len);
        }
    }

    fn write_header(&mut self) {
        let header = encode_header(self.capacity, self.length);
        self.write_bytes(0, &header);
    }

    /// Appends `text` (truncating at capacity) and flushes header+data to PoC.
    /// No-op when `open` found a wrapped/unwritable existing record.
    pub fn write_str(&mut self, text: &str) {
        if !self.writable {
            return;
        }
        let free = (self.capacity - self.length) as usize;
        let take = text.len().min(free);
        if take == 0 {
            return;
        }
        let start = self.length as usize;
        self.write_bytes(HEADER_SIZE + start, &text.as_bytes()[..take]);
        self.length += take as u32;
        self.write_header();
        // Only what changed: the whole log grows to 2 MiB.
        self.flush(HEADER_SIZE + start, take);
        self.flush(0, HEADER_SIZE);
    }

    /// The log region is a valid `fmt::Write` target.
    pub fn write_fmt(&mut self, args: fmt::Arguments<'_>) -> fmt::Result {
        struct Adapter<'a>(&'a mut RamoopsLog);
        impl fmt::Write for Adapter<'_> {
            fn write_str(&mut self, s: &str) -> fmt::Result {
                self.0.write_str(s);
                Ok(())
            }
        }
        fmt::Write::write_fmt(&mut Adapter(self), args)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use std::string::String;

    #[repr(align(16))]
    struct Buf([u8; 128]);

    #[test]
    fn open_preserves_existing_android_record_and_appends() {
        let mut backing = Buf([0u8; 128]);
        let existing = b"android-old";
        let header = encode_header(116, existing.len() as u32);
        backing.0[..HEADER_SIZE].copy_from_slice(&header);
        backing.0[HEADER_SIZE..HEADER_SIZE + existing.len()].copy_from_slice(existing);
        // SAFETY: test-only local buffer is valid writable memory for 128 B;
        // RamoopsLog only touches header+capacity and cache flush is a host
        // no-op.
        let mut log = unsafe { RamoopsLog::new(backing.0.as_mut_ptr() as usize, 128) }.unwrap();
        assert!(log.open());
        assert_eq!(log.length(), existing.len() as u32);
        assert_eq!(
            &backing.0[HEADER_SIZE..HEADER_SIZE + existing.len()],
            existing
        );
        log.write_str(" BMLLM");
        assert_eq!(
            &backing.0[HEADER_SIZE..HEADER_SIZE + existing.len()],
            existing
        );
        assert_eq!(
            decode_header(&backing.0[..HEADER_SIZE]).unwrap().size as usize,
            existing.len() + " BMLLM".len()
        );
    }

    #[test]
    fn open_preserves_wrapped_record_read_only() {
        let mut backing = Buf([0u8; 128]);
        let existing = b"wrapped-android";
        // Non-zero start marks a wrapped/partial pstore record; open() must
        // leave every byte untouched and refuse to append.
        let mut header = encode_header(116, existing.len() as u32);
        header[4..8].copy_from_slice(&7u32.to_le_bytes());
        backing.0[..HEADER_SIZE].copy_from_slice(&header);
        backing.0[HEADER_SIZE..HEADER_SIZE + existing.len()].copy_from_slice(existing);
        // SAFETY: test-only local buffer is valid writable memory for 128 B.
        let mut log = unsafe { RamoopsLog::new(backing.0.as_mut_ptr() as usize, 128) }.unwrap();
        assert!(log.open());
        log.write_str(" BMLLM");
        assert_eq!(&backing.0[..HEADER_SIZE], &header);
        assert_eq!(
            &backing.0[HEADER_SIZE..HEADER_SIZE + existing.len()],
            existing
        );
        assert_eq!(log.length(), 0);
    }

    #[test]
    fn open_installs_header_only_when_invalid() {
        let mut backing = Buf([0u8; 128]);
        // SAFETY: as above.
        let mut log = unsafe { RamoopsLog::new(backing.0.as_mut_ptr() as usize, 128) }.unwrap();
        assert!(!log.open());
        assert_eq!(decode_header(&backing.0[..HEADER_SIZE]).unwrap().size, 0);
        log.write_str("x");
        assert_eq!(decode_header(&backing.0[..HEADER_SIZE]).unwrap().size, 1);
    }

    #[test]
    fn header_roundtrip_and_validation() {
        let bytes = encode_header(100, 7);
        let h = decode_header(&bytes).unwrap();
        assert_eq!(h.sig, MAGIC);
        assert_eq!(h.start, 0);
        assert_eq!(h.size, 7);
        let mut bad = bytes;
        bad[0] = b'X';
        assert!(decode_header(&bad).is_none());
        let mut bad_start = bytes;
        bad_start[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert!(decode_header(&bad_start).is_none());
    }

    #[test]
    fn a_new_log_keeps_the_record_lines_of_the_old_one() {
        let mut backing = Buf([0u8; 128]);
        // SAFETY: test-only local buffer is valid writable memory for 128 B.
        let mut log = unsafe { RamoopsLog::new(backing.0.as_mut_ptr() as usize, 128) }.unwrap();
        log.open_fresh();
        log.write_str("BMLLM: REC a\nother\nsay BMLLM: REC no\nBMLLM: REC b\n");
        log.open_fresh();
        let mut got = String::new();
        last_boot(|line| got = got.clone() + line + "|");
        assert_eq!(got, "BMLLM: REC a|BMLLM: REC b|");
        assert_eq!(log.length(), 0);
    }

    #[test]
    fn header_truncates_size_to_capacity() {
        let bytes = encode_header(10, 99);
        assert_eq!(decode_header(&bytes).unwrap().size, 10);
    }
}
