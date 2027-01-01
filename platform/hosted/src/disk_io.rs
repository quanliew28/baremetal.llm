//! What reaches the disk: files kept out of the macOS file cache, and the
//! bytes this process has moved.

use std::fs::File;

/// Tells macOS not to keep what this handle reads and writes in spare memory.
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
pub fn bypass_cache(file: &File) -> std::io::Result<()> {
    use std::os::fd::AsRawFd;
    extern "C" {
        fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    }
    const F_NOCACHE: i32 = 48;
    // SAFETY: the variadic declaration of <fcntl.h>; the descriptor is open for
    // the whole call and F_NOCACHE takes one `int`.
    if unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, 1i32) } < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
pub fn bypass_cache(_file: &File) -> std::io::Result<()> {
    Err(std::io::ErrorKind::Unsupported.into())
}

/// Bytes read from and written to the disk by this process so far. Data served
/// by the file cache is not in it.
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
pub fn disk_bytes() -> Result<(u64, u64), &'static str> {
    /// `struct rusage_info_v2`: a 16-byte uuid and eighteen `uint64_t`.
    #[repr(C)]
    struct Usage {
        uuid: [u8; 16],
        fields: [u64; 18],
    }
    extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut Usage) -> i32;
    }
    let pid = i32::try_from(std::process::id()).map_err(|_| "proc_pid_rusage failed")?;
    let mut usage = Usage {
        uuid: [0; 16],
        fields: [0; 18],
    };
    // SAFETY: flavor 2 is RUSAGE_INFO_V2, which fills exactly the live 160-byte
    // struct above and keeps no pointer to it.
    if unsafe { proc_pid_rusage(pid, 2, &mut usage) } != 0 {
        return Err("proc_pid_rusage failed");
    }
    // ri_diskio_bytesread and ri_diskio_byteswritten.
    Ok((usage.fields[16], usage.fields[17]))
}

#[cfg(not(target_os = "macos"))]
pub fn disk_bytes() -> Result<(u64, u64), &'static str> {
    Err("not read on this system")
}
