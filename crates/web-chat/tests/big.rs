//! A gigabyte up through the server, in pieces and with cuts, and what it
//! costs in memory. HOST TESTED. On its own, so that the process's size is
//! this test's.

mod common;

use common::*;
use file_share::{Entry, FileError, Ownership, Progress, Volume, VolumeInfo, WriteId};
use smoltcp::socket::tcp;

const SIZE: u64 = 1 << 30;
/// What the page sends at a time.
const PIECE: u64 = 4 << 20;

/// The made-up file's bytes from `at` on.
fn make(at: u64, out: &mut [u8]) {
    for (i, b) in out.iter_mut().enumerate() {
        let n = at + i as u64;
        *b = ((n / 8).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (8 * (n % 8))) as u8;
    }
}

/// Keeps nothing: it looks at every byte as it comes.
#[derive(Default)]
struct Checking {
    written: u64,
    largest: usize,
    scratch: Vec<u8>,
    done: bool,
}

impl Volume for Checking {
    fn info(&self) -> VolumeInfo {
        VolumeInfo {
            label: "RAM".into(),
            total: 4 * SIZE,
            free: 4 * SIZE,
            ownership: Ownership::LocalReadWrite,
        }
    }
    fn create(&mut self, _: &str, size: Option<u64>, _: bool) -> Result<WriteId, FileError> {
        assert_eq!(size, Some(SIZE));
        Ok(WriteId(1))
    }
    fn write_at(&mut self, _: WriteId, offset: u64, data: &[u8]) -> Result<(), FileError> {
        if offset != self.written {
            return Err(FileError::BadOffset);
        }
        self.scratch.resize(data.len(), 0);
        make(offset, &mut self.scratch);
        assert!(self.scratch == data, "wrong bytes at {offset}");
        self.written += data.len() as u64;
        self.largest = self.largest.max(data.len());
        Ok(())
    }
    fn progress(&self, id: WriteId) -> Result<Progress, FileError> {
        Ok(Progress {
            id,
            path: "huge".into(),
            written: self.written,
            size: Some(SIZE),
        })
    }
    fn writes(&self) -> Vec<Progress> {
        self.progress(WriteId(1)).into_iter().collect()
    }
    fn commit(&mut self, _: WriteId, _: Option<&[u8; 32]>) -> Result<Entry, FileError> {
        self.done = true;
        Ok(Entry {
            name: "huge".into(),
            directory: false,
            size: self.written,
            version: 1,
            busy: false,
        })
    }
    fn abort(&mut self, _: WriteId) {
        panic!("an upload that was cut must be kept");
    }
    fn stat(&self, _: &str) -> Result<Entry, FileError> {
        Err(FileError::NotFound)
    }
    fn list(&self, _: &str, _: Option<&str>, _: usize) -> Result<Vec<Entry>, FileError> {
        Ok(Vec::new())
    }
    fn read_at(&mut self, _: &str, _: u64, _: &mut [u8]) -> Result<usize, FileError> {
        Err(FileError::NotFound)
    }
    fn mkdir(&mut self, _: &str) -> Result<(), FileError> {
        Ok(())
    }
    fn rename(&mut self, _: &str, _: &str, _: bool) -> Result<(), FileError> {
        Ok(())
    }
    fn remove(&mut self, _: &str, _: bool) -> Result<(), FileError> {
        Ok(())
    }
    fn sync(&mut self) -> Result<(), FileError> {
        Ok(())
    }
}

/// The process's resident memory in KiB, where `ps` can say.
fn resident() -> Option<u64> {
    let pid = std::process::id().to_string();
    let out = std::process::Command::new("ps")
        .args(["-o", "rss=", "-p", &pid])
        .output()
        .ok()?;
    String::from_utf8(out.stdout).ok()?.trim().parse().ok()
}

#[test]
fn a_gigabyte_goes_up_with_cuts_in_bounded_memory() {
    let mut p = Pair::with(0, Checking::default());
    let (status, _) = p.call(
        "POST",
        "/api/files/upload/init",
        format!("{{\"path\":\"huge\",\"size\":{SIZE}}}").as_bytes(),
    );
    assert_eq!(status, 200);
    let start = resident();
    let mut peak = start;
    let mut x = 0x2545_f491_4f6c_dd1du64;
    let mut buffer = vec![0u8; 60_000];
    let mut cuts = 0;
    let mut requests = 0u32;
    while p.volume.written < SIZE {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let at = p.volume.written;
        let len = PIECE.min(SIZE - at);
        // One in six is cut somewhere in the middle, as by a pulled cable.
        let send = match x % 6 {
            0 => x / 8 % len,
            _ => len,
        };
        let head = format!(
            "PUT /api/files/upload/chunk?id=1&at={at} HTTP/1.1\r\nHost: 192.168.77.1\r\n\
             X-Code: {CODE}\r\nContent-Length: {len}\r\n\r\n"
        );
        let h = p.send(head.as_bytes());
        let mut sent = 0;
        while sent < send {
            let n = (send - sent).min(buffer.len() as u64) as usize;
            make(at + sent, &mut buffer[..n]);
            p.push(h, &buffer[..n]);
            sent += n as u64;
        }
        if send == len {
            assert_eq!(p.finish(h).unwrap().0, 200);
        } else {
            for _ in 0..20 {
                p.step();
            }
            p.sockets.get_mut::<tcp::Socket>(h).abort();
            for _ in 0..5 {
                p.step();
            }
            p.sockets.remove(h);
            assert!(p.volume.written <= at + send);
            cuts += 1;
        }
        requests += 1;
        if requests.is_multiple_of(16) {
            peak = peak.max(resident());
        }
    }
    let (status, _) = p.call("POST", "/api/files/upload/commit", b"{\"id\":1}");
    assert_eq!((status, p.volume.done, p.volume.written), (200, true, SIZE));
    assert!(cuts > 10, "{cuts}");
    // Only ever what a socket holds.
    assert!(p.volume.largest <= 32 * 1024);
    if let (Some(start), Some(peak)) = (start, peak.max(resident())) {
        println!("{requests} requests, {cuts} cut; resident {start} to {peak} KiB");
        assert!(peak - start < 32 * 1024, "{start} to {peak} KiB");
    }
}
