//! Files of the sizes where things go wrong, up and down over HTTP and WebDAV,
//! cut and resumed, on a real exFAT volume in a sparse image FILE under
//! `target/`. Each is compared by SHA-256. HOST TESTED; the volume is a test's
//! own, not the phone's.
//!
//!     cargo test --release -p web-chat --test matrix
//!     cargo test --release -p web-chat --test matrix -- --ignored --nocapture

mod common;

use std::cell::RefCell;
use std::fs::File;
use std::os::unix::fs::{FileExt, MetadataExt};

use block_device::{check_request, BlockDevice, BlockError, BlockInfo};
use common::*;
use file_share::sha256::Sha256;
use file_share::{Entry, FileError, Ownership, Progress, Volume, VolumeInfo, WriteId};
use fs_exfat::{builder, ExFatRw};
use smoltcp::socket::tcp;
use storage_api::{FileStore, StorageError};

const BS: u64 = 512;

/// An image file that stays sparse: zeros over zeros are not written.
struct Image {
    file: File,
    blocks: u64,
}

impl BlockDevice for Image {
    fn info(&self) -> BlockInfo {
        BlockInfo {
            block_size: BS as u32,
            block_count: self.blocks,
            read_only: false,
        }
    }
    fn read_blocks(&mut self, lba: u64, buf: &mut [u8]) -> Result<(), BlockError> {
        check_request(&self.info(), lba, buf.len())?;
        self.file.read_exact_at(buf, lba * BS).unwrap();
        Ok(())
    }
    fn write_blocks(&mut self, lba: u64, buf: &[u8]) -> Result<(), BlockError> {
        check_request(&self.info(), lba, buf.len())?;
        if buf.iter().all(|&b| b == 0) {
            let mut there = vec![0; buf.len()];
            self.file.read_exact_at(&mut there, lba * BS).unwrap();
            if there == buf {
                return Ok(());
            }
        }
        self.file.write_all_at(buf, lba * BS).unwrap();
        Ok(())
    }
    fn flush(&mut self) -> Result<(), BlockError> {
        Ok(())
    }
}

struct Open {
    id: u32,
    path: String,
    part: String,
    size: Option<u64>,
    written: u64,
    hash: Sha256,
}

/// All of `Volume` that the two protocols need for files in the top folder.
struct ExFatVolume {
    fs: RefCell<ExFatRw<Image>>,
    writes: Vec<Open>,
    next: u32,
}

fn failed(error: StorageError) -> FileError {
    match error {
        StorageError::NotFound => FileError::NotFound,
        StorageError::QuotaExceeded => FileError::Full,
        StorageError::BadPath => FileError::BadPath,
        other => panic!("exFAT: {other}"),
    }
}

impl ExFatVolume {
    fn top(&self) -> Result<Vec<Entry>, FileError> {
        let list = self.fs.borrow_mut().list("").map_err(failed)?;
        Ok(list
            .into_iter()
            .filter(|e| !e.name.starts_with(".part-"))
            .map(|e| Entry {
                name: e.name,
                directory: e.is_dir,
                size: e.size,
                version: e.size + 1,
                busy: false,
            })
            .collect())
    }

    fn open(&mut self, id: WriteId) -> Result<&mut Open, FileError> {
        let found = self.writes.iter_mut().find(|w| w.id == id.0);
        found.ok_or(FileError::NotFound)
    }
}

impl Volume for ExFatVolume {
    fn info(&self) -> VolumeInfo {
        let info = self.fs.borrow_mut().info();
        VolumeInfo {
            label: "USB disk".into(),
            total: info.total_bytes.unwrap(),
            free: info.free_bytes.unwrap(),
            ownership: Ownership::LocalReadWrite,
        }
    }
    fn stat(&self, path: &str) -> Result<Entry, FileError> {
        if path.is_empty() {
            return Ok(Entry {
                name: String::new(),
                directory: true,
                size: 0,
                version: 1,
                busy: false,
            });
        }
        let found = self.top()?.into_iter().find(|e| e.name == path);
        found.ok_or(FileError::NotFound)
    }
    fn list(&self, _: &str, after: Option<&str>, max: usize) -> Result<Vec<Entry>, FileError> {
        let mut all = self.top()?;
        all.retain(|e| after.is_none_or(|a| e.name.as_str() > a));
        all.sort_by(|a, b| a.name.cmp(&b.name));
        all.truncate(max);
        Ok(all)
    }
    fn read_at(&mut self, path: &str, offset: u64, buf: &mut [u8]) -> Result<usize, FileError> {
        let fs = self.fs.get_mut();
        fs.read_path_at(path, offset, buf).map_err(failed)
    }
    fn create(
        &mut self,
        path: &str,
        size: Option<u64>,
        replace: bool,
    ) -> Result<WriteId, FileError> {
        if !replace && self.stat(path).is_ok() {
            return Err(FileError::Exists);
        }
        self.next += 1;
        let part = format!(".part-{}", self.next);
        let fs = self.fs.get_mut();
        fs.create(&part).map_err(failed)?;
        // The room is taken now; nothing of it is written.
        fs.truncate(&part, size.unwrap_or(0)).map_err(failed)?;
        self.writes.push(Open {
            id: self.next,
            path: path.into(),
            part,
            size,
            written: 0,
            hash: Sha256::new(),
        });
        Ok(WriteId(self.next))
    }
    fn write_at(&mut self, id: WriteId, offset: u64, data: &[u8]) -> Result<(), FileError> {
        let w = self.open(id)?;
        let end = offset + data.len() as u64;
        if offset != w.written || w.size.is_some_and(|s| end > s) {
            return Err(FileError::BadOffset);
        }
        w.hash.update(data);
        w.written = end;
        let part = w.part.clone();
        let fs = self.fs.get_mut();
        fs.write_at(&part, offset, data).map_err(failed)
    }
    fn progress(&self, id: WriteId) -> Result<Progress, FileError> {
        let found = self.writes().into_iter().find(|p| p.id == id);
        found.ok_or(FileError::NotFound)
    }
    fn writes(&self) -> Vec<Progress> {
        self.writes
            .iter()
            .map(|w| Progress {
                id: WriteId(w.id),
                path: w.path.clone(),
                written: w.written,
                size: w.size,
            })
            .collect()
    }
    fn commit(&mut self, id: WriteId, sha256: Option<&[u8; 32]>) -> Result<Entry, FileError> {
        let w = self.open(id)?;
        if sha256.is_some_and(|want| *want != w.hash.clone().finish()) {
            return Err(FileError::Digest);
        }
        let (part, path) = (w.part.clone(), w.path.clone());
        self.writes.retain(|w| w.id != id.0);
        let replaced = self.stat(&path).is_ok();
        let fs = self.fs.get_mut();
        if replaced {
            fs.remove_file(&path).map_err(failed)?;
        }
        fs.rename(&part, &path).map_err(failed)?;
        self.stat(&path)
    }
    fn abort(&mut self, id: WriteId) {
        if let Some(at) = self.writes.iter().position(|w| w.id == id.0) {
            let w = self.writes.remove(at);
            self.fs.get_mut().remove_file(&w.part).unwrap();
        }
    }
    fn mkdir(&mut self, _: &str) -> Result<(), FileError> {
        unimplemented!()
    }
    fn rename(&mut self, _: &str, _: &str, _: bool) -> Result<(), FileError> {
        unimplemented!()
    }
    fn remove(&mut self, path: &str, _: bool) -> Result<(), FileError> {
        self.fs.get_mut().remove_file(path).map_err(failed)
    }
    fn sync(&mut self) -> Result<(), FileError> {
        Ok(())
    }
}

/// The bytes from `at` on of a made-up file of `size` bytes. Small ones are
/// noise throughout. Large ones are zeros with a mark of their place every
/// 64 KiB and across the end, so that a piece put elsewhere shows.
fn make(size: u64, at: u64, out: &mut [u8]) {
    const STEP: u64 = 64 << 10;
    let noise = |n: u64| ((n / 8 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (8 * (n % 8))) as u8;
    for (i, b) in out.iter_mut().enumerate() {
        let n = at + i as u64;
        let marked = size <= 2 << 20 || (n + 8) % STEP < 16 || n + 16 >= size;
        *b = if marked { noise(n) } else { 0 };
    }
}

const PIECE: u64 = 4 << 20;

fn hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

fn expected(size: u64) -> [u8; 32] {
    let mut hash = Sha256::new();
    let mut piece = vec![0; 64 << 10];
    let mut at = 0;
    while at < size {
        let n = (size - at).min(piece.len() as u64) as usize;
        make(size, at, &mut piece[..n]);
        hash.update(&piece[..n]);
        at += n as u64;
    }
    hash.finish()
}

type Phone = Pair<ExFatVolume>;

/// Sends `head`, then `len` bytes of the file from `at`.
fn send(p: &mut Phone, head: &str, size: u64, at: u64, len: u64) -> smoltcp::iface::SocketHandle {
    let h = p.send(head.as_bytes());
    let mut piece = vec![0; 60_000];
    let mut sent = 0;
    while sent < len {
        let n = (len - sent).min(piece.len() as u64) as usize;
        make(size, at + sent, &mut piece[..n]);
        p.push(h, &piece[..n]);
        sent += n as u64;
    }
    h
}

/// The cable is pulled.
fn cut(p: &mut Phone, h: smoltcp::iface::SocketHandle) {
    for _ in 0..20 {
        p.step();
    }
    p.sockets.get_mut::<tcp::Socket>(h).abort();
    for _ in 0..5 {
        p.step();
    }
    p.sockets.remove(h);
}

fn head(method: &str, path: &str, extra: &str) -> String {
    format!("{method} {path} HTTP/1.1\r\nHost: 192.168.77.1\r\nX-Code: {CODE}\r\n{extra}\r\n")
}

/// `POST upload/init`, pieces with a cut in the middle, resume, commit.
fn upload_http(p: &mut Phone, name: &str, size: u64) {
    let body = format!("{{\"path\":\"{name}\",\"size\":{size}}}");
    let (status, said) = p.call("POST", "/api/files/upload/init", body.as_bytes());
    assert_eq!(status, 200, "{said}");
    let id: u32 = said.split(&[':', ','][..]).nth(1).unwrap().parse().unwrap();
    let mut pulled = size < 2;
    loop {
        let at = p.volume.progress(WriteId(id)).unwrap().written;
        if at == size {
            break;
        }
        let len = PIECE.min(size - at);
        let extra = format!("Content-Length: {len}\r\n");
        let path = format!("/api/files/upload/chunk?id={id}&at={at}");
        if !pulled && at + len > size / 2 {
            // Half of what remains of the middle piece, then nothing.
            let h = send(p, &head("PUT", &path, &extra), size, at, len / 2);
            cut(p, h);
            pulled = true;
            let (_, list) = p.call("GET", "/api/transfers", b"");
            let written = p.volume.progress(WriteId(id)).unwrap().written;
            assert!(list.contains(&format!("\"written\":{written}")), "{list}");
            assert!(written < at + len);
        } else {
            let h = send(p, &head("PUT", &path, &extra), size, at, len);
            assert_eq!(p.finish(h).unwrap().0, 200);
        }
    }
    let body = format!("{{\"id\":{id},\"sha256\":\"{}\"}}", hex(&expected(size)));
    let (status, said) = p.call("POST", "/api/files/upload/commit", body.as_bytes());
    assert_eq!(status, 200, "{said}");
}

/// A `PUT` cut half way leaves nothing; then a whole one replaces the file.
fn upload_dav(p: &mut Phone, name: &str, size: u64) {
    let path = format!("/dav/{}", web_chat::http::encode(name));
    let extra = format!("Content-Length: {size}\r\n");
    let auth = head("PUT", &path, &extra);
    if size > 1 {
        let h = send(p, &auth, size, 0, size / 2);
        cut(p, h);
        for _ in 0..20 {
            p.step();
        }
        assert!(p.volume.writes().is_empty(), "the half is still there");
    }
    let h = send(p, &auth, size, 0, size);
    let (status, _, _) = p.whole(h);
    assert_eq!(status, 204, "{name} {size}");
}

/// Reads an answer's body from `from`, taking no more than `stop` bytes of it
/// before the cable is pulled. Returns how far it came.
fn fetch(p: &mut Phone, path: &str, size: u64, from: u64, stop: u64, hash: &mut Sha256) -> u64 {
    let range = match from {
        0 => String::new(),
        _ => format!("Range: bytes={from}-\r\n"),
    };
    let h = p.send(head("GET", path, &range).as_bytes());
    let mut start = Vec::new();
    let mut body = None;
    let mut at = from;
    let mut idle = 0;
    loop {
        p.step();
        let mut got = p.read(h);
        idle = if got.is_empty() { idle + 1 } else { 0 };
        assert!(idle < 5000, "stuck at {at} of {size}");
        if body.is_none() {
            start.append(&mut got);
            if let Some((status, lines, rest)) = split(&start) {
                assert_eq!(status, if from == 0 { 200 } else { 206 }, "{lines}");
                let length = format!("Content-Length: {}\r\n", size - from);
                assert!(lines.contains(&length), "{lines}");
                got = rest;
                body = Some(());
            }
        }
        if body.is_some() {
            let n = (got.len() as u64).min(stop - at);
            hash.update(&got[..n as usize]);
            at += n;
            if at == stop {
                break;
            }
        }
    }
    cut(p, h);
    at
}

/// Downloads with a cut in the middle and a `Range` for the rest.
fn download(p: &mut Phone, path: &str, size: u64) {
    let mut hash = Sha256::new();
    let at = match size {
        0 | 1 => 0,
        _ => fetch(p, path, size, 0, size / 2, &mut hash),
    };
    if size == 0 {
        let h = p.send(head("GET", path, "").as_bytes());
        let (status, _, body) = p.whole(h);
        assert_eq!((status, body.len()), (200, 0));
    } else {
        assert_eq!(fetch(p, path, size, at, size, &mut hash), size);
    }
    assert_eq!(hash.finish(), expected(size), "{path} {size}");
}

fn matrix(volume_bytes: u64, cases: &[(u64, &str)], image: &str) {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(image);
    let file = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(&path)
        .unwrap();
    file.set_len(volume_bytes).unwrap();
    let mut device = Image {
        file,
        blocks: volume_bytes / BS,
    };
    builder::build(volume_bytes, Some(6), &[], |at, bytes: &[u8]| {
        let mut whole = bytes.to_vec();
        whole.resize(bytes.len().next_multiple_of(BS as usize), 0);
        device.write_blocks(at / BS, &whole)
    })
    .unwrap();
    let volume = ExFatVolume {
        fs: RefCell::new(ExFatRw::mount(device).unwrap()),
        writes: Vec::new(),
        next: 0,
    };
    let free = volume.info().free;
    let mut p = Pair::with(0, volume);
    let mut most = 0;
    for &(size, name) in cases {
        let started = std::time::Instant::now();
        let http = format!("/api/files/download?path={}", web_chat::http::encode(name));
        let dav = format!("/dav/{}", web_chat::http::encode(name));
        upload_http(&mut p, name, size);
        assert_eq!(p.volume.stat(name).unwrap().size, size);
        download(&mut p, &http, size);
        upload_dav(&mut p, name, size);
        download(&mut p, &dav, size);
        most = most.max(std::fs::metadata(&path).unwrap().blocks() * 512);
        p.volume.remove(name, false).unwrap();
        let fs = p.volume.fs.get_mut();
        let report = fs.check().unwrap();
        assert_eq!((report.files, report.leaked_clusters), (0, 0));
        assert_eq!(p.volume.info().free, free);
        println!(
            "{size:>11} {name:?}: HTTP and WebDAV, up and down, {:.1} s, sha256 {}",
            started.elapsed().as_secs_f32(),
            hex(&expected(size))
        );
    }
    println!("image on disk at most {} MiB", most >> 20);
    std::fs::remove_file(&path).unwrap();
}

const NAMES: [&str; 3] = ["with a space.bin", "中文 文件.bin", "😀 emoji.bin"];

#[test]
fn small_sizes_and_awkward_names() {
    let mut cases = Vec::new();
    for size in [0, 1, 2, 511, 512, 513, 4095, 4096, 4097] {
        cases.extend(NAMES.map(|n| (size, n)));
    }
    cases.push((1 << 20, NAMES[1]));
    matrix(64 << 20, &cases, "matrix-small.img");
}

#[test]
#[ignore = "minutes: cargo test --release -p web-chat --test matrix -- --ignored --nocapture"]
fn gigabytes_and_the_4_gib_edge() {
    let cases = [
        (1 << 30, NAMES[0]),
        ((1 << 32) - 1, NAMES[1]),
        (1 << 32, NAMES[2]),
        (5 << 30, NAMES[1]),
    ];
    matrix(12 << 30, &cases, "matrix-large.img");
}
