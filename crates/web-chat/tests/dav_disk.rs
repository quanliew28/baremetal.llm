//! Copy and move with the real memory files and USB disk, which ignores the
//! case of names; also the file API's move across the two, and the disk's room.

mod common;

use std::sync::{Arc, Mutex};

use block_device::{BlockDevice, BlockError, BlockInfo, Lba};
use common::{request, split, Pair};
use file_share::both::Both;
use file_share::disk::{format, DiskVolume, RamDisk, MIN_DISK};
use file_share::ram::{Limits, RamVolume};
use file_share::{Owner, Volume};

fn pair() -> Pair<Both> {
    let mut disk = RamDisk::new(MIN_DISK).unwrap();
    format(&mut disk, "TEST").unwrap();
    let mut owner = Owner::new();
    owner.attach(Box::new(disk)).map_err(|e| e.0).unwrap();
    let both = Both {
        memory: RamVolume::new(Limits::new(64 << 20)),
        disk: Some(owner),
    };
    Pair::with(0, both)
}

fn put(v: &mut Both, path: &str, data: &[u8]) {
    let id = v.create(path, Some(data.len() as u64), true).unwrap();
    v.write_at(id, 0, data).unwrap();
    v.commit(id, None).unwrap();
}

fn read(v: &mut Both, path: &str) -> Option<Vec<u8>> {
    let size = v.stat(path).ok()?.size as usize;
    let mut out = vec![0; size];
    let mut at = 0;
    while at < size {
        at += v.read_at(path, at as u64, &mut out[at..]).unwrap();
    }
    Some(out)
}

fn made(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i * 7 + i / 251) as u8).collect()
}

/// No file of a half-done job anywhere.
fn no_leftovers(v: &Both) {
    for folder in ["", "USB disk"] {
        for e in v.list(folder, None, 100).unwrap() {
            assert!(!e.name.starts_with(".bmllm"), "{}", e.name);
        }
    }
    assert!(v.writes().is_empty());
}

/// `COPY` or `MOVE` with the paths as URL parts.
fn dav(p: &mut Pair<Both>, method: &str, from: &str, to: &str) -> u16 {
    let extra = format!("Destination: /dav/{}\r\n", to.replace(' ', "%20"));
    let path = format!("/dav/{}", from.replace(' ', "%20"));
    let h = p.send(&request(method, &path, &extra, b""));
    let got = split(&p.drain(h)).expect("an answer").0;
    no_leftovers(&p.volume);
    got
}

fn api(p: &mut Pair<Both>, from: &str, to: &str, replace: bool) -> (u16, String) {
    let body = format!("{{\"path\":\"{from}\",\"to\":\"{to}\",\"replace\":{replace}}}");
    let got = p.call("POST", "/api/files/move", body.as_bytes());
    no_leftovers(&p.volume);
    got
}

fn tree(v: &mut Both, at: &str) {
    v.mkdir(at).unwrap();
    v.mkdir(&format!("{at}/sub")).unwrap();
    put(v, &format!("{at}/a"), &made(3 << 20));
    put(v, &format!("{at}/sub/b"), b"bb");
}

#[test]
fn files_move_between_the_memory_and_the_disk() {
    let mut p = pair();
    let data = made(5 << 20);
    put(&mut p.volume, "f", &data);
    assert_eq!(dav(&mut p, "MOVE", "f", "USB disk/f"), 201);
    assert!(p.volume.stat("f").is_err());
    assert_eq!(read(&mut p.volume, "USB disk/f"), Some(data.clone()));
    // Within the disk, which cannot rename.
    assert_eq!(dav(&mut p, "MOVE", "USB disk/f", "USB disk/g"), 201);
    assert!(p.volume.stat("USB disk/f").is_err());
    put(&mut p.volume, "f", b"old");
    assert_eq!(dav(&mut p, "MOVE", "USB disk/g", "f"), 204);
    assert!(p.volume.stat("USB disk/g").is_err());
    assert_eq!(read(&mut p.volume, "f"), Some(data.clone()));
    put(&mut p.volume, "USB disk/g", b"old");
    assert_eq!(dav(&mut p, "MOVE", "f", "USB disk/g"), 204);
    assert_eq!(read(&mut p.volume, "USB disk/g"), Some(data));
}

#[test]
fn folders_go_to_the_disk_and_copies_come_back() {
    let mut p = pair();
    tree(&mut p.volume, "d");
    assert_eq!(dav(&mut p, "COPY", "d", "USB disk/c"), 201);
    assert_eq!(dav(&mut p, "MOVE", "d", "USB disk/m"), 201);
    assert!(p.volume.stat("d").is_err());
    for at in ["USB disk/c", "USB disk/m"] {
        assert_eq!(read(&mut p.volume, &format!("{at}/a")), Some(made(3 << 20)));
        assert_eq!(read(&mut p.volume, &format!("{at}/sub/b")).unwrap(), b"bb");
    }
    assert_eq!(dav(&mut p, "COPY", "USB disk/m", "back"), 201);
    assert_eq!(read(&mut p.volume, "back/sub/b").unwrap(), b"bb");
}

#[test]
fn folders_move_within_the_disk_and_off_it() {
    let mut p = pair();
    tree(&mut p.volume, "USB disk/untitled folder");
    let to = "USB disk/My pictures é";
    assert_eq!(
        dav(
            &mut p,
            "MOVE",
            "USB disk/untitled%20folder",
            "USB disk/My%20pictures%20%C3%A9"
        ),
        201
    );
    assert!(p.volume.stat("USB disk/untitled folder").is_err());
    assert_eq!(read(&mut p.volume, &format!("{to}/sub/b")).unwrap(), b"bb");
    // Over a folder with files, and over a file.
    tree(&mut p.volume, "USB disk/old");
    put(&mut p.volume, "USB disk/old/extra", b"goes");
    assert_eq!(
        dav(
            &mut p,
            "MOVE",
            "USB disk/My%20pictures%20%C3%A9",
            "USB disk/old"
        ),
        204
    );
    assert!(p.volume.stat("USB disk/old/extra").is_err());
    put(&mut p.volume, "USB disk/f", b"file");
    assert_eq!(dav(&mut p, "MOVE", "USB disk/old", "USB disk/f"), 204);
    assert_eq!(dav(&mut p, "MOVE", "USB disk/f", "d"), 201);
    assert!(p.volume.stat("USB disk/f").is_err());
    assert_eq!(read(&mut p.volume, "d/a"), Some(made(3 << 20)));
    // And back over a folder that is there.
    tree(&mut p.volume, "USB disk/d");
    put(&mut p.volume, "USB disk/d/extra", b"goes");
    assert_eq!(dav(&mut p, "COPY", "d", "USB disk/d"), 204);
    assert!(p.volume.stat("USB disk/d/extra").is_err());
    assert_eq!(dav(&mut p, "MOVE", "d", "USB disk/d"), 204);
    assert!(p.volume.stat("d").is_err());
    let h = p.send(&request("DELETE", "/dav/USB%20disk/d", "", b""));
    assert_eq!(split(&p.drain(h)).unwrap().0, 204);
    assert!(p.volume.stat("USB disk/d").is_err());
}

#[test]
fn the_disks_own_folder_stays() {
    let mut p = pair();
    put(&mut p.volume, "f", b"file");
    tree(&mut p.volume, "m");
    assert_eq!(dav(&mut p, "MOVE", "USB disk", "x"), 403);
    for from in ["f", "m"] {
        assert_eq!(dav(&mut p, "MOVE", from, "USB disk"), 403);
        assert_eq!(dav(&mut p, "COPY", from, "USB disk"), 403);
    }
    let h = p.send(&request("DELETE", "/dav/USB%20disk", "", b""));
    assert_eq!(split(&p.drain(h)).unwrap().0, 403);
    assert_eq!(api(&mut p, "USB disk", "x", false).0, 403);
    assert_eq!(api(&mut p, "f", "USB disk", true).0, 403);
    assert_eq!(p.volume.stat("f").unwrap().size, 4);
}

fn names(v: &Both, folder: &str) -> Vec<String> {
    let all = v.list(folder, None, 100).unwrap();
    all.into_iter().map(|e| e.name).collect()
}

#[test]
fn a_new_spelling_on_the_disk_is_a_rename() {
    let mut p = pair();
    put(&mut p.volume, "USB disk/foo", b"data");
    tree(&mut p.volume, "USB disk/dir");
    // Nothing else is there, so `Overwrite: F` does not stop it.
    for (from, to) in [("foo", "Foo"), ("dir", "DIR")] {
        let extra = format!("Destination: /dav/USB%20disk/{to}\r\nOverwrite: F\r\n");
        let target = format!("/dav/USB%20disk/{from}");
        let h = p.send(&request("MOVE", &target, &extra, b""));
        assert_eq!(split(&p.drain(h)).unwrap().0, 201, "{to}");
    }
    assert_eq!(names(&p.volume, "USB disk"), ["DIR", "Foo"]);
    // With `Overwrite` nothing is set aside, and nothing is lost.
    assert_eq!(dav(&mut p, "MOVE", "USB disk/DIR", "USB disk/Dir"), 201);
    assert_eq!(dav(&mut p, "MOVE", "USB disk/Foo", "USB disk/FOO"), 201);
    assert_eq!(names(&p.volume, "USB disk"), ["Dir", "FOO"]);
    assert_eq!(read(&mut p.volume, "USB disk/dir/sub/b").unwrap(), b"bb");
    assert_eq!(api(&mut p, "USB disk/FOO", "USB disk/foo", false).0, 200);
    let body = br#"{"path":"USB disk/Dir","name":"dir"}"#;
    assert_eq!(p.call("POST", "/api/files/rename", body).0, 200);
    assert_eq!(names(&p.volume, "USB disk"), ["dir", "foo"]);
    // A copy onto itself, and a move into itself, however they are spelled.
    assert_eq!(dav(&mut p, "COPY", "USB disk/foo", "USB disk/FOO"), 403);
    assert_eq!(dav(&mut p, "MOVE", "USB disk/dir", "USB disk/DIR/in"), 403);
    assert_eq!(dav(&mut p, "COPY", "USB disk/dir", "USB disk/Dir/in"), 403);
    assert_eq!(api(&mut p, "USB disk/dir", "USB disk/DIR/in", false).0, 400);
    // In memory the two are two files.
    put(&mut p.volume, "a", b"1");
    assert_eq!(dav(&mut p, "COPY", "a", "A"), 201);
}

#[test]
fn a_lock_holds_under_every_spelling_on_the_disk() {
    let mut p = pair();
    tree(&mut p.volume, "USB disk/Dir");
    let info = "<D:lockinfo xmlns:D=\"DAV:\"><D:lockscope><D:exclusive/></D:lockscope>\
                <D:locktype><D:write/></D:locktype></D:lockinfo>";
    let h = p.send(&request(
        "LOCK",
        "/dav/USB%20disk/Dir/a",
        "",
        info.as_bytes(),
    ));
    assert_eq!(split(&p.drain(h)).unwrap().0, 200);
    let status = |p: &mut Pair<Both>, method: &str, path: &str| {
        let h = p.send(&request(method, path, "", b""));
        split(&p.drain(h)).unwrap().0
    };
    for path in ["/dav/USB%20disk/dir/A", "/dav/USB%20disk/DIR"] {
        assert_eq!(status(&mut p, "DELETE", path), 423, "{path}");
    }
    assert_eq!(status(&mut p, "PUT", "/dav/USB%20disk/dir/A"), 423);
    let other = p.send(&request(
        "LOCK",
        "/dav/USB%20disk/dir/A",
        "",
        info.as_bytes(),
    ));
    assert_eq!(split(&p.drain(other)).unwrap().0, 423);
    assert_eq!(dav(&mut p, "MOVE", "USB disk/dir", "USB disk/DIR"), 423);
}

#[test]
fn a_lock_does_not_go_with_a_new_spelling() {
    let mut p = pair();
    put(&mut p.volume, "USB disk/a", b"1");
    let info = "<D:lockinfo xmlns:D=\"DAV:\"><D:lockscope><D:exclusive/></D:lockscope>\
                <D:locktype><D:write/></D:locktype></D:lockinfo>";
    let h = p.send(&request("LOCK", "/dav/USB%20disk/a", "", info.as_bytes()));
    let answer = p.drain(h);
    let text = String::from_utf8_lossy(&answer);
    let token = &text[text.find("Lock-Token: <").unwrap() + 13..];
    let token = &token[..token.find('>').unwrap()];
    let extra = format!("Destination: /dav/USB%20disk/A\r\nIf: (<{token}>)\r\n");
    let h = p.send(&request("MOVE", "/dav/USB%20disk/a", &extra, b""));
    assert_eq!(split(&p.drain(h)).unwrap().0, 201);
    let h = p.send(&request("DELETE", "/dav/USB%20disk/A", "", b""));
    assert_eq!(split(&p.drain(h)).unwrap().0, 204);
}

#[test]
fn a_file_added_to_a_disk_folder_during_its_move_is_kept() {
    let mut p = pair();
    p.volume.mkdir("USB disk/d").unwrap();
    for name in ["a", "b", "c", "e"] {
        put(&mut p.volume, &format!("USB disk/d/{name}"), &made(2 << 20));
    }
    let extra = "Destination: /dav/d\r\n";
    let h = p.send(&request("MOVE", "/dav/USB%20disk/d", extra, b""));
    // The stage is there: the move is under way.
    while names(&p.volume, "").len() < 2 {
        p.step();
    }
    put(&mut p.volume, "USB disk/d/new", b"late");
    assert_eq!(split(&p.drain(h)).unwrap().0, 423);
    assert_eq!(read(&mut p.volume, "USB disk/d/new").unwrap(), b"late");
    assert_eq!(read(&mut p.volume, "USB disk/d/a"), Some(made(2 << 20)));
    assert!(p.volume.stat("d").is_err());
    no_leftovers(&p.volume);
}

#[test]
fn a_fifth_move_is_told_there_are_too_many() {
    let mut p = pair();
    let big = made(12 << 20);
    put(&mut p.volume, "big", &big);
    tree(&mut p.volume, "d");
    // Four downloads that nothing reads stay under way.
    let held: Vec<_> = (0..4)
        .map(|_| p.send(&request("GET", "/dav/big", "", b"")))
        .collect();
    for _ in 0..20 {
        p.step();
    }
    assert_eq!(dav(&mut p, "MOVE", "d", "USB disk/d"), 503);
    let (status, body) = api(&mut p, "d", "USB disk/d", false);
    assert!(status == 503 && body.contains("\"too_many\""), "{body}");
    assert!(p.volume.stat("USB disk/d").is_err());
    // A rename moves no bytes.
    assert_eq!(dav(&mut p, "MOVE", "d", "e"), 201);
    for h in held {
        p.sockets.get_mut::<smoltcp::socket::tcp::Socket>(h).abort();
    }
    for _ in 0..20 {
        p.step();
    }
    assert_eq!(api(&mut p, "e", "USB disk/e", false).0, 200);
}

#[test]
fn the_room_is_that_of_the_folders_storage() {
    let mut p = pair();
    put(&mut p.volume, "USB disk/f", b"x");
    let disk = p.volume.info_at("USB disk");
    let memory = p.volume.info();
    for (query, info) in [
        ("", &memory),
        ("?path=USB%20disk", &disk),
        ("?path=USB%20disk%2Fsub", &disk),
    ] {
        let (status, body) = p.call("GET", &format!("/api/storage{query}"), b"");
        let want = format!("\"total\":{},\"free\":{}", info.total, info.free);
        assert!(status == 200 && body.contains(&want), "{query}: {body}");
    }
    let ask =
        "<D:propfind xmlns:D=\"DAV:\"><D:prop><D:quota-available-bytes/></D:prop></D:propfind>";
    for (path, info) in [("/dav/", &memory), ("/dav/USB%20disk/", &disk)] {
        let h = p.send(&request("PROPFIND", path, "Depth: 0\r\n", ask.as_bytes()));
        let body = String::from_utf8(p.drain(h)).unwrap();
        let want = format!(">{}</D:quota-available-bytes>", info.free);
        assert!(body.contains(&want), "{path}: {body}");
    }
}

#[test]
fn a_move_that_fails_leaves_the_source_and_no_half_target() {
    let mut p = pair();
    // Larger than the disk.
    put(&mut p.volume, "big", &made(36 << 20));
    assert_eq!(dav(&mut p, "MOVE", "big", "USB disk/big"), 507);
    assert!(p.volume.stat("big").is_ok() && p.volume.stat("USB disk/big").is_err());

    // The second file does not fit: nothing of the folder stays on the disk.
    p.volume.mkdir("d").unwrap();
    p.volume.rename("big", "d/z", false).unwrap();
    put(&mut p.volume, "d/a", b"small");
    assert_eq!(dav(&mut p, "MOVE", "d", "USB disk/d"), 507);
    assert!(p.volume.stat("d/a").is_ok() && p.volume.stat("d/z").is_ok());
    assert!(p.volume.stat("USB disk/d").is_err());
    no_leftovers(&p.volume);
    // And over a folder that is there, which stays as it was.
    tree(&mut p.volume, "USB disk/d");
    assert_eq!(dav(&mut p, "MOVE", "d", "USB disk/d"), 507);
    assert_eq!(read(&mut p.volume, "USB disk/d/sub/b").unwrap(), b"bb");
}

#[test]
fn a_model_in_use_is_not_moved() {
    let mut p = pair();
    put(&mut p.volume, "model", b"weights");
    let pin = p.volume.memory.pin("model").unwrap();
    assert_eq!(dav(&mut p, "MOVE", "model", "USB disk/model"), 423);
    assert!(p.volume.stat("USB disk/model").is_err());

    // Inside a folder it is found at the end: the new copy is taken back.
    p.volume.mkdir("d").unwrap();
    put(&mut p.volume, "d/w", b"weights");
    let inside = p.volume.memory.pin("d/w").unwrap();
    assert_eq!(dav(&mut p, "MOVE", "d", "USB disk/d"), 423);
    assert!(p.volume.stat("d/w").is_ok() && p.volume.stat("USB disk/d/w").is_err());
    drop((pin, inside));
}

#[test]
fn a_source_that_changes_during_a_move_is_kept() {
    let mut p = pair();
    p.volume.mkdir("d").unwrap();
    for name in ["d/a", "d/b", "d/c", "d/e"] {
        put(&mut p.volume, name, &made(2 << 20));
    }
    let extra = "Destination: /dav/USB%20disk/d\r\n";
    let h = p.send(&request("MOVE", "/dav/d", extra, b""));
    while p.volume.stat("USB disk/.bmllm-tmp-0").is_err() {
        p.step();
    }
    put(&mut p.volume, "d/new", b"late");
    assert_eq!(split(&p.drain(h)).unwrap().0, 423);
    assert_eq!(read(&mut p.volume, "d/new").unwrap(), b"late");
    assert_eq!(read(&mut p.volume, "d/a"), Some(made(2 << 20)));
    assert!(p.volume.stat("USB disk/d").is_err());
    no_leftovers(&p.volume);
}

#[test]
fn locks_hold_for_a_move_across() {
    let mut p = pair();
    tree(&mut p.volume, "d");
    // Long enough for a LOCK to get in between.
    put(&mut p.volume, "d/z", &made(20 << 20));
    let info = "<D:lockinfo xmlns:D=\"DAV:\"><D:lockscope><D:exclusive/></D:lockscope>\
                <D:locktype><D:write/></D:locktype></D:lockinfo>";
    let lock = request("LOCK", "/dav/d/sub/b", "", info.as_bytes());
    // Taken while the files go: found at the last step.
    let extra = "Destination: /dav/USB%20disk/d\r\n";
    let h = p.send(&request("MOVE", "/dav/d", extra, b""));
    while p.volume.stat("USB disk/.bmllm-tmp-0").is_err() {
        p.step();
    }
    let other = p.send(&lock);
    assert_eq!(split(&p.drain(other)).unwrap().0, 200);
    assert_eq!(split(&p.drain(h)).unwrap().0, 423);
    assert!(p.volume.stat("d/a").is_ok() && p.volume.stat("USB disk/d/a").is_err());
    // And one that is there already stops it at the start.
    assert_eq!(dav(&mut p, "MOVE", "d", "USB disk/e"), 423);
    assert!(p.volume.stat("USB disk/e").is_err());
}

#[test]
fn a_client_that_leaves_during_a_move_changes_nothing() {
    let mut p = pair();
    put(&mut p.volume, "f", &made(8 << 20));
    let extra = "Destination: /dav/USB%20disk/f\r\n";
    let h = p.send(&request("MOVE", "/dav/f", extra, b""));
    while p.volume.writes().is_empty() {
        p.step();
    }
    p.sockets.get_mut::<smoltcp::socket::tcp::Socket>(h).abort();
    for _ in 0..20 {
        p.step();
    }
    assert!(p.volume.stat("f").is_ok() && p.volume.stat("USB disk/f").is_err());
    no_leftovers(&p.volume);
}

#[test]
fn the_file_api_moves_across_too() {
    let mut p = pair();
    tree(&mut p.volume, "d");
    assert_eq!(api(&mut p, "d", "USB disk/d", false), (200, "{}".into()));
    assert!(p.volume.stat("d").is_err());
    assert_eq!(read(&mut p.volume, "USB disk/d/a"), Some(made(3 << 20)));
    assert_eq!(api(&mut p, "USB disk/d", "USB disk/in", false).0, 200);
    assert_eq!(api(&mut p, "USB disk/in", "d", false).0, 200);
    assert_eq!(read(&mut p.volume, "d/sub/b").unwrap(), b"bb");

    put(&mut p.volume, "f", b"new");
    put(&mut p.volume, "USB disk/f", b"old");
    let (status, body) = api(&mut p, "f", "USB disk/f", false);
    assert!(status == 409 && body.contains("\"exists\""), "{body}");
    assert_eq!(api(&mut p, "f", "USB disk/f", true).0, 200);
    assert_eq!(read(&mut p.volume, "USB disk/f").unwrap(), b"new");
    // Within the disk.
    assert_eq!(api(&mut p, "USB disk/f", "USB disk/g", false).0, 200);
    assert_eq!(api(&mut p, "USB disk/g", "USB disk/g", false).0, 200);
    assert_eq!(api(&mut p, "USB disk/g", "g", false).0, 200);
    assert_eq!(read(&mut p.volume, "g").unwrap(), b"new");
    assert_eq!(api(&mut p, "g", "USB disk/no/g", false).0, 409);
    assert_eq!(api(&mut p, "none", "USB disk/g", false).0, 404);
}

/// A disk that can be looked at from outside, and that begins to fail.
#[derive(Clone)]
struct Failing {
    disk: Arc<Mutex<RamDisk>>,
    /// Writes until it fails, and whether the first that fails is still done.
    left: Arc<Mutex<Option<(usize, bool)>>>,
}

impl BlockDevice for Failing {
    fn info(&self) -> BlockInfo {
        self.disk.lock().unwrap().info()
    }

    fn read_blocks(&mut self, lba: Lba, buf: &mut [u8]) -> Result<(), BlockError> {
        self.disk.lock().unwrap().read_blocks(lba, buf)
    }

    fn write_blocks(&mut self, lba: Lba, data: &[u8]) -> Result<(), BlockError> {
        let mut done = true;
        let mut fails = false;
        if let Some((left, last)) = &mut *self.left.lock().unwrap() {
            fails = *left == 0;
            done = !fails || std::mem::take(last);
            *left = left.saturating_sub(1);
        }
        if done {
            self.disk.lock().unwrap().write_blocks(lba, data)?;
        }
        if fails {
            return Err(BlockError::NotReady);
        }
        Ok(())
    }
}

#[test]
fn a_disk_that_fails_during_a_move_off_it_loses_nothing() {
    let (mut failed, mut worked) = (0, 0);
    for (what, inner) in [("f", ""), ("d", "/sub/b")] {
        for fail in (0..24).flat_map(|n| [(n, false), (n, true)]) {
            let mut disk = RamDisk::new(MIN_DISK).unwrap();
            format(&mut disk, "TEST").unwrap();
            let device = Failing {
                disk: Arc::new(Mutex::new(disk)),
                left: Arc::default(),
            };
            let mut owner = Owner::new();
            let attached = owner.attach(Box::new(device.clone()));
            attached.map_err(|e| e.0).unwrap();
            let memory = RamVolume::new(Limits::new(64 << 20));
            let disk = Some(owner);
            let mut p = Pair::with(0, Both { memory, disk });
            put(&mut p.volume, "USB disk/f", b"bb");
            p.volume.mkdir("USB disk/d").unwrap();
            p.volume.mkdir("USB disk/d/sub").unwrap();
            put(&mut p.volume, "USB disk/d/sub/b", b"bb");
            *device.left.lock().unwrap() = Some(fail);
            let extra = format!("Destination: /dav/{what}\r\n");
            let h = p.send(&request(
                "MOVE",
                &format!("/dav/USB%20disk/{what}"),
                &extra,
                b"",
            ));
            let status = split(&p.drain(h)).expect("an answer").0;
            *device.left.lock().unwrap() = None;
            // What another start of the phone would find on the disk.
            let there = DiskVolume::mount(Box::new(device.clone()), true).map_err(|e| e.0);
            let mut two = [0; 2];
            let path = format!("{what}{inner}");
            let kept = there.is_ok_and(|mut v| v.read_at(&path, 0, &mut two) == Ok(2));
            let copied = read(&mut p.volume, &path).as_deref() == Some(b"bb");
            assert!(
                copied || (kept && two == *b"bb"),
                "{what} {fail:?} {status}"
            );
            if status == 201 {
                worked += 1;
            } else {
                failed += 1;
            }
        }
    }
    // Both ends of the range were reached.
    assert!(failed > 0 && worked > 0, "{failed} {worked}");
}

/// Said before a byte of the file is sent, and in words that are not "no room".
#[test]
fn a_file_fat32_cannot_hold_is_refused_as_that_before_it_is_sent() {
    let mut p = pair();
    let body = br#"{"path":"USB disk/big","size":4294967296}"#;
    let (status, said) = p.call("POST", "/api/files/upload/init", body);
    assert_eq!(status, 413, "{said}");
    assert!(
        said.contains("\"too_large\"") && said.contains("FAT32"),
        "{said}"
    );
    // WebDAV: the head alone is answered.
    let head = format!(
        "PUT /dav/USB%20disk/big HTTP/1.1\r\nHost: 192.168.77.1\r\nX-Code: {}\r\n\
         Content-Length: 4294967296\r\nExpect: 100-continue\r\n\r\n",
        common::CODE
    );
    let (status, ..) = split(&{
        let h = p.send(head.as_bytes());
        p.drain(h)
    })
    .unwrap();
    assert_eq!(status, 413);
    no_leftovers(&p.volume);
}
