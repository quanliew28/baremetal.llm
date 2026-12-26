//! What a connection that is lost leaves behind above the USB driver. The
//! computer does not close its connections: it stops answering, and comes back
//! at another address. And the USB disk goes to the computer under a request.

mod common;

use common::{request, Pair};
use file_share::both::Both;
use file_share::disk::{format, RamDisk, MIN_DISK};
use file_share::ram::{Limits, RamVolume};
use file_share::{Owner, Volume};
use web_chat::Ask;

fn both() -> Both {
    let mut disk = RamDisk::new(MIN_DISK).unwrap();
    format(&mut disk, "TEST").unwrap();
    let mut owner = Owner::new();
    owner.attach(Box::new(disk)).map_err(|e| e.0).unwrap();
    Both {
        memory: RamVolume::new(Limits::new(32 << 20)),
        disk: Some(owner),
    }
}

fn put(v: &mut Both, path: &str, data: &[u8]) {
    let id = v.create(path, Some(data.len() as u64), true).unwrap();
    v.write_at(id, 0, data).unwrap();
    v.commit(id, None).unwrap();
}

fn give(p: &mut Pair<Both>) {
    let medium = p.volume.disk.as_mut().unwrap().export(false).unwrap();
    // The server goes on while the computer has the disk.
    p.pass(200);
    let owner = p.volume.disk.as_mut().unwrap();
    owner.import(medium, true).map_err(|e| e.0).unwrap();
    p.pass(200);
}

/// Every name in the tree, with each file's bytes.
fn tree(v: &mut Both) -> Vec<String> {
    let mut out = Vec::new();
    let mut folders = vec![String::new()];
    while let Some(folder) = folders.pop() {
        for e in v.list(&folder, None, 1000).unwrap() {
            let path = match folder.as_str() {
                "" => e.name.clone(),
                _ => format!("{folder}/{}", e.name),
            };
            if e.directory {
                out.push(format!("{path}/"));
                folders.push(path);
            } else {
                let mut data = vec![0; e.size as usize];
                let mut at = 0;
                while at < data.len() {
                    at += v.read_at(&path, at as u64, &mut data[at..]).unwrap();
                }
                let sum: u64 = data.iter().map(|&b| u64::from(b)).sum();
                out.push(format!("{path} {} {sum}", e.size));
            }
        }
    }
    out.sort();
    out
}

const LOCK: &[u8] = b"<D:lockinfo xmlns:D=\"DAV:\"><D:lockscope><D:exclusive/></D:lockscope>\
    <D:locktype><D:write/></D:locktype></D:lockinfo>";

fn status(p: &mut Pair<Both>, method: &str, path: &str, body: &[u8]) -> u16 {
    let h = p.send(&request(method, path, "", body));
    p.whole(h).0
}

#[test]
fn a_lock_on_the_disk_does_not_outlive_the_hand_over() {
    let mut p = Pair::with(0, both());
    put(&mut p.volume, "USB disk/f", b"old");
    put(&mut p.volume, "m", b"old");
    assert_eq!(status(&mut p, "LOCK", "/dav/USB%20disk/f", LOCK), 200);
    assert_eq!(status(&mut p, "LOCK", "/dav/m", LOCK), 200);
    assert_eq!(status(&mut p, "PUT", "/dav/USB%20disk/f", b"new"), 423);
    give(&mut p);
    // The token is with a computer that may never be back.
    assert_eq!(status(&mut p, "PUT", "/dav/USB%20disk/f", b"new"), 204);
    // The memory did not go away, and nor did its locks.
    assert_eq!(status(&mut p, "PUT", "/dav/m", b"new"), 423);
}

#[test]
fn a_folder_copy_broken_off_by_a_hand_over_leaves_nothing_on_the_disk() {
    let mut p = Pair::with(0, both());
    p.volume.mkdir("d").unwrap();
    // Folders only: then no file is open between two steps, and the disk can
    // be given away in the middle.
    for n in 0..200 {
        p.volume.mkdir(&format!("d/{n:03}")).unwrap();
    }
    let extra = "Destination: /dav/USB%20disk/d\r\n";
    let h = p.send(&request("COPY", "/dav/d", extra, b""));
    while p.volume.list("USB disk", None, 9).unwrap().is_empty() {
        p.step();
    }
    let medium = p.volume.disk.as_mut().unwrap().export(false).unwrap();
    let answer = p.whole(h).0;
    assert!(answer >= 400, "{answer}");
    let owner = p.volume.disk.as_mut().unwrap();
    owner.import(medium, true).map_err(|e| e.0).unwrap();
    p.pass(200);
    assert_eq!(p.volume.list("USB disk", None, 9).unwrap(), []);
}

#[test]
fn a_picture_that_was_never_sent_is_not_held_for_ever() {
    let mut p = Pair::with(0, both());
    assert_eq!(
        status(&mut p, "POST", "/api/picture?w=2&h=1&at=0", b"abc"),
        200
    );
    p.pass(90_000);
    // What came before is gone: the next piece has nothing to follow.
    assert_eq!(
        status(&mut p, "POST", "/api/picture?w=2&h=1&at=3", b"def"),
        409
    );
    // One that goes on in time is kept.
    assert_eq!(
        status(&mut p, "POST", "/api/picture?w=2&h=1&at=0", b"abc"),
        200
    );
    p.pass(30_000);
    assert_eq!(
        status(&mut p, "POST", "/api/picture?w=2&h=1&at=3", b"def"),
        200
    );
    let _h = p.send(&request("POST", "/api/send?with=1", "", b"look"));
    p.pass(200);
    assert!(matches!(p.server.take(), Some((_, Ask::Send(_, Some(_))))));
}

/// A request and the files it starts with.
fn requests() -> Vec<(&'static str, Vec<u8>)> {
    let to = |to: &str| format!("Destination: /dav/{to}\r\n");
    let body = vec![b'x'; 300_000];
    let plain = |name, method: &str, path: &str, extra: &str, body: &[u8]| {
        (name, request(method, path, extra, body))
    };
    vec![
        plain("put", "PUT", "/dav/big", "", &body),
        plain("put on disk", "PUT", "/dav/USB%20disk/big", "", &body),
        plain(
            "chunk",
            "PUT",
            "/api/files/upload/chunk?id=ID&at=0",
            "",
            &body,
        ),
        plain("download", "GET", "/api/files/download?path=big", "", b""),
        plain("dav get", "GET", "/dav/USB%20disk/big", "", b""),
        plain("copy tree", "COPY", "/dav/d", &to("USB%20disk/d2"), b""),
        plain("copy over", "COPY", "/dav/d", &to("e"), b""),
        plain("move across", "MOVE", "/dav/d", &to("USB%20disk/d3"), b""),
        plain("move back", "MOVE", "/dav/USB%20disk/d", &to("d4"), b""),
        plain("propfind", "PROPFIND", "/dav/", "Depth: 1\r\n", b""),
        plain("lock", "LOCK", "/dav/big", "", LOCK),
        plain("ticket", "POST", "/api/files/ticket?path=big", "", b""),
        plain("poll", "GET", "/api/chat?v=0", "", b""),
    ]
}

fn start() -> Pair<Both> {
    let mut p = Pair::with(0, both());
    let data: Vec<u8> = (0..1usize << 20).map(|i| (i % 251) as u8).collect();
    put(&mut p.volume, "big", &data);
    put(&mut p.volume, "USB disk/big", &data);
    for folder in ["d", "e", "USB disk/d"] {
        p.volume.mkdir(folder).unwrap();
        for n in 0..3 {
            put(&mut p.volume, &format!("{folder}/{n}"), &data[..256 << 10]);
        }
    }
    p
}

/// A request is cut off without a word at many points: while it is sent, and
/// while it is answered. Nothing half done stays, and nothing stays taken.
#[test]
fn a_computer_that_vanishes_leaves_nothing_half_done_or_taken() {
    for (name, mut full) in requests() {
        for polls in [0, 1, 2, 3, 5, 9, 17, 40] {
            let mut p = start();
            let before = tree(&mut p.volume);
            if name == "chunk" {
                let id = p.volume.create("up", Some(300_000), false).unwrap();
                let text = String::from_utf8(full.clone()).unwrap();
                full = text.replace("ID", &id.0.to_string()).into_bytes();
            }
            // What a run to the end makes of the files.
            let h = p.open();
            let sent = full.len().min(60_000);
            p.sockets
                .get_mut::<smoltcp::socket::tcp::Socket>(h)
                .send_slice(&full[..sent])
                .unwrap();
            for _ in 0..polls {
                p.step();
            }
            p.vanish(h, 9);
            // Longer than every limit on a silent connection, and a job ends.
            p.pass(20_000);
            assert!(!p.server.transferring(), "{name} after {polls}");
            let after = tree(&mut p.volume);
            for path in &after {
                assert!(!path.contains(".bmllm"), "{name} after {polls}: {path}");
            }
            // Only the upload that can be taken up again stays open.
            let open = p.volume.writes().len();
            assert_eq!(open, usize::from(name == "chunk"), "{name} after {polls}");
            // Each thing is as it was or as it would be at the end, never cut.
            for folder in ["d/", "USB disk/d/", "e/"] {
                let count = after.iter().filter(|l| l.starts_with(folder)).count();
                assert!(count == 0 || count == 4, "{name} after {polls}: {after:?}");
            }
            for file in ["big ", "USB disk/big "] {
                let kept = |t: &[String]| t.iter().find(|l| l.starts_with(file)).cloned();
                let now = kept(&after);
                let new = name.starts_with("put")
                    && now.as_deref().is_some_and(|l| l.contains(" 300000 "));
                assert!(now == kept(&before) || new, "{name} after {polls}: {now:?}");
            }
            // All ten connections are free for the computer that came back.
            let mut held: Vec<_> = (0..10).map(|_| p.open()).collect();
            let last = held.pop().unwrap();
            p.push(last, &request("GET", "/api/storage", "", b""));
            assert_eq!(p.whole(last).0, 200, "{name} after {polls}");
        }
    }
}
