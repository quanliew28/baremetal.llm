//! The file API against a whole client stack and a small volume. HOST TESTED.

mod common;

use common::*;
use file_share::{Ownership, Volume};
use smoltcp::socket::tcp;

fn made(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i * 31 % 251) as u8).collect()
}

/// The number after `"name":`.
fn field(json: &str, name: &str) -> u64 {
    let after = json.split(&format!("\"{name}\":")).nth(1).expect(json);
    let end = after.find(|c: char| !c.is_ascii_digit()).unwrap();
    after[..end].parse().unwrap()
}

fn init(p: &mut Pair, path: &str, size: usize) -> u64 {
    let body = format!("{{\"path\":\"{path}\",\"size\":{size}}}");
    let (status, json) = p.call("POST", "/api/files/upload/init", body.as_bytes());
    assert_eq!(status, 200, "{json}");
    field(&json, "id")
}

fn chunk(id: u64, at: usize, data: &[u8]) -> Vec<u8> {
    let path = format!("/api/files/upload/chunk?id={id}&at={at}");
    request("PUT", &path, "", data)
}

fn written(p: &mut Pair) -> usize {
    let (status, json) = p.call("GET", "/api/transfers", b"");
    assert_eq!(status, 200);
    field(&json, "written") as usize
}

/// A head that announces more than is sent, so that the cable can be "pulled".
fn part_of(id: u64, at: usize, data: &[u8], sent: usize) -> Vec<u8> {
    let whole = chunk(id, at, data);
    let head = whole.len() - data.len();
    whole[..head + sent].to_vec()
}

fn cut(p: &mut Pair, h: smoltcp::iface::SocketHandle) {
    p.sockets.get_mut::<tcp::Socket>(h).abort();
    for _ in 0..10 {
        p.step();
    }
    p.sockets.remove(h);
}

#[test]
fn an_upload_that_is_cut_goes_on_where_it_stopped() {
    for lose in [0, 9] {
        let mut p = Pair::new(lose);
        let data = made(300_000);
        let id = init(&mut p, "big.bin", data.len());
        let mut x = 0x1234_5678u64;
        let mut at = 0;
        let mut cuts = 0;
        while at < data.len() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let n = (data.len() - at).min(1 + x as usize % 90_000);
            if x.is_multiple_of(3) {
                let h = p.send(&part_of(id, at, &data[at..at + n], x as usize % n));
                for _ in 0..30 {
                    p.step();
                }
                cut(&mut p, h);
                cuts += 1;
            } else {
                let h = p.send(&chunk(id, at, &data[at..at + n]));
                assert_eq!(p.finish(h).unwrap().0, 200);
            }
            let now = written(&mut p);
            assert!(now >= at && now <= at + n);
            at = now;
        }
        assert!(cuts > 0);
        assert!(p.volume.largest <= 32 * 1024, "only the socket's buffer");
        assert!(!p.server.transferring());
        let commit = format!(
            "{{\"id\":{id},\"sha256\":\"{:02x}{}\"}}",
            data.len() as u8,
            "0".repeat(62)
        );
        let (status, json) = p.call("POST", "/api/files/upload/commit", commit.as_bytes());
        assert_eq!((status, field(&json, "size")), (200, data.len() as u64));
        assert_eq!(p.volume.data("big.bin"), data);
    }
}

#[test]
fn pieces_must_follow_each_other_and_fit() {
    let mut p = Pair::new(0);
    let id = init(&mut p, "a", 10);
    let put = |p: &mut Pair, at, data: &[u8]| {
        let h = p.send(&chunk(id, at, data));
        p.finish(h).unwrap()
    };
    assert_eq!(put(&mut p, 1, b"x").0, 409);
    assert_eq!(put(&mut p, 0, b"0123456789a").0, 409);
    assert_eq!(written(&mut p), 0, "nothing of a piece that cannot fit");
    assert_eq!(put(&mut p, 0, b"01234").0, 200);
    assert!(put(&mut p, 0, b"01234").1.contains("\"bad_offset\""));
    // Not all there: no commit, and the write stays.
    let commit = format!("{{\"id\":{id}}}");
    let early = p.call("POST", "/api/files/upload/commit", commit.as_bytes());
    assert_eq!(early.0, 409);
    assert_eq!(put(&mut p, 5, b"56789").0, 200);
    let wrong = format!("{{\"id\":{id},\"sha256\":\"{}\"}}", "0".repeat(64));
    let (status, json) = p.call("POST", "/api/files/upload/commit", wrong.as_bytes());
    assert_eq!(status, 422, "{json}");
    for bad in ["{\"id\":1,\"sha256\":\"12\"}", "[]", "{}", "{\"id\":\"1\"}"] {
        assert_eq!(
            p.call("POST", "/api/files/upload/commit", bad.as_bytes()).0,
            400,
            "{bad}"
        );
    }
    assert_eq!(
        p.call("POST", "/api/files/upload/cancel", commit.as_bytes())
            .0,
        200
    );
    assert_eq!(p.call("GET", "/api/transfers", b"").1, "{\"transfers\":[]}");
    assert_eq!(put(&mut p, 0, b"x").0, 404);
    let h = p.send(&request(
        "PUT",
        "/api/files/upload/chunk?id=x&at=0",
        "",
        b"a",
    ));
    assert_eq!(p.finish(h).unwrap().0, 400);
}

#[test]
fn chunked_bodies_and_continue() {
    let mut p = Pair::new(7);
    let data = made(100_000);
    let id = init(&mut p, "c", data.len());
    let head = format!(
        "PUT /api/files/upload/chunk?id={id}&at=0 HTTP/1.1\r\nHost: 192.168.77.1\r\n\
         X-Code: {CODE}\r\nTransfer-Encoding: chunked\r\nExpect: 100-continue\r\n\r\n"
    );
    let h = p.send(head.as_bytes());
    let mut got = Vec::new();
    for _ in 0..500 {
        p.step();
        got.extend(p.read(h));
    }
    assert_eq!(got, b"HTTP/1.1 100 Continue\r\n\r\n");
    for piece in data.chunks(7001) {
        p.push(h, format!("{:x}\r\n", piece.len()).as_bytes());
        p.push(h, piece);
        p.push(h, b"\r\n");
    }
    p.push(h, b"0\r\n\r\n");
    assert_eq!(p.finish(h).unwrap(), (200, "{\"written\":100000}".into()));
    // A wrong code is told before the body is asked for.
    let h = p.send(head.replace(CODE, "000000").as_bytes());
    assert!(p.drain(h).starts_with(b"HTTP/1.1 401"));
    // Damage in the chunk sizes ends it.
    let id = init(&mut p, "d", 5);
    let h = p.send(head.replace("id=1", &format!("id={id}")).as_bytes());
    p.push(h, b"zz\r\n");
    let text = String::from_utf8(p.drain(h)).unwrap();
    assert!(text.contains("HTTP/1.1 400"), "{text}");
}

#[test]
fn ranges_etags_and_head() {
    let mut p = Pair::new(11);
    let data = made(200_000);
    p.volume.put("模型 1\"%.gguf", &data);
    let url = "/api/files/download?path=%E6%A8%A1%E5%9E%8B%201%22%25.gguf";
    let fetch = |p: &mut Pair, method: &str, extra: &str| {
        let h = p.send(&request(method, url, extra, b""));
        p.whole(h)
    };
    let (status, head, body) = fetch(&mut p, "GET", "");
    assert_eq!((status, body == data), (200, true));
    assert!(head.contains("Content-Length: 200000\r\n"));
    assert!(
        head.contains(
            "filename=\"__ 1__.gguf\"; filename*=UTF-8''%E6%A8%A1%E5%9E%8B%201%22%25.gguf\r\n"
        ),
        "{head}"
    );
    let tag = head
        .split("ETag: ")
        .nth(1)
        .unwrap()
        .split("\r\n")
        .next()
        .unwrap()
        .to_string();
    let (status, head, body) = fetch(&mut p, "HEAD", "Range: bytes=0-1\r\n");
    assert_eq!((status, body.len()), (200, 0));
    assert!(head.contains("Content-Length: 200000\r\n"));
    for (range, from, end) in [
        ("0-0", 0, 1),
        ("199999-", 199_999, 200_000),
        ("-3", 199_997, 200_000),
        ("100-70000", 100, 70_001),
    ] {
        let (status, head, body) = fetch(
            &mut p,
            "GET",
            &format!("Range: bytes={range}\r\nIf-Range: {tag}\r\n"),
        );
        assert_eq!((status, &body[..]), (206, &data[from..end]), "{range}");
        assert!(head.contains(&format!(
            "Content-Range: bytes {from}-{}/200000\r\n",
            end - 1
        )));
    }
    let (status, head, body) = fetch(&mut p, "GET", "Range: bytes=200000-\r\n");
    assert_eq!((status, body.len()), (416, 0));
    assert!(head.contains("Content-Range: bytes */200000\r\n"));
    let (status, _, body) = fetch(&mut p, "GET", "Range: bytes=5-9\r\nIf-Range: \"old\"\r\n");
    assert_eq!((status, body.len()), (200, 200_000));
    p.volume.put("empty", b"");
    let h = p.send(&request("GET", "/api/files/download?path=empty", "", b""));
    assert_eq!(p.whole(h).2, b"");
}

#[test]
fn a_file_that_changes_is_cut_off_not_mixed() {
    let mut p = Pair::new(0);
    p.volume.put("f", &made(500_000));
    let h = p.send(&request("GET", "/api/files/download?path=f", "", b""));
    for _ in 0..5 {
        p.step();
    }
    p.volume.put("f", &made(500_000));
    let (status, _, body) = p.whole(h);
    assert_eq!(status, 200);
    assert!(body.len() < 500_000);
}

#[test]
fn a_reader_that_stops_is_let_go_and_a_slow_one_is_not() {
    let mut p = Pair::new(0);
    p.volume.put("f", &made(400_000));
    let get = request("GET", "/api/files/download?path=f", "", b"");
    // Takes a little every five seconds: far over ten in all.
    let h = p.send(&get);
    let mut got = Vec::new();
    for _ in 0..12 {
        p.now += 5_000;
        for _ in 0..20 {
            p.step();
        }
        got.extend(p.read(h));
    }
    got.extend(p.drain(h));
    assert_eq!(split(&got).unwrap().2.len(), 400_000);
    // Takes nothing.
    let h = p.send(&get);
    for _ in 0..50 {
        p.step();
    }
    assert!(p.server.transferring());
    for _ in 0..1200 {
        p.step();
    }
    assert!(!p.server.transferring());
    p.sockets.remove(h);
}

#[test]
fn an_upload_may_take_long_while_bytes_come() {
    let mut p = Pair::new(0);
    let id = init(&mut p, "slow", 100);
    let data = made(100);
    let whole = chunk(id, 0, &data);
    let h = p.send(&whole[..whole.len() - 100]);
    for byte in data.chunks(10) {
        p.now += 9_000;
        p.push(h, byte);
        for _ in 0..10 {
            p.step();
        }
    }
    assert_eq!(p.finish(h).unwrap().0, 200);
    // And not without them.
    let id = init(&mut p, "stuck", 100);
    let h = p.send(&part_of(id, 0, &data, 5));
    for _ in 0..1200 {
        p.step();
    }
    assert!(!p.server.transferring());
    p.sockets.remove(h);
}

#[test]
fn folders_listing_in_pages_and_changes() {
    let mut p = Pair::new(0);
    let post = |p: &mut Pair, path: &str, body: &str| p.call("POST", path, body.as_bytes()).0;
    assert_eq!(post(&mut p, "/api/files/mkdir", "{\"path\":\"dir\"}"), 200);
    assert_eq!(post(&mut p, "/api/files/mkdir", "{\"path\":\"dir\"}"), 409);
    assert_eq!(
        post(&mut p, "/api/files/mkdir", "{\"path\":\"no/dir\"}"),
        409
    );
    for i in 0..205 {
        p.volume.put(&format!("dir/f{i:03}"), b"x");
    }
    let (status, first) = p.call("GET", "/api/files?path=dir", b"");
    assert_eq!(status, 200);
    assert_eq!(first.matches("\"name\"").count(), 200);
    assert!(first.ends_with("\"next\":\"f199\"}"), "{first}");
    let (_, rest) = p.call("GET", "/api/files?path=dir&after=f199", b"");
    assert_eq!(rest.matches("\"name\"").count(), 5);
    assert!(rest.ends_with("\"next\":null}"));
    assert_eq!(
        post(
            &mut p,
            "/api/files/rename",
            "{\"path\":\"dir/f000\",\"name\":\"é \\\" 1\"}"
        ),
        200
    );
    let (_, one) = p.call("GET", "/api/files/stat?path=dir%2F%C3%A9%20%22%201", b"");
    assert!(
        one.starts_with("{\"name\":\"é \\\" 1\",\"directory\":false,\"size\":1,"),
        "{one}"
    );
    assert_eq!(
        post(
            &mut p,
            "/api/files/rename",
            "{\"path\":\"dir/f001\",\"name\":\"a/b\"}"
        ),
        400
    );
    assert_eq!(
        post(
            &mut p,
            "/api/files/move",
            "{\"path\":\"dir/f001\",\"to\":\"top\"}"
        ),
        200
    );
    assert_eq!(
        post(
            &mut p,
            "/api/files/move",
            "{\"path\":\"dir/f002\",\"to\":\"top\"}"
        ),
        409
    );
    assert_eq!(
        post(
            &mut p,
            "/api/files/move",
            "{\"path\":\"dir/f002\",\"to\":\"top\",\"replace\":true}"
        ),
        200
    );
    assert_eq!(p.call("DELETE", "/api/files?path=dir", b"").0, 409);
    assert_eq!(p.call("DELETE", "/api/files?path=", b"").0, 400);
    p.volume.nodes.get_mut("top").unwrap().busy = true;
    assert_eq!(p.call("DELETE", "/api/files?path=top", b"").0, 423);
    assert_eq!(
        p.call("DELETE", "/api/files?path=dir&recursive=1", b"").0,
        200
    );
    assert_eq!(p.volume.nodes.len(), 1);
}

/// Every route of the file API, as `(method, target)`.
const ROUTES: [(&str, &str); 15] = [
    ("GET", "/api/storage"),
    ("GET", "/api/files?path="),
    ("GET", "/api/files/stat?path=a"),
    ("GET", "/api/files/download?path=a"),
    ("GET", "/api/transfers"),
    ("POST", "/api/files/ticket?path=a"),
    ("POST", "/api/files/upload/init"),
    ("PUT", "/api/files/upload/chunk?id=1&at=0"),
    ("POST", "/api/files/upload/commit"),
    ("POST", "/api/files/upload/cancel"),
    ("POST", "/api/files/mkdir"),
    ("POST", "/api/files/rename"),
    ("POST", "/api/files/move"),
    ("DELETE", "/api/files?path=a"),
    ("GET", "/dav/a"),
];

#[test]
fn every_route_needs_the_code_and_this_page() {
    let mut p = Pair::new(0);
    p.volume.put("a", b"abc");
    for (method, target) in ROUTES {
        for extra in ["", "X-Code: 000000\r\n"] {
            let head = format!("{method} {target} HTTP/1.1\r\nHost: 192.168.77.1\r\n{extra}Content-Length: 0\r\n\r\n");
            assert_eq!(p.ask(&head).0, 401, "{method} {target}");
            // Five wrong ones would pause it.
            p.now += 60_000;
            let h = p.send(&request("GET", "/api/storage", "", b""));
            assert_eq!(p.finish(h).unwrap().0, 200);
        }
        if method != "GET" {
            let foreign = request(method, target, "Origin: http://evil.example\r\n", b"{}");
            let h = p.send(&foreign);
            assert_eq!(p.finish(h).unwrap().0, 403, "{method} {target}");
        }
        let other = format!("{method} {target} HTTP/1.1\r\nHost: evil\r\nX-Code: {CODE}\r\nContent-Length: 0\r\n\r\n");
        assert_eq!(p.ask(&other).0, 421);
    }
    assert_eq!(p.volume.data("a"), b"abc");
    let ours = request(
        "POST",
        "/api/files/mkdir",
        "Origin: http://192.168.77.1\r\n",
        b"{\"path\":\"d\"}",
    );
    let h = p.send(&ours);
    assert_eq!(p.finish(h).unwrap().0, 200);
}

#[test]
fn a_ticket_downloads_its_own_file_only() {
    let mut p = Pair::new(0);
    p.volume.put("a", b"abc");
    p.volume.put("b", b"def");
    let (status, json) = p.call("POST", "/api/files/ticket?path=a", b"");
    assert_eq!(status, 200);
    let ticket = json.split('"').nth(3).unwrap().to_string();
    let get = |path: &str, t: &str| {
        format!(
            "GET /api/files/download?path={path}&ticket={t} HTTP/1.1\r\nHost: 192.168.77.1\r\n\r\n"
        )
    };
    assert_eq!(p.ask(&get("a", &ticket)), (200, "abc".into()));
    assert_eq!(p.ask(&get("b", &ticket)).0, 401);
    assert_eq!(p.ask(&get("a", "0000000000000000")).0, 401);
    // Only downloads.
    let stat = get("a", &ticket).replace("files/download", "files/stat");
    assert_eq!(p.ask(&stat).0, 401);
    p.now += 3_600_000;
    assert_eq!(p.ask(&get("a", &ticket)).0, 401);
}

#[test]
fn names_that_climb_out_are_refused() {
    let mut p = Pair::new(0);
    p.volume.put("a", b"abc");
    for path in [
        "..",
        "../a",
        "a/..",
        "%2e%2e",
        "%2E%2E%2Fa",
        "/a",
        "%2Fa",
        "a%2F%2Fb",
        "a%00",
        "a%5Cb",
        "c%3Ax",
        "%",
        "%g1",
        "%ff",
        "%c0%af",
        "a&path=b",
    ] {
        for route in ["files?path=", "files/stat?path=", "files/download?path="] {
            let (status, _) = p.call("GET", &format!("/api/{route}{path}"), b"");
            assert_eq!(status, 400, "{route}{path}");
        }
        assert_eq!(
            p.call("DELETE", &format!("/api/files?path={path}"), b"").0,
            400
        );
    }
    for path in ["..", "a/../b", "/a", "a\\u0000", "", "a\\\\b"] {
        let body = format!("{{\"path\":\"{path}\",\"size\":1}}");
        for route in ["upload/init", "mkdir"] {
            let (status, _) = p.call("POST", &format!("/api/files/{route}"), body.as_bytes());
            assert_eq!(status, 400, "{route} {path}");
        }
        let body = format!("{{\"path\":\"a\",\"to\":\"{path}\"}}");
        assert_eq!(
            p.call("POST", "/api/files/move", body.as_bytes()).0,
            400,
            "{path}"
        );
    }
    for name in ["..", ".", ""] {
        let body = format!("{{\"path\":\"a\",\"name\":\"{name}\"}}");
        assert_eq!(
            p.call("POST", "/api/files/rename", body.as_bytes()).0,
            400,
            "{name:?}"
        );
    }
    // Decoded once: this is a name with percent signs.
    assert_eq!(p.call("GET", "/api/files/stat?path=%252e%252e", b"").0, 404);
    assert_eq!(p.volume.nodes.len(), 1);
}

#[test]
fn a_full_volume_says_so() {
    let mut p = Pair::with(0, Mem::new(1000));
    let (status, json) = p.call(
        "POST",
        "/api/files/upload/init",
        b"{\"path\":\"a\",\"size\":1001}",
    );
    assert_eq!(status, 507, "{json}");
    assert_eq!(p.call("GET", "/api/transfers", b"").1, "{\"transfers\":[]}");
    assert_eq!(
        p.call("GET", "/api/storage", b"").1,
        "{\"label\":\"RAM\",\"total\":1000,\"free\":1000,\"state\":\"read_write\"}"
    );
    // A length that is not known in advance.
    let h = p.send(&request("PUT", "/dav/big", "", &made(5000)));
    assert_eq!(p.finish(h).unwrap().0, 507);
    let chunked = format!(
        "PUT /dav/big HTTP/1.1\r\nHost: 192.168.77.1\r\nX-Code: {CODE}\r\nTransfer-Encoding: chunked\r\n\r\n7d0\r\n{}\r\n0\r\n\r\n",
        "x".repeat(2000)
    );
    assert_eq!(p.ask(&chunked).0, 507);
    assert!(p.volume.writes().is_empty(), "nothing is kept");
}

#[test]
fn a_dav_upload_that_is_cut_leaves_nothing() {
    let mut p = Pair::new(0);
    p.volume.put("a", b"old");
    let whole = request("PUT", "/dav/a", "", &made(100_000));
    let h = p.send(&whole[..50_000]);
    for _ in 0..30 {
        p.step();
    }
    assert_eq!(p.volume.writes().len(), 1);
    cut(&mut p, h);
    assert_eq!((p.volume.writes().len(), p.volume.aborted), (0, 1));
    assert_eq!(p.volume.data("a"), b"old");
    let h = p.send(&whole);
    assert_eq!(p.finish(h).unwrap().0, 204);
    assert_eq!(p.volume.data("a"), made(100_000));
}

#[test]
fn a_volume_that_goes_away_is_told_to_every_route() {
    let mut p = Pair::new(0);
    p.volume.put("a", b"abc");
    for (lend, ownership, status) in [
        (Lend::Gone, Ownership::LocalReadWrite, 409),
        (Lend::Volume, Ownership::HostOwned, 423),
        (Lend::Volume, Ownership::Offline, 423),
    ] {
        p.lend = lend;
        p.volume.ownership = ownership;
        for (method, target) in ROUTES {
            let h = p.send(&request(method, target, "", b"{}"));
            assert_eq!(p.finish(h).unwrap().0, status, "{method} {target}");
        }
    }
    p.lend = Lend::Volume;
    p.volume.ownership = Ownership::LocalReadOnly;
    assert_eq!(
        p.call("GET", "/api/files/download?path=a", b""),
        (200, "abc".into())
    );
    assert!(p
        .call("GET", "/api/storage", b"")
        .1
        .contains("\"read_only\""));
    assert_eq!(p.call("DELETE", "/api/files?path=a", b"").0, 403);
}

#[test]
fn the_volume_goes_away_in_the_middle() {
    for (lend, ownership, status) in [
        (Lend::Gone, Ownership::LocalReadWrite, "409"),
        (Lend::Volume, Ownership::HostOwned, "423"),
    ] {
        let mut p = Pair::new(0);
        p.volume.put("down", &made(500_000));
        let id = init(&mut p, "up", 100_000);
        let data = made(100_000);
        let up = p.send(&part_of(id, 0, &data, 50_000));
        let down = p.send(&request("GET", "/api/files/download?path=down", "", b""));
        for _ in 0..5 {
            p.step();
        }
        p.lend = lend;
        p.volume.ownership = ownership;
        let text = String::from_utf8(p.drain(up)).unwrap();
        assert!(text.starts_with(&format!("HTTP/1.1 {status}")), "{text}");
        assert!(p.whole(down).2.len() < 500_000);
        assert!(!p.server.transferring());
    }
}

#[test]
fn requests_wait_while_the_volume_cannot_be_had() {
    let mut p = Pair::new(0);
    p.volume.put("a", &made(100_000));
    p.lend = Lend::Later;
    let h = p.send(&request("GET", "/api/files/download?path=a", "", b""));
    // Longer than the limit on progress: it is not the sender's fault.
    for _ in 0..1500 {
        p.step();
    }
    assert!(p.read(h).is_empty());
    // The page and the chat go on.
    assert_eq!(p.ask("GET / HTTP/1.1\r\nHost: 192.168.77.1\r\n\r\n").0, 200);
    p.lend = Lend::Volume;
    assert_eq!(p.whole(h).2.len(), 100_000);
}

#[test]
fn transfers_leave_room_for_the_chat() {
    let mut p = Pair::new(0);
    p.volume.put("a", &made(1 << 20));
    let get = request("GET", "/api/files/download?path=a", "", b"");
    let held: Vec<_> = (0..4).map(|_| p.send(&get)).collect();
    for _ in 0..30 {
        p.step();
    }
    let h = p.send(&get);
    assert_eq!(p.finish(h).unwrap().0, 503);
    assert_eq!(p.call("POST", "/api/stop", b"").0, 200);
    assert_eq!(p.call("GET", "/api/storage", b"").0, 200);
    for h in held {
        assert_eq!(p.whole(h).2.len(), 1 << 20);
    }
}

#[test]
fn head_of_the_page_and_what_has_no_head() {
    let mut p = Pair::new(0);
    let h = p.send(&request("HEAD", "/", "", b""));
    let (status, head, body) = p.whole(h);
    assert_eq!((status, body.len()), (200, 0));
    assert!(head.contains("Content-Security-Policy: default-src 'none'"));
    // No answer to HEAD has a body, whatever it says.
    p.volume.put("a", b"abc");
    for target in [
        "/api/storage",
        "/api/files?path=",
        "/api/files/stat?path=a",
        "/api/files/stat?path=none",
        "/api/transfers",
        "/api/models",
        "/dav/",
        "/dav/a",
        "/nothing",
    ] {
        let h = p.send(&request("HEAD", target, "", b""));
        let (status, _, body) = p.whole(h);
        assert_eq!(body.len(), 0, "{target} {status}");
    }
    let h = p.send(b"HEAD /api/storage HTTP/1.1\r\nHost: 192.168.77.1\r\n\r\n");
    assert_eq!(p.whole(h).2.len(), 0);
    let h = p.send(&request("HEAD", "/api/models", "", b""));
    assert_eq!(p.whole(h).0, 405);
    assert!(p.server.take().is_none());
}

#[test]
fn the_simple_dav_serves_the_same_files() {
    let mut p = Pair::new(0);
    p.volume.put("note.txt", b"hi");
    p.volume.put("é", b"e");
    assert_eq!(
        p.call("GET", "/dav/", b""),
        (200, "note.txt 2\né 1\n".into())
    );
    let (status, xml) = p.call("PROPFIND", "/dav/", b"");
    assert_eq!(status, 207);
    assert!(xml.contains("<D:href>/dav/note.txt</D:href>"));
    assert_eq!(p.call("PUT", "/dav/two", b"2").0, 201);
    assert_eq!(p.volume.data("two"), b"2");
    assert_eq!(p.call("PUT", "/dav/..", b"2").0, 400);
    assert_eq!(p.call("MKCOL", "/dav/x", b"").0, 201);
    assert_eq!(p.call("DELETE", "/dav/two", b"").0, 204);
    assert_eq!(p.call("DELETE", "/dav/two", b"").0, 404);
}

#[test]
fn polls_without_the_volume_do_not_keep_a_stalled_transfer() {
    let mut p = Pair::new(0);
    p.volume.put("f", &made(400_000));
    let down = p.send(&request("GET", "/api/files/download?path=f", "", b""));
    let id = init(&mut p, "up", 100);
    let up = p.send(&part_of(id, 0, &made(100), 5));
    for _ in 0..50 {
        p.step();
    }
    // As the kernel does: most polls are in the middle of an engine step.
    for i in 0..3000u32 {
        p.lend = if i.is_multiple_of(5) {
            Lend::Volume
        } else {
            Lend::Later
        };
        p.step();
    }
    assert!(!p.server.transferring());
    p.sockets.remove(down);
    p.sockets.remove(up);
}
