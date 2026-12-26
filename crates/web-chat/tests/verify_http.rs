//! The server's doors (HTTP-API.md, "Safety" and "Limits") and what a broken,
//! slow or second client can do to an upload. Against the real `RamVolume`.

mod common;

use common::{request, split, Pair, CODE};
use file_share::disk::{format, RamDisk, MIN_DISK};
use file_share::ram::{Limits, RamVolume};
use file_share::{Owner, Volume};
use smoltcp::iface::SocketHandle;
use smoltcp::socket::tcp;

const PAGE_ORIGIN: &str = "http://192.168.77.1";

fn volume() -> RamVolume {
    let mut v = RamVolume::new(Limits::new(8 << 20));
    v.mkdir("d").unwrap();
    for (path, data) in [("f", &b"file"[..]), ("d/g", b"inner")] {
        let id = v.create(path, Some(data.len() as u64), false).unwrap();
        v.write_at(id, 0, data).unwrap();
        v.commit(id, None).unwrap();
    }
    v
}

fn pair() -> Pair<RamVolume> {
    Pair::with(0, volume())
}

/// Everything a request could have changed.
fn state(v: &mut RamVolume) -> Vec<String> {
    let mut out = Vec::new();
    let mut dirs = vec![String::new()];
    while let Some(dir) = dirs.pop() {
        for e in v.list(&dir, None, 100).unwrap() {
            let path = match dir.as_str() {
                "" => e.name.clone(),
                _ => format!("{dir}/{}", e.name),
            };
            if e.directory {
                out.push(format!("{path}/"));
                dirs.push(path);
            } else {
                let mut data = vec![0; e.size as usize];
                v.read_at(&path, 0, &mut data).unwrap();
                out.push(format!("{path} {} {data:?}", e.version));
            }
        }
    }
    out.extend(v.writes().iter().map(|w| format!("{w:?}")));
    out.sort();
    out
}

/// Method, target, extra header lines and body of every route.
fn routes() -> Vec<(&'static str, &'static str, &'static str, &'static str)> {
    vec![
        ("GET", "/api/storage", "", ""),
        ("GET", "/api/files?path=", "", ""),
        ("GET", "/api/files/stat?path=f", "", ""),
        ("GET", "/api/files/download?path=f", "", ""),
        ("HEAD", "/api/files/download?path=f", "", ""),
        ("POST", "/api/files/ticket?path=f", "", ""),
        ("DELETE", "/api/files?path=f", "", ""),
        ("GET", "/api/transfers", "", ""),
        (
            "POST",
            "/api/files/upload/init",
            "",
            "{\"path\":\"n\",\"size\":1}",
        ),
        ("PUT", "/api/files/upload/chunk?id=1&at=0", "", "x"),
        ("POST", "/api/files/upload/commit", "", "{\"id\":1}"),
        ("POST", "/api/files/upload/cancel", "", "{\"id\":1}"),
        ("POST", "/api/files/mkdir", "", "{\"path\":\"n\"}"),
        (
            "POST",
            "/api/files/rename",
            "",
            "{\"path\":\"f\",\"name\":\"n\"}",
        ),
        (
            "POST",
            "/api/files/move",
            "",
            "{\"path\":\"f\",\"to\":\"d/f\"}",
        ),
        ("GET", "/api/chat?v=0&n=0&h=0", "", ""),
        ("POST", "/api/send", "", "hello"),
        ("POST", "/api/stop", "", ""),
        ("POST", "/api/new", "", ""),
        ("POST", "/api/speak", "", ""),
        ("GET", "/api/models", "", ""),
        ("GET", "/api/chats", "", ""),
        ("GET", "/api/said", "", ""),
        ("POST", "/api/model", "", "m"),
        ("POST", "/api/open", "", "1"),
        ("POST", "/api/picture?w=1&h=1&at=0", "", "rgb"),
        ("POST", "/api/sound?n=1&at=0", "", "ab"),
        ("GET", "/api/disk", "", ""),
        ("POST", "/api/disk", "", "reformat"),
        ("GET", "/api/nothing", "", ""),
        ("GET", "/dav/f", "", ""),
        ("HEAD", "/dav/f", "", ""),
        ("OPTIONS", "/dav/", "", ""),
        ("PROPFIND", "/dav/", "Depth: 1\r\n", ""),
        ("PROPPATCH", "/dav/f", "", ""),
        ("PUT", "/dav/n", "", "x"),
        ("DELETE", "/dav/f", "", ""),
        ("MKCOL", "/dav/n", "", ""),
        (
            "COPY",
            "/dav/f",
            "Destination: http://192.168.77.1/dav/n\r\n",
            "",
        ),
        (
            "MOVE",
            "/dav/f",
            "Destination: http://192.168.77.1/dav/n\r\n",
            "",
        ),
        ("LOCK", "/dav/f", "", ""),
        ("UNLOCK", "/dav/f", "Lock-Token: <x>\r\n", ""),
    ]
}

fn built(method: &str, target: &str, headers: &str, body: &str) -> Vec<u8> {
    let length = match (method, body) {
        ("POST" | "PUT", _) => format!("Content-Length: {}\r\n", body.len()),
        (_, "") => String::new(),
        _ => format!("Content-Length: {}\r\n", body.len()),
    };
    format!("{method} {target} HTTP/1.1\r\n{headers}{length}\r\n{body}").into_bytes()
}

/// The status a request gets, and that it did nothing.
fn refused(headers: &str, route: (&str, &str, &str, &str)) -> u16 {
    let (method, target, extra, body) = route;
    let mut p = pair();
    // An upload for the upload routes to aim at.
    let id = p.volume.create("up", Some(1), false).unwrap();
    let before = state(&mut p.volume);
    let target = target.replace("id=1", &format!("id={}", id.0));
    let body = body.replace("\"id\":1", &format!("\"id\":{}", id.0));
    let headers = format!("{headers}{extra}");
    let h = p.send(&built(method, &target, &headers, &body));
    let (status, ..) = p.whole(h);
    assert_eq!(state(&mut p.volume), before, "{method} {target} {headers}");
    assert!(
        p.server.take().is_none(),
        "{method} {target} reached the chat"
    );
    assert!(!p.server.stop_asked(), "{method} {target}");
    status
}

/// So that the refusals below are refusals of requests that would be taken.
#[test]
fn the_same_routes_are_let_in_with_the_code_and_the_pages_origin() {
    for (method, target, extra, body) in routes() {
        let mut p = pair();
        let headers =
            format!("Host: 192.168.77.1\r\nX-Code: {CODE}\r\nOrigin: {PAGE_ORIGIN}\r\n{extra}");
        let h = p.send(&built(method, target, &headers, body));
        for _ in 0..50 {
            p.step();
        }
        // The chat answers its own routes; the harness has no chat.
        if p.server.take().is_some() || p.server.waiting() {
            p.sockets.remove(h);
            continue;
        }
        let status = p.whole(h).0;
        assert!(
            ![401, 403, 421, 429].contains(&status),
            "{method} {target}: {status}"
        );
    }
}

#[test]
fn no_route_works_without_the_code_or_with_a_wrong_one() {
    let basic = "Authorization: Basic dXNiOjAwMDAwMA==\r\n"; // usb:000000
    for route in routes() {
        let host = "Host: 192.168.77.1\r\n";
        assert_eq!(refused(host, route), 401, "{route:?}");
        let wrong = format!("{host}X-Code: 000000\r\n");
        assert_eq!(refused(&wrong, route), 401, "{route:?}");
        let wrong = format!("{host}{basic}");
        assert_eq!(refused(&wrong, route), 401, "{route:?}");
        // The right code with more or less of it.
        for code in [&CODE[..5], "3141590", ""] {
            let near = format!("{host}X-Code: {code}\r\n");
            assert_eq!(refused(&near, route), 401, "{route:?} {code:?}");
        }
    }
}

#[test]
fn no_route_works_under_another_host_name() {
    for route in routes() {
        for host in [
            "",
            "Host: evil.example\r\n",
            "Host: 192.168.77.1.evil.example\r\n",
            "Host: 192.168.77.1:8080\r\n",
            "Host: 192.168.77.2\r\n",
            "Host:\r\n",
        ] {
            let headers = format!("{host}X-Code: {CODE}\r\n");
            assert_eq!(refused(&headers, route), 421, "{route:?} {host:?}");
        }
    }
}

#[test]
fn no_change_is_taken_from_a_foreign_page() {
    for route in routes() {
        if matches!(route.0, "GET" | "HEAD" | "OPTIONS" | "PROPFIND") {
            continue;
        }
        for origin in [
            "null",
            "http://evil.example",
            "https://192.168.77.1",
            "http://192.168.77.1.evil.example",
            "http://192.168.77.1:81",
            "",
        ] {
            let headers = format!("Host: 192.168.77.1\r\nX-Code: {CODE}\r\nOrigin: {origin}\r\n");
            assert_eq!(refused(&headers, route), 403, "{route:?} {origin:?}");
        }
    }
}

#[test]
fn a_ticket_opens_its_own_file_only() {
    let mut p = pair();
    let (status, body) = p.call("POST", "/api/files/ticket?path=f", b"");
    assert_eq!(status, 200);
    let ticket = body.split('"').nth(3).unwrap().to_string();
    let get = |p: &mut Pair<RamVolume>, method: &str, target: String| {
        let h = p.send(&built(method, &target, "Host: 192.168.77.1\r\n", ""));
        p.whole(h).0
    };
    let base = "/api/files/download?path=";
    assert_eq!(get(&mut p, "GET", format!("{base}f&ticket={ticket}")), 200);
    assert_eq!(
        get(&mut p, "GET", format!("{base}d/g&ticket={ticket}")),
        401
    );
    assert_eq!(get(&mut p, "GET", format!("{base}f&ticket={ticket}0")), 401);
    let stat = format!("/api/files/stat?path=f&ticket={ticket}");
    assert_eq!(get(&mut p, "GET", stat), 401);
    let remove = format!("/api/files?path=f&ticket={ticket}");
    assert_eq!(get(&mut p, "DELETE", remove), 401);
    assert!(p.volume.stat("f").is_ok());
}

/// Send what there is, then end the sending side, and let the server see it.
fn cut(p: &mut Pair<RamVolume>, bytes: &[u8]) -> Vec<u8> {
    let h = p.send(bytes);
    for _ in 0..20 {
        p.step();
    }
    p.sockets.get_mut::<tcp::Socket>(h).close();
    let mut got = Vec::new();
    for _ in 0..1200 {
        p.step();
        got.extend(p.read(h));
        if !p.sockets.get_mut::<tcp::Socket>(h).may_recv() {
            break;
        }
    }
    p.sockets.get_mut::<tcp::Socket>(h).abort();
    for _ in 0..3 {
        p.step();
    }
    p.sockets.remove(h);
    got
}

#[test]
fn a_request_cut_at_any_byte_changes_nothing() {
    let with = |method: &str, target: &str, extra: &str, body: &str| {
        request(method, target, extra, body.as_bytes())
    };
    let requests = [
        with("DELETE", "/api/files?path=f", "", ""),
        with(
            "POST",
            "/api/files/upload/init",
            "",
            "{\"path\":\"n\",\"size\":9}",
        ),
        with("POST", "/api/files/mkdir", "", "{\"path\":\"n\"}"),
        with(
            "POST",
            "/api/files/rename",
            "",
            "{\"path\":\"f\",\"name\":\"n\"}",
        ),
        with(
            "POST",
            "/api/files/move",
            "",
            "{\"path\":\"f\",\"to\":\"d/n\"}",
        ),
        with("PUT", "/dav/f", "", "replaced!"),
        with("PUT", "/dav/new", "", "created"),
        with("DELETE", "/dav/d", "", ""),
        with(
            "MOVE",
            "/dav/f",
            "Destination: http://192.168.77.1/dav/n\r\n",
            "",
        ),
        format!(
            "PUT /dav/c HTTP/1.1\r\nHost: 192.168.77.1\r\nX-Code: {CODE}\r\n\
             Transfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n2\r\nde\r\n0\r\n\r\n"
        )
        .into_bytes(),
    ];
    for full in requests {
        let mut p = pair();
        let before = state(&mut p.volume);
        for n in 0..full.len() {
            cut(&mut p, &full[..n]);
            let text = String::from_utf8_lossy(&full[..n]).into_owned();
            assert_eq!(state(&mut p.volume), before, "cut at {n}: {text:?}");
        }
        // And the whole of it does something: the cuts were of a real request.
        let h = p.send(&full);
        let status = p.whole(h).0;
        assert!((200..300).contains(&status), "{status}");
        assert_ne!(state(&mut p.volume), before);
    }
}

#[test]
fn an_upload_piece_cut_at_any_byte_keeps_a_true_prefix() {
    let data: Vec<u8> = (0..40u8).collect();
    let mut p = pair();
    let init = "{\"path\":\"up\",\"size\":40}";
    assert_eq!(
        p.call("POST", "/api/files/upload/init", init.as_bytes()).0,
        200
    );
    let id = p.volume.writes()[0].id;
    let mut written = 0;
    // Each time: resume, and lose the line after one more byte of body.
    while written < data.len() {
        let target = format!("/api/files/upload/chunk?id={}&at={written}", id.0);
        let full = request("PUT", &target, "", &data[written..]);
        let head = full.len() - (data.len() - written);
        cut(&mut p, &full[..head + 1]);
        let now = p.volume.progress(id).unwrap().written as usize;
        assert!(
            now == written || now == written + 1,
            "{now} after {written}"
        );
        written = now.max(written);
        if written == 0 {
            panic!("a byte that arrived before the cut is never kept");
        }
    }
    let body = format!("{{\"id\":{}}}", id.0);
    assert_eq!(
        p.call("POST", "/api/files/upload/commit", body.as_bytes())
            .0,
        200
    );
    let mut got = vec![0; 40];
    p.volume.read_at("up", 0, &mut got).unwrap();
    assert_eq!(got, data);
}

fn answer(p: &mut Pair<RamVolume>, h: SocketHandle) -> u16 {
    p.whole(h).0
}

#[test]
fn two_clients_on_one_upload_never_mix_at_one_offset() {
    let mut p = pair();
    let id = p.volume.create("up", Some(20), false).unwrap();
    let target = format!("/api/files/upload/chunk?id={}&at=0", id.0);
    let (a, b) = (
        request("PUT", &target, "", &[b'a'; 20]),
        request("PUT", &target, "", &[b'b'; 20]),
    );
    let head = a.len() - 20;
    // Both heads are accepted before either has sent a byte.
    let one = p.send(&a[..head]);
    let two = p.send(&b[..head]);
    for _ in 0..10 {
        p.step();
    }
    p.push(one, &a[head..head + 10]);
    for _ in 0..10 {
        p.step();
    }
    p.push(two, &b[head..]);
    assert_eq!(answer(&mut p, two), 409);
    p.push(one, &a[head + 10..]);
    assert_eq!(answer(&mut p, one), 200);
    p.volume.commit(id, None).unwrap();
    let mut got = [0; 20];
    p.volume.read_at("up", 0, &mut got).unwrap();
    assert_eq!(got, [b'a'; 20]);
}

#[test]
fn cancel_and_commit_under_a_running_piece() {
    let mut p = pair();
    let id = p.volume.create("up", Some(20), false).unwrap();
    let target = format!("/api/files/upload/chunk?id={}&at=0", id.0);
    let full = request("PUT", &target, "", &[7; 20]);
    let one = p.send(&full[..full.len() - 10]);
    for _ in 0..10 {
        p.step();
    }
    let body = format!("{{\"id\":{}}}", id.0);
    let commit = p.call("POST", "/api/files/upload/commit", body.as_bytes());
    assert_eq!(commit.0, 409, "half a file was committed: {commit:?}");
    assert!(p.volume.stat("up").is_err());
    assert_eq!(
        p.call("POST", "/api/files/upload/cancel", body.as_bytes())
            .0,
        200
    );
    let next = p.volume.create("other", Some(20), false).unwrap();
    assert_ne!(next, id);
    p.push(one, &full[full.len() - 10..]);
    assert_eq!(answer(&mut p, one), 404);
    assert_eq!(p.volume.progress(next).unwrap().written, 0);
}

fn wait(p: &mut Pair<RamVolume>, ms: u64) {
    for _ in 0..ms / 10 {
        p.step();
    }
}

#[test]
fn a_body_of_one_byte_a_second_is_taken() {
    let mut p = pair();
    let full = request("PUT", "/dav/slow", "", b"thirty bytes at one a second!!");
    let h = p.send(&full[..full.len() - 30]);
    for byte in &full[full.len() - 30..] {
        wait(&mut p, 1000);
        p.push(h, &[*byte]);
    }
    assert_eq!(answer(&mut p, h), 201);
    assert_eq!(p.volume.stat("slow").unwrap().size, 30);
}

#[test]
fn a_head_of_one_byte_a_second_is_cut_after_ten_seconds() {
    let mut p = pair();
    let full = request("DELETE", "/api/files?path=f", "", b"");
    let h = p.send(&full[..1]);
    let start = p.now;
    for byte in &full[1..] {
        wait(&mut p, 1000);
        if !p.sockets.get_mut::<tcp::Socket>(h).may_send() {
            break;
        }
        p.push(h, &[*byte]);
    }
    assert!(!p.sockets.get_mut::<tcp::Socket>(h).may_recv());
    assert!(p.now - start < 13_000, "{} ms", p.now - start);
    assert!(p.volume.stat("f").is_ok());
}

#[test]
fn ten_that_never_finish_do_not_keep_the_server() {
    // Heads that stop, with no code at all; then bodies that stop.
    for body in [false, true] {
        let mut p = pair();
        let before = state(&mut p.volume);
        let held: Vec<SocketHandle> = (0..10)
            .map(|n| match body {
                false => p.send(b"GET /api/storage HTTP/1.1\r\n"),
                true => {
                    let full = request("PUT", &format!("/dav/x{n}"), "", &[1; 100]);
                    p.send(&full[..full.len() - 50])
                }
            })
            .collect();
        wait(&mut p, 100);
        let writes = p.volume.writes().len();
        assert!(writes <= 4, "{writes} files at once");
        wait(&mut p, 12_000);
        for h in held {
            p.sockets.get_mut::<tcp::Socket>(h).abort();
        }
        wait(&mut p, 11_000);
        assert_eq!(state(&mut p.volume), before, "body={body}");
        let h = p.send(&request("GET", "/api/storage", "", b""));
        let got = p.drain(h);
        assert_eq!(split(&got).map(|a| a.0), Some(200), "body={body}");
    }
}

/// An upload of one client, the disk to the computer and back, and then
/// another client's upload: the first client's number now names the second's.
#[test]
fn a_client_cannot_write_into_an_upload_made_after_the_hand_over() {
    let mut disk = RamDisk::new(MIN_DISK).unwrap();
    format(&mut disk, "VERIFY").unwrap();
    let mut owner = Owner::new();
    owner.attach(Box::new(disk)).map_err(|e| e.0).unwrap();
    let mut p = Pair::with(0, owner);
    let init = |p: &mut Pair<Owner>, name: &str| {
        let body = format!("{{\"path\":\"{name}\",\"size\":5}}");
        let (status, text) = p.call("POST", "/api/files/upload/init", body.as_bytes());
        assert_eq!(status, 200, "{text}");
        p.volume.writes()[0].id.0
    };
    let alice = init(&mut p, "alice");
    let medium = p.volume.export(true).unwrap();
    p.volume.import(medium, true).map_err(|e| e.0).unwrap();
    let bob = init(&mut p, "bob");
    let target = format!("/api/files/upload/chunk?id={alice}&at=0");
    let h = p.send(&request("PUT", &target, "", b"ALICE"));
    let status = p.whole(h).0;
    assert_eq!(status, 404, "bob's upload is {bob}, alice's was {alice}");
}
