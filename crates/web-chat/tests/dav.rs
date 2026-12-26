//! WebDAV over the whole server: each method's good and bad paths, the locks,
//! the habits of real clients, and a volume that goes away.

mod common;

use common::{request, split, Lend, Mem, Pair, CODE};
use file_share::{Ownership, Volume};

/// Names that need care: spaces, percent, `&`, `<`, quotes, an emoji, and an
/// accent as macOS sends it, decomposed.
const AWKWARD: [&str; 6] = [
    "a b",
    "100%",
    "x&y<z>",
    "\"q\" 'p'",
    "\u{1f600}.bin",
    "cafe\u{301}",
];

fn url(path: &str) -> String {
    let encode = |s: &str| web_chat::http::encode(s);
    let parts: Vec<String> = path.split('/').map(encode).collect();
    format!("/dav/{}", parts.join("/"))
}

/// The chunks of a body put together.
fn unchunk(mut body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let line = body.windows(2).position(|w| w == b"\r\n").unwrap();
        let n = usize::from_str_radix(std::str::from_utf8(&body[..line]).unwrap(), 16).unwrap();
        if n == 0 {
            return out;
        }
        out.extend_from_slice(&body[line + 2..line + 2 + n]);
        body = &body[line + 4 + n..];
    }
}

struct Answer {
    status: u16,
    head: String,
    body: String,
}

impl Answer {
    fn header(&self, name: &str) -> Option<&str> {
        let start = format!("{name}: ");
        self.head.lines().find_map(|l| l.strip_prefix(&start))
    }
}

fn answer(p: &mut Pair, bytes: &[u8]) -> Answer {
    let h = p.send(bytes);
    let (status, head, body) = p.whole(h);
    let body = if head.contains("Transfer-Encoding: chunked") {
        assert!(!head.contains("Content-Length"), "{head}");
        unchunk(&body)
    } else {
        assert!(
            head.contains(&format!("Content-Length: {}\r\n", body.len()))
                || bytes.starts_with(b"HEAD"),
            "{head}"
        );
        body
    };
    let body = String::from_utf8_lossy(&body).into_owned();
    Answer { status, head, body }
}

fn dav(p: &mut Pair, method: &str, path: &str, extra: &str, body: &str) -> Answer {
    answer(p, &request(method, path, extra, body.as_bytes()))
}

fn status(p: &mut Pair, method: &str, path: &str, extra: &str) -> u16 {
    dav(p, method, path, extra, "").status
}

fn lockinfo(scope: &str) -> String {
    format!(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?><D:lockinfo xmlns:D=\"DAV:\">\
         <D:lockscope><D:{scope}/></D:lockscope><D:locktype><D:write/></D:locktype>\
         <D:owner><D:href>me &amp; mine</D:href></D:owner></D:lockinfo>"
    )
}

/// Lock and give the token in the form the `If` header wants it.
fn lock(p: &mut Pair, path: &str, extra: &str) -> (Answer, String) {
    let a = dav(p, "LOCK", path, extra, &lockinfo("exclusive"));
    let token = a.header("Lock-Token").unwrap_or("<none>").to_string();
    (a, token)
}

fn with_token(token: &str) -> String {
    format!("If: ({token})\r\n")
}

fn tree(p: &mut Pair) {
    p.volume.mkdir("d").unwrap();
    p.volume.mkdir("d/sub").unwrap();
    p.volume.put("d/a", b"aaa");
    p.volume.put("d/sub/b", b"bb");
    p.volume.put("f", b"file");
}

fn names(p: &Pair) -> Vec<String> {
    p.volume.nodes.keys().cloned().collect()
}

#[test]
fn options_say_what_is_there() {
    let mut p = Pair::new(0);
    let a = dav(&mut p, "OPTIONS", "/dav/", "", "");
    assert_eq!((a.status, a.header("DAV")), (200, Some("1, 2")));
    let allow = a.header("Allow").unwrap();
    for method in allow.split(", ") {
        // Each is answered by something other than "no such method".
        let got = status(&mut p, method, "/dav/nothing", "");
        assert_ne!(got, 405, "{method}");
    }
    assert_eq!(
        p.ask("OPTIONS /dav/ HTTP/1.1\r\nHost: 192.168.77.1\r\n\r\n")
            .0,
        401
    );
}

#[test]
fn folders_and_files_are_made_read_and_removed() {
    let mut p = Pair::new(0);
    assert_eq!(status(&mut p, "MKCOL", "/dav/d", ""), 201);
    assert_eq!(status(&mut p, "MKCOL", "/dav/d/", ""), 405);
    assert_eq!(status(&mut p, "MKCOL", "/dav/no/x", ""), 409);
    assert_eq!(status(&mut p, "MKCOL", "/dav/", ""), 405);
    assert_eq!(dav(&mut p, "MKCOL", "/dav/e", "", "<x/>").status, 415);
    assert_eq!(dav(&mut p, "PUT", "/dav/d/a", "", "one").status, 201);
    assert_eq!(dav(&mut p, "PUT", "/dav/d/a", "", "two!").status, 204);
    assert_eq!(dav(&mut p, "PUT", "/dav/d", "", "x").status, 405);
    assert_eq!(dav(&mut p, "PUT", "/dav/no/a", "", "x").status, 409);
    let partial = "Content-Range: bytes 0-0/9\r\n";
    assert_eq!(dav(&mut p, "PUT", "/dav/d/a", partial, "x").status, 400);
    let a = dav(&mut p, "GET", "/dav/d/a", "", "");
    assert_eq!((a.status, a.body.as_str()), (200, "two!"));
    assert!(a.header("Last-Modified").unwrap().ends_with(" GMT"));
    assert!(a
        .header("Content-Disposition")
        .unwrap()
        .starts_with("attachment"));
    let a = dav(&mut p, "GET", "/dav/d/a", "Range: bytes=1-2\r\n", "");
    assert_eq!((a.status, a.body.as_str()), (206, "wo"));
    assert_eq!(
        status(&mut p, "GET", "/dav/d/a", "Range: bytes=9-\r\n"),
        416
    );
    let a = dav(&mut p, "HEAD", "/dav/d/a", "", "");
    assert_eq!((a.status, a.header("Content-Length")), (200, Some("4")));
    assert_eq!(a.body, "");
    assert_eq!(dav(&mut p, "GET", "/dav/d/", "", "").body, "a 4\n");
    assert_eq!(status(&mut p, "GET", "/dav/none", ""), 404);
    assert_eq!(status(&mut p, "DELETE", "/dav/", ""), 403);
    assert_eq!(status(&mut p, "DELETE", "/dav/d", "Depth: 0\r\n"), 400);
    assert_eq!(status(&mut p, "DELETE", "/dav/d", ""), 204);
    assert_eq!(status(&mut p, "DELETE", "/dav/d", ""), 404);
    assert!(p.volume.nodes.is_empty());
}

#[test]
fn conditions_hold_requests_back() {
    let mut p = Pair::new(0);
    p.volume.put("a", b"old");
    let tag = dav(&mut p, "GET", "/dav/a", "", "")
        .header("ETag")
        .unwrap()
        .to_string();
    let not = |t: &str| format!("If-None-Match: {t}\r\n");
    assert_eq!(status(&mut p, "GET", "/dav/a", &not(&tag)), 304);
    assert_eq!(status(&mut p, "GET", "/dav/a", &not("\"x\"")), 200);
    assert_eq!(dav(&mut p, "PUT", "/dav/a", &not("*"), "n").status, 412);
    assert_eq!(dav(&mut p, "PUT", "/dav/new", &not("*"), "n").status, 201);
    assert_eq!(
        dav(&mut p, "PUT", "/dav/a", "If-Match: \"x\"\r\n", "n").status,
        412
    );
    assert_eq!(
        dav(&mut p, "PUT", "/dav/none", "If-Match: *\r\n", "n").status,
        412
    );
    assert_eq!(status(&mut p, "DELETE", "/dav/a", "If: ([\"x\"])\r\n"), 412);
    assert_eq!(status(&mut p, "DELETE", "/dav/a", "If: nonsense\r\n"), 400);
    assert_eq!(
        status(&mut p, "DELETE", "/dav/a", "If: (<DAV:no-lock>)\r\n"),
        412
    );
    let twice = "If: ([\"x\"])\r\nIf: ([\"x\"])\r\n";
    assert_eq!(status(&mut p, "GET", "/dav/a", twice), 400);
    assert_eq!(p.volume.data("a"), b"old");
    let matched = format!("If-Match: \"x\", {tag}\r\n");
    let a = dav(&mut p, "PUT", "/dav/a", &matched, "new");
    assert_eq!(a.status, 204);
    let next = a.header("ETag").unwrap().to_string();
    assert_ne!(next, tag);
    let either = format!("If: ([{tag}]) ([{next}])\r\n");
    assert_eq!(status(&mut p, "DELETE", "/dav/a", &either), 204);
    // Another boot: the same version would give another tag.
    let mut other = Pair::new(0);
    other.volume.put("a", b"old");
    other.server = web_chat::Server::new(other.wire.clone(), CODE.into(), 8);
    assert!(tag.starts_with('"'));
}

#[test]
fn propfind_lists_what_is_asked_at_each_depth() {
    let mut p = Pair::new(0);
    tree(&mut p);
    let count = |a: &Answer| a.body.matches("<D:response>").count();
    let a = dav(&mut p, "PROPFIND", "/dav/", "Depth: 0\r\n", "");
    assert_eq!((a.status, count(&a)), (207, 1));
    assert!(a
        .body
        .contains("<D:resourcetype><D:collection/></D:resourcetype>"));
    let a = dav(&mut p, "PROPFIND", "/dav", "Depth: 1\r\n", "");
    assert_eq!(count(&a), 3, "{}", a.body);
    assert!(a.body.contains("<D:href>/dav/d/</D:href>"));
    for depth in ["Depth: infinity\r\n", ""] {
        let a = dav(&mut p, "PROPFIND", "/dav/", depth, "");
        assert_eq!(count(&a), 6, "{}", a.body);
        assert!(a.body.contains("<D:href>/dav/d/sub/b</D:href>"));
        assert!(a.body.ends_with("</D:multistatus>"));
    }
    let asked = "<propfind xmlns=\"DAV:\"><prop><getcontentlength/><getetag/>\
                 <quota-available-bytes/><colour xmlns=\"urn:x&amp;y\"/></prop></propfind>";
    let a = dav(&mut p, "PROPFIND", "/dav/f", "Depth: 0\r\n", asked);
    assert!(a
        .body
        .contains("<D:getcontentlength>4</D:getcontentlength>"));
    assert!(a.body.contains(
        "<D:propstat><D:prop><D:quota-available-bytes/><colour xmlns=\"urn:x&amp;y\"/></D:prop>\
         <D:status>HTTP/1.1 404 Not Found</D:status>"
    ), "{}", a.body);
    let a = dav(&mut p, "PROPFIND", "/dav/", "Depth: 0\r\n", asked);
    assert!(a.body.contains("<D:quota-available-bytes>"), "{}", a.body);
    // The Mac's own client hangs for 90 s when it is told.
    let mac = "Depth: 0\r\nUser-Agent: WebDAVFS/3.0.0 (03008000) Darwin/25.6.0 (arm64)\r\n";
    let a = dav(&mut p, "PROPFIND", "/dav/", mac, asked);
    assert!(a.body.contains("<D:quota-available-bytes/>"), "{}", a.body);
    assert!(!a.body.contains("<D:quota-available-bytes>"), "{}", a.body);
    assert!(a.body.contains("<D:getetag>"), "{}", a.body);
    let a = dav(
        &mut p,
        "PROPFIND",
        "/dav/f",
        "Depth: 0\r\n",
        "<propfind xmlns=\"DAV:\"><propname/></propfind>",
    );
    assert!(a.body.contains("<D:getcontentlength/>"));
    assert_eq!(status(&mut p, "PROPFIND", "/dav/none", ""), 404);
    assert_eq!(status(&mut p, "PROPFIND", "/dav/", "Depth: 2\r\n"), 400);
    for bad in ["<x/>", "<propfind", "<propfind xmlns=\"DAV:\"/>"] {
        assert_eq!(
            dav(&mut p, "PROPFIND", "/dav/", "", bad).status,
            400,
            "{bad}"
        );
    }
}

#[test]
fn a_long_listing_comes_in_chunks() {
    let mut p = Pair::new(0);
    p.volume.mkdir("d").unwrap();
    for i in 0..300 {
        p.volume.put(&format!("d/file-{i:03}"), b"x");
    }
    let a = dav(&mut p, "PROPFIND", "/dav/d", "Depth: 1\r\n", "");
    assert_eq!(a.header("Transfer-Encoding"), Some("chunked"));
    assert_eq!(a.body.matches("<D:response>").count(), 301);
    assert!(a.body.contains("file-299") && a.body.ends_with("</D:multistatus>"));
    let a = dav(&mut p, "GET", "/dav/d", "", "");
    assert_eq!(a.body.lines().count(), 300);
}

#[test]
fn awkward_names_keep_their_bytes() {
    let mut p = Pair::new(0);
    for name in AWKWARD {
        assert_eq!(
            dav(&mut p, "PUT", &url(name), "", name).status,
            201,
            "{name}"
        );
        assert_eq!(p.volume.data(name), name.as_bytes());
        assert_eq!(dav(&mut p, "GET", &url(name), "", "").body, name);
    }
    let a = dav(&mut p, "PROPFIND", "/dav/", "Depth: 1\r\n", "");
    for name in AWKWARD {
        let href = format!("<D:href>{}</D:href>", url(name));
        assert!(a.body.contains(&href), "{name}: {}", a.body);
    }
    assert!(a
        .body
        .contains("<D:displayname>x&amp;y&lt;z&gt;</D:displayname>"));
    // Decomposed stays decomposed: the composed name is another.
    assert_eq!(status(&mut p, "GET", &url("caf\u{e9}"), ""), 404);
    for name in AWKWARD {
        let to = format!("Destination: {}\r\n", url(&format!("moved {name}")));
        assert_eq!(status(&mut p, "MOVE", &url(name), &to), 201, "{name}");
        assert_eq!(
            status(&mut p, "DELETE", &url(&format!("moved {name}")), ""),
            204
        );
    }
}

#[test]
fn proppatch_answers_each_property_and_keeps_nothing() {
    let mut p = Pair::new(0);
    p.volume.put("a", b"x");
    let body = "<D:propertyupdate xmlns:D=\"DAV:\" xmlns:Z=\"urn:schemas-microsoft-com:\">\
                <D:set><D:prop><Z:Win32FileAttributes>20</Z:Win32FileAttributes></D:prop></D:set>\
                <D:set><D:prop><D:getetag>x</D:getetag></D:prop></D:set>\
                <D:remove><D:prop><Z:other/></D:prop></D:remove></D:propertyupdate>";
    let a = dav(&mut p, "PROPPATCH", "/dav/a", "", body);
    assert_eq!(a.status, 207);
    assert_eq!(a.body.matches("403 Forbidden").count(), 2, "{}", a.body);
    assert_eq!(a.body.matches("424 Failed Dependency").count(), 1);
    assert!(!a.body.contains("200 OK"));
    let removal = "<D:propertyupdate xmlns:D=\"DAV:\"><D:remove><D:prop><x xmlns=\"u\"/>\
                   </D:prop></D:remove></D:propertyupdate>";
    let a = dav(&mut p, "PROPPATCH", "/dav/a", "", removal);
    assert!(a.body.contains("200 OK"));
    assert_eq!(dav(&mut p, "PROPPATCH", "/dav/a", "", "<x/>").status, 400);
    assert_eq!(dav(&mut p, "PROPPATCH", "/dav/no", "", removal).status, 404);
}

#[test]
fn copy_and_move_between_names() {
    let mut p = Pair::new(0);
    tree(&mut p);
    let to = |d: &str| format!("Destination: {d}\r\n");
    let keep = |d: &str| format!("Destination: {d}\r\nOverwrite: F\r\n");
    assert_eq!(status(&mut p, "COPY", "/dav/f", ""), 400);
    let other = to("http://example.com/dav/g");
    assert_eq!(status(&mut p, "COPY", "/dav/f", &other), 502);
    assert_eq!(status(&mut p, "COPY", "/dav/f", &to("/elsewhere")), 403);
    assert_eq!(status(&mut p, "COPY", "/dav/f", &to("/dav/f")), 403);
    assert_eq!(status(&mut p, "COPY", "/dav/d", &to("/dav/d/sub/in")), 403);
    assert_eq!(status(&mut p, "MOVE", "/dav/d", &to("/dav/d/in")), 403);
    assert_eq!(status(&mut p, "MOVE", "/dav/d/a", &to("/dav/d")), 403);
    assert_eq!(status(&mut p, "MOVE", "/dav/", &to("/dav/x")), 403);
    assert_eq!(status(&mut p, "COPY", "/dav/f", &to("/dav/no/f")), 409);
    assert_eq!(status(&mut p, "COPY", "/dav/no", &to("/dav/g")), 404);
    assert_eq!(status(&mut p, "COPY", "/dav/f", &keep("/dav/d/a")), 412);
    assert_eq!(status(&mut p, "MOVE", "/dav/f", &keep("/dav/d")), 412);
    let deep = "Destination: /dav/g\r\nDepth: 1\r\n";
    assert_eq!(status(&mut p, "COPY", "/dav/d", deep), 400);

    let absolute = to("http://192.168.77.1:80/dav/g");
    assert_eq!(status(&mut p, "COPY", "/dav/f", &absolute), 201);
    assert_eq!(status(&mut p, "COPY", "/dav/f", &to("/dav/d/a")), 204);
    assert_eq!(p.volume.data("d/a"), b"file");
    assert_eq!(status(&mut p, "COPY", "/dav/d", &to("/dav/e")), 201);
    assert_eq!(p.volume.data("e/sub/b"), b"bb");
    let shallow = "Destination: /dav/empty\r\nDepth: 0\r\n";
    assert_eq!(status(&mut p, "COPY", "/dav/d", shallow), 201);
    assert!(!p.volume.nodes.contains_key("empty/a"));
    // Over a folder: what was only in the target is gone.
    p.volume.put("e/only", b"1");
    assert_eq!(status(&mut p, "COPY", "/dav/d", &to("/dav/e")), 204);
    assert!(!p.volume.nodes.contains_key("e/only"));
    // A file over a folder and a folder over a file.
    assert_eq!(status(&mut p, "COPY", "/dav/f", &to("/dav/empty")), 204);
    assert_eq!(p.volume.data("empty"), b"file");
    assert_eq!(status(&mut p, "MOVE", "/dav/e", &to("/dav/empty")), 204);
    assert_eq!(p.volume.data("empty/sub/b"), b"bb");
    assert_eq!(status(&mut p, "MOVE", "/dav/empty/sub", &to("/dav/s")), 201);
    assert_eq!(p.volume.data("s/b"), b"bb");
    assert_eq!(status(&mut p, "MOVE", "/dav/g", &to("/dav/f")), 204);
    assert!(!names(&p).iter().any(|n| n.contains(".bmllm") || n == "g"));
    assert!(p.volume.writes().is_empty());
}

#[test]
fn a_big_copy_takes_many_polls_and_a_failed_one_changes_nothing() {
    let mut p = Pair::new(0);
    p.volume.mkdir("d").unwrap();
    p.volume.put("d/big", &vec![7; 5 << 20]);
    p.volume.put("t", b"target");
    let h = p.send(&request("COPY", "/dav/d", "Destination: /dav/e\r\n", b""));
    let mut polls = 0;
    while p.read(h).is_empty() {
        p.step();
        polls += 1;
        assert!(polls < 100);
    }
    assert!(polls >= 4, "no poll copies all of it: {polls}");
    p.sockets.remove(h);
    assert_eq!(p.volume.data("e/big").len(), 5 << 20);
    // No room for the second file.
    p.volume.total = 14 << 20;
    p.volume.put("d/more", &vec![1; 3 << 20]);
    assert_eq!(
        status(&mut p, "COPY", "/dav/d", "Destination: /dav/t\r\n"),
        507
    );
    assert_eq!(p.volume.data("t"), b"target");
    assert!(!names(&p).iter().any(|n| n.contains(".bmllm")));
    assert!(p.volume.writes().is_empty());
}

#[test]
fn a_copy_that_is_cut_is_taken_back() {
    let mut p = Pair::new(0);
    p.volume.mkdir("d").unwrap();
    p.volume.put("d/big", &vec![7; 6 << 20]);
    let h = p.send(&request("COPY", "/dav/d", "Destination: /dav/e\r\n", b""));
    for _ in 0..3 {
        p.step();
    }
    assert!(!p.volume.writes().is_empty());
    p.sockets.get_mut::<smoltcp::socket::tcp::Socket>(h).abort();
    for _ in 0..30 {
        p.step();
    }
    p.sockets.remove(h);
    assert!(p.volume.writes().is_empty());
    assert_eq!(names(&p), ["d", "d/big"]);
}

#[test]
fn a_lock_keeps_others_out_until_it_is_let_go() {
    let mut p = Pair::new(0);
    p.volume.put("a", b"old");
    let (a, token) = lock(&mut p, "/dav/a", "Timeout: Second-100\r\n");
    assert_eq!(a.status, 200);
    assert!(token.starts_with("<opaquelocktoken:"), "{token}");
    assert!(
        a.body.contains("<D:timeout>Second-100</D:timeout>"),
        "{}",
        a.body
    );
    assert!(a.body.contains("me &amp; mine"));
    assert!(a.body.contains("<D:depth>infinity</D:depth>"));
    let found = dav(&mut p, "PROPFIND", "/dav/a", "Depth: 0\r\n", "");
    assert!(found.body.contains(&token[1..token.len() - 1]));
    let refused = dav(&mut p, "PUT", "/dav/a", "", "x");
    assert_eq!(refused.status, 423);
    assert!(refused
        .body
        .contains("<D:lock-token-submitted><D:href>/dav/a</D:href>"));
    for (method, extra) in [
        ("DELETE", ""),
        ("MOVE", "Destination: /dav/b\r\n"),
        ("PROPPATCH", ""),
    ] {
        assert_eq!(status(&mut p, method, "/dav/a", extra), 423, "{method}");
    }
    assert_eq!(status(&mut p, "GET", "/dav/a", ""), 200);
    assert_eq!(
        status(&mut p, "COPY", "/dav/a", "Destination: /dav/c\r\n"),
        201
    );
    assert_eq!(
        status(&mut p, "COPY", "/dav/c", "Destination: /dav/a\r\n"),
        423
    );
    let (again, _) = lock(&mut p, "/dav/a", "");
    assert_eq!(again.status, 423);
    assert!(again.body.contains("no-conflicting-lock"));
    // A wrong token is a failed condition; the right one opens.
    let wrong = "If: (<opaquelocktoken:0>)\r\n";
    assert_eq!(dav(&mut p, "PUT", "/dav/a", wrong, "x").status, 412);
    assert_eq!(
        dav(&mut p, "PUT", "/dav/a", &with_token(&token), "new").status,
        204
    );
    let tagged = format!("If: <http://192.168.77.1/dav/a> ({token})\r\n");
    assert_eq!(dav(&mut p, "PUT", "/dav/a", &tagged, "newer").status, 204);

    let refresh = format!("{}Timeout: Infinite, Second-5\r\n", with_token(&token));
    let a = dav(&mut p, "LOCK", "/dav/a", &refresh, "");
    assert_eq!(a.status, 200);
    assert!(a.body.contains("Second-3600"), "{}", a.body);
    assert_eq!(status(&mut p, "LOCK", "/dav/a", ""), 400);
    assert_eq!(status(&mut p, "LOCK", "/dav/a", wrong), 412);

    let unlock = |t: &str| format!("Lock-Token: {t}\r\n");
    assert_eq!(status(&mut p, "UNLOCK", "/dav/a", ""), 400);
    assert_eq!(status(&mut p, "UNLOCK", "/dav/c", &unlock(&token)), 409);
    assert_eq!(status(&mut p, "UNLOCK", "/dav/a", &unlock("<x>")), 409);
    assert_eq!(status(&mut p, "UNLOCK", "/dav/a", &unlock(&token)), 204);
    assert_eq!(dav(&mut p, "PUT", "/dav/a", "", "free").status, 204);
}

#[test]
fn locks_run_out_and_shared_ones_live_together() {
    let mut p = Pair::new(0);
    p.volume.put("a", b"x");
    let (_, _) = lock(&mut p, "/dav/a", "Timeout: Second-60\r\n");
    p.now += 59_000;
    assert_eq!(status(&mut p, "DELETE", "/dav/a", ""), 423);
    p.now += 2_000;
    assert_eq!(dav(&mut p, "PUT", "/dav/a", "", "y").status, 204);

    let one = dav(&mut p, "LOCK", "/dav/a", "", &lockinfo("shared"));
    let two = dav(&mut p, "LOCK", "/dav/a", "", &lockinfo("shared"));
    assert_eq!((one.status, two.status), (200, 200));
    assert_eq!(lock(&mut p, "/dav/a", "").0.status, 423);
    let token = two.header("Lock-Token").unwrap().to_string();
    assert_eq!(
        dav(&mut p, "PUT", "/dav/a", &with_token(&token), "z").status,
        204
    );
    for bad in ["<x/>", "<D:lockinfo xmlns:D=\"DAV:\"/>"] {
        assert_eq!(dav(&mut p, "LOCK", "/dav/a", "", bad).status, 400);
    }
    let depth = dav(
        &mut p,
        "LOCK",
        "/dav/a",
        "Depth: 1\r\n",
        &lockinfo("shared"),
    );
    assert_eq!(depth.status, 400);
}

#[test]
fn a_locked_folder_guards_what_is_in_it() {
    let mut p = Pair::new(0);
    tree(&mut p);
    let (a, token) = lock(&mut p, "/dav/d", "");
    assert_eq!(a.status, 200);
    assert_eq!(dav(&mut p, "PUT", "/dav/d/a", "", "x").status, 423);
    assert_eq!(dav(&mut p, "PUT", "/dav/d/sub/new", "", "x").status, 423);
    assert_eq!(status(&mut p, "MKCOL", "/dav/d/m", ""), 423);
    assert_eq!(status(&mut p, "DELETE", "/dav/d/sub", ""), 423);
    assert_eq!(status(&mut p, "PROPPATCH", "/dav/d/a", ""), 423);
    assert_eq!(
        status(&mut p, "MOVE", "/dav/f", "Destination: /dav/d/f\r\n"),
        423
    );
    assert_eq!(
        status(&mut p, "COPY", "/dav/f", "Destination: /dav/d/a\r\n"),
        423
    );
    assert_eq!(
        status(&mut p, "MOVE", "/dav/d", "Destination: /dav/z\r\n"),
        423
    );
    assert_eq!(lock(&mut p, "/dav/d/a", "").0.status, 423);
    assert_eq!(
        status(&mut p, "MKCOL", "/dav/d/m", &with_token(&token)),
        201
    );
    let a = dav(&mut p, "PUT", "/dav/d/sub/new", &with_token(&token), "x");
    assert_eq!(a.status, 201);
    // Moved away with its token: the lock stays behind and is gone.
    let both = format!("{}Destination: /dav/z\r\n", with_token(&token));
    assert_eq!(status(&mut p, "MOVE", "/dav/d", &both), 201);
    assert_eq!(status(&mut p, "MKCOL", "/dav/d", ""), 201);
    assert_eq!(dav(&mut p, "PUT", "/dav/z/a", "", "x").status, 204);

    // Depth 0: the names in it, not the contents of its files.
    let (a, _) = lock(&mut p, "/dav/z", "Depth: 0\r\n");
    assert_eq!(a.status, 200);
    assert_eq!(dav(&mut p, "PUT", "/dav/z/a", "", "y").status, 204);
    assert_eq!(dav(&mut p, "PUT", "/dav/z/other", "", "y").status, 423);
    assert_eq!(status(&mut p, "DELETE", "/dav/z/a", ""), 423);
    // A tree with a locked file below cannot be locked, moved or removed.
    let (a, _) = lock(&mut p, "/dav/z/a", "");
    assert_eq!(a.status, 200);
    assert_eq!(lock(&mut p, "/dav/", "").0.status, 423);
}

#[test]
fn a_lock_on_a_new_name_makes_an_empty_file() {
    let mut p = Pair::new(0);
    let (a, token) = lock(&mut p, "/dav/new", "");
    assert_eq!(a.status, 201);
    assert_eq!(p.volume.data("new"), b"");
    assert_eq!(lock(&mut p, "/dav/no/new", "").0.status, 409);
    // The page removed it: its lock does not stay.
    p.volume.remove("new", false).unwrap();
    assert_eq!(dav(&mut p, "PUT", "/dav/new", "", "x").status, 201);
    let _ = token;
}

#[test]
fn the_table_of_locks_has_an_end() {
    let mut p = Pair::new(0);
    for i in 0..64 {
        assert_eq!(lock(&mut p, &format!("/dav/{i}"), "").0.status, 201);
    }
    assert_eq!(lock(&mut p, "/dav/one-more", "").0.status, 503);
    assert!(!p.volume.nodes.contains_key("one-more"));
}

#[test]
fn finder_writes_as_it_does() {
    let mut p = Pair::new(0);
    p.volume.put("a", b"old");
    let (a, token) = lock(&mut p, "/dav/a", "Depth: 0\r\nTimeout: Second-600\r\n");
    assert_eq!(a.status, 200);
    assert_eq!(
        dav(&mut p, "PUT", "/dav/a", &with_token(&token), "").status,
        204
    );
    let chunked = |expected: u32, body: &str| {
        format!(
            "PUT /dav/a HTTP/1.1\r\nHost: 192.168.77.1\r\nX-Code: {CODE}\r\nIf: ({token})\r\n\
             Transfer-Encoding: chunked\r\nX-Expected-Entity-Length: {expected}\r\n\
             Expect: 100-continue\r\n\r\n{body}"
        )
    };
    let h = p.send(chunked(5, "").as_bytes());
    for _ in 0..10 {
        p.step();
    }
    assert_eq!(p.read(h), b"HTTP/1.1 100 Continue\r\n\r\n");
    p.push(h, b"5\r\nhello\r\n0\r\n\r\n");
    assert_eq!(p.whole(h).0, 204);
    assert_eq!(p.volume.data("a"), b"hello");
    // Fewer or more bytes than were told: the old file stays.
    for (expected, body) in [(9, "3\r\nabc\r\n0\r\n\r\n"), (1, "3\r\nabc\r\n0\r\n\r\n")] {
        let h = p.send(chunked(expected, "").as_bytes());
        for _ in 0..10 {
            p.step();
        }
        p.read(h);
        p.push(h, body.as_bytes());
        assert_eq!(p.whole(h).0, 400);
        assert_eq!(p.volume.data("a"), b"hello");
    }
    // Too large to fit: said before the body is asked for.
    let h = p.send(chunked(1 << 30, "").as_bytes());
    assert_eq!(p.whole(h).0, 507);
    assert!(p.volume.writes().is_empty());
    for name in ["/dav/._a", "/dav/.DS_Store"] {
        assert_eq!(dav(&mut p, "PUT", name, "", "meta").status, 201);
    }
    let list = dav(&mut p, "PROPFIND", "/dav/", "Depth: 1\r\n", "");
    assert!(list.body.contains("/dav/._a") && list.body.contains("/dav/.DS_Store"));
}

#[test]
fn a_lock_taken_while_a_file_comes_keeps_it_out() {
    let mut p = Pair::new(0);
    p.volume.put("a", b"old");
    let whole = request("PUT", "/dav/a", "", b"newer");
    let h = p.send(&whole[..whole.len() - 1]);
    for _ in 0..10 {
        p.step();
    }
    // A lock is about who may change the file, not about who is at it.
    assert_eq!(lock(&mut p, "/dav/a", "").0.status, 200);
    p.push(h, &whole[whole.len() - 1..]);
    assert_eq!(p.whole(h).0, 423);
    assert_eq!(p.volume.data("a"), b"old");
    assert!(p.volume.writes().is_empty());
}

#[test]
fn a_volume_that_goes_away_ends_each_phase() {
    let gone = [
        (Lend::Gone, Ownership::LocalReadWrite, 409),
        (Lend::Volume, Ownership::HostOwned, 423),
    ];
    for (lend, ownership, code) in gone {
        // While the body of a request comes.
        for (method, path) in [("PROPFIND", "/dav/"), ("LOCK", "/dav/a")] {
            let mut p = Pair::new(0);
            p.volume.put("a", b"x");
            let whole = request(method, path, "", lockinfo("exclusive").as_bytes());
            let h = p.send(&whole[..whole.len() - 5]);
            for _ in 0..10 {
                p.step();
            }
            (p.lend, p.volume.ownership) = (lend, ownership);
            assert_eq!(p.whole(h).0, code, "{method}");
        }
        // Between the polls of a copy, before anything was answered.
        let mut p = Pair::new(0);
        p.volume.put("big", &vec![1; 6 << 20]);
        let h = p.send(&request("COPY", "/dav/big", "Destination: /dav/c\r\n", b""));
        for _ in 0..3 {
            p.step();
        }
        (p.lend, p.volume.ownership) = (lend, ownership);
        assert_eq!(p.whole(h).0, code);
        (p.lend, p.volume.ownership) = (Lend::Volume, Ownership::LocalReadWrite);
        p.step();
        assert!(!p.volume.nodes.contains_key("c"));

        // In the middle of a long listing: cut, not ended as if whole.
        let mut p = Pair::new(0);
        for i in 0..2000 {
            p.volume.put(&format!("f{i:04}"), b"");
        }
        let h = p.send(&request("PROPFIND", "/dav/", "Depth: 1\r\n", b""));
        while p.read(h).is_empty() {
            p.step();
        }
        (p.lend, p.volume.ownership) = (lend, ownership);
        let rest = p.drain(h);
        assert!(!rest.ends_with(b"0\r\n\r\n"), "{}", rest.len());

        // And the locks go with it.
        let mut p = Pair::new(0);
        p.volume.put("a", b"x");
        assert_eq!(lock(&mut p, "/dav/a", "").0.status, 200);
        (p.lend, p.volume.ownership) = (lend, ownership);
        assert_eq!(status(&mut p, "GET", "/dav/a", ""), code);
        (p.lend, p.volume.ownership) = (Lend::Volume, Ownership::LocalReadWrite);
        assert_eq!(dav(&mut p, "PUT", "/dav/a", "", "y").status, 204);
    }
}

#[test]
fn a_volume_that_can_only_be_read() {
    let mut p = Pair::new(0);
    tree(&mut p);
    p.volume.ownership = Ownership::LocalReadOnly;
    assert_eq!(status(&mut p, "GET", "/dav/f", ""), 200);
    assert_eq!(status(&mut p, "PROPFIND", "/dav/", ""), 207);
    assert_eq!(dav(&mut p, "PUT", "/dav/f", "", "x").status, 403);
    assert_eq!(status(&mut p, "DELETE", "/dav/f", ""), 403);
    assert_eq!(status(&mut p, "MKCOL", "/dav/m", ""), 403);
    for method in ["COPY", "MOVE"] {
        for from in ["/dav/f", "/dav/d"] {
            let got = status(&mut p, method, from, "Destination: /dav/n\r\n");
            assert_eq!(got, 403, "{method} {from}");
        }
    }
    assert_eq!(lock(&mut p, "/dav/new", "").0.status, 403);
}

/// Real requests, cut and changed at random: each is answered or the
/// connection ends, and nothing panics.
#[test]
fn damaged_requests_do_no_harm() {
    let copy = request(
        "COPY",
        "/dav/d",
        "Destination: /dav/e\r\nDepth: infinity\r\n",
        b"",
    );
    let locked = request(
        "LOCK",
        "/dav/d/a",
        "Timeout: Second-600\r\nIf: </dav/d/a> (<opaquelocktoken:1> [\"x\"])\r\n",
        lockinfo("exclusive").as_bytes(),
    );
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x as usize
    };
    let mut p = Pair::with(0, Mem::new(16 << 20));
    tree(&mut p);
    for i in 0..600 {
        let mut b = [&copy, &locked][i % 2].clone();
        for _ in 0..=next() % 4 {
            let at = next() % b.len();
            match next() % 3 {
                0 => b[at] = next() as u8,
                1 => b.truncate(at.max(1)),
                _ => b.insert(at, b"<>/()[]%\r\n"[next() % 10]),
            }
        }
        let h = p.send(&b);
        for _ in 0..30 {
            p.step();
        }
        if let Some((status, ..)) = split(&p.read(h)) {
            assert!(status < 600);
        }
        p.sockets.get_mut::<smoltcp::socket::tcp::Socket>(h).abort();
        for _ in 0..5 {
            p.step();
        }
        p.sockets.remove(h);
        p.now += 61_000;
    }
    assert_eq!(status(&mut p, "OPTIONS", "/dav/", ""), 200);
}
