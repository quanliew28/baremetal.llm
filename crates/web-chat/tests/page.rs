//! The server against a whole client stack, over a wire that can lose frames.
//! HOST TESTED.

mod common;

use common::*;
use smoltcp::socket::{dhcpv4, tcp};
use smoltcp::time::Instant;
use web_chat::{Ask, Disk, Media, Order, Picture, HOST_IP};

#[test]
fn the_computer_gets_an_address_and_no_route() {
    let mut p = Pair::new(0);
    p.iface.update_ip_addrs(|a| a.clear());
    let h = p.sockets.add(dhcpv4::Socket::new());
    let mut got = None;
    for _ in 0..1000 {
        p.step();
        if let Some(dhcpv4::Event::Configured(c)) = p.sockets.get_mut::<dhcpv4::Socket>(h).poll() {
            got = Some((c.address, c.router, c.dns_servers.len()));
            break;
        }
    }
    let (address, router, names) = got.expect("an address");
    assert_eq!(address.address(), HOST_IP);
    // Either would take the computer's internet traffic to the phone.
    assert_eq!((address.prefix_len(), router, names), (24, None, 0));
}

#[test]
fn the_page_is_open_and_the_chat_needs_the_code() {
    let mut p = Pair::new(0);
    let (status, page) = p.ask("GET / HTTP/1.1\r\nHost: 192.168.77.1\r\n\r\n");
    assert_eq!(status, 200);
    assert!(page.starts_with("<!doctype html>"));
    // What the page shows and plays is what its policy lets a browser load.
    let head = String::from_utf8(web_chat::http::answer(200, "text/html", b"")).unwrap();
    for (used, allowed) in [
        ("toDataURL", "img-src blob: data:"),
        ("createObjectURL", "media-src blob:"),
    ] {
        assert!(page.contains(used) && head.contains(allowed), "{used}");
    }
    let plain = |path: &str| format!("GET {path} HTTP/1.1\r\nHost: 192.168.77.1\r\n\r\n");
    assert_eq!(p.ask(&plain("/api/models")).0, 401);
    assert_eq!(p.ask(&plain("/other")).0, 404);
    // A name that someone else's page points here.
    let other = "GET / HTTP/1.1\r\nHost: evil.example\r\n\r\n";
    assert_eq!(p.ask(other).0, 421);
    assert_eq!(p.ask("GET / HTTP/1.1\r\n\r\n").0, 421);
    assert_eq!(p.ask("OPTIONS /api/send HTTP/1.1\r\n\r\n").0, 405);
    assert!(p.server.take().is_none());
}

#[test]
fn guessing_the_code_is_slow() {
    let mut p = Pair::new(0);
    for guess in 0..5 {
        assert_eq!(p.ask(&get("/api/models", &format!("00000{guess}"))).0, 401);
    }
    assert_eq!(p.ask(&get("/api/models", CODE)).0, 429, "the right one too");
    p.now += 60_000;
    let h = p.send(get("/api/models", CODE).as_bytes());
    for _ in 0..20 {
        p.step();
    }
    let (ticket, ask) = p.server.take().expect("let in");
    assert_eq!(ask, Ask::Models);
    p.server.answer(ticket, 200, "[]", p.now);
    // A second answer to the same ticket goes nowhere.
    p.server.answer(ticket, 200, "[1]", p.now);
    assert_eq!(p.finish(h), Some((200, "[]".into())));
}

#[test]
fn requests_reach_the_chat_and_news_reaches_the_page() {
    for lose in [0, 5] {
        let mut p = Pair::new(lose);
        let waiting = p.send(get("/api/chat?v=4&n=2&h=18446744073709551615", CODE).as_bytes());
        let h = p.send(post("/api/send", "Grüße").as_bytes());
        let mut ask = None;
        for _ in 0..3000 {
            p.step();
            p.server.news(4, p.now, |_, _| panic!("nothing is new"));
            ask = p.server.take();
            if ask.is_some() {
                break;
            }
        }
        let (ticket, ask) = ask.expect("the prompt");
        assert_eq!(ask, Ask::Send("Grüße".into(), None));
        p.server.answer(ticket, 200, "{}", p.now);
        assert_eq!(p.finish(h), Some((200, "{}".into())));
        // Long enough to need many segments and more than one buffer.
        let long = "x".repeat(60_000);
        p.server
            .news(5, p.now, |have, keep| format!("{have}{keep}{long}"));
        let (status, body) = p.finish(waiting).unwrap();
        assert_eq!(
            (status, body.len()),
            (200, 60_021),
            "every {lose}th frame lost"
        );
        assert!(body.starts_with(&format!("2{}x", u64::MAX)));
    }
}

fn piece(path: &str, body: &[u8]) -> Vec<u8> {
    let length = format!("Content-Length: {}", body.len());
    let mut b = post(path, "")
        .replace("Content-Length: 0", &length)
        .into_bytes();
    b.extend_from_slice(body);
    b
}

#[test]
fn a_sound_comes_in_pieces_and_goes_with_one_message() {
    let mut p = Pair::new(8);
    let sound: Vec<i16> = (0..3000).map(|i| i * 10 - 15000).collect();
    let bytes: Vec<u8> = sound.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut put = |path: &str, body: &[u8]| {
        let h = p.send(&piece(path, body));
        p.finish(h).unwrap().0
    };
    assert_eq!(put("/api/sound?n=3000&at=0", &bytes[..4001]), 200);
    // Not a picture halfway, nor another length.
    assert_eq!(put("/api/picture?w=40&h=50&at=4001", &bytes[4001..]), 409);
    assert_eq!(put("/api/sound?n=3001&at=4001", &bytes[4001..]), 409);
    assert_eq!(put("/api/sound?n=3000&at=4001", &bytes[4001..]), 200);
    for (path, status) in [
        ("/api/sound?at=0", 400),
        ("/api/sound?n=5", 400),
        ("/api/sound?n=0&at=0", 413),
        ("/api/sound?n=960001&at=0", 413),
        ("/api/sound?n=18446744073709551615&at=0", 413),
    ] {
        assert_eq!(put(path, b""), status, "{path}");
    }
    p.send(post("/api/send?with=1", "What?").as_bytes());
    let ask = (0..500).find_map(|_| {
        p.step();
        p.server.take()
    });
    assert_eq!(
        ask.unwrap().1,
        Ask::Send("What?".into(), Some(Media::Sound(sound)))
    );
}

#[test]
fn a_picture_comes_in_pieces_and_goes_with_one_message() {
    let mut p = Pair::new(7);
    let rgb: Vec<u8> = (0..40 * 30 * 3).map(|i| (i % 251) as u8).collect();
    let piece = |at: usize, body: &[u8]| piece(&format!("/api/picture?w=40&h=30&at={at}"), body);
    let put = |p: &mut Pair, at: usize, body: &[u8]| {
        let h = p.send(&piece(at, body));
        p.finish(h).unwrap().0
    };
    // Not from the middle, and not sent before it is whole.
    assert_eq!(put(&mut p, 2000, &rgb[2000..]), 409);
    assert_eq!(put(&mut p, 0, &rgb[..2000]), 200);
    assert_eq!(p.ask(&post("/api/send?with=1", "What?")).0, 400);
    assert_eq!(put(&mut p, 0, &rgb[..2000]), 200);
    assert_eq!(put(&mut p, 2000, &rgb), 409);
    assert_eq!(put(&mut p, 2000, &rgb[2000..]), 200);
    let h = p.send(post("/api/send?with=1", "What?").as_bytes());
    let ask = (0..500).find_map(|_| {
        p.step();
        p.server.take()
    });
    let (ticket, ask) = ask.unwrap();
    let want = Picture {
        width: 40,
        height: 30,
        rgb,
    };
    assert_eq!(ask, Ask::Send("What?".into(), Some(Media::Picture(want))));
    p.server.answer(ticket, 200, "{}", p.now);
    assert_eq!(p.finish(h).unwrap().0, 200);
    // It went with that one.
    assert_eq!(p.ask(&post("/api/send?with=1", "What?")).0, 400);
    // Sizes that do not fit, or overflow.
    for (w, h) in [
        ("99999", "99999"),
        ("0", "5"),
        ("18446744073709551615", "2"),
        ("x", "1"),
    ] {
        let path = format!("/api/picture?w={w}&h={h}&at=0");
        assert!(matches!(p.ask(&post(&path, "")).0, 400 | 413), "{w} {h}");
    }
}

#[test]
fn stop_needs_no_answer_from_the_chat() {
    let mut p = Pair::new(0);
    assert!(!p.server.stop_asked());
    assert_eq!(p.ask(&post("/api/stop", "")).0, 200);
    assert!(p.server.stop_asked() && p.server.take_stop() && !p.server.stop_asked());
    for (request, status) in [
        (post("/api/open", "x"), 400),
        (post("/api/send", " \n"), 400),
        (post("/api/none", ""), 404),
        (get("/api/send", CODE), 404),
        (
            post("/api/send", "a").replace("\r\n\r\na", "\r\n\r\n\u{0}"),
            200,
        ),
    ] {
        if status == 200 {
            continue;
        }
        assert_eq!(p.ask(&request).0, status, "{request:?}");
    }
    assert!(p.server.take().is_none());
}

#[test]
fn stalled_connections_make_room_again() {
    let mut p = Pair::new(0);
    // Every connection there is, each with half a request.
    let all: Vec<_> = (0..10).map(|_| p.send(b"GET / HT")).collect();
    let start = p.now;
    while p.now < start + 11_000 {
        p.step();
    }
    for h in all {
        p.sockets.remove(h);
    }
    assert_eq!(p.ask("GET / HTTP/1.1\r\nHost: 192.168.77.1\r\n\r\n").0, 200);
}

#[test]
fn a_page_that_went_away_frees_its_place() {
    let mut p = Pair::new(0);
    for _ in 0..40 {
        let h = p.send(get("/api/chat?v=1&n=0", CODE).as_bytes());
        for _ in 0..5 {
            p.step();
        }
        // As a browser tab that is closed.
        p.sockets.get_mut::<tcp::Socket>(h).abort();
        for _ in 0..5 {
            p.step();
        }
        p.sockets.remove(h);
        p.server.news(1, p.now, |_, _| panic!("nothing is new"));
    }
    assert_eq!(p.ask("GET / HTTP/1.1\r\nHost: 192.168.77.1\r\n\r\n").0, 200);
}

#[test]
fn junk_on_the_wire_does_no_harm() {
    let mut p = Pair::new(0);
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    // Real frames, to be damaged.
    let mut seen: Vec<Vec<u8>> = Vec::new();
    let h = p.send(get("/api/models", CODE).as_bytes());
    p.iface.poll(
        Instant::from_millis(p.now as i64),
        &mut p.wire,
        &mut p.sockets,
    );
    seen.extend(p.wire.output.borrow().iter().cloned());
    p.sockets.remove(h);
    assert!(!seen.is_empty());
    seen.push(vec![0xff; 342]);
    for i in 0..60_000 {
        let mut f = seen[next() as usize % seen.len()].clone();
        for _ in 0..=next() % 8 {
            let at = next() as usize % f.len();
            f[at] = next() as u8;
        }
        f.truncate(1 + next() as usize % f.len());
        p.wire.output.borrow_mut().push_back(f);
        if i % 8 == 0 {
            p.now += 1;
            p.server.poll(p.now);
            assert!(p.wire.output.borrow().is_empty());
            p.wire.input.borrow_mut().clear();
        }
    }
    while p.server.take().is_some() {}
    // Whatever half-open connections that made have timed out.
    p.now += 16_000;
    for _ in 0..50 {
        p.step();
    }
    assert_eq!(p.ask("GET / HTTP/1.1\r\nHost: 192.168.77.1\r\n\r\n").0, 200);
}

#[test]
fn the_spoken_reply_is_asked_for_and_fetched_whole() {
    let mut p = Pair::new(7);
    // Two seconds of sound, sent over a wire that loses frames.
    let wav: String = (0..96_044u32)
        .map(|i| char::from(b'a' + (i % 23) as u8))
        .collect();
    for (request, wanted) in [
        (post("/api/speak", ""), Ask::Speak),
        (get("/api/said", CODE), Ask::Said),
    ] {
        let h = p.send(request.as_bytes());
        let asked = (0..500).find_map(|_| {
            p.step();
            p.server.take()
        });
        let (ticket, ask) = asked.unwrap();
        assert_eq!(ask, wanted);
        p.server.answer_wav(ticket, wav.as_bytes(), p.now);
        // A second answer to the same request goes nowhere.
        p.server.answer_wav(ticket, b"other", p.now);
        assert_eq!(p.finish(h).unwrap(), (200, wav.clone()));
    }
    assert_eq!(p.ask(&get("/api/said", "000000")).0, 401);
    assert!(p.server.take().is_none());
}

#[test]
fn dav_and_browser_share_only_paired_files() {
    let mut p = Pair::new(0);
    assert_eq!(
        p.ask("GET /dav/ HTTP/1.1\r\nHost: 192.168.77.1\r\n\r\n").0,
        401
    );
    let put = post("/dav/demo.txt", "hello").replacen("POST", "PUT", 1);
    assert_eq!(p.ask(&put).0, 201);
    assert_eq!(p.ask(&get("/dav/demo.txt", "000000")).0, 401);
    assert_eq!(p.ask("PROPFIND /dav/ HTTP/1.1\r\nHost: 192.168.77.1\r\nDepth: 1\r\nAuthorization: Basic dXNiOjMxNDE1OQ==\r\n\r\n").0,207);
    assert!(p.ask(&get("/dav/demo.txt", CODE)).1.ends_with("hello"));
    assert_eq!(
        p.ask(&get("/dav/demo.txt", CODE).replacen("GET", "DELETE", 1))
            .0,
        204
    );
    assert_eq!(p.ask(&get("/dav/demo.txt", CODE)).0, 404);
}

#[test]
fn the_usb_disk_changes_hands_only_by_a_known_word() {
    let mut p = Pair::new(0);
    for (request, wish) in [
        (get("/api/disk", CODE), Disk::State),
        (post("/api/disk", "give"), Disk::Give),
        (post("/api/disk", "take"), Disk::Take),
        (post("/api/disk", "force"), Disk::Force),
        (post("/api/disk", "accept"), Disk::Accept),
        (post("/api/disk", "repair"), Disk::Repair),
        (post("/api/disk", "reformat"), Disk::Reformat),
    ] {
        let h = p.send(request.as_bytes());
        for _ in 0..20 {
            p.step();
        }
        let (ticket, ask) = p.server.take().expect("asked");
        assert_eq!(ask, Ask::Disk(wish));
        p.server.answer(ticket, 200, "{}", p.now);
        assert_eq!(p.finish(h), Some((200, "{}".into())));
    }
    for word in ["", "Give", "give ", "format"] {
        assert_eq!(p.ask(&post("/api/disk", word)).0, 400, "{word:?}");
    }
    assert_eq!(
        p.ask(&post("/api/disk", "force").replace(CODE, "000000")).0,
        401
    );
    assert!(p.server.take().is_none());
}

#[test]
fn a_download_and_the_time_of_day_need_the_code() {
    let mut p = Pair::new(0);
    for (request, expected) in [
        (get("/api/download", CODE), Ask::Download(None)),
        (
            post("/api/download", "start\na/b/c.gguf\n\nhf_secret"),
            Ask::Download(Some(Order("start\na/b/c.gguf\n\nhf_secret".into()))),
        ),
        (post("/api/time", "1800000000"), Ask::Time(1_800_000_000)),
    ] {
        assert_eq!(p.ask(&request.replace(CODE, "000000")).0, 401);
        let h = p.send(request.as_bytes());
        for _ in 0..20 {
            p.step();
        }
        let (ticket, ask) = p.server.take().expect("asked");
        assert_eq!(ask, expected);
        assert!(!format!("{ask:?}").contains("secret"));
        p.server.answer(ticket, 200, "{}", p.now);
        assert_eq!(p.finish(h), Some((200, "{}".into())));
    }
    assert_eq!(p.ask(&post("/api/time", "noon")).0, 400);
}

/// The page's own logic is not run here: this holds the one line that keeps a
/// replaced file of the same size from counting as the upload.
#[test]
fn a_lost_commit_of_a_replacing_upload_is_not_taken_as_done() {
    let page = include_str!("../src/page.html");
    assert!(page.contains("e.size === file.size && !job.replace) return;"));
}

#[test]
fn health_is_told_to_those_with_the_code_without_asking_the_chat() {
    let mut p = Pair::new(0);
    p.server.set_health(String::from("{\"up_ms\":5}"));
    let h = p.send(get("/api/health", CODE).as_bytes());
    assert_eq!(p.finish(h), Some((200, "{\"up_ms\":5}".into())));
    assert!(p.server.take().is_none());
    let h = p.send(get("/api/health", "000000").as_bytes());
    assert_eq!(p.finish(h).map(|r| r.0), Some(401));
}

#[test]
fn a_chat_is_renamed_and_exported_with_the_code() {
    let mut p = Pair::new(0);
    let plain = "GET /api/export?id=3 HTTP/1.1\r\nHost: 192.168.77.1\r\n\r\n";
    assert_eq!(p.ask(plain).0, 401);
    for bad in [
        "/api/export",
        "/api/export?id=x",
        "/api/export?id=4294967296",
    ] {
        assert_eq!(p.ask(&get(bad, CODE)).0, 400, "{bad}");
    }
    assert_eq!(p.ask(&post("/api/rename", "name")).0, 400);
    assert!(p.server.take().is_none());
    let take = |p: &mut Pair| {
        (0..500)
            .find_map(|_| {
                p.step();
                p.server.take()
            })
            .expect("asked")
    };
    for name in ["Zoë's 猫", ""] {
        let h = p.send(post("/api/rename?id=3", name).as_bytes());
        let (ticket, ask) = take(&mut p);
        assert_eq!(ask, Ask::Rename(3, name.into()));
        p.server.answer(ticket, 200, "{}", p.now);
        assert_eq!(p.finish(h), Some((200, "{}".into())));
    }
    let h = p.send(get("/api/export?id=3", CODE).as_bytes());
    let (ticket, ask) = take(&mut p);
    assert_eq!(ask, Ask::Export(3));
    let text = "A \"title\"\n\n[you]\nhi\n";
    p.server
        .answer_text_file(ticket, 3, "A \"ti\r\ntle\" 猫", text.as_bytes(), p.now);
    assert_eq!(p.finish(h), Some((200, text.into())));
}

#[test]
fn settings_and_the_restart_need_the_code() {
    let mut p = Pair::new(0);
    for (request, expected) in [
        (get("/api/settings", CODE), Ask::Settings(None)),
        (
            post("/api/settings", "top_k=5\nseed=1"),
            Ask::Settings(Some("top_k=5\nseed=1".into())),
        ),
        (post("/api/reboot", ""), Ask::Reboot),
    ] {
        assert_eq!(p.ask(&request.replace(CODE, "000000")).0, 401);
        let foreign = request.replacen("\r\n", "\r\nOrigin: http://evil.example\r\n", 1);
        if request.starts_with("POST") {
            assert_eq!(p.ask(&foreign).0, 403);
        }
        assert!(p.server.take().is_none());
        let h = p.send(request.as_bytes());
        for _ in 0..20 {
            p.step();
        }
        let (ticket, ask) = p.server.take().expect("asked");
        assert_eq!(ask, expected);
        p.server.answer(ticket, 409, "{\"error\":\"no\"}", p.now);
        assert_eq!(p.finish(h), Some((409, "{\"error\":\"no\"}".into())));
    }
    // A look at the address must not restart the phone.
    assert_eq!(p.ask(&get("/api/reboot", CODE)).0, 404);
    assert!(p.server.take().is_none());
}
