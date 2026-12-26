//! The phone as a client of a network: its address, names and connections out,
//! against a simulated router.

mod common;

use std::task::Poll;

use common::router::{ip, Lan, Plan, ECHO, FAR, QUIET, REFUSED, RESET, SILENT};
use common::CODE;
use web_chat::net::{ConnError, ConnState, CACHE, IDLE_MS, LOOKUPS, NEGATIVE_MS, TRY_MS};
use web_chat::{DnsError, Fault, Role, State};

fn status(lan: &mut Lan) -> State {
    lan.net().status()
}

fn fixed() -> Role {
    Role::from_bootargs(
        "bmllm.net_role=static bmllm.net_ip=10.0.0.50/24 bmllm.net_gw=10.0.0.1 \
         bmllm.net_dns=10.0.0.1,10.0.0.2",
    )
    .unwrap()
}

fn failed(why: ConnError) -> ConnState {
    ConnState::Failed(why)
}

#[test]
fn standalone_has_its_address_and_no_way_out() {
    let mut lan = Lan::new(Role::Standalone);
    lan.pass(100);
    assert_eq!(status(&mut lan), State::LocalReady);
    assert_eq!(lan.net().address(), Some(ip(192, 168, 77, 1)));
    assert_eq!(lan.net().connect(FAR, ECHO), Err(ConnError::Unreachable));
    assert_eq!(lan.resolve("a.test"), Err(DnsError::NoServer));
    assert_eq!(lan.dhcp_seen, 0);
}

#[test]
fn a_lease_gives_address_gateway_and_name_servers() {
    let mut lan = Lan::new(Role::Client);
    assert_eq!(status(&mut lan), State::Configuring);
    lan.until(|l| status(l) == State::Routed);
    let d = lan.net().diagnostics();
    assert_eq!(d.address, Some((ip(10, 0, 0, 50), 24)));
    assert_eq!(d.gateway, Some(ip(10, 0, 0, 1)));
    assert_eq!(d.name_servers, [ip(10, 0, 0, 1), ip(10, 0, 0, 2)]);
    assert_eq!(d.lease.map(|l| l.0), Some(3600));
    assert!(d.bytes_in > 0 && d.bytes_out > 0);
    assert_eq!(d.fault, None);
    let json = d.json();
    assert!(
        json.contains(r#""state":"routed","address":"10.0.0.50/24""#),
        "{json}"
    );
}

#[test]
fn the_page_and_its_checks_follow_the_address() {
    let mut lan = Lan::routed();
    let code = format!("X-Code: {CODE}\r\n");
    for host in ["10.0.0.50", "10.0.0.50:80"] {
        assert_eq!(lan.get(host, "/", "").0, 200);
    }
    for host in ["192.168.77.1", "10.0.0.50:81", "10.0.0.50:80:80", "phone"] {
        assert_eq!(lan.get(host, "/", "").0, 421, "{host}");
    }
    assert_eq!(lan.get("10.0.0.50", "/api/network", "").0, 401);
    let (status, text) = lan.get("10.0.0.50", "/api/network", &code);
    assert_eq!(status, 200);
    assert!(text.contains(r#""role":"client""#), "{text}");
    for (origin, expected) in [
        ("http://10.0.0.50", 200),
        ("http://10.0.0.50:80", 200),
        ("http://192.168.77.1", 403),
        ("https://10.0.0.50", 403),
        ("10.0.0.50", 403),
    ] {
        let head = format!("{code}Origin: {origin}\r\nContent-Length: 0\r\n");
        let request = format!("POST /api/stop HTTP/1.1\r\nHost: 10.0.0.50\r\n{head}\r\n");
        let h = lan.open_page(ip(10, 0, 0, 50), &request);
        assert_eq!(lan.answer(h).0, expected, "{origin}");
    }
}

#[test]
fn a_renewed_lease_keeps_what_runs_over_it() {
    let mut lan = Lan::new(Role::Client);
    lan.plan.lease_s = 200;
    lan.until(|l| status(l) == State::Routed);
    let conn = lan.connect(FAR, ECHO);
    lan.resolve("forever.test").unwrap();
    let seen = lan.dhcp_seen;
    for _ in 0..5 {
        lan.wait(50);
        assert_eq!(lan.echo(conn, b"still here"), b"still here");
    }
    assert!(lan.dhcp_seen > seen, "never renewed");
    assert_eq!(status(&mut lan), State::Routed);
    assert_eq!(lan.net().cached_names(), 1);
    assert!(lan.net().diagnostics().lease.unwrap().1 > 60);
}

/// A connection, a cached name and a verified network, then `lose` it.
fn lost_by(lose: fn(&mut Lan), wait_s: u64) -> Lan {
    let mut lan = Lan::new(Role::Client);
    // Shorter than the connection's idle limit.
    lan.plan.lease_s = 40;
    lan.until(|l| status(l) == State::Routed);
    let conn = lan.connect(FAR, ECHO);
    lan.resolve("forever.test").unwrap();
    lan.net().mark_verified();
    assert!(lan.net().internet_ready());
    lose(&mut lan);
    lan.wait(wait_s);
    assert_eq!(lan.net().fault(), Some(Fault::LeaseLost));
    assert_eq!(lan.net().address(), None);
    assert_eq!(lan.net().gateway(), None);
    assert!(lan.net().name_servers().is_empty());
    assert_eq!(lan.net().cached_names(), 0);
    assert!(!lan.net().internet_ready());
    assert_eq!(lan.net().state(conn), failed(ConnError::NetworkChanged));
    assert_eq!(lan.net().connect(FAR, ECHO), Err(ConnError::Unreachable));
    assert_eq!(lan.resolve("forever.test"), Err(DnsError::NoServer));
    lan
}

#[test]
fn an_expired_lease_drops_everything() {
    let mut lan = lost_by(|l| l.plan.silent = true, 45);
    lan.plan.silent = false;
    lan.until(|l| status(l) == State::Routed);
    assert_eq!(lan.net().fault(), None);
}

#[test]
fn a_refused_renewal_drops_everything() {
    // The lease is renewed at its half; the refusal is for that request.
    let mut lan = Lan::new(Role::Client);
    lan.plan.lease_s = 200;
    lan.until(|l| status(l) == State::Routed);
    lan.plan.nak = true;
    lan.until(|l| {
        l.step_by(1000);
        l.net().fault() == Some(Fault::LeaseLost)
    });
    assert_eq!(lan.net().address(), None);
    lan.plan.nak = false;
    lan.until(|l| status(l) == State::Routed);
}

#[test]
fn no_server_is_told_and_asked_again() {
    let mut lan = Lan::new(Role::Client);
    lan.plan.silent = true;
    lan.wait(29);
    assert_eq!(status(&mut lan), State::Configuring);
    lan.wait(2);
    assert_eq!(status(&mut lan), State::Failed);
    assert_eq!(lan.net().fault(), Some(Fault::NoDhcpServer));
    let seen = lan.dhcp_seen;
    lan.wait(25);
    assert!(lan.dhcp_seen > seen);
    lan.plan.silent = false;
    lan.wait(15);
    assert_eq!(status(&mut lan), State::Routed);
}

#[test]
fn a_gateway_that_cannot_be_one_is_left_out() {
    for router in [ip(10, 0, 1, 1), ip(10, 0, 0, 50), ip(10, 0, 0, 255)] {
        let mut lan = Lan::new(Role::Client);
        lan.plan.router = Some(router);
        lan.until(|l| l.net().address().is_some());
        assert_eq!(status(&mut lan), State::Degraded, "{router}");
        assert_eq!(lan.net().fault(), Some(Fault::BadGateway));
        assert_eq!(lan.net().gateway(), None);
        assert_eq!(lan.net().connect(FAR, ECHO), Err(ConnError::Unreachable));
        lan.net().mark_verified();
        assert!(!lan.net().internet_ready());
    }
}

#[test]
fn a_lease_with_less_is_said_to_have_less() {
    let cases = [
        (None, false, State::LocalReady),
        (None, true, State::Degraded),
        (Some(ip(10, 0, 0, 1)), false, State::Degraded),
    ];
    for (router, names, expected) in cases {
        let mut lan = Lan::new(Role::Client);
        lan.plan.router = router;
        if !names {
            lan.plan.dns = vec![];
        }
        lan.until(|l| l.net().address().is_some());
        assert_eq!(status(&mut lan), expected);
    }
}

#[test]
fn an_address_that_no_host_can_have_fails() {
    let mut lan = Lan::new(Role::Client);
    lan.plan.address = ip(10, 0, 0, 255);
    lan.until(|l| status(l) == State::Failed);
    assert_eq!(lan.net().fault(), Some(Fault::BadAddress));
    assert_eq!(lan.net().address(), None);
    // Nor does a role made by hand, past the parser.
    let bad = Role::Static {
        address: ip(224, 0, 0, 1),
        prefix: 40,
        gateway: None,
        dns: vec![],
    };
    let mut lan = Lan::new(bad);
    lan.pass(100);
    assert_eq!(status(&mut lan), State::Failed);
    assert_eq!(lan.net().address(), None);
}

#[test]
fn a_new_link_to_another_subnet() {
    let mut lan = Lan::routed();
    let conn = lan.connect(FAR, ECHO);
    lan.resolve("forever.test").unwrap();
    // A request half sent to the page.
    let old = lan.open_page(ip(10, 0, 0, 50), "GET / HT");
    lan.pass(50);
    lan.net().set_link(false);
    assert_eq!(status(&mut lan), State::LinkDown);
    assert_eq!(lan.net().state(conn), failed(ConnError::LinkLost));
    assert_eq!(lan.net().address(), None);
    assert_eq!(lan.net().cached_names(), 0);
    let before = lan.net().traffic();
    lan.pass(1000);
    assert_eq!(lan.net().traffic(), before);
    lan.sockets.remove(old);
    lan.renumber(Plan::subnet(3));
    lan.net().set_link(true);
    assert_eq!(status(&mut lan), State::Configuring);
    lan.until(|l| status(l) == State::Routed);
    assert_eq!(lan.net().address(), Some(ip(10, 0, 3, 50)));
    assert_eq!(lan.get("10.0.3.50", "/", "").0, 200);
    assert_eq!(lan.get("10.0.0.50", "/", "").0, 421);
    lan.net().abort(conn);
    let conn = lan.connect(FAR, ECHO);
    assert_eq!(lan.echo(conn, b"again"), b"again");
}

#[test]
fn a_static_address_and_turning_it_off() {
    let mut lan = Lan::new(fixed());
    lan.pass(100);
    assert_eq!(status(&mut lan), State::Routed);
    assert_eq!(lan.resolve("a.test"), Ok(vec![FAR]));
    let conn = lan.connect(FAR, ECHO);
    assert_eq!(lan.echo(conn, b"static"), b"static");
    lan.net().mark_verified();
    assert!(lan.net().internet_ready());
    lan.net().set_enabled(false);
    assert_eq!(status(&mut lan), State::Disabled);
    assert!(!lan.net().internet_ready());
    assert_eq!(lan.net().state(conn), failed(ConnError::LinkLost));
    lan.net().set_enabled(true);
    assert_eq!(status(&mut lan), State::Routed);
    assert!(!lan.net().internet_ready());
    assert_eq!(lan.dhcp_seen, 0);
}

#[test]
fn names_and_aliases_are_resolved_and_remembered() {
    let mut lan = Lan::routed();
    assert_eq!(lan.resolve("a.test"), Ok(vec![FAR]));
    assert_eq!(lan.resolve("A.Test."), Ok(vec![FAR]));
    assert_eq!(lan.resolve("alias.test"), Ok(vec![FAR]));
    assert_eq!(lan.resolve("10.1.2.3"), Ok(vec![ip(10, 1, 2, 3)]));
    assert_eq!(lan.resolve("not a name"), Err(DnsError::BadName));
    assert_eq!(lan.asked.len(), 2);
    // 60 seconds of life.
    lan.wait(61);
    lan.resolve("a.test").unwrap();
    assert_eq!(lan.asked.len(), 3);
    // No life is not remembered, and a long one is cut to an hour.
    lan.resolve("zero.test").unwrap();
    lan.resolve("zero.test").unwrap();
    assert_eq!(lan.asked.len(), 5);
    lan.plan.lease_s = 100_000;
    lan.resolve("forever.test").unwrap();
    lan.wait(3601);
    lan.resolve("forever.test").unwrap();
    assert_eq!(
        lan.asked.iter().filter(|a| a.0 == "forever.test").count(),
        2
    );
}

#[test]
fn a_name_that_is_not_there_is_remembered_briefly() {
    let mut lan = Lan::routed();
    assert_eq!(lan.resolve("none.test"), Err(DnsError::NotFound));
    assert_eq!(lan.resolve("none.test"), Err(DnsError::NotFound));
    assert_eq!(lan.asked.len(), 1);
    lan.pass(NEGATIVE_MS + 100);
    assert_eq!(lan.resolve("none.test"), Err(DnsError::NotFound));
    assert_eq!(lan.asked.len(), 2);
}

#[test]
fn bad_answers_end_in_the_right_error() {
    let mut lan = Lan::routed();
    for (name, why) in [
        ("malformed.test", DnsError::Malformed),
        ("loop.test", DnsError::Malformed),
        ("short.test", DnsError::Malformed),
        ("truncated.test", DnsError::Truncated),
        ("wrongid.test", DnsError::TimedOut),
        ("silent.test", DnsError::TimedOut),
    ] {
        let start = lan.now;
        assert_eq!(lan.resolve(name), Err(why), "{name}");
        assert!(lan.now - start <= 4 * TRY_MS + 200, "{name}");
    }
    assert_eq!(lan.net().cached_names(), 0);
    // A forged answer with another id comes first and is passed over.
    assert_eq!(lan.resolve("forged.test"), Ok(vec![FAR]));
}

#[test]
fn the_second_name_server_is_asked() {
    let mut lan = Lan::routed();
    for name in ["second.test", "servfail.test"] {
        lan.asked.clear();
        assert_eq!(lan.resolve(name), Ok(vec![FAR]), "{name}");
        let servers: Vec<_> = lan.asked.iter().map(|a| a.1).collect();
        assert_eq!(servers, [ip(10, 0, 0, 1), ip(10, 0, 0, 2)], "{name}");
    }
}

#[test]
fn lookups_and_the_cache_are_bounded() {
    let mut lan = Lan::routed();
    let silent: Vec<String> = (0..LOOKUPS).map(|n| format!("silent.n{n}")).collect();
    for name in &silent {
        assert_eq!(lan.net().resolve(name), Poll::Pending);
    }
    assert_eq!(
        lan.net().resolve("a.test"),
        Poll::Ready(Err(DnsError::Busy))
    );
    lan.net().cancel_resolve(&silent[0]);
    assert_eq!(lan.resolve("a.test"), Ok(vec![FAR]));
    // Results nobody asks about do not fill the table for ever.
    lan.wait(60);
    assert_eq!(lan.net().resolve("b.test"), Poll::Pending);
    for n in 0..CACHE + 8 {
        lan.resolve(&format!("n{n}.test")).unwrap();
    }
    assert_eq!(lan.net().cached_names(), CACHE);
}

#[test]
fn four_connections_and_no_fifth() {
    let mut lan = Lan::routed();
    let conns: Vec<_> = (0..4).map(|_| lan.connect(FAR, ECHO)).collect();
    assert_eq!(lan.net().connect(FAR, ECHO), Err(ConnError::Full));
    for (n, &conn) in conns.iter().enumerate() {
        let data: Vec<u8> = (0..100_000u32).map(|i| (i as usize + n) as u8).collect();
        assert_eq!(lan.echo(conn, &data), data);
    }
    lan.net().close(conns[0]);
    assert_eq!(lan.net().state(conns[0]), failed(ConnError::Stale));
    assert_eq!(lan.net().send(conns[0], b"x"), 0);
    lan.pass(100);
    let new = lan.connect(FAR, ECHO);
    assert_eq!(lan.net().state(new), ConnState::Open);
    lan.net().abort(conns[1]);
    // At once, before the next poll.
    lan.net().connect(FAR, ECHO).unwrap();
}

#[test]
fn what_cannot_be_connected_to() {
    let mut lan = Lan::routed();
    for to in [
        ip(0, 0, 0, 0),
        ip(127, 0, 0, 1),
        ip(224, 0, 0, 1),
        ip(10, 0, 0, 50),
        ip(10, 0, 0, 255),
    ] {
        let got = lan.net().connect(to, ECHO);
        assert_eq!(got, Err(ConnError::BadEndpoint), "{to}");
    }
    assert_eq!(lan.net().connect(FAR, 0), Err(ConnError::BadEndpoint));
}

#[test]
fn refused_timed_out_and_reset_are_told_apart() {
    let mut lan = Lan::routed();
    let refused = lan.connect(FAR, REFUSED);
    assert_eq!(lan.net().state(refused), failed(ConnError::Refused));
    let start = lan.now;
    let silent = lan.connect(FAR, SILENT);
    assert_eq!(lan.net().state(silent), failed(ConnError::TimedOut));
    assert!((10_000..11_000).contains(&(lan.now - start)));
    let reset = lan.connect(FAR, RESET);
    assert_eq!(lan.net().state(reset), ConnState::Open);
    lan.net().send(reset, b"x");
    lan.pass(200);
    assert_eq!(lan.net().state(reset), failed(ConnError::Reset));
}

#[test]
fn an_idle_connection_times_out_and_a_busy_one_does_not() {
    let mut lan = Lan::routed();
    let quiet = lan.connect(FAR, QUIET);
    let busy = lan.connect(FAR, ECHO);
    // The same bytes each time: the buffers look the same at every poll.
    for _ in 0..(2 * IDLE_MS / 1000) {
        assert_eq!(lan.echo(busy, b"tick"), b"tick");
        lan.pass(1000);
    }
    assert_eq!(lan.net().state(busy), ConnState::Open);
    assert_eq!(lan.net().state(quiet), failed(ConnError::TimedOut));
}

#[test]
fn the_other_side_ending_leaves_its_bytes() {
    let mut lan = Lan::routed();
    let conn = lan.connect(FAR, ECHO);
    let echo = lan.echo(conn, b"one");
    assert_eq!(echo, b"one");
    lan.net().send(conn, b"last words");
    lan.pass(100);
    // The router closes: end each of its echo connections.
    for (_, socket) in lan.sockets.iter_mut() {
        if let smoltcp::socket::Socket::Tcp(s) = socket {
            if s.state() == smoltcp::socket::tcp::State::Established {
                s.close();
            }
        }
    }
    lan.pass(100);
    assert_eq!(lan.net().state(conn), ConnState::PeerClosed);
    let mut got = [0; 64];
    let n = lan.net().receive(conn, &mut got);
    assert_eq!(&got[..n], b"last words");
    lan.net().close(conn);
    lan.pass(100);
}

#[test]
fn the_link_lost_in_the_middle_of_a_transfer() {
    let mut lan = Lan::routed();
    let conn = lan.connect(FAR, ECHO);
    let data = vec![7; 64 << 10];
    lan.net().send(conn, &data);
    lan.step();
    lan.net().set_link(false);
    assert_eq!(lan.net().state(conn), failed(ConnError::LinkLost));
    assert_eq!(lan.net().send(conn, &data), 0);
    assert_eq!(lan.net().receive(conn, &mut [0; 64]), 0);
    lan.pass(100);
    lan.net().set_link(true);
    lan.until(|l| status(l) == State::Routed);
    assert_eq!(lan.net().state(conn), failed(ConnError::LinkLost));
    lan.net().close(conn);
    assert_eq!(lan.net().state(conn), failed(ConnError::Stale));
}

#[test]
fn a_page_is_served_while_a_transfer_runs() {
    let mut lan = Lan::routed();
    let conn = lan.connect(FAR, ECHO);
    let data: Vec<u8> = (0..1_000_000u32).map(|i| (i % 251) as u8).collect();
    let (mut sent, mut got) = (0, Vec::new());
    let request = "GET / HTTP/1.1\r\nHost: 10.0.0.50\r\n\r\n";
    let page = lan.open_page(ip(10, 0, 0, 50), request);
    let mut answered = 0;
    let mut piece = [0; 4096];
    let mut steps = 0;
    while got.len() < data.len() {
        sent += lan.net().send(conn, &data[sent..]);
        lan.step();
        let n = lan.net().receive(conn, &mut piece);
        got.extend_from_slice(&piece[..n]);
        let s = lan.sockets.get_mut::<smoltcp::socket::tcp::Socket>(page);
        while s.can_recv() {
            answered += s.recv(|b| (b.len(), b.len())).unwrap();
        }
        if !s.may_recv() && answered > 0 && got.len() < data.len() {
            // The whole page came while bytes were still on their way out.
            steps += 1;
        }
        assert!(sent <= data.len());
    }
    assert_eq!(got, data);
    assert!(answered > 10_000 && steps > 0, "{answered} {steps}");
}

/// The router stands for the computer at the other end of the cable.
#[test]
fn on_a_foreign_network_only_the_gateway_gets_the_page() {
    let mut lan = Lan::routed();
    assert_eq!(lan.get("10.0.0.50", "/", "").0, 200);
    lan.iface.update_ip_addrs(|a| {
        a.clear();
        a.push("10.0.0.99/24".parse().unwrap()).unwrap();
    });
    assert_eq!(lan.net().gateway(), Some(ip(10, 0, 0, 1)));
    let request = "GET / HTTP/1.1\r\nHost: 10.0.0.50\r\n\r\n";
    let h = lan.open_page(ip(10, 0, 0, 50), request);
    lan.pass(2000);
    let s = lan.sockets.get_mut::<smoltcp::socket::tcp::Socket>(h);
    assert!(
        !s.can_recv() && !s.is_open(),
        "a stranger was answered or kept"
    );
    // Unless the person who started the phone wants that.
    lan.server.answer_all();
    let h = lan.open_page(ip(10, 0, 0, 50), request);
    assert_eq!(lan.answer(h).0, 200);
}

/// The phone's own network, with a program on its computer that knows names.
#[test]
fn a_helper_on_the_computer_answers_names_and_is_the_way_out() {
    let mut lan = Lan::new(Role::Helper);
    lan.iface.update_ip_addrs(|a| {
        a.clear();
        a.push("192.168.77.2/24".parse().unwrap()).unwrap();
    });
    lan.pass(100);
    assert_eq!(status(&mut lan), State::Routed);
    assert_eq!(lan.net().address(), Some(ip(192, 168, 77, 1)));
    assert_eq!(lan.net().gateway(), Some(ip(192, 168, 77, 2)));
    assert!(lan.resolve("a.test").is_ok());
    assert!(lan.asked.iter().all(|a| a.1 == ip(192, 168, 77, 2)));
    let conn = lan.net().connect(ip(192, 168, 77, 2), ECHO).unwrap();
    lan.until(|l| l.net().state(conn) == ConnState::Open);
    assert_eq!(lan.get("192.168.77.1", "/", "").0, 200);
}

#[test]
fn on_a_foreign_network_the_api_too_answers_the_gateway_alone() {
    let mut lan = Lan::routed();
    lan.server.allow_api(|out| {
        out.fill(7);
        true
    });
    assert_eq!(lan.get("10.0.0.50", "/v1/models", "").0, 401);
    lan.iface.update_ip_addrs(|a| {
        a.clear();
        a.push("10.0.0.99/24".parse().unwrap()).unwrap();
    });
    for path in ["/health", "/v1/models"] {
        let request = format!("GET {path} HTTP/1.1\r\nHost: 10.0.0.50\r\n\r\n");
        let h = lan.open_page(ip(10, 0, 0, 50), &request);
        lan.pass(2000);
        let s = lan.sockets.get_mut::<smoltcp::socket::tcp::Socket>(h);
        assert!(!s.can_recv() && !s.is_open(), "{path}");
    }
}

/// No router in the lease, or one that cannot be: nobody is known, so nobody
/// is answered.
#[test]
fn a_lease_without_a_router_answers_nobody() {
    for router in [None, Some(ip(10, 0, 1, 1))] {
        let mut lan = Lan::new(Role::Client);
        lan.plan.router = router;
        lan.until(|l| l.net().address().is_some());
        let request = "GET / HTTP/1.1\r\nHost: 10.0.0.50\r\n\r\n";
        let h = lan.open_page(ip(10, 0, 0, 50), request);
        lan.pass(2000);
        let s = lan.sockets.get_mut::<smoltcp::socket::tcp::Socket>(h);
        assert!(!s.can_recv() && !s.is_open(), "{router:?}");
    }
}
