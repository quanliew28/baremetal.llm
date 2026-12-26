use super::*;
use alloc::format;

fn request(method: Method, url: &str) -> Request {
    let mut r = Request::new(method, Url::parse(url).unwrap());
    r.header("Authorization", "Bearer t").unwrap();
    r.header("Cookie", "c=1").unwrap();
    r.secret("X-Key", "k").unwrap();
    r.header("Range", "bytes=1-").unwrap();
    r
}

fn answer(status: u16, location: &str) -> Head {
    Head::parse(format!("HTTP/1.1 {status} R\r\nLocation: {location}\r\n\r\n").as_bytes()).unwrap()
}

fn names(r: &Request) -> Vec<&str> {
    r.headers().iter().map(|h| h.name.as_str()).collect()
}

fn fault(f: RedirectFault) -> Option<Error> {
    Some(Error::Redirect(f))
}

#[test]
fn credentials_stay_with_their_origin() {
    let from = request(Method::Get, "https://a.com/x");
    let same = Redirects::default()
        .follow(&from, &answer(302, "/y"))
        .unwrap();
    assert_eq!(names(&same).len(), 4);
    for to in ["https://b.com/x", "https://a.com:444/x"] {
        let next = Redirects::default()
            .follow(&from, &answer(307, to))
            .unwrap();
        assert_eq!(names(&next), ["Range"], "{to}");
    }
    let from = request(Method::Get, "http://a.com/x");
    let up = Redirects::default()
        .follow(&from, &answer(301, "https://a.com/x"))
        .unwrap();
    assert_eq!(names(&up), ["Range"]);
}

#[test]
fn refusals() {
    let get = request(Method::Get, "https://a.com/x");
    let follow = |r: &Request, h: &Head| Redirects::default().follow(r, h).err();
    assert_eq!(
        follow(&get, &answer(302, "http://a.com/x")),
        fault(RedirectFault::Downgrade)
    );
    assert_eq!(follow(&get, &answer(302, "/x")), fault(RedirectFault::Loop));
    assert_eq!(
        follow(&get, &answer(302, "ftp://a/")),
        fault(RedirectFault::BadTarget)
    );
    let none = Head::parse(b"HTTP/1.1 302 R\r\n\r\n").unwrap();
    assert_eq!(follow(&get, &none), fault(RedirectFault::BadTarget));
    assert_eq!(follow(&get, &answer(200, "/y")), Some(Error::Status(200)));

    let mut r = Redirects::default();
    let next = r.follow(&get, &answer(302, "/y")).unwrap();
    assert_eq!(
        r.follow(&next, &answer(302, "/x")).err(),
        fault(RedirectFault::Loop)
    );

    let mut r = Redirects::new(2);
    let mut at = get.clone();
    for n in 0..2 {
        at = r.follow(&at, &answer(302, &format!("/{n}"))).unwrap();
    }
    assert_eq!(
        r.follow(&at, &answer(302, "/z")).err(),
        fault(RedirectFault::TooMany)
    );
}

#[test]
fn posts() {
    let mut post = request(Method::Post, "https://a.com/x");
    post.header("Content-Type", "a/b").unwrap();
    post.body(Body::Whole(b"data".to_vec())).unwrap();
    for status in [301, 302, 307, 308] {
        let got = Redirects::default().follow(&post, &answer(status, "/y"));
        assert_eq!(got.err(), fault(RedirectFault::Replay), "{status}");
    }
    // 303 reads the result, also at the same address.
    let next = Redirects::default()
        .follow(&post, &answer(303, "/x"))
        .unwrap();
    assert_eq!(next.method, Method::Get);
    assert_eq!(next.body.len(), 0);
    assert!(!names(&next).contains(&"Content-Type"));
    let mut told = Redirects::default();
    told.replay_posts();
    let next = told.follow(&post, &answer(307, "/y")).unwrap();
    assert_eq!((next.method, next.body.len()), (Method::Post, 4));
}

#[test]
fn plain_http_only_to_home_addresses() {
    let from = request(Method::Get, "http://192.168.1.2/m");
    let follow = |to: &str| Redirects::default().follow(&from, &answer(302, to));
    for home in [
        "http://10.0.0.1/x",
        "http://172.16.0.1/x",
        "http://172.31.255.254:8080/x",
        "http://192.168.200.9/x",
        "http://169.254.1.1/x",
        "http://127.0.0.1/x",
        "/x",
        "https://public.example/x",
    ] {
        assert!(follow(home).is_ok(), "{home}");
    }
    for away in [
        "http://public.example/x",
        "//public.example/x",
        "http://8.8.8.8/x",
        "http://172.32.0.1/x",
        "http://0.0.0.0/x",
        "http://255.255.255.255/x",
        "http://nas.local/x",
        "http://localhost/x",
    ] {
        assert_eq!(
            follow(away).err(),
            fault(RedirectFault::Downgrade),
            "{away}"
        );
    }
    // https to http stays refused, at home too.
    let from = request(Method::Get, "https://a.com/x");
    let got = Redirects::default().follow(&from, &answer(302, "http://10.0.0.1/x"));
    assert_eq!(got.err(), fault(RedirectFault::Downgrade));
}
