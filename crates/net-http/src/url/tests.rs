use super::*;

#[test]
fn parses() {
    let url = Url::parse("HTTPS://Example.COM:8443/a/b?t=1#frag").unwrap();
    assert_eq!(url.scheme, Scheme::Https);
    assert_eq!(url.host, Host::Name("example.com".into()));
    assert_eq!(url.port, 8443);
    assert_eq!(
        (url.path.as_str(), url.query.as_deref()),
        ("/a/b", Some("t=1"))
    );
    let url = Url::parse("http://192.168.0.1").unwrap();
    assert_eq!(url.host, Host::V4([192, 168, 0, 1]));
    assert_eq!((url.port, url.path.as_str()), (80, "/"));
    assert_eq!(Url::parse("http://a?q").unwrap().text(), "http://a/?q");
}

#[test]
fn refuses() {
    let long = format!("http://a/{}", "x".repeat(MAX_URL));
    let label = format!("http://{}.com/", "a".repeat(MAX_LABEL + 1));
    for bad in [
        "",
        "a.com",
        "ftp://a/",
        "file:///etc",
        "http://",
        "http:///x",
        "http://u@a/",
        "http://u:p@a/",
        "http://a:0/",
        "http://a:65536/",
        "http://a:/",
        "http://a:+1/",
        "http://[::1]/",
        "http://a b/",
        "http://a/\r\n",
        "http://a/\0",
        "http://a/é",
        "http://a\\b/",
        "http://a..b/",
        "http://a./",
        "http://127.1/",
        "http://2130706433/",
        "http://0x7f.0.0.1/",
        "http://010.0.0.1/",
        "http://256.0.0.1/",
        "http://1.2.3.4.5/",
        "http://a%40b/",
        &long,
        &label,
    ] {
        assert_eq!(Url::parse(bad), Err(Error::BadUrl), "{bad}");
    }
}

#[test]
fn resolves() {
    let base = Url::parse("https://a.com:444/x/y/z?q=1").unwrap();
    for (location, want) in [
        ("http://b.org/n", "http://b.org/n"),
        ("//c.net/m?k", "https://c.net/m?k"),
        ("/r", "https://a.com:444/r"),
        ("r?s", "https://a.com:444/x/y/r?s"),
        ("../r", "https://a.com:444/x/r"),
        ("../../../../r", "https://a.com:444/r"),
        ("./", "https://a.com:444/x/y/"),
        ("..", "https://a.com:444/x/"),
        ("?only", "https://a.com:444/x/y/z?only"),
        ("", "https://a.com:444/x/y/z?q=1"),
        ("#f", "https://a.com:444/x/y/z?q=1"),
        ("/a:b", "https://a.com:444/a:b"),
    ] {
        assert_eq!(base.resolve(location).unwrap().text(), want, "{location}");
    }
    for bad in ["javascript:alert(1)", "ftp://a/", "a b", "/\r", "//u@h/"] {
        assert_eq!(base.resolve(bad), Err(Error::BadUrl), "{bad}");
    }
}

#[test]
fn origins_and_debug() {
    let a = Url::parse("https://a.com/x?token=SECRET").unwrap();
    assert!(a.same_origin(&Url::parse("https://A.com:443/y").unwrap()));
    for other in ["http://a.com/", "https://b.com/", "https://a.com:444/"] {
        assert!(!a.same_origin(&Url::parse(other).unwrap()));
    }
    assert!(!format!("{a:?}").contains("SECRET"));
    assert_eq!(a.without_query(), "https://a.com/x");
}
