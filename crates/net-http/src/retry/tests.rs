use super::*;

#[test]
fn timeouts() {
    let times = Timeouts {
        connect_ms: 10,
        first_byte_ms: 20,
        idle_ms: 30,
    };
    let mut watch = Watch::new(times, 100);
    assert_eq!(watch.check(109), Ok(()));
    assert_eq!(watch.check(110), Err(Error::Timeout(Phase::Connect)));
    watch.connected(110);
    watch.sent(120);
    assert_eq!(watch.check(139), Ok(()));
    assert_eq!(watch.check(140), Err(Error::Timeout(Phase::FirstByte)));
    watch.received(140);
    assert_eq!(watch.check(169), Ok(()));
    assert_eq!(watch.check(170), Err(Error::Timeout(Phase::Between)));
    // A clock that goes back is no timeout.
    assert_eq!(watch.check(0), Ok(()));
}

#[test]
fn pauses_grow_and_end() {
    let mut retry = Retry::default();
    let pause = |r: &mut Retry| r.next(Method::Get, &Error::Interrupted, None);
    let got: [_; 6] = core::array::from_fn(|_| pause(&mut retry));
    assert_eq!(
        got,
        [
            Some(1000),
            Some(2000),
            Some(4000),
            Some(8000),
            Some(16000),
            None
        ]
    );
    retry.reset();
    assert_eq!(pause(&mut retry), Some(1000));
    retry.attempts = 100;
    for _ in 0..90 {
        assert!(pause(&mut retry).unwrap() <= retry.max_ms);
    }
}

#[test]
fn what_is_repeated() {
    let next = |method, error, after| Retry::default().next(method, &error, after);
    assert_eq!(
        next(Method::Get, Error::Status(429), Some(5000)),
        Some(5000)
    );
    assert_eq!(next(Method::Get, Error::Status(503), Some(1)), Some(1000));
    assert_eq!(
        next(Method::Head, Error::Status(503), Some(u64::MAX)),
        Some(120_000)
    );
    for method in [Method::Post, Method::Put] {
        assert_eq!(next(method, Error::Interrupted, None), None);
    }
    assert_eq!(next(Method::Get, Error::Name, None), Some(1000));
    for error in [
        Error::NoSuchName,
        Error::Status(404),
        Error::Status(401),
        Error::Digest,
        Error::StorageFull,
        Error::Tls(crate::TlsFault::Expired),
        Error::Protocol(crate::Protocol::Framing),
    ] {
        assert_eq!(next(Method::Get, error, None), None, "{error:?}");
    }
}
