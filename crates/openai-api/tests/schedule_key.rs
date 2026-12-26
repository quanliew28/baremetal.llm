use openai_api::error::ApiError;
use openai_api::key::{ApiKey, Keys, Scopes, KEY_BYTES, MAX_KEYS};
use openai_api::schedule::{Event, Scheduler, LOCAL_GRACE_MS, QUEUE_MS};

#[test]
fn one_runs_two_wait() {
    let mut s = Scheduler::new();
    let a = s.submit(0).unwrap();
    assert_eq!(s.poll(0, true), Some(Event::Start(a)));
    let b = s.submit(1).unwrap();
    let c = s.submit(2).unwrap();
    assert_eq!(s.submit(3), Err(ApiError::QUEUE_FULL));
    assert_eq!(s.poll(3, true), None);
    s.done(a);
    assert_eq!(s.poll(4, true), Some(Event::Start(b)));
    assert!(s.gone(b));
    assert_eq!(s.poll(5, true), Some(Event::Start(c)));
    s.done(c);
    assert_eq!((s.poll(6, true), s.running()), (None, None));
}

#[test]
fn three_fit_before_the_first_poll() {
    let mut s = Scheduler::new();
    for _ in 0..3 {
        s.submit(0).unwrap();
    }
    assert_eq!(s.submit(0), Err(ApiError::QUEUE_FULL));
}

#[test]
fn a_waiting_client_that_goes() {
    let mut s = Scheduler::new();
    let a = s.submit(0).unwrap();
    s.poll(0, true);
    let b = s.submit(0).unwrap();
    let c = s.submit(0).unwrap();
    assert!(!s.gone(b));
    s.done(a);
    assert_eq!(s.poll(0, true), Some(Event::Start(c)));
    // Old tickets do nothing.
    s.done(a);
    assert!(!s.gone(b));
    assert_eq!(s.running(), Some(c));
}

#[test]
fn waiting_has_an_end() {
    let mut s = Scheduler::new();
    let a = s.submit(0).unwrap();
    s.poll(0, true);
    let b = s.submit(10).unwrap();
    let c = s.submit(20).unwrap();
    assert_eq!(s.poll(10 + QUEUE_MS - 1, true), None);
    assert_eq!(s.poll(10 + QUEUE_MS, true), Some(Event::Expired(b)));
    assert_eq!(s.poll(20 + QUEUE_MS, true), Some(Event::Expired(c)));
    assert_eq!(s.running(), Some(a));
}

#[test]
fn nothing_starts_while_not_ready() {
    let mut s = Scheduler::new();
    let a = s.submit(0).unwrap();
    assert_eq!(s.poll(1, false), None);
    assert_eq!(s.poll(2, true), Some(Event::Start(a)));
    s.done(a);
    let b = s.submit(3).unwrap();
    assert_eq!(s.poll(3 + QUEUE_MS, false), Some(Event::Expired(b)));
}

#[test]
fn the_user_comes_first() {
    let mut s = Scheduler::new();
    let a = s.submit(0).unwrap();
    s.poll(0, true);
    let b = s.submit(0).unwrap();
    assert_eq!(s.local_begins(), Some(a));
    assert_eq!(s.local_begins(), None);
    assert_eq!(s.submit(1), Err(ApiError::IN_USE));
    assert_eq!(s.poll(1, true), None);
    s.local_ends(100);
    let c = s.submit(101).unwrap();
    assert_eq!(s.poll(100 + LOCAL_GRACE_MS - 1, true), None);
    assert_eq!(s.poll(100 + LOCAL_GRACE_MS, true), Some(Event::Start(b)));
    s.done(b);
    assert_eq!(s.poll(100 + LOCAL_GRACE_MS, true), Some(Event::Start(c)));
    // Ending what never began holds nothing up.
    let mut s = Scheduler::new();
    s.local_ends(5);
    let a = s.submit(5).unwrap();
    assert_eq!(s.poll(5, true), Some(Event::Start(a)));
}

fn bearer(key: &str) -> String {
    format!("Bearer {key}")
}

#[test]
fn keys() {
    let mut keys = Keys::new();
    assert_eq!(
        keys.check(Some("Bearer x"), Scopes::INFERENCE),
        Err(ApiError::UNAUTHORIZED)
    );
    let (secret, key) = ApiKey::new([0xab; KEY_BYTES], Scopes::INFERENCE);
    assert_eq!(secret.reveal(), format!("bml-{}", "ab".repeat(KEY_BYTES)));
    let slot = keys.add(key).unwrap();
    let good = bearer(secret.reveal());
    assert_eq!(keys.check(Some(&good), Scopes::INFERENCE), Ok(()));
    assert_eq!(
        keys.check(Some(&good.replace("Bearer", "bearer")), Scopes::INFERENCE),
        Ok(())
    );
    assert_eq!(
        keys.check(Some(&good), Scopes::FILES),
        Err(ApiError::FORBIDDEN)
    );
    assert_eq!(
        keys.check(Some(&good), Scopes::INFERENCE.with(Scopes::ADMIN)),
        Err(ApiError::FORBIDDEN)
    );
    for bad in [
        None,
        Some(""),
        Some("Bearer"),
        Some("Basic x"),
        Some(secret.reveal()),
    ] {
        assert_eq!(
            keys.check(bad, Scopes::INFERENCE),
            Err(ApiError::UNAUTHORIZED)
        );
    }
    let mut wrong = good.clone();
    wrong.pop();
    assert!(keys.check(Some(&wrong), Scopes::INFERENCE).is_err());

    let new = keys.rotate(slot, [1; KEY_BYTES]).unwrap();
    assert!(keys.check(Some(&good), Scopes::INFERENCE).is_err());
    let newer = bearer(new.reveal());
    assert_eq!(keys.check(Some(&newer), Scopes::INFERENCE), Ok(()));

    let (digest, scopes) = keys.get(slot).unwrap().stored();
    let mut read_back = Keys::new();
    read_back.add(ApiKey::from_stored(digest, scopes));
    assert_eq!(read_back.check(Some(&newer), Scopes::INFERENCE), Ok(()));

    keys.revoke(slot);
    keys.revoke(99);
    assert!(keys.check(Some(&newer), Scopes::INFERENCE).is_err());
    assert!(keys.rotate(slot, [2; KEY_BYTES]).is_none());
    for _ in 0..MAX_KEYS {
        assert!(keys.add(ApiKey::from_stored(digest, scopes)).is_some());
    }
    assert!(keys.add(ApiKey::from_stored(digest, scopes)).is_none());
}

#[test]
fn a_key_is_never_shown() {
    let (secret, key) = ApiKey::new([0xcd; KEY_BYTES], Scopes::ADMIN);
    let mut keys = Keys::new();
    keys.add(key);
    let shown = format!(
        "{secret:?} {key:?} {keys:?} {:?}",
        keys.check(Some(&bearer(secret.reveal())), Scopes::FILES)
    );
    let digest = format!("{:?}", key.stored().0);
    assert!(!shown.contains("cdcd") && !shown.contains("bml-") && !shown.contains(&digest));
}
