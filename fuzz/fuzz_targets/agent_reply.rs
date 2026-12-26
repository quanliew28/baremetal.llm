//! Any bytes as a model's reply, whole and in pieces: the stream ends with the
//! reply the call reader gives for the whole, and shows only text that is in
//! it. The first two bytes choose the sizes of the pieces.
#![no_main]
use agent::call::{parse_bytes, render, Reply, MAX_CALLS, MAX_PARAMS, MAX_REPLY};
use agent::stream::Stream;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let [first, second, reply @ ..] = data else {
        return;
    };
    let whole = parse_bytes(reply);
    if let Reply::Calls(calls) = &whole {
        assert!((1..=MAX_CALLS).contains(&calls.len()));
        for call in calls {
            let agent::Value::Object(members) = &call.input else {
                panic!("the arguments are no object");
            };
            assert!(members.len() <= MAX_PARAMS);
            let _ = render(call);
        }
    }
    let mut stream = Stream::new();
    let mut shown = String::new();
    let mut rest = reply;
    let mut sizes = [first, second].into_iter().cycle();
    while !rest.is_empty() {
        let size = usize::from(*sizes.next().unwrap_or(&1)).max(1);
        let (piece, left) = rest.split_at(size.min(rest.len()));
        rest = left;
        shown.push_str(&stream.push(piece));
        let _ = (stream.call_complete(), stream.done());
    }
    assert_eq!(stream.finish(), whole);
    if reply.len() <= MAX_REPLY {
        assert_eq!(stream.shown(), shown.len());
        assert!(String::from_utf8_lossy(reply).starts_with(&shown));
    }
});
