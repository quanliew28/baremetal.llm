//! Review 2: each ignored test shows one finding and fails while it is open.

use openai_api::reply::{Finish, Kind, Reply, Usage};
use openai_api::request;
use openai_api::tools::{MadeCall, Read, ReplyReader};

/// A reply that is one call of `f` with the text `123` as `code`.
struct OneCall;

impl ReplyReader for OneCall {
    fn push(&mut self, _: &[u8]) -> String {
        String::new()
    }
    fn enough(&self) -> bool {
        false
    }
    fn finish(&mut self) -> Read {
        let arguments = openai_api::json::parse(br#"{"code":"123"}"#).unwrap();
        Read::Calls(vec![MadeCall {
            name: "f".into(),
            arguments,
        }])
    }
}

#[test]
fn a_text_stays_a_text_where_the_schema_takes_one() {
    let body = br#"{"model":"m","messages":[{"role":"user","content":"go"}],"tools":[
        {"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{
        "code":{"anyOf":[{"type":["string","null"]},{"type":"integer"}]}}}}}]}"#;
    let chat = request::chat(body).unwrap();
    let mut reply = Reply::new(Kind::Chat, 1, 0, "m", &chat.params);
    reply.read_calls(&chat.tool_use, Box::new(OneCall));
    let mut out = Vec::new();
    reply.push(b"x", &mut out);
    reply.finish(Finish::Stop, Usage::default(), &mut out);
    let out = String::from_utf8(out).unwrap();
    assert!(out.contains(r#"{\"code\":\"123\"}"#), "{out}");
}
