use agent::schema::{check, to_json_schema, Field, Kind};
use agent::{json, Value};

const fn field(name: &'static str, kind: Kind, required: bool) -> Field {
    Field {
        name,
        kind,
        required,
        about: "x",
    }
}

const FIELDS: &[Field] = &[
    field("s", Kind::Text(4), true),
    field("i", Kind::Int { min: -5, max: 100 }, false),
    field("n", Kind::Number, false),
    field("b", Kind::Bool, false),
    field("c", Kind::Choice(&["red", "green"]), false),
];

fn run(input: &str) -> Result<Value, String> {
    let input = json::parse(input.as_bytes()).unwrap();
    check(FIELDS, &input).map_err(|e| e.to_string())
}

#[test]
fn texts_become_their_kinds_in_field_order() {
    let got = run(r#"{"c":" red ","b":"false","n":"12","i":"12","s":" é "}"#).unwrap();
    let want = json::parse(r#"{"s":" é ","i":12,"n":12,"b":false,"c":"red"}"#.as_bytes()).unwrap();
    assert!(got == want);
    let got = run(r#"{"s":"a","i":-5,"n":1.5,"b":true,"c":null}"#).unwrap();
    assert!(got.get("n") == Some(&Value::Float(1.5)));
    assert!(got.get("c").is_none());
}

#[test]
fn refusals_name_the_field_and_the_expectation() {
    let cases = [
        (r#"{}"#, "s", "missing"),
        (r#"{"s":null}"#, "s", "missing"),
        (r#"{"s":"abcde"}"#, "s", "at most 4"),
        (r#"{"s":5}"#, "s", "text"),
        (r#"{"s":"","i":101}"#, "i", "-5 to 100"),
        (r#"{"s":"","i":"-6"}"#, "i", "-5 to 100"),
        (r#"{"s":"","i":"1.0"}"#, "i", "whole"),
        (r#"{"s":"","i":1.0}"#, "i", "whole"),
        (r#"{"s":"","i":"99999999999999999999"}"#, "i", "whole"),
        (r#"{"s":"","n":"nan"}"#, "n", "number"),
        (r#"{"s":"","n":"1e999"}"#, "n", "number"),
        (r#"{"s":"","b":"yes"}"#, "b", "true or false"),
        (r#"{"s":"","c":"blue"}"#, "c", "red, green"),
        (r#"{"s":"","z":1}"#, "z", "takes s, i"),
        (r#"[1]"#, "", "object"),
    ];
    for (input, field, word) in cases {
        let said = run(input).unwrap_err();
        assert!(
            said.starts_with(field) && said.contains(word),
            "{input}: {said}"
        );
    }
    let twice = Value::Object(vec![
        ("s".into(), Value::Text("a".into())),
        ("s".into(), Value::Text("b".into())),
    ]);
    assert!(check(FIELDS, &twice)
        .unwrap_err()
        .to_string()
        .contains("twice"));
    let long = Value::Object(vec![("x".repeat(10_000), Value::Null)]);
    assert!(check(FIELDS, &long).unwrap_err().to_string().len() < 200);
}

#[test]
fn json_schema() {
    let text = to_json_schema(FIELDS);
    let schema = json::parse(text.as_bytes()).unwrap();
    let properties = schema.get("properties").unwrap();
    assert!(properties.get("s").unwrap().get("maxLength") == Some(&Value::Int(4)));
    assert!(properties.get("i").unwrap().get("minimum") == Some(&Value::Int(-5)));
    assert!(text.contains(r#""enum":["red","green"]"#));
    assert!(schema.get("required") == Some(&Value::Array(vec![Value::Text("s".into())])));
    json::parse(to_json_schema(&[]).as_bytes()).unwrap();
}
