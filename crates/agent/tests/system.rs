//! `system.*` through the registry, which checks each result as declared.

use std::cell::RefCell;
use std::rc::Rc;

use agent::policy::Caps;
use agent::registry::Registry;
use agent::system::{Facts, Memory, Model, System};
use agent::tools::{ToolError, Work};
use agent::Value;

fn call(facts: Facts, name: &str, caps: Caps) -> Result<Value, ToolError> {
    let system = System(Rc::new(RefCell::new(facts)));
    let mut tools = Registry::new(vec![Box::new(system)]).unwrap();
    match tools.call(name, &Value::Object(vec![]), caps, 0)? {
        Work::Done(value) => Ok(value),
        Work::Running => panic!("it does not run on"),
    }
}

fn phone() -> Facts {
    Facts {
        device: "phone".into(),
        up_seconds: 90,
        memory: Memory {
            free: Some(3_000_000_000),
            total: Some(8_000_000_000),
            weights: None,
            context: None,
        },
        millicelsius: Some(41_260),
        limit_millicelsius: Some(65_000),
        battery_percent: Some(80),
        model: Some(Model {
            name: "m".into(),
            context_limit: 2048,
            ..Model::default()
        }),
        can: vec!["touch".into()],
        ..Facts::default()
    }
}

fn text(name: &str) -> String {
    let value = call(phone(), name, Caps::READ_SYSTEM).unwrap();
    Registry::result_text(&value, 1024)
}

#[test]
fn results_are_what_was_measured_and_name_what_was_not() {
    assert_eq!(
        text("system.memory"),
        r#"{"free_mb":3000,"used_mb":5000,"total_mb":8000,"not_available":"weights_mb, context_mb"}"#
    );
    assert_eq!(
        text("system.temperature"),
        r#"{"celsius":41.2,"limit_celsius":65,"cooling_down":false}"#
    );
    assert_eq!(
        text("system.battery"),
        r#"{"percent":80,"not_available":"charging"}"#
    );
    assert!(text("system.stats").contains(r#""up_seconds":90"#));
    assert!(text("system.model_info").contains(r#""context_limit_tokens":2048"#));
    assert_eq!(text("system.capabilities"), r#"{"can":["touch"]}"#);
}

#[test]
fn nothing_is_made_up() {
    for name in ["system.memory", "system.temperature", "system.battery"] {
        let result = call(Facts::default(), name, Caps::READ_SYSTEM);
        assert!(matches!(result, Err(ToolError::Unsupported(_))), "{name}");
    }
    let result = call(Facts::default(), "system.model_info", Caps::READ_SYSTEM);
    assert!(matches!(result, Err(ToolError::NotFound(_))));
    let odd = Facts {
        reply_tokens_per_second: Some(f32::NAN),
        ..phone()
    };
    let stats = call(odd, "system.stats", Caps::READ_SYSTEM).unwrap();
    assert!(stats.get("reply_tokens_per_second").is_none());
}

#[test]
fn it_must_be_granted() {
    let result = call(phone(), "system.stats", Caps::NONE);
    assert_eq!(result, Err(ToolError::Denied(Caps::READ_SYSTEM)));
}
