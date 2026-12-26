//! What the device can say about itself: `system.*`. The platform keeps
//! [`Facts`] up to date; the tools read them and touch no hardware.

use alloc::format;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::cell::RefCell;

use crate::policy::Caps;
use crate::schema::{Field, Kind};
use crate::tools::{Effect, ToolError, ToolSpec, Toolbox, Work};
use crate::Value;

/// `None`: this device cannot tell, or not now. Never an estimate.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Facts {
    pub device: String,
    pub up_seconds: u64,
    pub cores: Option<u32>,
    pub prompt_tokens_per_second: Option<f32>,
    pub reply_tokens_per_second: Option<f32>,
    pub first_token_ms: Option<f32>,
    pub memory: Memory,
    pub millicelsius: Option<i32>,
    /// Work is held back until it is cooler.
    pub cooling_down: bool,
    /// Work stops at this temperature.
    pub limit_millicelsius: Option<i32>,
    pub battery_percent: Option<u8>,
    pub charging: Option<bool>,
    pub model: Option<Model>,
    /// What this device and this build can do, e.g. `touch`, `wifi`.
    pub can: Vec<String>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    pub free: Option<u64>,
    pub total: Option<u64>,
    pub weights: Option<u64>,
    pub context: Option<u64>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Model {
    pub name: String,
    pub architecture: String,
    pub quantisation: String,
    pub context_limit: u32,
    pub context_used: u32,
}

const fn field(name: &'static str, kind: Kind, about: &'static str) -> Field {
    Field {
        name,
        kind,
        required: false,
        about,
    }
}

const fn spec(name: &'static str, about: &'static str, output: &'static [Field]) -> ToolSpec {
    ToolSpec {
        name,
        about,
        input: &[],
        output,
        needs: Caps::READ_SYSTEM,
        effect: Effect::Reads,
        budget_ns: 1_000_000_000,
        repeatable: false,
    }
}

const TEXT: Kind = Kind::Text(256);

const SPECS: &[ToolSpec] = &[
    spec(
        "system.stats",
        "Tells the device's name, time since start, processor cores and speed of the model.",
        &[
            field("device", TEXT, ""),
            field("up_seconds", Kind::Number, ""),
            field("cores", Kind::Number, ""),
            field("prompt_tokens_per_second", Kind::Number, ""),
            field("reply_tokens_per_second", Kind::Number, ""),
            field("first_token_ms", Kind::Number, ""),
            field("not_available", TEXT, ""),
        ],
    ),
    spec(
        "system.memory",
        "Tells the free, used and total memory in MB, and the part the model takes.",
        &[
            field("free_mb", Kind::Number, ""),
            field("used_mb", Kind::Number, ""),
            field("total_mb", Kind::Number, ""),
            field("weights_mb", Kind::Number, ""),
            field("context_mb", Kind::Number, ""),
            field("not_available", TEXT, ""),
        ],
    ),
    spec(
        "system.temperature",
        "Tells the processor's temperature in degrees Celsius.",
        &[
            field("celsius", Kind::Number, ""),
            field("limit_celsius", Kind::Number, ""),
            field("cooling_down", Kind::Bool, ""),
            field("not_available", TEXT, ""),
        ],
    ),
    spec(
        "system.battery",
        "Tells the battery's charge in percent and whether it is charging.",
        &[
            field("percent", Kind::Number, ""),
            field("charging", Kind::Bool, ""),
            field("not_available", TEXT, ""),
        ],
    ),
    spec(
        "system.model_info",
        "Tells the loaded language model's name, kind, size in MB and how many tokens its context holds.",
        &[
            field("name", TEXT, ""),
            field("architecture", TEXT, ""),
            field("quantisation", TEXT, ""),
            field("weights_mb", Kind::Number, ""),
            field("context_limit_tokens", Kind::Number, ""),
            field("context_used_tokens", Kind::Number, ""),
            field("context_free_tokens", Kind::Number, ""),
            field("not_available", TEXT, ""),
        ],
    ),
    spec(
        "system.capabilities",
        "Lists what this device can do.",
        &[field("can", Kind::Any, "")],
    ),
];

/// The `system.*` tools.
#[derive(Clone, Debug)]
pub struct System(pub Rc<RefCell<Facts>>);

/// The members of a result; what is not known is named, not left out in silence.
#[derive(Default)]
struct Members {
    known: Vec<(String, Value)>,
    missing: Vec<&'static str>,
}

impl Members {
    fn put(&mut self, name: &'static str, value: Option<Value>) {
        match value {
            Some(value) => self.known.push((name.to_string(), value)),
            None => self.missing.push(name),
        }
    }

    fn done(mut self) -> Result<Work, ToolError> {
        if self.known.is_empty() {
            return Err(ToolError::Unsupported("this device cannot measure that"));
        }
        if !self.missing.is_empty() {
            let names = Value::Text(self.missing.join(", "));
            self.known.push(("not_available".to_string(), names));
        }
        Ok(Work::Done(Value::Object(self.known)))
    }
}

fn whole(n: impl Into<i128>) -> Value {
    Value::Int(n.into())
}

/// `value / 10^digits` with its digits as they are.
fn decimal(value: i64, digits: u32) -> Value {
    let unit = 10i64.pow(digits);
    if value % unit == 0 {
        return whole(value / unit);
    }
    Value::Float(value as f64 / unit as f64)
}

/// One digit after the point.
fn tenths(n: f32) -> Option<Value> {
    (n.is_finite() && n.abs() < 1e9).then(|| {
        let half = if n < 0.0 { -0.5 } else { 0.5 };
        decimal((f64::from(n) * 10.0 + half) as i64, 1)
    })
}

fn mb(bytes: Option<u64>) -> Option<Value> {
    bytes.map(|b| whole(b / 1_000_000))
}

fn short(text: &str) -> Value {
    Value::Text(crate::context::prefix(text, 128).to_string())
}

impl Toolbox for System {
    fn specs(&self) -> &[ToolSpec] {
        SPECS
    }

    fn begin(&mut self, tool: &ToolSpec, _: &Value, _: u64) -> Result<Work, ToolError> {
        let Ok(facts) = self.0.try_borrow() else {
            return Err(ToolError::Failed("the device is busy; try again".into()));
        };
        let mut out = Members::default();
        match tool.name {
            "system.stats" => {
                out.put("device", Some(short(&facts.device)));
                out.put("up_seconds", Some(whole(facts.up_seconds)));
                out.put("cores", facts.cores.map(whole));
                out.put(
                    "prompt_tokens_per_second",
                    facts.prompt_tokens_per_second.and_then(tenths),
                );
                out.put(
                    "reply_tokens_per_second",
                    facts.reply_tokens_per_second.and_then(tenths),
                );
                out.put("first_token_ms", facts.first_token_ms.and_then(tenths));
            }
            "system.memory" => {
                let m = &facts.memory;
                let used = m.total.zip(m.free).map(|(t, f)| t.saturating_sub(f));
                out.put("free_mb", mb(m.free));
                out.put("used_mb", mb(used));
                out.put("total_mb", mb(m.total));
                out.put("weights_mb", mb(m.weights));
                out.put("context_mb", mb(m.context));
            }
            "system.temperature" => {
                let Some(now) = facts.millicelsius else {
                    return Err(ToolError::Unsupported("no temperature can be read"));
                };
                let round = |t: i32| decimal(i64::from(t).div_euclid(100), 1);
                out.put("celsius", Some(round(now)));
                out.put("limit_celsius", facts.limit_millicelsius.map(round));
                out.put("cooling_down", Some(Value::Bool(facts.cooling_down)));
            }
            "system.battery" => {
                out.put("percent", facts.battery_percent.map(whole));
                out.put("charging", facts.charging.map(Value::Bool));
            }
            "system.model_info" => {
                let Some(model) = &facts.model else {
                    return Err(ToolError::NotFound("no model is loaded".into()));
                };
                out.put("name", Some(short(&model.name)));
                let known = |text: &str| (!text.is_empty()).then(|| short(text));
                out.put("architecture", known(&model.architecture));
                out.put("quantisation", known(&model.quantisation));
                out.put("weights_mb", mb(facts.memory.weights));
                out.put("context_limit_tokens", Some(whole(model.context_limit)));
                out.put("context_used_tokens", Some(whole(model.context_used)));
                let free = model.context_limit.saturating_sub(model.context_used);
                out.put("context_free_tokens", Some(whole(free)));
            }
            "system.capabilities" => {
                let can = facts.can.iter().take(32).map(|c| short(c)).collect();
                out.put("can", Some(Value::Array(can)));
            }
            other => return Err(ToolError::Failed(format!("{other} is not a system tool"))),
        }
        out.done()
    }

    fn poll(&mut self, _: u64) -> Result<Work, ToolError> {
        Err(ToolError::Cancelled)
    }

    fn cancel(&mut self) {}
}
