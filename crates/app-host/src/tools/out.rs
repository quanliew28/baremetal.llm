//! Results held to [`MAX_RESULT`], and errors a small model can act on.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use agent::registry::Registry;
use agent::tools::ToolError;
use agent::Value;
use applang::program::{Use, USES};
use applang::Diagnostic;

use super::MAX_RESULT;
use crate::experience::clean;
use crate::manager::{Error, Manager};
use crate::model::{AppId, Manifest};

pub(super) fn text(s: impl Into<String>) -> Value {
    Value::Text(s.into())
}

pub(super) fn int(n: impl TryInto<i128>) -> Value {
    Value::Int(n.try_into().unwrap_or(i128::MAX))
}

pub(super) fn list(items: impl IntoIterator<Item = Value>) -> Value {
    Value::Array(items.into_iter().collect())
}

pub(super) fn uses(uses: &[Use]) -> Value {
    list(
        USES.iter()
            .filter(|(_, u)| uses.contains(u))
            .map(|(name, _)| text(*name)),
    )
}

/// The length of a value as the agent writes it.
pub(super) fn rendered(value: &Value) -> usize {
    Registry::result_text(value, usize::MAX).len()
}

/// The longest prefix of at most `most` bytes.
pub(super) fn prefix(s: &str, most: usize) -> &str {
    let mut end = most.min(s.len());
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    s.get(..end).unwrap_or("")
}

/// The object of `members` with `cut` behind them, shortened from its
/// longest members until it fits.
pub(super) fn fit<'a>(members: impl IntoIterator<Item = (&'a str, Value)>, cut: bool) -> Value {
    let mut members: Vec<(String, Value)> = members
        .into_iter()
        .map(|(n, v)| (n.to_string(), v))
        .collect();
    members.push(("cut".to_string(), Value::Bool(cut)));
    let mut value = Value::Object(members);
    loop {
        let over = rendered(&value).saturating_sub(MAX_RESULT);
        let Value::Object(members) = &mut value else {
            return value;
        };
        if over == 0 {
            return value;
        }
        let longest = members
            .iter_mut()
            .filter(|(_, v)| match v {
                Value::Text(t) => !t.is_empty(),
                Value::Array(a) => !a.is_empty(),
                _ => false,
            })
            .max_by_key(|(_, v)| rendered(v));
        match longest {
            // As many at once as make up for what is over.
            Some((_, Value::Array(a))) => {
                let mut gone = 0;
                while gone < over {
                    let Some(item) = a.pop() else { break };
                    gone += rendered(&item) + 1;
                }
            }
            Some((_, Value::Text(t))) => {
                let keep = prefix(t, t.len().saturating_sub(over + 8)).len();
                t.truncate(keep);
                if keep > 0 {
                    t.push('…');
                }
            }
            _ => return value,
        }
        if let Some((_, flag)) = members.last_mut() {
            *flag = Value::Bool(true);
        }
    }
}

/// Text that holds no trusted test's name or expectations.
pub(super) fn scrub(why: &str) -> String {
    match why.find("trusted test \"") {
        Some(at) => format!("{}a trusted test failed", why.get(..at).unwrap_or("")),
        None => why.to_string(),
    }
}

/// One line of at most `most` bytes, without what the model must not see.
pub(super) fn line(why: &str, most: usize) -> String {
    clean(&scrub(why), most)
}

fn diagnostic(d: &Diagnostic) -> String {
    let mut out = format!("line {}: {}", d.line, d.message);
    if let Some(hint) = &d.hint {
        out.push_str("; ");
        out.push_str(hint);
    }
    out
}

pub(super) fn compile_error(found: &[Diagnostic]) -> ToolError {
    let first = found.first().map(diagnostic).unwrap_or_default();
    ToolError::Failed(line(&format!("it does not compile: {first}"), 300))
}

pub(super) fn failed(error: Error) -> ToolError {
    match error {
        Error::Compile(found) => compile_error(&found),
        Error::Rejected(trial) => {
            let why = trial.first_failure.as_deref().unwrap_or("a test failed");
            ToolError::Failed(line(&format!("rejected, nothing changed: {why}"), 300))
        }
        other => ToolError::Failed(line(&other.to_string(), 300)),
    }
}

/// A string argument; the registry has checked that it is there.
pub(super) fn arg<'a>(input: &'a Value, name: &str) -> Result<&'a str, ToolError> {
    input
        .get(name)
        .and_then(Value::text)
        .ok_or_else(|| ToolError::BadArgument(format!("{name}: missing")))
}

pub(super) fn number(input: &Value, name: &str) -> u64 {
    match input.get(name) {
        Some(Value::Int(n)) => u64::try_from(*n).unwrap_or(0),
        _ => 0,
    }
}

/// The app an argument means: by id, else by name. An unknown one names the
/// nearest there is.
pub(super) fn app<'a>(manager: &'a Manager<'_>, given: &str) -> Result<&'a Manifest, ToolError> {
    let apps = manager.list();
    let by_name = || {
        let mut named = apps.iter().filter(|m| m.name.eq_ignore_ascii_case(given));
        named.next().filter(|_| named.next().is_none())
    };
    if let Some(found) = apps
        .iter()
        .find(|m| m.id.as_str() == given)
        .or_else(by_name)
    {
        return Ok(found);
    }
    let wanted = AppId::from_name(given);
    let near = Registry::nearest(wanted.as_str(), apps.iter().map(|m| m.id.as_str()));
    let hint = match near {
        Some(near) => format!("; nearest is {near}"),
        None => "; there are no apps".to_string(),
    };
    Err(ToolError::NotFound(format!(
        "no app \"{}\"{hint}",
        line(given, 40)
    )))
}

pub(super) fn app_id(manager: &Manager<'_>, input: &Value) -> Result<AppId, ToolError> {
    Ok(app(manager, arg(input, "app")?)?.id.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whatever_is_put_in_fits() {
        let long = "<\u{1}\"é".repeat(500);
        let value = fit(
            [
                ("a", text(long.clone())),
                ("b", list((0..100).map(|_| text(long.clone())))),
                ("c", text(long)),
            ],
            false,
        );
        assert!(rendered(&value) <= MAX_RESULT);
        assert_eq!(value.get("cut"), Some(&Value::Bool(true)));
    }
}
