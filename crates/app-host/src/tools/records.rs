//! `experiments.history`, `experience.search`, `benchmark.last`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use agent::tools::ToolError;
use agent::Value;

use super::out::{self, int, line, list as array, text};
use crate::evolve::{Experiment, Numbers, Records};
use crate::experience::{Experience, Query};
use crate::manager::Manager;

const EXPERIMENTS: usize = 8;
const FOUND: usize = 6;

/// The app asked for, if one is. An app that is gone may still have records.
fn wanted(manager: &Manager<'_>, input: &Value) -> Option<String> {
    let given = input.get("app")?.text()?;
    Some(match out::app(manager, given) {
        Ok(found) => String::from(found.id.as_str()),
        Err(_) => String::from(given),
    })
}

/// The records of the app, or of all, newest first.
fn records(manager: &mut Manager<'_>, input: &Value) -> Result<Vec<Experiment>, ToolError> {
    let app = wanted(manager, input);
    let (all, _) = Records::new(manager.files())
        .list()
        .map_err(|e| ToolError::Failed(format!("the records cannot be read: {e}")))?;
    Ok(all
        .into_iter()
        .rev()
        .filter(|e| app.as_ref().is_none_or(|a| e.app == *a))
        .collect())
}

pub(super) fn history(manager: &mut Manager<'_>, input: &Value) -> Result<Value, ToolError> {
    let all = records(manager, input)?;
    let count = all.len();
    let shown = all.iter().take(EXPERIMENTS).map(|e| {
        let to = e
            .candidate
            .map_or_else(|| String::from("-"), |v| format!("v{v}"));
        let measured = e.measured.map_or_else(String::new, |m| {
            format!(", median {} to {}", e.baseline.median, m.median)
        });
        text(format!(
            "#{} {} v{} to {to} {} {:?}{measured}: {}",
            e.id,
            line(&e.app, 24),
            e.parent,
            e.objective.name(),
            e.decision,
            line(&e.reason, 80),
        ))
    });
    Ok(out::fit(
        [("experiments", array(shown)), ("count", int(count))],
        count > EXPERIMENTS,
    ))
}

pub(super) fn search(manager: &mut Manager<'_>, input: &Value) -> Result<Value, ToolError> {
    let words = String::from(out::arg(input, "query")?);
    let app = wanted(manager, input);
    let (memory, damage) = Experience::load(manager.files());
    if let Some(why) = damage.filter(|_| memory.is_empty()) {
        return Err(ToolError::Failed(format!(
            "what was tried cannot be read: {}",
            line(&why, 100)
        )));
    }
    let query = Query {
        app: app.clone().unwrap_or_default(),
        words,
        ..Query::default()
    };
    let mut found = memory.search(&query, memory.len());
    found.retain(|f| app.as_ref().is_none_or(|a| f.entry.app == *a));
    let cut = found.len() > FOUND;
    let shown = found.iter().take(FOUND).map(|f| {
        let e = &f.entry;
        let how = if e.worked { "worked" } else { "failed" };
        text(format!(
            "{} {how}: {} => {} (x{})",
            line(&e.app, 24),
            line(&e.change, 48),
            line(&e.result, 64),
            e.count
        ))
    });
    Ok(out::fit([("found", array(shown))], cut))
}

fn numbers(n: &Numbers) -> Value {
    text(format!(
        "median {} worst {} total {} instructions, peak {} bytes",
        n.median, n.worst, n.total, n.peak_memory
    ))
}

pub(super) fn benchmark(manager: &mut Manager<'_>, input: &Value) -> Result<Value, ToolError> {
    let all = records(manager, input)?;
    let Some(last) = all.first() else {
        return Err(ToolError::NotFound(String::from(
            "nothing has been measured; apps.evolve measures",
        )));
    };
    let mut members = Vec::from([
        ("app", text(line(&last.app, 24))),
        ("experiment", int(last.id)),
        ("version", int(last.parent)),
        ("before", numbers(&last.baseline)),
    ]);
    if let Some(after) = &last.measured {
        members.push(("after", numbers(after)));
    }
    Ok(out::fit(members, false))
}
