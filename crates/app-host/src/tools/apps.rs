//! `apps.list`, `apps.inspect`, `apps.versions`, `apps.test_results`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use agent::tools::ToolError;
use agent::Value;
use applang::edit::outline;
use applang::parser::parse;
use applang::program::Use;

use super::out::{self, int, line, list as array, text};
use super::Desk;
use crate::manager::Manager;
use crate::model::Origin;

pub(super) fn list(manager: &mut Manager<'_>, input: &Value) -> Result<Value, ToolError> {
    let from = usize::try_from(out::number(input, "from")).unwrap_or(usize::MAX);
    let mut entries: Vec<String> = manager
        .list()
        .iter()
        .map(|m| {
            let state = if m.quarantined {
                " stopped-for-failures"
            } else if manager.front() == Some(&m.id) {
                " front"
            } else if manager.is_open(&m.id) {
                " open"
            } else {
                ""
            };
            let name = line(&m.name, 32);
            format!("{} \"{name}\" v{}{state}", m.id.as_str(), m.active)
        })
        .collect();
    let broken = manager.damaged().iter();
    entries.extend(broken.map(|d| format!("{} damaged", d.id.as_str())));
    let count = entries.len();
    let shown = array(entries.into_iter().skip(from).map(text));
    Ok(out::fit([("apps", shown), ("count", int(count))], false))
}

pub(super) fn inspect(
    desk: &Desk,
    manager: &mut Manager<'_>,
    input: &Value,
) -> Result<Value, ToolError> {
    let id = out::app_id(manager, input)?;
    let manifest = manager.manifest(&id).map_err(out::failed)?.clone();
    let version = manager.version(&id, manifest.active).map_err(out::failed)?;
    let parsed = parse(&version.source);
    let (shape, asked): (String, Vec<Use>) = match parsed.diagnostics.first() {
        None => (
            outline(&parsed.app),
            applang::compile(&version.source).map_or_else(|_| Vec::new(), |p| p.uses),
        ),
        Some(why) => (format!("it does not compile: {why}"), Vec::new()),
    };
    let wants: Vec<Use> = asked
        .into_iter()
        .filter(|u| !manifest.granted.contains(u))
        .collect();
    let front_fault = (manager.front() == Some(&id))
        .then(|| manager.fault())
        .flatten();
    let failure = manager
        .trouble(&id)
        .or(front_fault)
        .map(String::from)
        .or_else(|| desk.last_run(&id, manifest.active).and_then(|r| r.1));
    let mut members = Vec::from([
        ("app", text(id.as_str())),
        ("name", text(line(&manifest.name, 64))),
        ("version", int(manifest.active)),
        ("open", Value::Bool(manager.is_open(&id))),
        ("granted", out::uses(&manifest.granted)),
        ("wants", out::uses(&wants)),
        (
            "versions",
            array(manifest.versions.iter().rev().map(|&n| int(n))),
        ),
        ("outline", text(shape)),
    ]);
    if let Some(good) = manifest.good {
        members.push(("good", int(good)));
    }
    if let Some(why) = failure {
        members.push(("failure", text(line(&why, 200))));
    }
    Ok(out::fit(members, false))
}

pub(super) fn versions(manager: &mut Manager<'_>, input: &Value) -> Result<Value, ToolError> {
    let id = out::app_id(manager, input)?;
    let active = manager.manifest(&id).map_err(out::failed)?.active;
    let mut kept = manager.versions(&id).map_err(out::failed)?;
    kept.reverse();
    let shown = kept.iter().map(|v| {
        let origin = match v.origin {
            Origin::Template => "template",
            Origin::Model => "model",
            Origin::User => "user",
            Origin::Evolution => "evolution",
            Origin::Fixture => "fixture",
        };
        let parent = v.parent.map_or_else(String::new, |p| format!(" from v{p}"));
        let t = v.tested;
        let passed = u32::from(t.own_passed) + u32::from(t.trusted_passed);
        let all = passed + u32::from(t.own_failed) + u32::from(t.trusted_failed);
        let note = match v.note.is_empty() {
            true => String::new(),
            false => format!(" \"{}\"", line(&v.note, 48)),
        };
        text(format!(
            "v{} {origin}{parent} tests {passed}/{all}{note}",
            v.number
        ))
    });
    Ok(out::fit(
        [
            ("app", text(id.as_str())),
            ("active", int(active)),
            ("versions", array(shown)),
        ],
        false,
    ))
}

pub(super) fn test_results(
    desk: &Desk,
    manager: &mut Manager<'_>,
    input: &Value,
) -> Result<Value, ToolError> {
    let id = out::app_id(manager, input)?;
    let active = manager.manifest(&id).map_err(out::failed)?.active;
    let (tested, failure, from) = match desk.last_run(&id, active) {
        Some((tested, failure)) => (tested, failure, "apps.test"),
        None => {
            let version = manager.version(&id, active).map_err(out::failed)?;
            (version.tested, None, "install")
        }
    };
    let failure = failure.or_else(|| manager.trouble(&id).map(String::from));
    let mut members = Vec::from([
        ("app", text(id.as_str())),
        ("version", int(active)),
        ("from", text(from)),
        ("passed", int(tested.own_passed)),
        ("failed", int(tested.own_failed)),
        ("trusted_passed", int(tested.trusted_passed)),
        ("trusted_failed", int(tested.trusted_failed)),
    ]);
    if let Some(why) = failure {
        members.push(("failure", text(line(&why, 200))));
    }
    Ok(out::fit(members, false))
}
