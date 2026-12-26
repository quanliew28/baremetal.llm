//! The tools that change something. Each needs its capability, checked by the
//! registry before the call gets here.

use alloc::format;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use agent::tools::ToolError;
use agent::Value;
use applang::program::Use;

use super::out::{self, int, line, text};
use super::{Desk, Job, Run};
use crate::manager::Manager;
use crate::model::{AppId, Origin};
use crate::score::Objective;
use crate::trial::trial;

fn request(input: &Value) -> Result<String, ToolError> {
    let request = out::arg(input, "request")?.trim();
    if request.is_empty() {
        return Err(ToolError::BadArgument(String::from("request: it is empty")));
    }
    Ok(request.to_string())
}

fn handed(app: Option<&AppId>, note: &str) -> Value {
    let mut members = Vec::from([("handed_over", Value::Bool(true)), ("note", text(note))]);
    if let Some(app) = app {
        members.push(("app", text(app.as_str())));
    }
    out::fit(members, false)
}

pub(super) fn create(desk: &Desk, input: &Value) -> Result<Value, ToolError> {
    desk.queue(Job::Create {
        request: request(input)?,
    })?;
    Ok(handed(
        None,
        "handed to the app builder; the app is not made yet",
    ))
}

pub(super) fn edit(
    desk: &Desk,
    manager: &mut Manager<'_>,
    input: &Value,
) -> Result<Value, ToolError> {
    let app = out::app_id(manager, input)?;
    desk.queue(Job::Edit {
        app: app.clone(),
        request: request(input)?,
    })?;
    Ok(handed(
        Some(&app),
        "handed to the app builder; the app is not changed yet",
    ))
}

pub(super) fn evolve(
    desk: &Desk,
    manager: &mut Manager<'_>,
    input: &Value,
) -> Result<Value, ToolError> {
    let app = out::app_id(manager, input)?;
    let wanted = out::arg(input, "objective")?;
    let objective = Objective::ALL
        .into_iter()
        .find(|o| o.name() == wanted)
        .ok_or_else(|| ToolError::BadArgument(String::from("objective: unknown")))?;
    desk.queue(Job::Evolve {
        app: app.clone(),
        objective,
    })?;
    Ok(handed(
        Some(&app),
        "handed over; nothing is changed, and a proposal waits for the user",
    ))
}

pub(super) fn test(
    desk: &Desk,
    manager: &mut Manager<'_>,
    input: &Value,
) -> Result<Value, ToolError> {
    let id = out::app_id(manager, input)?;
    let manifest = manager.manifest(&id).map_err(out::failed)?.clone();
    let version = manager.version(&id, manifest.active).map_err(out::failed)?;
    let program = applang::compile(&version.source).map_err(|e| out::compile_error(&e))?;
    let report = trial(
        &Rc::new(program),
        &manifest.granted,
        manager.limits(),
        &manager.trusted_of(&id),
    );
    let failure = report.first_failure.as_deref().map(|w| line(w, 200));
    let t = report.tested;
    desk.keep_run(
        Run {
            app: id.clone(),
            version: manifest.active,
            tested: t,
            failure: failure.clone(),
        },
        manager,
    );
    let mut members = Vec::from([
        ("app", text(id.as_str())),
        ("version", int(manifest.active)),
        ("ok", Value::Bool(report.passed())),
        ("passed", int(t.own_passed)),
        ("failed", int(t.own_failed)),
        ("trusted_passed", int(t.trusted_passed)),
        ("trusted_failed", int(t.trusted_failed)),
    ]);
    if let Some(why) = failure {
        members.push(("failure", text(why)));
    }
    Ok(out::fit(members, false))
}

fn ran(
    id: &AppId,
    version: u32,
    state: &str,
    previous: Option<u32>,
    wants: &[Use],
) -> Result<Value, ToolError> {
    let mut members = Vec::from([
        ("app", text(id.as_str())),
        ("version", int(version)),
        ("state", text(state)),
    ]);
    if let Some(previous) = previous {
        members.push(("previous", int(previous)));
    }
    if !wants.is_empty() {
        members.push(("wants", out::uses(wants)));
    }
    Ok(out::fit(members, false))
}

pub(super) fn open(manager: &mut Manager<'_>, input: &Value) -> Result<Value, ToolError> {
    let id = out::app_id(manager, input)?;
    manager.open(&id).map_err(out::failed)?;
    let version = manager.manifest(&id).map_err(out::failed)?.active;
    ran(&id, version, "open", None, &[])
}

pub(super) fn close(manager: &mut Manager<'_>, input: &Value) -> Result<Value, ToolError> {
    let id = out::app_id(manager, input)?;
    if !manager.is_open(&id) {
        return Err(ToolError::Failed(String::from("it is not open")));
    }
    manager.close(&id);
    let version = manager.manifest(&id).map_err(out::failed)?.active;
    ran(&id, version, "closed", None, &[])
}

pub(super) fn update(manager: &mut Manager<'_>, input: &Value) -> Result<Value, ToolError> {
    let id = out::app_id(manager, input)?;
    let source = out::arg(input, "source")?;
    let note = input.get("note").and_then(Value::text).unwrap_or("");
    let manifest = manager.manifest(&id).map_err(out::failed)?.clone();
    let program = applang::compile(source).map_err(|e| out::compile_error(&e))?;
    // Named for the user; what is granted stays as it is.
    let wants: Vec<Use> = program
        .uses
        .iter()
        .copied()
        .filter(|u| !manifest.granted.contains(u))
        .collect();
    let installed = manager
        .update(&id, source, Origin::Model, note, &manifest.granted)
        .map_err(out::failed)?;
    ran(
        &id,
        installed.version,
        "installed",
        Some(manifest.active),
        &wants,
    )
}

pub(super) fn rollback(manager: &mut Manager<'_>, input: &Value) -> Result<Value, ToolError> {
    let id = out::app_id(manager, input)?;
    let from = manager.manifest(&id).map_err(out::failed)?.active;
    if manager.previous(&id).is_none() {
        return Err(ToolError::Failed(format!(
            "{} has no earlier version",
            id.as_str()
        )));
    }
    let to = manager.take_back(&id).map_err(out::failed)?;
    ran(&id, to, "rolled back", Some(from), &[])
}
