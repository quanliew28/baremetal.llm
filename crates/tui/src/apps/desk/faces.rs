//! The launcher's screens, as views of the same widgets apps use.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use agent::run::Check;
use app_host::dashboard;
use app_host::manager::{Manager, VersionInfo};
use app_host::model::{AppId, Origin};
use app_host::tools::Job;
use app_host::workflow::{End, Runner};
use applang::vm::Node;
use applang::widgets::{Widget, WIDGETS};
use applang::Value;

use super::super::asking::Told;
use super::super::making::Shown;
use super::Act;

/// Characters of one piece of a source.
const PIECE: usize = 3000;

/// A view being made, and what each of its buttons does.
#[derive(Default)]
pub(super) struct Page {
    pub nodes: Vec<Node>,
    pub acts: Vec<Act>,
}

fn node(widget: Widget, args: &[Value], children: Vec<Node>) -> Node {
    let mut args = args.to_vec();
    let want = WIDGETS.get(widget as usize).map_or(0, |w| w.params.len());
    args.resize(want, Value::None);
    Node {
        widget,
        args,
        children,
        line: 0,
    }
}

fn optional(text: &str) -> Value {
    if text.is_empty() {
        Value::None
    } else {
        Value::text(text)
    }
}

pub(super) fn text(words: &str, size: &str, color: &str) -> Node {
    let args = [Value::text(words), optional(size), optional(color)];
    node(Widget::Text, &args, Vec::new())
}

fn card(title: &str, children: Vec<Node>) -> Node {
    node(Widget::Card, &[optional(title)], children)
}

fn row(children: Vec<Node>) -> Node {
    node(Widget::Row, &[], children)
}

impl Page {
    fn button(&mut self, label: &str, act: Act, size: &str, color: &str) -> Node {
        let at = i64::try_from(self.acts.len()).unwrap_or(0);
        self.acts.push(act);
        let args = [
            Value::text(label),
            Value::Int(at),
            optional(size),
            optional(color),
        ];
        node(Widget::Button, &args, Vec::new())
    }

    fn push_button(&mut self, label: &str, act: Act, color: &str) {
        let b = self.button(label, act, "", color);
        self.nodes.push(b);
    }

    fn dialog(&mut self, title: &str, words: &str, yes: (&str, Act), no: Act) {
        let yes = self.button(yes.0, yes.1, "", "warn");
        let no = self.button("Cancel", no, "", "");
        let children = Vec::from([text(words, "", ""), row(Vec::from([yes, no]))]);
        let args = [Value::Bool(true), Value::text(title)];
        self.nodes.push(node(Widget::Dialog, &args, children));
    }
}

/// An app's state in plain words, and the color to say it in.
fn state_of(manager: &Manager<'_>, id: &AppId) -> (String, &'static str) {
    let Ok(m) = manager.manifest(id) else {
        return (String::from("damaged"), "bad");
    };
    let why = manager.trouble(id);
    if m.quarantined {
        let why = why.unwrap_or("it failed too often");
        (format!("not started: {why}"), "bad")
    } else if let Some(why) = why {
        (why.to_string(), "warn")
    } else if manager.is_open(id) && manager.front() != Some(id) {
        (String::from("running in the background"), "good")
    } else if m.probation {
        (String::from("on trial"), "warn")
    } else if m.good.is_none() {
        (String::from("new"), "accent")
    } else {
        (String::from("ready"), "dim")
    }
}

fn status(manager: &Manager<'_>, id: &AppId) -> Node {
    let (words, color) = state_of(manager, id);
    let version = manager.manifest(id).map_or(0, |m| m.active);
    text(&format!("version {version}, {words}"), "small", color)
}

/// `columns` 1 or 2.
pub(super) fn launcher(manager: &Manager<'_>, columns: i64) -> Page {
    let mut page = Page::default();
    page.push_button("New app", Act::Ask(None), "good");
    page.push_button("Ask", Act::Task, "");
    page.push_button("Dashboard", Act::Dashboard, "");
    let mut cards = Vec::new();
    for manifest in manager.list() {
        let id = manifest.id.clone();
        let open = page.button(&manifest.name, Act::Open(id.clone()), "large", "accent");
        let more = page.button("More", Act::More(id.clone()), "", "");
        let line = row(Vec::from([status(manager, &id), more]));
        cards.push(card("", Vec::from([open, line])));
    }
    for damaged in manager.damaged() {
        let id = damaged.id.clone();
        let remove = page.button("Remove", Act::AskRemove(id), "", "bad");
        let children = Vec::from([
            text(damaged.id.as_str(), "large", ""),
            text(&format!("damaged: {}", damaged.why), "small", "bad"),
            remove,
        ]);
        cards.push(card("", children));
    }
    if cards.is_empty() {
        page.nodes.push(text("No apps yet.", "large", ""));
        let hint = "Apps that are made or installed appear here. \
                    The ones that came with the phone can be added again.";
        page.nodes.push(text(hint, "", "dim"));
        page.push_button("Add the built-in apps", Act::Restore, "accent");
    } else if columns > 1 {
        let grid = node(Widget::Grid, &[Value::Int(columns)], cards);
        page.nodes.push(grid);
    } else {
        page.nodes.extend(cards);
    }
    page
}

pub(super) fn menu(manager: &Manager<'_>, id: &AppId) -> Page {
    let mut page = Page::default();
    page.nodes.push(status(manager, id));
    page.push_button("Open", Act::Open(id.clone()), "accent");
    page.push_button("Change", Act::Ask(Some(id.clone())), "good");
    page.push_button("Improve", Act::Improve(id.clone()), "good");
    page.push_button("Versions", Act::Versions(id.clone()), "");
    if manager.previous(id).is_some() {
        page.push_button("Take back", Act::TakeBack(id.clone()), "");
    }
    page.push_button("Source", Act::Source(id.clone()), "");
    page.push_button("Remove", Act::AskRemove(id.clone()), "bad");
    page.push_button("Back", Act::Launcher, "");
    page
}

fn maker(origin: Origin) -> &'static str {
    match origin {
        Origin::Template => "template",
        Origin::Model => "local model",
        Origin::User => "you",
        Origin::Evolution => "improved",
        Origin::Fixture => "test",
    }
}

/// Newest first; `asked` is the version to be confirmed.
pub(super) fn versions(id: &AppId, list: &[VersionInfo], active: u32, asked: Option<u32>) -> Page {
    let mut page = Page::default();
    page.push_button("Back", Act::More(id.clone()), "");
    for v in list.iter().rev() {
        let t = v.tested;
        let passed = u32::from(t.own_passed) + u32::from(t.trusted_passed);
        let all = passed + u32::from(t.own_failed) + u32::from(t.trusted_failed);
        let by = format!("by {}, {passed} of {all} tests passed", maker(v.origin));
        let mut children = Vec::from([text(&by, "small", "dim")]);
        if !v.note.is_empty() {
            children.push(text(&v.note, "", ""));
        }
        let number = v.number;
        let title = if number == active {
            format!("Version {number} (in use)")
        } else {
            let verb = if number < active {
                "Go back to"
            } else {
                "Use version"
            };
            let act = Act::AskBack(id.clone(), number);
            children.push(page.button(&format!("{verb} {number}"), act, "", ""));
            format!("Version {number}")
        };
        page.nodes.push(card(&title, children));
    }
    if let Some(number) = asked {
        page.dialog(
            &format!("Use version {number}?"),
            "It is tested first. The version in use stays in the list.",
            ("Yes", Act::Activate(id.clone(), number)),
            Act::Versions(id.clone()),
        );
    }
    page
}

pub(super) fn remove(manager: &Manager<'_>, id: &AppId, name: &str) -> Page {
    let mut page = if manager.manifest(id).is_ok() {
        menu(manager, id)
    } else {
        launcher(manager, 1)
    };
    let no = if manager.manifest(id).is_ok() {
        Act::More(id.clone())
    } else {
        Act::Launcher
    };
    page.dialog(
        &format!("Remove {name}?"),
        "All its versions and what it kept are deleted.",
        ("Yes, remove", Act::Remove(id.clone())),
        no,
    );
    page
}

/// Pieces small enough for one text each, cut at line ends where possible.
fn pieces(source: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut piece = String::new();
    let mut held = 0;
    for line in source.split('\n') {
        let long = line.chars().count();
        if held > 0 && held + long > PIECE {
            out.push(core::mem::take(&mut piece));
            held = 0;
        }
        if held > 0 {
            piece.push('\n');
        }
        for c in line.chars() {
            if held >= PIECE {
                out.push(core::mem::take(&mut piece));
                held = 0;
            }
            piece.push(c);
            held += 1;
        }
        // An empty line counts too.
        held += 1;
    }
    out.push(piece);
    out
}

pub(super) fn source(id: &AppId, source: &str) -> Page {
    let mut page = Page::default();
    page.push_button("Back", Act::More(id.clone()), "");
    for piece in pieces(source.trim_end()) {
        page.nodes.push(text(&piece, "small", ""));
    }
    page
}

/// What a trap means, for a person.
fn plain(what: &str) -> &str {
    if what.starts_with("OutOfFuel") {
        "It ran too long and was stopped."
    } else if what.starts_with("OutOfMemory") {
        "It used too much memory and was stopped."
    } else if what.starts_with("Host") {
        "It asked for something it cannot have."
    } else {
        "A fault in the app stopped it."
    }
}

pub(super) fn trouble(manager: &Manager<'_>, id: &AppId, what: &str) -> Page {
    let mut page = Page::default();
    page.nodes.push(text("This app stopped", "large", "bad"));
    if !what.is_empty() {
        page.nodes.push(text(plain(what), "", ""));
        page.nodes.push(text(what, "small", "dim"));
    }
    if let Some(why) = manager.trouble(id) {
        page.nodes.push(text(why, "", "warn"));
    }
    page.push_button("Restart", Act::Restart(id.clone()), "accent");
    if manager.previous(id).is_some() {
        page.push_button("Take back", Act::TakeBack(id.clone()), "");
    }
    page.push_button("Close", Act::CloseApp(id.clone()), "");
    page
}

/// State 0 is what the user types.
pub(super) fn task() -> Page {
    let mut page = Page::default();
    page.nodes
        .push(text("What should the model do?", "large", ""));
    let args = [Value::Int(0), Value::text("how much memory is free?")];
    page.nodes.push(node(Widget::Input, &args, Vec::new()));
    page.push_button("Go", Act::Run, "good");
    page.push_button("Saved steps", Act::Flows, "");
    page.push_button("Back", Act::Launcher, "");
    let about = "It can read this device's figures, calculate, look at your apps and suggest \
                 one. It changes nothing without asking you.";
    page.nodes.push(text(about, "small", "dim"));
    page
}

pub(super) fn answer(task: &str, told: &Told, wished: Option<&Job>) -> Page {
    let mut page = Page::default();
    page.nodes.push(text(task, "", "accent"));
    if !told.lines.is_empty() {
        let lines = told.lines.iter().map(|l| text(l, "small", "")).collect();
        page.nodes.push(card("What it did", lines));
    }
    let Some(end) = &told.end else {
        page.nodes.push(text("working", "large", ""));
        page.push_button("Stop", Act::StopMaking, "warn");
        return page;
    };
    match end {
        Ok((answer, check)) => {
            page.nodes.push(text(answer, "large", ""));
            let (words, color) = match check {
                Check::Verified => ("every number comes from a tool", "good"),
                Check::Unverified => ("not verified: a number came from no tool", "warn"),
                Check::NoTools => ("no tool was used", "dim"),
            };
            page.nodes.push(text(words, "small", color));
        }
        Err(why) => page
            .nodes
            .push(text(&format!("No answer: {why}"), "", "bad")),
    }
    suggestion(&mut page, wished);
    if let Some(Ok(made)) = &told.steps {
        let lines = made.notes.iter().map(|l| text(l, "small", "dim")).collect();
        page.nodes.push(card("The steps, without the model", lines));
        page.push_button("Save these steps", Act::KeepSteps, "");
    }
    page.push_button("Ask again", Act::Task, "");
    page.push_button("Back", Act::StopMaking, "");
    page
}

fn suggestion(page: &mut Page, wished: Option<&Job>) {
    if let Some(job) = wished {
        let words = match job {
            Job::Create { request } => format!("It suggests a new app: {request}"),
            Job::Edit { app, request } => {
                format!("It suggests a change of {}: {request}", app.as_str())
            }
            Job::Evolve { app, .. } => format!("It suggests improving {}", app.as_str()),
        };
        page.nodes.push(text(&words, "", ""));
        page.push_button("Do it", Act::TakeUp, "good");
    }
}

pub(super) fn flows(names: &[String]) -> Page {
    let mut page = Page::default();
    if names.is_empty() {
        let words = "None yet. When the model has done a task with tools, its steps can be kept \
                     and done again without it.";
        page.nodes.push(text(words, "", ""));
    }
    for name in names {
        page.push_button(name, Act::RunFlow(name.clone()), "good");
        page.push_button("Remove", Act::RemoveFlow(name.clone()), "warn");
    }
    page.push_button("Back", Act::Task, "");
    page
}

pub(super) fn flow(runner: &Runner, wished: Option<&Job>) -> Page {
    let mut page = Page::default();
    let record = runner.record();
    page.nodes.push(text(&record.workflow, "", "accent"));
    for step in &record.steps {
        let lines = Vec::from([
            text(&step.args, "small", "dim"),
            text(&step.note, "", ""),
            text(&format!("{:?}", step.did), "small", ""),
        ]);
        page.nodes
            .push(card(&format!("{}. {}", step.step, step.tool), lines));
    }
    if let Some((step, tool, args)) = runner.pending() {
        let words = format!("Step {step} is {tool} with {args:?}. Do it?");
        page.nodes.push(text(&words, "", "warn"));
        page.push_button("Yes", Act::Allow(true), "good");
        page.push_button("No", Act::Allow(false), "");
    }
    match &record.end {
        Some(End::Finished) => page
            .nodes
            .push(text("Done, without the model.", "", "good")),
        Some(end) => page.nodes.push(text(&format!("{end:?}"), "", "bad")),
        None => {}
    }
    suggestion(&mut page, wished.filter(|_| record.end.is_some()));
    page.push_button("Back", Act::Flows, "");
    page
}

/// A page of the dashboard, with the way on or back.
pub(super) fn board(from: dashboard::Page, back: bool) -> Page {
    let mut page = Page {
        nodes: from.nodes,
        acts: from.acts.into_iter().map(Act::Dash).collect(),
    };
    match back {
        true => page.push_button("Back", Act::Dashboard, ""),
        false => {
            page.push_button("History", Act::History, "");
            page.push_button("Back", Act::Launcher, "");
        }
    }
    page
}

/// State 0 is what the user types.
pub(super) fn ask(id: Option<&AppId>) -> Page {
    let mut page = Page::default();
    let (words, hint) = match id {
        None => ("What should the app do?", "a calculator with a history"),
        Some(_) => ("What should be different?", "make the buttons larger"),
    };
    page.nodes.push(text(words, "large", ""));
    let args = [Value::Int(0), Value::text(hint)];
    page.nodes.push(node(Widget::Input, &args, Vec::new()));
    page.push_button("Make it", Act::Make(id.cloned()), "good");
    let back = id.map_or(Act::Launcher, |id| Act::More(id.clone()));
    page.push_button("Cancel", back, "");
    let about = "The model on this device does it, without a network. It begins with an app that \
                 works and changes it step by step; every step is tested.";
    page.nodes.push(text(about, "small", "dim"));
    if id.is_none() {
        page.nodes.push(text(
            "Start with original: to write a new button-driven app from scratch.",
            "small",
            "accent",
        ));
    }
    page
}

/// What the model has done so far, or in the end.
pub(super) fn making(id: Option<&AppId>, request: &str, shown: &Shown) -> Page {
    let mut page = Page::default();
    page.nodes.push(text(request, "", "accent"));
    let made = &shown.made;
    let mut steps = Vec::new();
    if let Some(plan) = &made.plan {
        page.nodes.push(card(
            "Planned button check",
            alloc::vec![text(plan, "small", "")],
        ));
        if let Some(Ok(source)) = &shown.end {
            page.nodes.push(text(
                "The check passed. Review the program before adding it.",
                "small",
                "good",
            ));
            for piece in pieces(source.trim_end()) {
                page.nodes.push(text(&piece, "small", ""));
            }
        }
    }
    if let (None, Some(template)) = (id, made.template) {
        let line = format!("began with the {template} that comes along");
        steps.push(text(&line, "", ""));
    }
    for feature in &made.features {
        steps.push(text(&format!("added {feature}, a ready part"), "", ""));
    }
    for change in &made.changes {
        steps.push(text(change, "", ""));
    }
    for edit in &made.edits {
        steps.push(text(&format!("wrote {edit}"), "", ""));
    }
    if !steps.is_empty() {
        page.nodes.push(card("Done by the model", steps));
    }
    for test in &made.tests_dropped {
        let line = format!("its old test \"{test}\" no longer fits and was dropped");
        page.nodes.push(text(&line, "small", "warn"));
    }
    if let Some(Ok(_)) = &shown.end {
        let keep = if id.is_some() { "Use it" } else { "Add it" };
        page.push_button(keep, Act::Keep(id.cloned()), "good");
        page.push_button("Throw away", Act::StopMaking, "");
    } else {
        page.nodes.push(text(shown.doing, "large", ""));
        page.push_button("Stop", Act::StopMaking, "warn");
    }
    page
}

pub(super) fn problem(words: &str) -> Page {
    let mut page = Page::default();
    page.nodes.push(text(words, "", "bad"));
    page.push_button("Back", Act::Launcher, "");
    page
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_source_is_cut_at_lines_and_nothing_is_lost() {
        let source = "abc\n\n".repeat(2000);
        let got = pieces(&source);
        assert!(got.len() > 1);
        assert!(got.iter().all(|p| p.chars().count() <= PIECE));
        assert_eq!(got.join("\n"), source);
        let long = "é".repeat(PIECE * 2 + 5);
        assert_eq!(pieces(&long).concat(), long);
    }
}
