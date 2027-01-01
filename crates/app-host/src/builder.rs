//! From a request in words to a changed app, with a small model choosing.
//!
//! The model never writes a file. It is asked one short question at a time,
//! each in a conversation of its own and each answer held to a grammar: which
//! [`Template`] is nearest, which kind of change is wanted, then what that
//! change needs (a label, a value, a line of code). The edit is put together
//! here and tried at once; one that does not compile is refused, and the
//! question asked again with the reason. What comes out is a source and a
//! record of who made what; to try and install it is
//! [`crate::manager::Manager`]'s matter.

use alloc::format;
use alloc::rc::Rc;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write;

use agent::grammar::{ByteSet, Grammar, Rule};
use agent::run::{From, Model, ModelStep};
use applang::ast::App;
use applang::edit::{apply, outline, parse_edits};
use applang::parser::parse;
use applang::print::print;
use applang::vm::Limits as VmLimits;
use applang::{compile, Diagnostic};

use crate::trial::trial;

/// An app to begin with.
#[derive(Clone, Copy, Debug)]
pub struct Template {
    /// One lower-case word.
    pub id: &'static str,
    /// For the model: what it does, in a few words.
    pub about: &'static str,
    pub source: &'static str,
    pub features: &'static [Feature],
}

/// A change written beforehand. It is offered only where it can be made.
#[derive(Clone, Copy, Debug)]
pub struct Feature {
    /// Lower-case words joined by `-`.
    pub id: &'static str,
    pub about: &'static str,
    /// In the text form of [`applang::edit`].
    pub edits: &'static str,
}

/// How much of the work is left to the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Freedom {
    pub features: bool,
    /// Changes whose words and code the model writes itself.
    pub edits: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Replies of the model for one request.
    pub replies: u16,
    /// Changes of one request.
    pub changes: u8,
    /// Refused answers in a row.
    pub refused: u8,
    pub tokens: u32,
    /// Of one reply.
    pub reply_tokens: usize,
    pub freedom: Freedom,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            replies: 20,
            changes: 4,
            refused: 4, // first answer and up to three repairs
            tokens: 2048,
            reply_tokens: 80,
            freedom: Freedom {
                features: true,
                edits: true,
            },
        }
    }
}

/// Who made what, for reports: what the model chose and what it wrote are
/// not the same.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Made {
    /// Fixed model-predicted behaviour for original source.
    pub plan: Option<String>,
    /// Last error category on the way to the preview.
    pub repair: Option<Repair>,
    pub template: Option<&'static str>,
    /// Chosen by the model, written beforehand.
    pub features: Vec<&'static str>,
    /// General changes, including literal user commands.
    pub changes: Vec<String>,
    /// Changes with words or code the model wrote.
    pub edits: Vec<String>,
    /// The app's own tests that a wanted change made meaningless.
    pub tests_dropped: Vec<String>,
    pub refused: u16,
    pub replies: u16,
    pub tokens: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Progress {
    Working,
    /// The source as [`print`] writes it; it compiles.
    Done {
        source: String,
        made: Made,
    },
    Failed {
        why: String,
        made: Made,
    },
}

/// A kind of change that is not written beforehand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sort {
    ButtonSize,
    TextSize,
    ButtonColor,
    Rename,
    NewButton,
    NewText,
    StartValue,
    ChangePart,
    RemovePart,
}

const SORTS: [(Sort, &str, &str); 9] = [
    (
        Sort::ButtonSize,
        "button-size",
        "all buttons small, normal, large or huge",
    ),
    (
        Sort::TextSize,
        "text-size",
        "all texts small, normal, large or huge",
    ),
    (
        Sort::ButtonColor,
        "button-color",
        "another colour for all buttons",
    ),
    (Sort::Rename, "rename", "the app itself gets another name"),
    (
        Sort::NewButton,
        "new-button",
        "one more button, and what it does",
    ),
    (
        Sort::NewText,
        "new-text",
        "a title or other words on the screen",
    ),
    (
        Sort::StartValue,
        "start-value",
        "another number or word that the app begins with",
    ),
    (
        Sort::ChangePart,
        "change-part",
        "one button, slider or text gets another label or other limits",
    ),
    (
        Sort::RemovePart,
        "remove-part",
        "one button, slider or text goes away",
    ),
];
mod counter;
mod literal;
mod original;
pub use original::Repair;

const NOTHING: &str = "nothing";

/// The question that is open.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Ask {
    Plan,
    Source,
    Template,
    /// Which change comes next.
    Wanted,
    /// What a change of this kind needs.
    Detail(Sort),
    /// What the button with this label does.
    Does(String),
    /// The part with this number, written anew.
    Part(usize),
}

#[derive(Debug)]
pub struct Builder {
    counter: Option<counter::Counter>,
    request: String,
    catalogue: &'static [Template],
    limits: Limits,
    app: Option<App>,
    ask: Ask,
    /// Why the last answer to this question was refused.
    objection: Option<String>,
    prior: Option<Repair>,
    writing: bool,
    reply: String,
    refused: u8,
    /// Kinds the model chose and could not bring to an end.
    given_up: Vec<Sort>,
    changed: bool,
    /// Topics of the request that nothing done so far is about.
    open: Vec<String>,
    made: Made,
    ended: Option<Progress>,
}

pub const MAX_REQUEST: usize = 1024;
const SIZES: [&str; 4] = ["small", "normal", "large", "huge"];
const COLORS: [(&str, &str); 5] = [
    ("green", "good"),
    ("yellow", "warn"),
    ("red", "bad"),
    ("grey", "dim"),
    ("bright", "accent"),
];
/// Longest label, name or line of words.
const WORDS: usize = 60;
const CODE: usize = 100;

fn reason(why: &Diagnostic) -> String {
    // The model sees its own words, not the number of a line it never saw.
    let mut out = why.message.clone();
    if let Some(hint) = &why.hint {
        let _ = write!(out, "; {hint}");
    }
    out
}

/// Words that say nothing about what is wanted.
const EMPTY: &[&str] = &[
    "about",
    "all",
    "also",
    "and",
    "another",
    "any",
    "app",
    "apps",
    "are",
    "but",
    "can",
    "for",
    "from",
    "get",
    "give",
    "goes",
    "has",
    "have",
    "how",
    "into",
    "its",
    "just",
    "let",
    "like",
    "make",
    "makes",
    "more",
    "much",
    "need",
    "needs",
    "not",
    "off",
    "one",
    "other",
    "our",
    "out",
    "please",
    "says",
    "set",
    "sets",
    "should",
    "show",
    "shows",
    "some",
    "something",
    "than",
    "that",
    "the",
    "them",
    "then",
    "there",
    "these",
    "they",
    "thing",
    "things",
    "this",
    "too",
    "use",
    "want",
    "was",
    "way",
    "what",
    "when",
    "where",
    "which",
    "who",
    "will",
    "with",
    "you",
    "your",
];

/// What a text is about: its telling words, cut so that `count`, `counts` and
/// `counting` are one.
fn topics(text: &str) -> Vec<String> {
    let mut out: Vec<String> = text
        .split(|c: char| !c.is_alphanumeric())
        .map(str::to_lowercase)
        .filter(|w| w.chars().count() > 2 && !EMPTY.contains(&w.as_str()))
        .map(|w| w.trim_end_matches('s').chars().take(5).collect())
        .collect();
    out.sort();
    out.dedup();
    out
}

fn shared(a: &[String], b: &[String]) -> usize {
    a.iter().filter(|w| b.contains(w)).count()
}

fn words(list: &[&str]) -> Rule {
    Rule::Alternative(list.iter().map(|w| Rule::literal(w)).collect())
}

/// Words in quotes, with nothing in them that would end a text.
fn quoted() -> Rule {
    // Printable, without the quote and the backslash.
    let first = ByteSet::of("!")
        .or(ByteSet::range(b'#', b'['))
        .or(ByteSet::range(b']', b'~'));
    let plain = first.or(ByteSet::of(" "));
    Rule::Sequence(Vec::from([
        Rule::literal("\""),
        Rule::Class(first),
        Rule::repeat(Rule::Class(plain), 0, WORDS - 1),
        Rule::literal("\""),
    ]))
}

/// Code up to the end of the line, not empty.
fn code() -> Rule {
    Rule::Sequence(Vec::from([
        Rule::Class(ByteSet::range(b'!', b'~')),
        Rule::until("\n", CODE),
    ]))
}

/// An app's text could spell the tags that end a turn or begin a call: no `<`
/// is left right before a word or a sign.
fn untagged(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text.chars().peekable();
    while let Some(c) = rest.next() {
        out.push(c);
        let open = rest.peek().is_some_and(|n| !n.is_whitespace() && *n != '=');
        if c == '<' && open {
            out.push(' ');
        }
    }
    out
}

impl Builder {
    /// Begins a new app.
    pub fn create(
        request: &str,
        catalogue: &'static [Template],
        limits: Limits,
    ) -> Result<Self, String> {
        Self::new(request, catalogue, limits, None)
    }

    /// Begins a change of the app `source`, made from the template `from` if
    /// that is known.
    pub fn change(
        request: &str,
        source: &str,
        from: Option<&str>,
        catalogue: &'static [Template],
        limits: Limits,
    ) -> Result<Self, String> {
        let parsed = parse(source);
        if let Some(why) = parsed.diagnostics.first() {
            return Err(format!("the app does not compile: {why}"));
        }
        let mut builder = Self::new(request, catalogue, limits, Some(parsed.app))?;
        builder.made.template = from
            .and_then(|id| catalogue.iter().find(|t| t.id == id))
            .map(|t| t.id);
        // Words that only say which app is meant ask for nothing.
        if let Some(t) = catalogue
            .iter()
            .find(|t| Some(t.id) == builder.made.template)
        {
            builder.settle(t.id, t.about);
        }
        Ok(builder)
    }

    fn new(
        request: &str,
        catalogue: &'static [Template],
        limits: Limits,
        app: Option<App>,
    ) -> Result<Self, String> {
        let request = request.trim();
        if request.is_empty() {
            return Err("there is no request".to_string());
        }
        if request.len() > MAX_REQUEST {
            return Err(format!("the request is longer than {MAX_REQUEST} bytes"));
        }
        let ask = match app {
            Some(_) => Ask::Wanted,
            None => Ask::Template,
        };
        Ok(Self {
            counter: None,
            request: request.to_string(),
            catalogue,
            limits,
            app,
            ask,
            objection: None,
            prior: None,
            writing: false,
            reply: String::new(),
            refused: 0,
            given_up: Vec::new(),
            changed: false,
            open: topics(request),
            made: Made::default(),
            ended: None,
        })
    }

    pub fn made(&self) -> &Made {
        &self.made
    }

    /// For the screen: what is being done, in a few words.
    pub fn doing(&self) -> &'static str {
        match (&self.ask, self.refused) {
            (Ask::Plan, _) => "planning a button press",
            (Ask::Source, 0) => "writing a Tap app",
            (Ask::Source, _) => "repairing the Tap app",
            (Ask::Template, _) => "choosing where to begin",
            (Ask::Wanted, 0) => "choosing the next change",
            (_, 0) => "making a change",
            _ => "correcting a change",
        }
    }

    pub fn cancel(&mut self, model: &mut dyn Model) {
        if self.ended.is_none() {
            model.cancel();
            self.fail("cancelled");
        }
    }

    /// One bounded piece of work.
    pub fn turn(&mut self, now_ns: u64, model: &mut dyn Model) -> Progress {
        if self.ended.is_none() {
            if let Err(why) = self.work(now_ns, model) {
                model.cancel();
                self.fail(&why);
            }
        }
        self.ended.clone().unwrap_or(Progress::Working)
    }

    fn fail(&mut self, why: &str) {
        self.ended = Some(Progress::Failed {
            why: why.to_string(),
            made: self.made.clone(),
        });
    }

    fn work(&mut self, now_ns: u64, model: &mut dyn Model) -> Result<(), String> {
        if !self.writing {
            return self.say(now_ns, model);
        }
        match model.step(now_ns) {
            ModelStep::Working => Ok(()),
            ModelStep::Text(text) => {
                if self.reply.len().saturating_add(text.len()) > original::SOURCE_BYTES {
                    return Err("reply exceeds the builder byte limit".into());
                }
                self.reply.push_str(&text);
                Ok(())
            }
            ModelStep::Failed(why) => Err(format!("the model failed: {why}")),
            ModelStep::Done { cut } => {
                self.writing = false;
                let written = u32::try_from(model.written()).unwrap_or(u32::MAX);
                self.made.tokens = self.made.tokens.saturating_add(written);
                let reply = core::mem::take(&mut self.reply);
                if cut {
                    return self.refuse("that was too long");
                }
                self.answered(reply.trim())
            }
        }
    }

    fn say(&mut self, now_ns: u64, model: &mut dyn Model) -> Result<(), String> {
        let spent = self.made.replies >= self.limits.replies
            || self.made.tokens >= self.limits.tokens
            || self.made.count() >= usize::from(self.limits.changes);
        if spent {
            return self.enough("the model came to no result");
        }
        if matches!(self.ask, Ask::Wanted)
            && !self.changed
            && self.made.replies == 0
            && self.objection.is_none()
        {
            if let Some(plan) = self
                .app
                .as_ref()
                .and_then(|app| literal::plan(app, &self.request, self.limits.freedom.edits))
            {
                if plan.len() <= usize::from(self.limits.changes) {
                    let mut batch = String::new();
                    for (edit, _) in &plan {
                        batch.push_str(edit);
                    }
                    // Apply the batch atomically through the same compiler and tests as model edits.
                    self.make(&batch, Who::Chosen, plan[0].1.clone())?;
                    if self.changed {
                        self.made
                            .changes
                            .extend(plan.into_iter().skip(1).map(|(_, desc)| desc));
                        return self.enough("");
                    }
                }
            }
        }
        model.open(if matches!(self.ask, Ask::Plan | Ask::Source) {
            original::SYSTEM
        } else {
            RULES
        })?;
        let grammar = self
            .grammar()
            .map_err(|e| format!("no grammar for this app: {e:?}"))?;
        let left = (self.limits.tokens - self.made.tokens) as usize;
        let mut limit = self.limits.reply_tokens.min(left);
        if matches!(self.ask, Ask::Plan | Ask::Source) {
            let room = model.room().saturating_sub(32);
            let ceiling = if self.ask == Ask::Plan { 96 } else { 448 };
            limit = limit.min(ceiling).min(room / 2);
            if limit < 32 {
                return Err("too little context for original source".into());
            }
        }
        model.say(
            &untagged(&self.question()),
            From::User,
            Some(grammar),
            limit,
            now_ns,
        )?;
        self.made.replies += 1;
        self.writing = true;
        Ok(())
    }

    /// Ends with what there is: it compiles. Without a change it fails.
    fn enough(&mut self, why: &str) -> Result<(), String> {
        if !self.changed {
            return Err(why.to_string());
        }
        let source = self.app.as_ref().map(print).unwrap_or_default();
        self.ended = Some(match compile(&source) {
            Ok(_) => Progress::Done {
                source,
                made: self.made.clone(),
            },
            Err(why) => Progress::Failed {
                why: why.first().map(|d| d.to_string()).unwrap_or_default(),
                made: self.made.clone(),
            },
        });
        Ok(())
    }

    fn next(&mut self, ask: Ask) -> Result<(), String> {
        self.ask = ask;
        self.objection = None;
        Ok(())
    }

    fn refuse(&mut self, why: &str) -> Result<(), String> {
        self.made.refused = self.made.refused.saturating_add(1);
        self.refused += 1;
        self.objection = Some(why.to_string());
        if self.refused < self.limits.refused {
            return Ok(());
        }
        // Not this kind of change, then.
        let sort = match self.ask {
            Ask::Plan | Ask::Source => return Err(format!("original app failed: {why}")),
            Ask::Template | Ask::Wanted => {
                return self.enough(&format!("the model found no change that works: {why}"));
            }
            Ask::Detail(sort) => sort,
            Ask::Does(_) => Sort::NewButton,
            Ask::Part(_) => Sort::ChangePart,
        };
        self.given_up.push(sort);
        self.refused = 0;
        self.next(Ask::Wanted)
    }

    fn answered(&mut self, reply: &str) -> Result<(), String> {
        match self.ask.clone() {
            Ask::Plan | Ask::Source => self.original_answer(reply),
            Ask::Template => self.picked(reply),
            Ask::Wanted => self.wanted(reply),
            Ask::Detail(sort) => self.detail(sort, reply),
            Ask::Does(label) => {
                let Some(app) = &self.app else {
                    return Err("there is no app".to_string());
                };
                let name = handler_name(app, &label);
                let edits = format!(
                    "add_handler {name}():\n    {reply}\nend\nadd_widget end button(\"{label}\", {name})\n"
                );
                self.make(
                    &edits,
                    Who::Model,
                    format!("new-button \"{label}\": {reply}"),
                )
            }
            Ask::Part(n) => self.make(
                &format!("replace_widget {n} {reply}\n"),
                Who::Model,
                format!("change-part {n}: {reply}"),
            ),
        }
    }

    fn picked(&mut self, reply: &str) -> Result<(), String> {
        let Some(template) = self.catalogue.iter().find(|t| t.id == reply) else {
            return Err("no app to begin with fits the request".to_string());
        };
        let parsed = parse(template.source);
        if let Some(why) = parsed.diagnostics.first() {
            return Err(format!("the template {} is broken: {why}", template.id));
        }
        self.made.template = Some(template.id);
        self.app = Some(parsed.app);
        self.changed = true;
        self.go_on(template.id, template.about)
    }

    /// After something was done that is about `id` and `about`: asks for the
    /// next change if the request has more to it. When to stop is not left to
    /// the model: small ones go on for ever or never start.
    fn go_on(&mut self, id: &str, about: &str) -> Result<(), String> {
        self.settle(id, about);
        self.next(Ask::Wanted)?;
        if self.choices().len() < 2 {
            return self.enough("");
        }
        Ok(())
    }

    /// Takes the words of `id` and `about` off the open ones.
    fn settle(&mut self, id: &str, about: &str) {
        let done = topics(&format!("{id} {about}"));
        // A template's text may name what one of its features brings.
        let ids: Vec<&str> = self.features().iter().map(|f| f.id).collect();
        let still = topics(&ids.join(" "));
        self.open.retain(|w| !done.contains(w) || still.contains(w));
    }

    fn wanted(&mut self, reply: &str) -> Result<(), String> {
        if reply == NOTHING {
            return self.enough("the model saw nothing to change");
        }
        if let Some(f) = self.features().into_iter().find(|f| f.id == reply) {
            return self.make(f.edits, Who::Written(f.id), String::new());
        }
        match SORTS.iter().find(|s| s.1 == reply) {
            Some((sort, ..)) => self.next(Ask::Detail(*sort)),
            None => self.refuse("there is no such change"),
        }
    }

    fn detail(&mut self, sort: Sort, reply: &str) -> Result<(), String> {
        let Some(app) = &self.app else {
            return Err("there is no app".to_string());
        };
        let bare = reply.trim_matches('"');
        let option = |kinds: &[&str], option: &str, value: &str| {
            let mut out = String::new();
            for (n, widget) in numbered(app) {
                if kinds.iter().any(|k| widget.starts_with(k)) {
                    let _ = writeln!(out, "set_option {n} {option}=\"{value}\"");
                }
            }
            out
        };
        const BUTTONS: &[&str] = &["button(", "buttons("];
        let (edits, who) = match sort {
            Sort::ButtonSize => (option(BUTTONS, "size", bare), Who::Chosen),
            Sort::TextSize => (option(&["text("], "size", bare), Who::Chosen),
            Sort::ButtonColor => {
                let color = COLORS.iter().find(|c| c.0 == bare).map_or("", |c| c.1);
                (option(BUTTONS, "color", color), Who::Chosen)
            }
            Sort::Rename => (format!("rename_app \"{bare}\"\n"), Who::Model),
            Sort::NewButton => {
                let taken = numbered(app)
                    .iter()
                    .any(|w| w.1.starts_with(&format!("button(\"{bare}\"")));
                if taken {
                    return self.refuse("there is a button with this label");
                }
                return self.next(Ask::Does(bare.to_string()));
            }
            Sort::NewText => {
                let (at, text) = reply.split_once(' ').unwrap_or(("bottom", reply));
                let at = if at == "top" { "start" } else { "end" };
                (format!("add_widget {at} text({text})\n"), Who::Model)
            }
            Sort::StartValue => (format!("set_state {reply}\n"), Who::Model),
            Sort::ChangePart => match reply.parse() {
                Ok(n) => return self.next(Ask::Part(n)),
                Err(_) => return self.refuse("that is no part"),
            },
            Sort::RemovePart => (format!("remove_widget {reply}\n"), Who::Model),
        };
        let name = SORTS.iter().find(|s| s.0 == sort).map_or("", |s| s.1);
        self.make(&edits, who, format!("{name} {reply}"))
    }

    /// Makes a change, or asks again.
    fn make(&mut self, edits: &str, who: Who, what: String) -> Result<(), String> {
        let Some(app) = &self.app else {
            return Err("there is no app".to_string());
        };
        match parse_edits(edits).and_then(|edits| apply(app, &edits)) {
            Ok(new) if new == *app => self.refuse("that changes nothing"),
            Ok(mut new) => {
                while let Some((failed, why)) = failing(&new) {
                    // A test for the old start value, or that taps a part the
                    // user wants changed, says nothing now.
                    let old = what.starts_with("start-value ")
                        || ((what.starts_with("change-part ") || what.starts_with("remove-part "))
                            && why.contains("there is no button"));
                    let before = new.tests.len();
                    if old {
                        new.tests.retain(|t| t.name != failed);
                    }
                    if new.tests.len() == before {
                        return self.refuse(&format!("then the app fails: {why}"));
                    }
                    self.made.tests_dropped.push(failed);
                }
                let kind = match who {
                    Who::Written(id) => id,
                    _ => what.split(' ').next().unwrap_or(""),
                };
                let all = self.choices().into_iter();
                let about = all.filter(|c| c.0 == kind).map(|c| c.1).next();
                let about = format!("{} {what}", about.unwrap_or(""));
                let kind = kind.to_string();
                match who {
                    Who::Written(id) => self.made.features.push(id),
                    Who::Chosen => self.made.changes.push(what),
                    Who::Model => self.made.edits.push(what),
                }
                self.app = Some(new);
                self.changed = true;
                self.refused = 0;
                self.go_on(&kind, &about)
            }
            Err(why) => self.refuse(&reason(&why)),
        }
    }

    /// The features that can be made in the app as it is.
    fn features(&self) -> Vec<&'static Feature> {
        let (Some(app), Some(id)) = (&self.app, self.made.template) else {
            return Vec::new();
        };
        if !self.limits.freedom.features {
            return Vec::new();
        }
        let of = self.catalogue.iter().find(|t| t.id == id);
        of.map_or(&[][..], |t| t.features)
            .iter()
            .filter(|f| !self.made.features.contains(&f.id))
            .filter(|f| parse_edits(f.edits).is_ok_and(|e| apply(app, &e).is_ok()))
            .collect()
    }

    /// What the model can choose now, with what it means: what the request
    /// has words of comes first, and after the first change nothing else.
    fn choices(&self) -> Vec<(&'static str, &'static str)> {
        let Some(app) = &self.app else {
            return self.catalogue.iter().map(|t| (t.id, t.about)).collect();
        };
        let mut out: Vec<_> = self.features().iter().map(|f| (f.id, f.about)).collect();
        let parts = numbered(app);
        let has = |kind: &str| parts.iter().any(|p| p.1.starts_with(kind));
        for (sort, name, about) in SORTS {
            let own = !matches!(sort, Sort::ButtonSize | Sort::TextSize | Sort::ButtonColor);
            let used = |made: &str| made.split(' ').next() == Some(name);
            let fits = match sort {
                Sort::ButtonSize | Sort::ButtonColor => has("button"),
                Sort::TextSize => has("text("),
                Sort::StartValue => !app.states.is_empty(),
                Sort::ChangePart | Sort::RemovePart => !parts.is_empty(),
                Sort::Rename => !self.made.edits.iter().any(|e| used(e)),
                Sort::NewButton | Sort::NewText => true,
            };
            if fits
                && (!own || self.limits.freedom.edits)
                && !self.given_up.contains(&sort)
                && !self.made.changes.iter().any(|c| used(c))
            {
                out.push((name, about));
            }
        }
        let fit = |c: &(&str, &str)| shared(&self.open, &topics(&format!("{} {}", c.0, c.1)));
        if self.changed {
            out.retain(|c| fit(c) > 0);
        }
        out.sort_by_key(|c| core::cmp::Reverse(fit(c)));
        if self.changed {
            out.push((NOTHING, "the app does all that is asked"));
        }
        out
    }

    fn question(&self) -> String {
        let mut out = format!("The user wants: {}\n\n", self.request);
        let parts = self.app.as_ref().map(numbered).unwrap_or_default();
        match &self.ask {
            Ask::Plan if self.counter.is_some() => self.counter.as_ref().unwrap().question(&mut out),
            Ask::Plan | Ask::Source => original::prompt(&mut out, self.made.plan.as_deref(), self.prior),
            Ask::Template | Ask::Wanted => {
                if let (Ask::Wanted, Some(app)) = (&self.ask, &self.app) {
                    let about = self
                        .catalogue
                        .iter()
                        .find(|t| Some(t.id) == self.made.template)
                        .map_or("", |t| t.about);
                    let _ = writeln!(out, "There is the app \"{}\": {about}", app.name);
                    out.push_str("Its parts:\n");
                    for (_, part) in &parts {
                        let _ = writeln!(out, "- {part}");
                    }
                    let done = self.made.features.iter().map(|f| f.to_string());
                    let done = done
                        .chain(self.made.changes.iter().cloned())
                        .chain(self.made.edits.iter().cloned());
                    for change in done {
                        let _ = writeln!(out, "Already changed: {change}");
                    }
                    out.push_str("\nWhat is still to do for the user? Choose one:\n");
                } else {
                    out.push_str("Which app is nearest to that? Choose one:\n");
                }
                for (id, about) in self.choices() {
                    let _ = writeln!(out, "{id}: {about}");
                }
                out.push_str("\nReply with one of these names only.");
            }
            Ask::Detail(sort) => match sort {
                Sort::ButtonSize => out.push_str("Which size should the buttons have?"),
                Sort::TextSize => out.push_str("Which size should the texts have?"),
                Sort::ButtonColor => out.push_str("Which colour should the buttons have?"),
                Sort::Rename => out.push_str("What is the app's new name? Write it in quotes."),
                Sort::NewButton => {
                    out.push_str("Which label does the new button have? Write it in quotes.");
                }
                Sort::NewText => out.push_str(
                    "Which words should be on the screen, at the top or at the bottom? Write top or \
                     bottom, then the words in quotes.",
                ),
                Sort::StartValue => {
                    out.push_str("The app begins with:\n");
                    self.states(&mut out);
                    out.push_str("\nWrite the one line that must change, with its new value.");
                }
                Sort::ChangePart | Sort::RemovePart => {
                    for (n, part) in &parts {
                        let _ = writeln!(out, "{n} {part}");
                    }
                    let verb = match sort {
                        Sort::RemovePart => "go away",
                        _ => "change",
                    };
                    let _ = write!(out, "\nWhich part must {verb}? Reply with its number.");
                }
            },
            Ask::Does(label) => {
                out.push_str("The app remembers:\n");
                self.states(&mut out);
                let _ = write!(
                    out,
                    "\nWhat happens when the button \"{label}\" is pressed? Write one line that \
                     gives one of these names its new value, like\nname = name + 1\nname = []"
                );
            }
            Ask::Part(n) => {
                let part = parts.iter().find(|p| p.0 == *n).map_or("", |p| &p.1);
                let _ = write!(
                    out,
                    "This part of the app must change:\n{part}\n\nWrite the line as it must be."
                );
            }
        }
        if let Some(why) = &self.objection {
            let _ = write!(out, "\nYour last answer did not work: {why}.");
        }
        out
    }

    fn states(&self, out: &mut String) {
        let Some(app) = &self.app else { return };
        for line in outline(app)
            .lines()
            .filter_map(|l| l.strip_prefix("state "))
        {
            let _ = writeln!(out, "{line}");
        }
    }

    fn grammar(&self) -> Result<Grammar, agent::grammar::Refused> {
        let lit = Rule::literal;
        let line = |parts: &[Rule]| Rule::Sequence(parts.to_vec());
        let app = self.app.as_ref();
        let parts = app.map(numbered).unwrap_or_default();
        let assigns = |marks: &[&str]| {
            let states = app.map_or(&[][..], |a| &a.states);
            let mut all = Vec::new();
            for s in states {
                for mark in marks {
                    all.push(Rule::Sequence(Vec::from([
                        lit(&format!("{} {mark} ", s.name)),
                        code(),
                    ])));
                }
            }
            Rule::Alternative(all)
        };
        let rule = match &self.ask {
            Ask::Plan if self.counter.is_some() => return self.counter.as_ref().unwrap().grammar(),
            Ask::Plan | Ask::Source => return original::grammar(self.ask == Ask::Plan),
            Ask::Template | Ask::Wanted => {
                let names: Vec<&str> = self.choices().iter().map(|c| c.0).collect();
                return Grammar::choice(&names);
            }
            Ask::Detail(sort) => match sort {
                Sort::ButtonSize | Sort::TextSize => return Grammar::choice(&SIZES),
                Sort::ButtonColor => return Grammar::choice(&COLORS.map(|c| c.0)),
                Sort::Rename | Sort::NewButton => quoted(),
                Sort::NewText => line(&[words(&["top ", "bottom "]), quoted()]),
                Sort::StartValue => assigns(&["="]),
                Sort::ChangePart | Sort::RemovePart => {
                    let all: Vec<String> = parts.iter().map(|p| p.0.to_string()).collect();
                    let all: Vec<&str> = all.iter().map(String::as_str).collect();
                    return Grammar::choice(&all);
                }
            },
            Ask::Does(_) => assigns(&["=", "+=", "-="]),
            Ask::Part(n) => {
                let part = parts.iter().find(|p| p.0 == *n).map_or("", |p| &p.1);
                let kind = part.split_inclusive('(').next().unwrap_or("text(");
                line(&[lit(kind), code()])
            }
        };
        Grammar::from_rule(&rule, 256)
    }
}

/// Who a change is owed to.
#[derive(Clone, Copy)]
enum Who {
    Written(&'static str),
    Chosen,
    Model,
}

impl Made {
    /// Changes made so far.
    pub fn count(&self) -> usize {
        self.features.len() + self.changes.len() + self.edits.len()
    }
}

/// The first of the app's own tests that fails (no name if something else
/// goes wrong in a trial), and why.
fn failing(app: &App) -> Option<(String, String)> {
    let program = match compile(&print(app)) {
        Ok(program) => program,
        Err(why) => {
            let why = why.first().map(|d| d.message.clone()).unwrap_or_default();
            return Some((String::new(), why));
        }
    };
    let uses = program.uses.clone();
    let report = trial(&Rc::new(program), &uses, VmLimits::default(), &[]);
    if report.passed() {
        return None;
    }
    let why = report.first_failure.unwrap_or_default();
    let test = app.tests.iter().find(|t| {
        why.strip_prefix("test \"")
            .and_then(|w| w.strip_prefix(t.name.as_str()))
            .is_some_and(|w| w.starts_with("\":"))
    });
    Some((test.map(|t| t.name.clone()).unwrap_or_default(), why))
}

/// A name no handler, function or state has yet.
fn handler_name(app: &App, label: &str) -> String {
    let mut name: String = label
        .chars()
        .map(|c| c.to_ascii_lowercase())
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .take(20)
        .collect();
    name.insert_str(0, "on_");
    let taken = |name: &str| {
        app.handlers.iter().any(|f| f.name == name)
            || app.functions.iter().any(|f| f.name == name)
            || app.states.iter().any(|s| s.name == name)
    };
    for n in 2..100 {
        if !taken(&name) {
            break;
        }
        name.truncate(23);
        let _ = write!(name, "{n}");
    }
    name
}

/// The parts of the view with their numbers in [`outline`].
fn numbered(app: &App) -> Vec<(usize, String)> {
    let text = outline(app);
    let view = text.split_once("view:\n").map_or("", |v| v.1);
    view.lines()
        .take_while(|l| l.starts_with(' '))
        .filter_map(|l| {
            let (n, widget) = l.trim_start().split_once(' ')?;
            Some((n.parse().ok()?, widget.to_string()))
        })
        .collect()
}

const RULES: &str = "You help to make small apps. Answer the one question, shortly and exactly in \
the form it asks for.\n";
