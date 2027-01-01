//! Blank-page generation. Freeze one observable transition before requesting
//! source. This is a model prediction, never an owner-supplied trusted test.
use super::*;
use crate::experience::{Entry, Experience};
use crate::trial::{Step, TrustedTest};
use applang::program::Use;

pub(super) const SOURCE_BYTES: usize = 3072;
const END: &str = "\nEND";

pub(super) const SYSTEM: &str =
    "Follow the examples exactly. Output only the requested format. No markdown.";

pub(super) fn grammar(plan: bool) -> Result<Grammar, agent::grammar::Refused> {
    let (prefix, limit) = if plan {
        ("expect state ", 240)
    } else {
        ("app \"", SOURCE_BYTES)
    };
    Grammar::from_rule(
        &Rule::Sequence(Vec::from([
            Rule::literal(prefix),
            Rule::until(END, limit - prefix.len() - END.len()),
        ])),
        limit,
    )
}

/// Only a closed set of hints can move from the experience log into a prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Repair {
    Compile,
    Behaviour,
    Permission,
}

impl Repair {
    const TOOL: &'static str = "builder/original";
    fn key(self) -> &'static str {
        match self {
            Self::Compile => "compile",
            Self::Behaviour => "behaviour",
            Self::Permission => "permission",
        }
    }
    fn hint(self) -> &'static str {
        match self {
        Self::Compile=>"Check indentation. Each button takes a label and an unquoted handler name defined by on.",
        Self::Behaviour=>"Simulate the planned tap before answering. Check the initial value, sign and amount.",
        Self::Permission=>"Keep all behaviour local, with no external calls or uses declarations."
    }
    }
    pub fn remember(self, experience: &mut Experience) {
        experience.record(Entry {
            tool: Self::TOOL.into(),
            error: self.key().into(),
            worked: true,
            change: "repaired before installation".into(),
            ..Entry::default()
        });
    }
    pub fn previous(experience: &Experience) -> Option<Self> {
        experience
            .entries()
            .iter()
            .rev()
            .filter(|e| e.tool == Self::TOOL && e.worked)
            .find_map(|e| {
                [Self::Compile, Self::Behaviour, Self::Permission]
                    .into_iter()
                    .find(|kind| kind.key() == e.error)
            })
    }
}

pub(super) fn prompt(out: &mut String, plan: Option<&str>, prior: Option<Repair>) {
    let task = core::mem::take(out);

    if let Some(plan) = plan {
        out.push_str(r#"Write a complete small Tap app. No imports or permissions. Four spaces per indent. A state is a variable. Buttons name a handler without parentheses. No markdown. Example for a score tracker:

app "Score"
state score = 0
view:
    text(score)
    button("Point", add)
    button("Reset", reset)
on add():
    score += 1
on reset():
    score = 0
END

Another example:

app "Coins"
state coins = 12
view:
    text(coins)
    button("Spend", spend)
    button("Earn", earn)
on spend():
    coins -= 3
on earn():
    coins += 2
END

Each button needs a handler. Use text(variable) with a single argument. Copy the requested labels exactly.

"#);
        if let Some(kind) = prior {
            out.push_str(kind.hint());
            out.push('\n');
        }
        out.push_str(&task);
        out.push_str(
            "Required behaviour from a fresh start (do not paste these test lines into the app):\n",
        );
        out.push_str(plan);
        out.push_str(
            "\nWrite the complete Tap app including all buttons, then a line containing only END",
        );
    } else {
        out.push_str(r#"Plan one button press in the requested app. State the initial value, tap the button label without quotes, then state the changed value of the same variable. Use a simple variable name and JSON values. Example for adding a point:

expect state score 0
tap Point
expect state score 1
END

Example for a lamp:

expect state lit false
tap Switch
expect state lit true
END

Copy the first requested button label exactly. Compute its result from the starting value.
"#);
        out.push_str(&task);
        out.push_str("Give the four lines ending with END");
    }
}

fn transition(text: &str) -> Result<TrustedTest, String> {
    if text.lines().count() != 3 || text.len() > 240 {
        return Err("expected exactly three short steps".into());
    }
    let test = TrustedTest::parse("planned transition", text)?;
    if let [Step::StateIs(first, before), Step::Tap(label), Step::StateIs(last, after)] =
        test.steps.as_slice()
    {
        if first == last
            && applang::ast::is_name(first)
            && before != after
            && label.len() <= WORDS
            && !label.chars().any(char::is_control)
        {
            return Ok(test);
        }
    }
    Err("show one variable before and after a button changes it".into())
}

fn check(source: &str, plan: &str) -> Result<(), (Repair, String)> {
    let program = compile(source).map_err(|errors| {
        (
            Repair::Compile,
            errors
                .first()
                .map_or_else(|| "compile failed".into(), |error| error.to_string()),
        )
    })?;
    if program.uses.iter().any(|u| *u != Use::Storage) {
        return Err((
            Repair::Permission,
            "the only allowed permission is storage".into(),
        ));
    }
    let test = transition(plan).map_err(|why| (Repair::Behaviour, why))?;
    let report = trial(
        &Rc::new(program),
        &[Use::Storage],
        VmLimits::default(),
        &[test],
    );
    if report.passed() && report.tested.trusted_passed == 1 {
        Ok(())
    } else {
        Err((
            Repair::Behaviour,
            report
                .first_failure
                .unwrap_or_else(|| "the planned transition did not run".into()),
        ))
    }
}

impl Builder {
    pub fn with_prior_repair(mut self, hint: Option<Repair>) -> Self {
        self.prior = hint;
        self
    }

    /// Select blank-page synthesis explicitly. Keep existing template requests unchanged.
    pub fn requested(
        request: &str,
        catalogue: &'static [Template],
        freedom: Freedom,
    ) -> Result<Self, String> {
        let mut limits = Limits {
            freedom,
            ..Limits::default()
        };
        let Some(task) = request.trim().strip_prefix("original:") else {
            return Self::create(request, catalogue, limits);
        };
        if !freedom.edits {
            return Err("original apps require source edits".into());
        }
        limits.reply_tokens = 448;
        // A person can state the observable behaviour directly, before the
        // first model reply. The same trial checks it after every repair.
        let (task, check) = task
            .split_once(" | check: ")
            .map_or((task, None), |(task, check)| (task, Some(check)));
        let mut builder = Self::new(task, &[], limits, None)?;
        builder.ask = Ask::Plan;
        if let Some(check) = check {
            let plan = check.replace(" | ", "\n");
            transition(&plan)?;
            builder.made.plan = Some(plan);
            builder.ask = Ask::Source;
        }
        if check.is_none() {
            builder.counter = counter::Counter::parse(task);
        }
        Ok(builder)
    }

    pub(super) fn original_answer(&mut self, reply: &str) -> Result<(), String> {
        let Some(body) = reply.strip_suffix(END).map(str::trim) else {
            return self.refuse("finish with END on a separate line");
        };
        if let Some(counter) = &self.counter {
            let (source, plans) = match counter.lower(body) {
                Ok(result) => result,
                Err(why) => return self.refuse(&why),
            };
            for plan in &plans {
                if let Err((_, why)) = check(&source, plan) {
                    return self.refuse(&why);
                }
            }
            // These are checks on a newly generated app, not edits to an existing one.
            self.made.plan = Some(plans.join("\nRestart app for independent check\n"));
            self.ended = Some(Progress::Done {
                source,
                made: self.made.clone(),
            });
            return Ok(());
        }
        if self.ask == Ask::Plan {
            if let Err(why) = transition(body) {
                return self.refuse(&why);
            }
            self.made.plan = Some(body.into());
            self.refused = 0;
            return self.next(Ask::Source);
        }
        let plan = self.made.plan.as_deref().ok_or("missing plan")?;
        let source = format!("{body}\n");
        if let Err((kind, error)) = check(&source, plan) {
            self.made.repair = Some(kind);
            let why: String = error.chars().take(240).collect();
            return self.refuse(&format!(
                "{why}\nCorrect this version and return the complete app:\n{source}"
            ));
        }
        self.ended = Some(Progress::Done {
            source,
            made: self.made.clone(),
        });
        Ok(())
    }
}
