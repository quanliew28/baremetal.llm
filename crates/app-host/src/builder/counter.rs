//! A compact model output language for explicitly numbered counters.
//! The request supplies literals. The model maps controls to signed changes.
//! Ambiguous requests stay on the general Tap path.
use super::*;

#[derive(Debug)]
pub(super) struct Counter {
    name: String,
    start: i32,
    actions: Vec<(String, i32)>,
}

impl Counter {
    pub(super) fn parse(request: &str) -> Option<Self> {
        let words: Vec<_> = request
            .split_whitespace()
            .map(|w| w.trim_matches(['.', ',', ';', ':', '(', ')']))
            .collect();
        let start = words
            .windows(2)
            .position(|w| matches!(w[0], "starting" | "starts") && w[1] == "at")?;
        let name = *words.get(start.checked_sub(1)?)?;
        if !applang::ast::is_name(name) || name.len() > 32 {
            return None;
        }
        match &words[..start - 1] {
            ["Show" | "Display"] => (),
            ["Build" | "Make", "a", topic, "app", "Show" | "Display"]
                if topic.bytes().all(|b| b.is_ascii_alphabetic()) => {}
            _ => return None,
        }
        let initial = words.get(start + 2)?.parse::<i32>().ok()?;
        let mut actions: Vec<(String, i32)> = Vec::new();
        let mut rest = &words[start + 3..];
        let pair = rest.starts_with(&["Give", "me", "a", "pair"])
            || rest.ends_with(&["Use", "two", "buttons"]);
        if let Some(prefix) = rest.strip_suffix(&["Use", "two", "buttons"]) {
            rest = prefix;
        }
        while !rest.is_empty() {
            if !actions.is_empty() && rest.first() == Some(&"and") {
                rest = &rest[1..];
            }
            rest = match rest {
                ["Button" | "button", tail @ ..] | ["Each", "tap", "of", tail @ ..] => tail,
                ["Give", "me", "a", "pair", "of", "controls", "labelled" | "labeled", tail @ ..]
                    if actions.is_empty() =>
                {
                    tail
                }
                _ => rest,
            };
            let word = *rest.first()?;
            if !word.bytes().all(|b| b.is_ascii_alphabetic())
                || word.is_empty()
                || word.len() > 32
                || actions
                    .iter()
                    .any(|(label, _)| label.eq_ignore_ascii_case(word))
            {
                return None;
            }
            rest = &rest[1..];
            if rest.first() == Some(&"should") {
                rest = &rest[1..];
            }
            let delta = match *rest.first()? {
                verb @ ("adds" | "add" | "gains" | "gain" | "increases" | "subtracts"
                | "subtract" | "remove" | "removes" | "costs" | "cost" | "decreases") => {
                    rest = &rest[1..];
                    if rest.first() == Some(&"by") {
                        rest = &rest[1..];
                    }
                    let n = rest.first()?.parse::<i32>().ok()?;
                    if n <= 0 {
                        return None;
                    }
                    if matches!(verb, "adds" | "add" | "gains" | "gain" | "increases") {
                        n
                    } else {
                        -n
                    }
                }
                n if n.starts_with(['+', '-']) => n.parse().ok()?,
                _ => return None,
            };
            if delta == 0 || delta == i32::MIN || actions.len() >= 6 {
                return None;
            }
            initial.checked_add(delta)?;
            actions.push((word.to_string(), delta));
            rest = &rest[1..];
        }
        (actions.len() >= 2 && (!pair || actions.len() == 2)).then(|| Self {
            name: name.to_string(),
            start: initial,
            actions,
        })
    }

    pub(super) fn question(&self, text: &mut String) {
        let task = core::mem::take(text);
        let _=write!(text,"Translate each control to its signed change in request order. Use + for add or gain, - for remove, subtract or cost. Copy labels and amounts exactly. Example:\nButton Earn adds 3. Button Pay costs 2.\nEarn +3\nPay -2\nEND\n\n{task}Write the changes, one per line, then END.");
    }

    pub(super) fn grammar(&self) -> Result<Grammar, agent::grammar::Refused> {
        let mut amounts: Vec<_> = self.actions.iter().map(|(_, n)| n.abs()).collect();
        amounts.sort_unstable();
        amounts.dedup();
        let mut rules = Vec::new();
        for (label, _) in &self.actions {
            rules.push(Rule::literal(&format!("{label} ")));
            rules.push(Rule::Class(ByteSet::of("+-")));
            rules.push(Rule::Alternative(
                amounts
                    .iter()
                    .map(|n| Rule::literal(&format!("{n}\n")))
                    .collect(),
            ));
        }
        rules.push(Rule::literal("END"));
        Grammar::from_rule(&Rule::Sequence(rules), 512)
    }

    pub(super) fn lower(&self, body: &str) -> Result<(String, Vec<String>), String> {
        let name = &self.name;
        let start = self.start;
        let mut source =
            format!("app \"{name}\"\nstate {name} = {start}\nview:\n    text({name})\n");
        let mut handlers = String::new();
        let mut plans = Vec::new();
        let mut lines = body.lines();
        for (i, (label, expected)) in self.actions.iter().enumerate() {
            let (key, n) = lines
                .next()
                .and_then(|l| l.split_once(' '))
                .ok_or("missing control")?;
            let delta = n.parse::<i32>().map_err(|_| "expected a signed change")?;
            if key != label || delta != *expected {
                return Err(format!("check sign and amount for {label}"));
            }
            let op = if delta > 0 { "+" } else { "-" };
            let _ = writeln!(source, "    button(\"{label}\", change{i})");
            let _ = writeln!(
                handlers,
                "on change{i}():\n    {name} {op}= {}",
                delta.abs()
            );
            plans.push(format!(
                "expect state {name} {start}\ntap {label}\nexpect state {name} {}",
                start + expected
            ));
        }
        if lines.next().is_some() {
            return Err("unexpected extra control".into());
        }
        source.push_str(&handlers);
        Ok((source, plans))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leave_other_requirements_to_general_generation() {
        for request in [
            "Show n starting at 0. A +1 B -2. Also reset daily.",
            "Show n starting at 0. A +1 a -2",
            "Show n starting at 0. A +1 B -2147483648",
            "Show n starting at 2147483647. A +1 B -1",
            "Play sounds. Show n starting at 1. A +2 B -3",
            "Show n starting at 1. A +2 B -3 and",
            "Show n starting at 1. A +2 B -3 C +4. Use two buttons.",
        ] {
            assert!(Counter::parse(request).is_none(), "{request}");
        }
    }
}
