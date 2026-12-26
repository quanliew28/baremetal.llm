//! `bmllm app-trial`: how well a local model makes and changes apps.

use std::fmt::Write as _;
use std::rc::Rc;
use std::time::Instant;

use app_host::builder::{Builder, Freedom, Limits, Made, Progress};
use app_host::catalogue::TEMPLATES;
use app_host::trial::{trial as try_out, TrustedTest};
use inference_core::SamplerConfig;
use tui::apps::Talk;
use tui::engine::Engine;

const USAGE: &str = "usage: bmllm app-trial MODEL.gguf REQUESTS.txt [--seeds N] [--part I/N]
       [--context N] [--workers N] [--no-edits] [--out DIR]
       bmllm app-trial none REQUESTS.txt      (no model: what the unchanged apps pass)

Seed 0 is greedy; the others sample at temperature 0.7. PASS: does what was asked and nothing
else; MORE: does it, and was changed more often than needed; FAIL: does not do it.";

struct Request {
    id: String,
    group: String,
    base: String,
    say: String,
    source: Vec<String>,
    /// More changes than this do something nobody asked for.
    most: usize,
    test: TrustedTest,
}

fn read(text: &str) -> Result<Vec<Request>, String> {
    let mut out = Vec::new();
    for block in text.split("\nrequest ").skip(1) {
        let mut lines = block.lines();
        let head: Vec<&str> = lines.next().unwrap_or("").split_whitespace().collect();
        let [id, group, base] = head[..] else {
            return Err(format!("{head:?}: id, group and app are needed"));
        };
        let (mut say, mut source, mut steps) = (String::new(), Vec::new(), String::new());
        let mut most = usize::from(base != "new");
        for line in lines {
            if let Some(words) = line.strip_prefix("say ") {
                say = words.into();
            } else if let Some(part) = line.strip_prefix("source ") {
                source.push(part.into());
            } else if let Some(n) = line.strip_prefix("most ") {
                most = n.parse().map_err(|_| format!("{id}: most {n}?"))?;
            } else {
                steps.push_str(line);
                steps.push('\n');
            }
        }
        let test = TrustedTest::parse(id, &steps).map_err(|e| format!("{id}: {e}"))?;
        if say.is_empty() || (test.steps.is_empty() && source.is_empty()) {
            return Err(format!("{id}: nothing to say or to check"));
        }
        out.push(Request {
            id: id.into(),
            group: group.into(),
            base: base.into(),
            say,
            source,
            most,
            test,
        });
    }
    Ok(out)
}

/// Why the app does not do what was asked, by tests the model never sees.
fn judge(source: &str, request: &Request) -> Result<(), String> {
    let program = applang::compile::compile(source).map_err(|d| d[0].to_string())?;
    let uses = program.uses.clone();
    let tests = std::slice::from_ref(&request.test);
    let report = try_out(
        &Rc::new(program),
        &uses,
        applang::vm::Limits::default(),
        tests,
    );
    if !report.passed() {
        return Err(report.first_failure.unwrap_or_default());
    }
    match request.source.iter().find(|s| !source.contains(s.as_str())) {
        Some(missing) => Err(format!("the source has no {missing}")),
        None => Ok(()),
    }
}

fn template(id: &str) -> Option<&'static str> {
    TEMPLATES.iter().find(|t| t.id == id).map(|t| t.source)
}

fn build(
    engine: &mut dyn Engine,
    request: &Request,
    freedom: Freedom,
) -> Result<(Progress, f32), String> {
    let limits = Limits {
        freedom,
        ..Limits::default()
    };
    let mut builder = match template(&request.base) {
        None => Builder::requested(&request.say, TEMPLATES, freedom)?,
        Some(source) => {
            Builder::change(&request.say, source, Some(&request.base), TEMPLATES, limits)?
        }
    };
    let mut talk = Talk::default();
    let begun = Instant::now();
    loop {
        let now = u64::try_from(begun.elapsed().as_nanos()).unwrap_or(u64::MAX);
        match builder.turn(now, &mut talk.with(engine)) {
            Progress::Working => {}
            end => return Ok((end, begun.elapsed().as_secs_f32())),
        }
    }
}

fn choices(made: &Made) -> String {
    let mut out = made.template.unwrap_or("-").to_string();
    if let Some(plan) = &made.plan {
        let _ = write!(out, " original {}", plan.replace('\n', " / "));
    }
    for f in &made.features {
        let _ = write!(out, " +{f}");
    }
    for c in made.changes.iter().chain(&made.edits) {
        let _ = write!(out, " | {}", c.replace('\n', "\\n"));
    }
    out
}

pub fn trial(args: &[String]) -> Result<(), String> {
    let mut plain = Vec::new();
    let (mut context, mut workers, mut seeds) = (4096, 4, 1);
    let (mut part, mut parts, mut out) = (0, 1, None);
    let mut freedom = Limits::default().freedom;
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let mut value = || rest.next().ok_or(format!("{arg} needs a value\n{USAGE}"));
        let number = |v: &str| v.parse::<usize>().map_err(|_| format!("{v}: no number"));
        match arg.as_str() {
            "--context" => context = number(value()?)?,
            "--workers" => workers = number(value()?)?,
            "--seeds" => seeds = number(value()?)?,
            "--part" => {
                let (i, n) = value()?.split_once('/').ok_or("--part I/N")?;
                (part, parts) = (number(i)?, number(n)?.max(1));
            }
            "--out" => out = Some(std::path::PathBuf::from(value()?)),
            "--no-edits" => freedom.edits = false,
            other if other.starts_with("--") => return Err(USAGE.into()),
            _ => plain.push(arg.as_str()),
        }
    }
    let [model, requests] = plain[..] else {
        return Err(USAGE.into());
    };
    let text = std::fs::read_to_string(requests).map_err(|e| format!("{requests}: {e}"))?;
    let requests = read(&text)?;
    let mine = requests.iter().skip(part).step_by(parts);
    if model == "none" {
        for r in mine {
            let verdict = template(&r.base).map_or(Err("no app".into()), |s| judge(s, r));
            println!("{}\t{}\t{verdict:?}", r.id, r.group);
        }
        return Ok(());
    }
    if let Some(dir) = &out {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let mut engine = crate::agent_cli::engine(model, context, workers)?;
    for r in mine {
        for seed in 0..seeds {
            engine.set_sampler(&match seed {
                0 => SamplerConfig::GREEDY,
                _ => SamplerConfig {
                    temperature: 0.7,
                    top_k: 40,
                    top_p: 0.95,
                    seed: seed as u64,
                },
            });
            let (end, seconds) = build(&mut engine, r, freedom)?;
            let (verdict, made) = match end {
                Progress::Done { source, made } => {
                    if let Some(dir) = &out {
                        let file = dir.join(format!("{}-{seed}.tap", r.id));
                        std::fs::write(file, &source).map_err(|e| e.to_string())?;
                    }
                    (judge(&source, r), made)
                }
                Progress::Failed { why, made } => (Err(format!("not built: {why}")), made),
                Progress::Working => (Err("not finished".into()), Made::default()),
            };
            println!(
                "{}\t{}\t{seed}\t{}\t{}\t{} replies, {} refused, {} tokens, {seconds:.1} s\t{}",
                match &verdict {
                    Ok(()) if made.count() <= r.most => "PASS",
                    Ok(()) => "MORE",
                    Err(_) => "FAIL",
                },
                r.group,
                r.id,
                verdict.err().unwrap_or_default().replace('\n', " "),
                made.replies,
                made.refused,
                made.tokens,
                choices(&made)
            );
        }
    }
    Ok(())
}
