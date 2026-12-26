//! `bmllm propose`: measures an area, and writes a proposal for an engineer
//! from a report. Nothing here changes code or applies anything.

use std::io::Read;
use std::process::{Command, Stdio};
use std::rc::Rc;
use std::time::Instant;

use app_host::catalogue::TEMPLATES;
use app_host::evolve::{Proposer, Request, Rules, Step};
use app_host::propose::{
    area, compare, denied, plain, read_proposal, Area, Draft, Measurement, Outcome, Proposal,
    Proposals, Report, Source, Turn, MAX_PROPOSAL, MAX_REPORT,
};
use app_host::score::{self, Metrics, Objective, Verdict, Workload};
use applang::compile::compile;
use applang::program::Program;
use applang::vm::Limits;
use platform_hosted::{platform_info, FsFileStore};
use tui::apps::Talk;

const USAGE: &str = "\
usage: bmllm propose MODEL.gguf|none REPORT [--out DIR] [--context N] [--workers N]
       bmllm propose measure AREA MODEL.gguf|none --out FILE [--repeats N] [--with BMLLM FILE]
       bmllm propose compare BEFORE AFTER
       bmllm propose check PROPOSAL        (its area and the tests to run)
       bmllm propose touched < PATHS       (refuses paths of the trusted system)

A proposal is a page to review: nothing is changed or applied. `measure --with`
takes turns with a second build and writes its report to the second FILE.";

/// The most rewrites taken one after another.
const MAX_REWRITES: usize = 16;

pub fn run(args: &[String]) -> Result<(), String> {
    let rest = args.get(1..).unwrap_or_default();
    match args.first().map(String::as_str) {
        None | Some("-h" | "--help") => {
            println!("{USAGE}");
            Ok(())
        }
        Some("measure") => measure(rest),
        Some("sample") => sample(rest),
        Some("compare") => judge(rest),
        Some("check") => check(rest),
        Some("touched") => touched(),
        Some(_) => propose(args),
    }
}

fn read(path: &str, most: usize) -> Result<String, String> {
    let mut text = String::new();
    std::fs::File::open(path)
        .and_then(|f| f.take(most as u64 + 1).read_to_string(&mut text))
        .map_err(|e| format!("{path}: {e}"))?;
    if text.len() > most {
        return Err(format!("{path}: too long"));
    }
    Ok(text)
}

fn report(path: &str) -> Result<Report, String> {
    Report::parse(&read(path, MAX_REPORT)?).map_err(|e| format!("{path}: {e}"))
}

fn model_name(path: &str) -> String {
    let stem = std::path::Path::new(path).file_stem();
    stem.and_then(|s| s.to_str()).unwrap_or("model").into()
}

fn propose(args: &[String]) -> Result<(), String> {
    let (mut plain_args, mut out, mut context, mut workers) = (Vec::new(), None, 4096, 4);
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let mut value = || rest.next().ok_or(format!("{arg} needs a value\n{USAGE}"));
        let number = |v: &str| v.parse::<usize>().map_err(|_| format!("{v}: no number"));
        match arg.as_str() {
            "--out" => out = Some(value()?.clone()),
            "--context" => context = number(value()?)?,
            "--workers" => workers = number(value()?)?,
            other if other.starts_with("--") => return Err(USAGE.into()),
            _ => plain_args.push(arg.as_str()),
        }
    }
    let [model, file] = plain_args[..] else {
        return Err(USAGE.into());
    };
    let held = report(file)?;
    let proposal = if model == "none" {
        plain(&held)?
    } else {
        // Refused before the model is loaded.
        let draft = Draft::new(&held, &model_name(model))?;
        word(draft, model, context, workers)?
    };
    let page = proposal.markdown()?;
    let Some(dir) = out else {
        print!("{page}");
        return Ok(());
    };
    std::fs::create_dir_all(&dir).map_err(|e| format!("{dir}: {e}"))?;
    let mut files = FsFileStore::new(&dir);
    let id = Proposals::new(&mut files).add(&proposal)?;
    let file = format!("{dir}/proposal-{id}.md");
    std::fs::write(&file, page).map_err(|e| format!("{file}: {e}"))?;
    println!("{file}");
    Ok(())
}

fn word(mut draft: Draft, model: &str, context: usize, workers: usize) -> Result<Proposal, String> {
    let mut engine = crate::agent_cli::engine(model, context, workers)?;
    let mut talk = Talk::default();
    let begun = Instant::now();
    loop {
        let now = u64::try_from(begun.elapsed().as_nanos()).unwrap_or(u64::MAX);
        if let Turn::Done(proposal) = draft.turn(now, &mut talk.with(&mut engine)) {
            return Ok(*proposal);
        }
    }
}

/// `name unit value`, one figure of one run.
type Figure = (String, String, u64);

/// The figures of one run of `area` by the build `bmllm`.
fn run_once(bmllm: &str, area: &Area, model: &str, variant: &str) -> Result<Vec<Figure>, String> {
    let mut command = Command::new(bmllm);
    command.args(["propose", "sample", area.id, model]);
    if !variant.is_empty() {
        command.arg(variant);
    }
    let done = command
        .stderr(Stdio::inherit())
        .output()
        .map_err(|e| format!("{bmllm}: {e}"))?;
    if !done.status.success() {
        return Err(format!("{bmllm}: the run of {} failed", area.id));
    }
    String::from_utf8_lossy(&done.stdout)
        .lines()
        .map(|line| {
            let mut parts = line.split(' ');
            match (parts.next(), parts.next(), parts.next()) {
                (Some(name), Some(unit), Some(value)) => value
                    .parse()
                    .map(|v| (name.into(), unit.into(), v))
                    .map_err(|_| format!("{bmllm}: {line:?}")),
                _ => Err(format!("{bmllm}: {line:?}")),
            }
        })
        .collect()
}

/// The tokens a second of the summary line that begins `what:`, in thousandths.
fn rate(summary: &str, what: &str) -> Option<u64> {
    let line = summary.lines().find(|l| l.starts_with(what))?;
    let number = line.split_once(" tok/s)")?.0.rsplit_once('(')?.1;
    let value: f64 = number.parse().ok()?;
    (value > 0.0).then_some((value * 1000.0).round() as u64)
}

/// One run of `bmllm bench` with the variant's settings.
fn engine_figures(area: &Area, model: &str, variant: &str) -> Result<Vec<Figure>, String> {
    let settings = match variant {
        "" => &[][..],
        name => {
            let found = area.variants.iter().find(|v| v.0 == name);
            found.ok_or_else(|| format!("no variant {name}"))?.1
        }
    };
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let done = Command::new(exe)
        .args(["bench", "--model", model])
        .args(["--prompt-tokens", "128", "--gen", "16", "--ctx", "512"])
        .args(["--reps", "1", "--warmup", "1", "--json", "/dev/null"])
        .args(settings)
        .output()
        .map_err(|e| e.to_string())?;
    let summary = String::from_utf8_lossy(&done.stderr);
    if !done.status.success() {
        return Err(format!("bench failed: {summary}"));
    }
    area.metrics
        .iter()
        .map(|&metric| {
            let line = metric.trim_end_matches("_rate");
            let value = rate(&summary, &format!("{line}:"));
            let value = value.ok_or_else(|| format!("bench did not say the {line} rate"))?;
            let name = match variant {
                "" => metric.into(),
                v => format!("{metric}@{v}"),
            };
            Ok((name, "mtok/s".into(), value))
        })
        .collect()
}

fn measured(program: &Rc<Program>) -> Metrics {
    let workload = Workload::derive(program, &program.uses, Limits::default(), &[], 1);
    score::measure(program, &program.uses, Limits::default(), &workload, &[])
}

/// The app after the rules engine has rewritten it as far as it gains, judged
/// as evolution judges: same behaviour, fewer instructions.
fn rewritten(id: &str, source: &str) -> Result<Metrics, String> {
    let compiled = |s: &str| compile(s).map(Rc::new).map_err(|d| format!("{id}: {d:?}"));
    let program = compiled(source)?;
    let mut request = Request {
        app: app_host::model::AppId::from_name(id),
        parent: 1,
        source: source.into(),
        objective: Objective::Instructions,
        metrics: Default::default(),
        hot: Vec::new(),
        hot_words: Vec::new(),
        failure: None,
        avoid: Vec::new(),
        repairs: Vec::new(),
        known: Vec::new(),
    };
    let mut rules = Rules::default();
    let mut taken = 0;
    // The same workload for every candidate.
    let workload = Workload::derive(&program, &program.uses, Limits::default(), &[], 1);
    let of = |p: &Rc<Program>| score::measure(p, &p.uses, Limits::default(), &workload, &[]);
    let mut best = of(&program);
    while taken < MAX_REWRITES {
        let Step::Candidate { source, .. } = rules.propose(&request) else {
            break;
        };
        let Ok(candidate) = compiled(&source) else {
            continue;
        };
        let after = of(&candidate);
        let verdict = score::compare(Objective::Instructions, &best, &after);
        if matches!(verdict, Verdict::Promote { .. }) {
            (best, request.source) = (after, source);
            taken += 1;
        }
    }
    Ok(best)
}

fn app_figures(area: &Area) -> Result<Vec<Figure>, String> {
    let mut out = Vec::new();
    for template in TEMPLATES {
        let metrics = if area.id == "app-rules" {
            rewritten(template.id, template.source)?
        } else {
            let program =
                compile(template.source).map_err(|d| format!("{}: {d:?}", template.id))?;
            measured(&Rc::new(program))
        };
        for &metric in area.metrics {
            let (unit, value) = match metric {
                "app_event_instructions" => ("instructions", metrics.cost.median),
                "app_view_instructions" => ("instructions", metrics.cost.view),
                "app_widgets" => ("widgets", metrics.widgets as u64),
                other => return Err(format!("no way to measure {other}")),
            };
            out.push((format!("{metric}.{}", template.id), unit.into(), value));
        }
    }
    Ok(out)
}

fn sample(args: &[String]) -> Result<(), String> {
    let (id, model, variant) = match args {
        [id, model] => (id, model, ""),
        [id, model, variant] => (id, model, variant.as_str()),
        _ => return Err(USAGE.into()),
    };
    let area = area(id).ok_or_else(|| format!("no area {id}"))?;
    let figures = if area.on_apps() {
        app_figures(area)?
    } else {
        engine_figures(area, model, variant)?
    };
    for (name, unit, value) in figures {
        println!("{name} {unit} {value}");
    }
    Ok(())
}

/// How busy the computer is, as it says itself.
fn load() -> String {
    let said = Command::new("uptime").output().ok();
    let said = said.map(|o| String::from_utf8_lossy(&o.stdout).into_owned());
    let load = said.as_deref().and_then(|s| {
        let (_, load) = s.rsplit_once("load average")?;
        Some(load.trim_start_matches('s').trim_start_matches(':').trim())
    });
    let cores = platform_info().cpu_count;
    match load {
        Some(load) => format!("development computer, not a phone; {cores} cores, load {load}"),
        None => format!("development computer, not a phone; {cores} cores, load unknown"),
    }
}

fn measure(args: &[String]) -> Result<(), String> {
    let (mut plain_args, mut out, mut with, mut repeats) = (Vec::new(), None, None, 5u32);
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        let mut value = || rest.next().ok_or(format!("{arg} needs a value\n{USAGE}"));
        match arg.as_str() {
            "--out" => out = Some(value()?.clone()),
            "--with" => with = Some((value()?.clone(), value()?.clone())),
            "--repeats" => {
                repeats = value()?
                    .parse()
                    .ok()
                    .filter(|n| (1..=50).contains(n))
                    .ok_or("--repeats: 1 to 50")?;
            }
            other if other.starts_with("--") => return Err(USAGE.into()),
            _ => plain_args.push(arg.as_str()),
        }
    }
    let ([id, model], Some(out)) = (&plain_args[..], out) else {
        return Err(USAGE.into());
    };
    let area = area(id).ok_or_else(|| format!("no area {id}"))?;
    if !area.on_apps() && *model == "none" {
        return Err(format!("{id} is measured with a model"));
    }
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut builds = vec![(exe.to_string_lossy().into_owned(), out)];
    builds.extend(with);
    let variants: Vec<&str> = std::iter::once("")
        .chain(area.variants.iter().map(|v| v.0))
        .collect();
    let note = load();
    let mut samples: Vec<Vec<(Figure, Vec<u64>)>> = vec![Vec::new(); builds.len()];
    for turn in 0..repeats {
        for &variant in &variants {
            // Each build goes first in every other turn.
            for n in 0..builds.len() {
                let at = (n + turn as usize) % builds.len();
                let (Some(build), Some(held)) = (builds.get(at), samples.get_mut(at)) else {
                    continue;
                };
                for figure in run_once(&build.0, area, model, variant)? {
                    match held.iter_mut().find(|h| h.0 .0 == figure.0) {
                        Some(h) => h.1.push(figure.2),
                        None => {
                            let value = figure.2;
                            held.push((figure, vec![value]));
                        }
                    }
                }
            }
            eprintln!("measure: {id} {variant} turn {} of {repeats}", turn + 1);
        }
    }
    let device = platform_info().device;
    let source = Source {
        commit: benchmark::git_commit(),
        device,
        model: &if area.on_apps() {
            "none".into()
        } else {
            model_name(model)
        },
        evidence: if cfg!(target_os = "android") {
            "VERIFIED_ANDROID"
        } else {
            "VERIFIED_HOST"
        },
        note: &format!(
            "{note}; then {}",
            load().rsplit("load ").next().unwrap_or("")
        ),
    };
    for ((_, file), held) in builds.iter().zip(samples) {
        let mut report = Report::new(&source);
        for ((name, unit, _), values) in held {
            if !report.add(Measurement::of(&name, &unit, &values)) {
                return Err(format!("{name} cannot be put in a report"));
            }
        }
        std::fs::write(file, report.text()).map_err(|e| format!("{file}: {e}"))?;
    }
    Ok(())
}

fn judge(args: &[String]) -> Result<(), String> {
    let [before, after] = args else {
        return Err(USAGE.into());
    };
    let (outcome, lines) = compare(&report(before)?, &report(after)?)?;
    for line in lines {
        println!("{line}");
    }
    println!(
        "outcome: {}",
        match outcome {
            Outcome::Better => "better",
            Outcome::Worse => "worse",
            Outcome::NoDifference => "no-difference",
        }
    );
    Ok(())
}

fn check(args: &[String]) -> Result<(), String> {
    let [file] = args else {
        return Err(USAGE.into());
    };
    let area = read_proposal(&read(file, MAX_PROPOSAL)?).map_err(|e| format!("{file}: {e}"))?;
    println!("area {}", area.id);
    println!("apps {}", area.on_apps());
    for test in area.tests {
        println!("test {test}");
    }
    Ok(())
}

fn touched() -> Result<(), String> {
    let mut paths = String::new();
    std::io::stdin()
        .take(1 << 20)
        .read_to_string(&mut paths)
        .map_err(|e| e.to_string())?;
    let refused: Vec<String> = paths
        .lines()
        .filter_map(|p| denied(p).map(|why| format!("{p}: {why}")))
        .collect();
    if refused.is_empty() {
        Ok(())
    } else {
        Err(format!("may not be changed:\n{}", refused.join("\n")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rates_are_read_from_the_summary_of_bench() {
        let summary = "workers: x\nprefill: median 2191.601 ms (58.40 tok/s)\n\
                       decode: median 109.649 ms/tok (9.12 tok/s), p95 1 ms, n=15\n";
        assert_eq!(rate(summary, "prefill:"), Some(58_400));
        assert_eq!(rate(summary, "decode:"), Some(9_120));
        assert_eq!(rate("prefill: median 0 ms (0.00 tok/s)", "prefill:"), None);
        assert_eq!(rate(summary, "ttft:"), None);
    }

    #[test]
    fn every_app_area_measures_every_app_the_same_twice() {
        for area in app_host::propose::AREAS.iter().filter(|a| a.on_apps()) {
            let first = app_figures(area).unwrap();
            assert_eq!(first.len(), TEMPLATES.len() * area.metrics.len());
            assert!(first.iter().any(|f| f.2 > 0), "{first:?}");
            assert_eq!(first, app_figures(area).unwrap());
        }
    }
}
