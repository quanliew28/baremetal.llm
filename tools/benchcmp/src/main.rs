//! `benchcmp --out DIR [--title TITLE] [--historical] [--fail-on-refusal] FILE...`

use benchcmp::{
    analyze_with_mode, metrics::divergent_token_hashes, record::Record, write_outputs,
    ComparisonMode,
};
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
usage: benchcmp --out DIR [--title TITLE] [--historical] [--fail-on-refusal] FILE_OR_DIR...
       benchcmp --validate FILE_OR_DIR...
  Reads schema-v1/v2 JSON records from files (or *.json in directories), groups
  them by (model sha256, quantization, prompt sha256, gen, workers, ctx),
  refuses incompatible comparisons with a reason (strict by default: same git
  revision, device, backend/config, campaign, model hashes and model settings),
  and writes:
    results.csv report.md parity.md prefill.svg decode.svg ttft.svg memory.svg sustained.svg
  --historical explicitly allows cross-revision optimization comparisons and
  labels every affected result as HISTORICAL (not an equivalent-build speedup).
  --fail-on-refusal exits non-zero when any comparison is refused (for CI);
  the reports are still written.
  host-development and emulated (QEMU) records are flagged NOT hardware.
  --validate parses every input record against the schema and exits non-zero
  if any record is invalid (used by tools/bench-*.sh runners).
  Long options also accept the form --flag=value (for example --out=DIR).";

fn collect_inputs(args: &[String]) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    for arg in args {
        let p = PathBuf::from(arg);
        if p.is_dir() {
            let mut entries: Vec<PathBuf> = std::fs::read_dir(&p)
                .map_err(|e| format!("cannot read directory {}: {e}", p.display()))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|x| x.extension().and_then(|s| s.to_str()) == Some("json"))
                .collect();
            entries.sort();
            files.extend(entries);
        } else {
            files.push(p);
        }
    }
    Ok(files)
}

/// Splits a long option written as `--flag=value` into its name and value.
/// Anything else (a bare flag, a short option or a positional argument) keeps
/// its text and carries no inline value.
fn split_long_option(arg: &str) -> (String, Option<String>) {
    if let Some((flag, value)) = arg.strip_prefix("--").and_then(|rest| rest.split_once('=')) {
        (format!("--{flag}"), Some(value.to_string()))
    } else {
        (arg.to_string(), None)
    }
}

/// The value of an option, taken from `--flag=value` when present, otherwise
/// from the following argument.
fn option_value(
    param: &str,
    inline: Option<String>,
    args: &[String],
    i: &mut usize,
) -> Result<String, String> {
    if let Some(value) = inline {
        return Ok(value);
    }
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("missing value for {param}"))
}

/// Refuses an inline value on a flag that takes none, e.g. `--historical=1`.
fn reject_inline_value(param: &str, inline: &Option<String>) -> Result<(), String> {
    if inline.is_some() {
        Err(format!("{param} takes no value\n{USAGE}"))
    } else {
        Ok(())
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut out_dir = PathBuf::from("benchcmp-out");
    let mut title = String::from("benchmark comparison");
    let mut inputs: Vec<String> = Vec::new();
    let mut historical = false;
    let mut validate_only = false;
    let mut fail_on_refusal = false;
    let mut i = 0usize;
    while i < args.len() {
        // Accept both "--flag value" and the GNU-style "--flag=value".
        let (name, inline) = split_long_option(&args[i]);
        match name.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            "--out" | "-o" => {
                out_dir = PathBuf::from(option_value("--out", inline, &args, &mut i)?);
            }
            "--title" => title = option_value("--title", inline, &args, &mut i)?,
            "--historical" => {
                reject_inline_value("--historical", &inline)?;
                historical = true;
            }
            "--validate" => {
                reject_inline_value("--validate", &inline)?;
                validate_only = true;
            }
            "--fail-on-refusal" => {
                reject_inline_value("--fail-on-refusal", &inline)?;
                fail_on_refusal = true;
            }
            a if a.starts_with('-') => return Err(format!("unknown option: {a}\n{USAGE}")),
            _ => inputs.push(args[i].clone()),
        }
        i += 1;
    }
    if inputs.is_empty() {
        return Err(format!("no input files\n{USAGE}"));
    }
    let files = collect_inputs(&inputs)?;
    if validate_only {
        let mut invalid = 0usize;
        for path in &files {
            let text = std::fs::read_to_string(path)
                .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            match Record::from_json_str(&path.display().to_string(), &text) {
                Ok(_) => println!("valid: {}", path.display()),
                Err(e) => {
                    println!("invalid: {}: {e}", path.display());
                    invalid += 1;
                }
            }
        }
        if files.is_empty() {
            return Err("no input files to validate".to_string());
        }
        if invalid > 0 {
            return Err(format!("{invalid} invalid benchmark record(s)"));
        }
        println!("benchcmp: {} record(s) valid", files.len());
        return Ok(());
    }
    let mut records = Vec::new();
    for path in &files {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        match Record::from_json_str(&path.display().to_string(), &text) {
            Ok(r) => records.push(r),
            Err(e) => eprintln!("warning: skipping {}: {e}", path.display()),
        }
    }
    if records.is_empty() {
        return Err("no valid benchmark records were read".to_string());
    }
    let mode = if historical {
        ComparisonMode::Historical
    } else {
        ComparisonMode::Strict
    };
    let analysis = analyze_with_mode(&records, mode);
    if historical {
        println!("HISTORICAL MODE: cross-revision optimization comparisons; not equivalent-build speedups");
    }
    for (gi, g) in analysis.groups.iter().enumerate() {
        if let Some((android, baremetal)) =
            divergent_token_hashes(&records, &g.android, &g.baremetal)
        {
            println!(
                "GENERATED-TOKEN DIVERGENCE (group #{gi}): equivalent inference requires a consistent token sequence (Android: {}. Bare metal: {}).",
                android.join(", "), baremetal.join(", ")
            );
        }
    }
    for n in &analysis.notes {
        println!("NOTE: {n}");
    }
    for r in &analysis.refusals {
        println!(
            "REFUSED: refusing to compare {}: {}",
            r.files.join(" vs "),
            r.reason
        );
    }
    let written = write_outputs(&records, &analysis, &out_dir, &title)?;
    println!(
        "benchcmp: {} record(s), {} group(s), {} refusal(s)",
        records.len(),
        analysis.groups.len(),
        analysis.refusals.len()
    );
    for path in written {
        println!("wrote {path}");
    }
    if fail_on_refusal && !analysis.refusals.is_empty() {
        return Err(format!(
            "{} comparison(s) refused (--fail-on-refusal)",
            analysis.refusals.len()
        ));
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("benchcmp: {e}");
            ExitCode::from(2)
        }
    }
}
