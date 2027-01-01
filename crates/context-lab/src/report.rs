//! One record per run, the summary over them, and both written out.
//!
//! A metric that was not measured is `Err(why)`: written as `null`, with the
//! reason under `not_measured`. It is never zero.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::json::Json;
use crate::DISCLAIMER;

pub type Measured<T> = Result<T, &'static str>;

/// Upper bounds of the depth buckets, in tokens; the last is open.
pub const DEPTHS: [u64; 4] = [512, 2048, 8192, 32768];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Recall {
    pub right: u32,
    pub asked: u32,
}

impl Recall {
    pub fn add(&mut self, ok: bool) {
        self.asked = self.asked.saturating_add(1);
        self.right = self.right.saturating_add(u32::from(ok));
    }
    pub fn merge(&mut self, o: Self) {
        self.asked = self.asked.saturating_add(o.asked);
        self.right = self.right.saturating_add(o.right);
    }
    pub fn rate(self) -> Option<f64> {
        (self.asked > 0).then(|| f64::from(self.right) / f64::from(self.asked))
    }
}

/// Recall by how far back the evidence was. The first entry holds questions
/// without evidence (negative ones).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DepthRecall(pub [Recall; DEPTHS.len() + 2]);

impl DepthRecall {
    pub fn add(&mut self, depth: u64, ok: bool) {
        let i = if depth == 0 {
            0
        } else {
            1 + DEPTHS
                .iter()
                .position(|&d| depth <= d)
                .unwrap_or(DEPTHS.len())
        };
        self.0[i].add(ok);
    }
    pub fn merge(&mut self, o: &Self) {
        for (a, b) in self.0.iter_mut().zip(o.0) {
            a.merge(b);
        }
    }
    pub fn total(&self) -> Recall {
        let mut t = Recall::default();
        for &r in &self.0 {
            t.merge(r);
        }
        t
    }
    fn label(i: usize) -> String {
        match i {
            0 => "no-evidence".to_string(),
            i if i <= DEPTHS.len() => format!("le-{}", DEPTHS[i - 1]),
            _ => format!("gt-{}", DEPTHS[DEPTHS.len() - 1]),
        }
    }
}

/// Nearest-rank percentile of sorted samples.
pub fn percentile(sorted: &[u64], p: u32) -> Option<u64> {
    let n = sorted.len();
    let rank = (n * p.min(100) as usize).div_ceil(100).max(1);
    sorted.get(rank - 1).copied()
}

#[derive(Clone, Debug)]
pub struct Record {
    pub mode: String,
    pub workload: String,
    pub form: String,
    pub length: u64,
    pub seed: u64,
    /// Why the mode did not run; every measure is then absent.
    pub refused: Option<String>,
    pub native_context: u32,
    pub logical_tokens: u64,
    pub attention_slots: u64,
    /// Name and value of every setting that has an effect.
    pub config: Vec<(String, String)>,
    pub prefill_tok_s: Measured<f64>,
    pub decode_tok_s: Measured<f64>,
    pub ttft_ms: Measured<f64>,
    pub p50_ms: Measured<f64>,
    pub p95_ms: Measured<f64>,
    pub p99_ms: Measured<f64>,
    pub latency_samples: u64,
    /// Bytes by use.
    pub resident: Vec<(&'static str, u64)>,
    pub session_scratch_bytes: u64,
    pub storage_bytes: Measured<u64>,
    pub traffic_bytes_per_token: Measured<f64>,
    pub peak_heap_bytes: Measured<u64>,
    /// Of the process since it started, so it only grows.
    pub process_peak_rss_bytes: Measured<u64>,
    /// By the whole process during this run, weights included. Data served by
    /// the system's file cache is not counted.
    pub disk_read_bytes: Measured<u64>,
    pub disk_written_bytes: Measured<u64>,
    pub page_hit_rate: Measured<f64>,
    pub dropped_tokens: u64,
    pub recall: DepthRecall,
    pub answers: Vec<(String, String, bool)>,
    pub nll: Measured<f64>,
    pub max_logit_diff: Measured<f64>,
    pub mean_logit_diff: Measured<f64>,
    pub temperature_c: Measured<f64>,
    pub energy_j: Measured<f64>,
}

impl Record {
    /// All measures absent for the reason `why`.
    pub fn empty(why: &'static str) -> Self {
        Self {
            mode: String::new(),
            workload: String::new(),
            form: String::new(),
            length: 0,
            seed: 0,
            refused: None,
            native_context: 0,
            logical_tokens: 0,
            attention_slots: 0,
            config: Vec::new(),
            prefill_tok_s: Err(why),
            decode_tok_s: Err(why),
            ttft_ms: Err(why),
            p50_ms: Err(why),
            p95_ms: Err(why),
            p99_ms: Err(why),
            latency_samples: 0,
            resident: Vec::new(),
            session_scratch_bytes: 0,
            storage_bytes: Err(why),
            traffic_bytes_per_token: Err(why),
            peak_heap_bytes: Err(why),
            process_peak_rss_bytes: Err(why),
            disk_read_bytes: Err(why),
            disk_written_bytes: Err(why),
            page_hit_rate: Err(why),
            dropped_tokens: 0,
            recall: DepthRecall::default(),
            answers: Vec::new(),
            nll: Err(why),
            max_logit_diff: Err(why),
            mean_logit_diff: Err(why),
            temperature_c: Err(why),
            energy_j: Err(why),
        }
    }

    pub fn resident_total(&self) -> u64 {
        self.resident
            .iter()
            .fold(0, |a, (_, b)| a.saturating_add(*b))
    }

    fn measures(&self) -> [(&'static str, Result<Json, &'static str>); 17] {
        let f = |m: Measured<f64>| m.map(Json::Float);
        let u = |m: Measured<u64>| m.map(Json::Int);
        [
            ("prefill_tok_s", f(self.prefill_tok_s)),
            ("decode_tok_s", f(self.decode_tok_s)),
            ("ttft_ms", f(self.ttft_ms)),
            ("p50_ms", f(self.p50_ms)),
            ("p95_ms", f(self.p95_ms)),
            ("p99_ms", f(self.p99_ms)),
            ("storage_bytes", u(self.storage_bytes)),
            ("traffic_bytes_per_token", f(self.traffic_bytes_per_token)),
            ("peak_heap_bytes", u(self.peak_heap_bytes)),
            ("process_peak_rss_bytes", u(self.process_peak_rss_bytes)),
            ("disk_read_bytes", u(self.disk_read_bytes)),
            ("disk_written_bytes", u(self.disk_written_bytes)),
            ("page_hit_rate", f(self.page_hit_rate)),
            ("nll", f(self.nll)),
            ("max_logit_diff", f(self.max_logit_diff)),
            ("mean_logit_diff", f(self.mean_logit_diff)),
            ("temperature_c", f(self.temperature_c)),
        ]
    }

    pub fn json(&self) -> Json {
        let mut o: Vec<(String, Json)> = Vec::new();
        let mut put = |k: &str, v: Json| o.push((k.to_string(), v));
        put("mode", Json::str(&self.mode));
        put("workload", Json::str(&self.workload));
        put("form", Json::str(&self.form));
        put("length", Json::Int(self.length));
        put("seed", Json::Int(self.seed));
        if let Some(r) = &self.refused {
            put("refused", Json::str(r));
        }
        put("native_context", Json::Int(self.native_context.into()));
        put("logical_tokens", Json::Int(self.logical_tokens));
        put("attention_slots", Json::Int(self.attention_slots));
        put(
            "config",
            Json::Obj(
                self.config
                    .iter()
                    .map(|(k, v)| (k.clone(), Json::str(v)))
                    .collect(),
            ),
        );
        let mut missing = Vec::new();
        let energy = ("energy_j", self.energy_j.map(Json::Float));
        for (name, m) in self.measures().into_iter().chain([energy]) {
            match m {
                Ok(v) => put(name, v),
                Err(why) => {
                    put(name, Json::Null);
                    missing.push((name.to_string(), Json::str(why)));
                }
            }
        }
        put("latency_samples", Json::Int(self.latency_samples));
        put(
            "resident_bytes",
            Json::Obj(
                self.resident
                    .iter()
                    .map(|(k, v)| (k.to_string(), Json::Int(*v)))
                    .collect(),
            ),
        );
        put("resident_total_bytes", Json::Int(self.resident_total()));
        put(
            "session_scratch_bytes",
            Json::Int(self.session_scratch_bytes),
        );
        put("dropped_tokens", Json::Int(self.dropped_tokens));
        put("recall", recall_json(&self.recall));
        put(
            "answers",
            Json::Arr(
                self.answers
                    .iter()
                    .map(|(want, got, ok)| {
                        Json::obj([
                            ("expected", Json::str(want)),
                            ("got", Json::str(got)),
                            ("right", Json::Bool(*ok)),
                        ])
                    })
                    .collect(),
            ),
        );
        put("not_measured", Json::Obj(missing));
        Json::Obj(o)
    }
}

fn one(r: Recall) -> Json {
    Json::obj([
        ("right", Json::Int(r.right.into())),
        ("asked", Json::Int(r.asked.into())),
    ])
}

fn recall_json(d: &DepthRecall) -> Json {
    let mut o = Vec::new();
    o.push(("total".to_string(), one(d.total())));
    for (i, &r) in d.0.iter().enumerate() {
        if r.asked > 0 {
            o.push((DepthRecall::label(i), one(r)));
        }
    }
    Json::Obj(o)
}

/// Limits for "best under limits".
#[derive(Clone, Copy, Debug, Default)]
pub struct Limits {
    pub max_resident_bytes: Option<u64>,
    pub min_recall: Option<f64>,
    pub min_decode_tok_s: Option<f64>,
}

/// One mode at one length, over its workloads and seeds.
#[derive(Clone, Debug)]
pub struct ModeSummary {
    pub mode: String,
    pub length: u64,
    pub runs: u32,
    /// Mean over the runs that measured it.
    pub decode_tok_s: Option<f64>,
    pub prefill_tok_s: Option<f64>,
    /// Largest seen.
    pub resident_bytes: u64,
    pub storage_bytes: u64,
    pub recall: DepthRecall,
}

fn mean(values: impl Iterator<Item = f64>) -> Option<f64> {
    let (mut sum, mut n) = (0.0, 0u32);
    for v in values {
        sum += v;
        n += 1;
    }
    (n > 0).then(|| sum / f64::from(n))
}

/// By length, then in the order the modes first appear. Refused runs count for
/// nothing.
pub fn by_mode(records: &[Record]) -> Vec<ModeSummary> {
    let mut keys: Vec<(u64, &str)> = Vec::new();
    for r in records.iter().filter(|r| r.refused.is_none()) {
        if !keys.contains(&(r.length, r.mode.as_str())) {
            keys.push((r.length, &r.mode));
        }
    }
    keys.sort_by_key(|k| k.0);
    keys.iter()
        .map(|&(length, mode)| {
            let of = || {
                records
                    .iter()
                    .filter(move |r| r.refused.is_none() && r.length == length && r.mode == mode)
            };
            let mut recall = DepthRecall::default();
            for r in of() {
                recall.merge(&r.recall);
            }
            ModeSummary {
                mode: mode.to_string(),
                length,
                runs: of().count() as u32,
                decode_tok_s: mean(of().filter_map(|r| r.decode_tok_s.ok())),
                prefill_tok_s: mean(of().filter_map(|r| r.prefill_tok_s.ok())),
                resident_bytes: of().map(Record::resident_total).max().unwrap_or(0),
                storage_bytes: of().filter_map(|r| r.storage_bytes.ok()).max().unwrap_or(0),
                recall,
            }
        })
        .collect()
}

/// Every mode that ties for the best of `key`, larger being better.
fn best(rows: &[&ModeSummary], key: impl Fn(&ModeSummary) -> Option<f64>) -> Json {
    let top = rows
        .iter()
        .filter_map(|r| key(r))
        .fold(None, |a: Option<f64>, v| Some(a.map_or(v, |a| a.max(v))));
    Json::Arr(
        rows.iter()
            .filter(|r| top.is_some() && key(r) == top)
            .map(|r| Json::str(&r.mode))
            .collect(),
    )
}

/// Several winners by several measures, never one.
pub fn summary(records: &[Record], limits: &Limits) -> Json {
    let rows = by_mode(records);
    let mut lengths: Vec<u64> = rows.iter().map(|r| r.length).collect();
    lengths.dedup();
    Json::Arr(
        lengths
            .into_iter()
            .map(|length| {
                let at: Vec<&ModeSummary> = rows.iter().filter(|r| r.length == length).collect();
                let within: Vec<&ModeSummary> = at
                    .iter()
                    .copied()
                    .filter(|r| {
                        limits
                            .max_resident_bytes
                            .is_none_or(|m| r.resident_bytes <= m)
                            && limits
                                .min_recall
                                .is_none_or(|m| r.recall.total().rate().is_some_and(|v| v >= m))
                            && limits
                                .min_decode_tok_s
                                .is_none_or(|m| r.decode_tok_s.is_some_and(|v| v >= m))
                    })
                    .collect();
                // Recall first, speed to break ties.
                let top = within
                    .iter()
                    .filter_map(|r| r.recall.total().rate())
                    .fold(0.0f64, f64::max);
                let of_top: Vec<&ModeSummary> = within
                    .iter()
                    .copied()
                    .filter(|r| r.recall.total().rate() == Some(top))
                    .collect();
                Json::obj([
                    ("length", Json::Int(length)),
                    ("fastest_decode", best(&at, |r| r.decode_tok_s)),
                    (
                        "least_resident_memory",
                        best(&at, |r| Some(-(r.resident_bytes as f64))),
                    ),
                    ("highest_recall", best(&at, |r| r.recall.total().rate())),
                    (
                        "least_storage",
                        best(&at, |r| Some(-(r.storage_bytes as f64))),
                    ),
                    ("best_under_limits", best(&of_top, |r| r.decode_tok_s)),
                    (
                        "modes",
                        Json::Arr(at.iter().map(|r| mode_json(r)).collect()),
                    ),
                ])
            })
            .collect(),
    )
}

fn mode_json(r: &ModeSummary) -> Json {
    let f = |v: Option<f64>| v.map_or(Json::Null, Json::Float);
    Json::obj([
        ("mode", Json::str(&r.mode)),
        ("runs", Json::Int(r.runs.into())),
        ("decode_tok_s", f(r.decode_tok_s)),
        ("prefill_tok_s", f(r.prefill_tok_s)),
        ("resident_bytes", Json::Int(r.resident_bytes)),
        ("storage_bytes", Json::Int(r.storage_bytes)),
        ("recall", recall_json(&r.recall)),
    ])
}

/// The whole report. `run` says what was run where.
pub fn document(run: Vec<(&str, Json)>, records: &[Record], limits: &Limits) -> String {
    let mut o = alloc::vec![("note", Json::str(DISCLAIMER))];
    o.extend(run);
    o.push(("summary", summary(records, limits)));
    o.push((
        "records",
        Json::Arr(records.iter().map(Record::json).collect()),
    ));
    let mut text = Json::obj(o).text();
    text.push('\n');
    text
}

const CSV_HEAD: &str = "mode,workload,form,length,seed,refused,native_context,logical_tokens,\
attention_slots,prefill_tok_s,decode_tok_s,ttft_ms,p50_ms,p95_ms,p99_ms,resident_bytes,\
storage_bytes,traffic_bytes_per_token,peak_heap_bytes,page_hit_rate,dropped_tokens,right,asked,\
nll,max_logit_diff,mean_logit_diff";

fn cell(s: &str) -> String {
    if s.contains([',', '"', '\n']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// One line per record; a measure that was not taken is an empty cell.
pub fn csv(records: &[Record]) -> String {
    let mut out = String::from(CSV_HEAD);
    out.push('\n');
    for r in records {
        let f = |m: Measured<f64>| m.map_or(String::new(), |v| format!("{v}"));
        let u = |m: Measured<u64>| m.map_or(String::new(), |v| format!("{v}"));
        let total = r.recall.total();
        let cells = [
            cell(&r.mode),
            cell(&r.workload),
            cell(&r.form),
            r.length.to_string(),
            r.seed.to_string(),
            cell(r.refused.as_deref().unwrap_or("")),
            r.native_context.to_string(),
            r.logical_tokens.to_string(),
            r.attention_slots.to_string(),
            f(r.prefill_tok_s),
            f(r.decode_tok_s),
            f(r.ttft_ms),
            f(r.p50_ms),
            f(r.p95_ms),
            f(r.p99_ms),
            r.resident_total().to_string(),
            u(r.storage_bytes),
            f(r.traffic_bytes_per_token),
            u(r.peak_heap_bytes),
            f(r.page_hit_rate),
            r.dropped_tokens.to_string(),
            total.right.to_string(),
            total.asked.to_string(),
            f(r.nll),
            f(r.max_logit_diff),
            f(r.mean_logit_diff),
        ];
        out.push_str(&cells.join(","));
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(mode: &str, tok_s: f64, bytes: u64, ok: bool) -> Record {
        let mut r = Record::empty("not run");
        r.mode = mode.into();
        r.length = 512;
        r.decode_tok_s = Ok(tok_s);
        r.resident = alloc::vec![("window", bytes)];
        r.recall.add(100, ok);
        r
    }

    #[test]
    fn percentiles_by_nearest_rank() {
        let v = [1, 2, 3, 4];
        assert_eq!(percentile(&v, 50), Some(2));
        assert_eq!(percentile(&v, 99), Some(4));
        assert_eq!(percentile(&[], 50), None);
    }

    #[test]
    fn no_single_winner_and_no_false_zero() {
        let rs = [
            record("full", 10.0, 100, true),
            record("sliding", 20.0, 10, false),
        ];
        let s = summary(
            &rs,
            &Limits {
                max_resident_bytes: Some(50),
                ..Limits::default()
            },
        )
        .text();
        assert!(s.contains("\"fastest_decode\":[\"sliding\"]"), "{s}");
        assert!(s.contains("\"highest_recall\":[\"full\"]"), "{s}");
        assert!(s.contains("\"best_under_limits\":[\"sliding\"]"), "{s}");
        let j = rs[0].json().text();
        assert!(j.contains("\"temperature_c\":null"));
        assert!(j.contains("\"temperature_c\":\"not run\""));
    }

    #[test]
    fn csv_has_one_cell_per_column() {
        let mut r = record("full", 1.0, 1, true);
        r.refused = Some("a, \"b\"".into());
        let text = csv(&[r]);
        let mut lines = text.lines();
        let head = lines.next().unwrap().split(',').count();
        let line = lines.next().unwrap().replace("\"a, \"\"b\"\"\"", "x");
        assert_eq!(line.split(',').count(), head);
    }
}
