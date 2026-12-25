//! Grouping, compatibility refusals, per-platform metrics and parity.

use crate::hash::token_sha256;
use crate::provenance::ProvenanceField;
use crate::record::{Record, Sampler};
use std::collections::{BTreeMap, BTreeSet};

/// Strict comparisons refuse records that cannot be proven equivalent.
/// Historical mode is an explicit opt-in for cross-revision optimization
/// comparisons and is always labelled as such in every output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ComparisonMode {
    #[default]
    Strict,
    Historical,
}

impl ComparisonMode {
    pub fn is_historical(self) -> bool {
        matches!(self, Self::Historical)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct GroupKey {
    pub model_sha256: String,
    pub quantization: String,
    pub prompt_sha256: String,
    pub output_tokens: u64,
    pub workers: u64,
    pub context_len: u64,
}

impl GroupKey {
    pub fn of(r: &Record) -> Self {
        Self {
            model_sha256: r.model_sha256.clone(),
            quantization: r.quantization.clone(),
            prompt_sha256: r.prompt_sha256.clone(),
            output_tokens: r.config.output_tokens,
            workers: r.config.workers,
            context_len: r.config.context_len,
        }
    }
    pub fn short_label(&self, prompt_len: usize) -> String {
        format!(
            "{} p{} g{} w{} c{}",
            self.quantization, prompt_len, self.output_tokens, self.workers, self.context_len
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Refusal {
    pub files: Vec<String>,
    pub reason: String,
}

#[derive(Clone, Debug)]
pub struct Group {
    pub key: GroupKey,
    pub prompt_len: usize,
    pub all: Vec<usize>,
    pub android: Vec<usize>,
    pub baremetal: Vec<usize>,
    pub other: Vec<usize>,
    pub refusal: Option<String>,
    pub mode: ComparisonMode,
}

#[derive(Clone, Debug)]
pub struct Analysis {
    pub groups: Vec<Group>,
    pub refusals: Vec<Refusal>,
    pub notes: Vec<String>,
    pub mode: ComparisonMode,
}

fn sampler_key(s: &Sampler) -> String {
    format!(
        "temperature={},top_k={},top_p={},seed={}",
        s.temperature, s.top_k, s.top_p, s.seed
    )
}

fn sampler_same(a: &Sampler, b: &Sampler) -> bool {
    a.temperature.total_cmp(&b.temperature).is_eq()
        && a.top_k == b.top_k
        && a.top_p.total_cmp(&b.top_p).is_eq()
        && a.seed == b.seed
}

pub fn is_android(r: &Record) -> bool {
    r.boot_env == "android-hosted"
}
pub fn is_baremetal(r: &Record) -> bool {
    r.boot_env == "physical-bare-metal"
}
pub fn is_physical_evidence(r: &Record) -> bool {
    r.evidence == "physical-device"
}
pub fn is_hardware_claim(r: &Record) -> bool {
    is_physical_evidence(r)
        && matches!(
            r.boot_env.as_str(),
            "android-hosted" | "physical-bare-metal" | "uefi-exited-boot-services"
        )
}

/// Human-readable evidence/platform label; host and QEMU are never hardware.
pub fn evidence_label(r: &Record) -> String {
    match r.boot_env.as_str() {
        "qemu-virt" | "uefi-application" => format!(
            "emulated (boot_env={}, evidence={}) — NOT hardware",
            r.boot_env, r.evidence
        ),
        "macos-hosted" | "linux-hosted" => format!(
            "host-development (boot_env={}, evidence={}) — NOT hardware",
            r.boot_env, r.evidence
        ),
        "android-hosted" | "physical-bare-metal" | "uefi-exited-boot-services" => {
            if r.evidence == "physical-device" {
                format!("physical-device ({})", r.boot_env)
            } else {
                format!("{} (evidence={}) — NOT hardware", r.boot_env, r.evidence)
            }
        }
        other => format!(
            "unknown boot_env={other} (evidence={}) — NOT hardware",
            r.evidence
        ),
    }
}

fn present(value: &str) -> Option<&str> {
    (!value.trim().is_empty() && !value.eq_ignore_ascii_case("unknown")).then_some(value)
}

fn known_revision(r: &Record) -> Option<&str> {
    if r.schema_version == 1 {
        return present(&r.git_commit);
    }
    r.provenance.git_revision.value().and_then(|revision| {
        (revision == &r.git_commit)
            .then(|| present(revision))
            .flatten()
    })
}

fn known_campaign(r: &Record) -> Option<&str> {
    r.provenance.campaign_id.value().and_then(|id| present(id))
}

fn valid_hash(hash: &str) -> bool {
    hash.len() == 64 && hash.bytes().all(|byte| byte.is_ascii_hexdigit())
}

fn device_identity(r: &Record) -> Option<&str> {
    // These exact labels are emitted by the Android and kernel producers
    // for the same board. The campaign identifies the particular test unit.
    match (
        r.boot_env.as_str(),
        r.device.as_str(),
        r.hardware_variant.as_deref(),
    ) {
        ("android-hosted", "Xiaomi M2012K11AG", Some("alioth/qcom/kona"))
        | ("physical-bare-metal", "xiaomi-alioth", None) => Some("xiaomi-alioth"),
        _ => present(&r.device),
    }
}

fn provenance_differs<T: PartialEq>(a: &ProvenanceField<T>, b: &ProvenanceField<T>) -> bool {
    match (a.value(), b.value()) {
        (Some(x), Some(y)) => x != y,
        (None, None) => false,
        _ => true,
    }
}

fn expected_environment_class(r: &Record) -> Option<&'static str> {
    match (r.boot_env.as_str(), r.evidence.as_str()) {
        ("macos-hosted" | "linux-hosted", _) => Some("host_development"),
        ("android-hosted", "emulated") => Some("android_emulator"),
        ("android-hosted", "physical-device") => Some("android_physical_userspace"),
        ("qemu-virt", _) => Some("qemu_bare_metal"),
        ("physical-bare-metal" | "uefi-exited-boot-services", "physical-device") => {
            Some("physical_bare_metal")
        }
        _ => None,
    }
}

fn workload_differs(a: &Record, b: &Record) -> Vec<&'static str> {
    let mut reasons = Vec::new();
    if let (Some(wa), Some(wb)) = (&a.workload, &b.workload) {
        if wa.name.is_some() && wb.name.is_some() && wa.name != wb.name {
            reasons.push("workload name differs");
        }
        if wa.affinity.is_some() && wb.affinity.is_some() && wa.affinity != wb.affinity {
            reasons.push("workload affinity differs");
        }
        if wa.load_mode.is_some() && wb.load_mode.is_some() && wa.load_mode != wb.load_mode {
            reasons.push("cold/warm load mode differs");
        }
        if wa.thermal_precondition.is_some()
            && wb.thermal_precondition.is_some()
            && wa.thermal_precondition != wb.thermal_precondition
        {
            reasons.push("thermal precondition differs");
        }
        if wa.battery_precondition.is_some()
            && wb.battery_precondition.is_some()
            && wa.battery_precondition != wb.battery_precondition
        {
            reasons.push("battery precondition differs");
        }
    }
    reasons
}

fn different_work(a: &Record, b: &Record) -> Vec<&'static str> {
    let mut reasons: Vec<&'static str> = [
        (a.backend != b.backend, "backend differs"),
        (a.model_sha256 != b.model_sha256, "model_sha256 differs"),
        (a.model_arch != b.model_arch, "model architecture differs"),
        (a.quantization != b.quantization, "quantization differs"),
        (a.prompt_sha256 != b.prompt_sha256, "prompt_sha256 differs"),
        (
            a.config.prompt_tokens.len() != b.config.prompt_tokens.len(),
            "prompt token count differs",
        ),
        (
            a.config.prompt_tokens != b.config.prompt_tokens,
            "prompt token IDs differ",
        ),
        (
            a.config.output_tokens != b.config.output_tokens,
            "generation length differs",
        ),
        (
            a.config.context_len != b.config.context_len,
            "context length differs",
        ),
        (a.config.workers != b.config.workers, "worker count differs"),
        (
            a.config.warmup_runs != b.config.warmup_runs,
            "warmup_runs differs",
        ),
        (
            !sampler_same(&a.config.sampler, &b.config.sampler),
            "sampler differs",
        ),
        (
            a.config.stop_at_eos != b.config.stop_at_eos,
            "stop_at_eos differs",
        ),
        (
            a.config.ui_enabled != b.config.ui_enabled,
            "ui_enabled differs",
        ),
        (
            a.cpu_features != b.cpu_features,
            "runtime CPU features differ",
        ),
        (
            provenance_differs(
                &a.provenance.model_fingerprint,
                &b.provenance.model_fingerprint,
            ),
            "model fingerprint differs",
        ),
        (
            provenance_differs(
                &a.provenance.prompt_token_ids,
                &b.provenance.prompt_token_ids,
            ),
            "prompt token ids digest differs",
        ),
        (
            provenance_differs(&a.provenance.context_len, &b.provenance.context_len),
            "provenance context length differs",
        ),
        (
            provenance_differs(&a.provenance.workers, &b.provenance.workers),
            "provenance worker count differs",
        ),
        (
            provenance_differs(&a.provenance.backend, &b.provenance.backend),
            "provenance backend differs",
        ),
        (
            provenance_differs(&a.provenance.weight_layout, &b.provenance.weight_layout),
            "weight layout differs",
        ),
    ]
    .into_iter()
    .filter_map(|(different, reason)| different.then_some(reason))
    .collect();
    reasons.extend(workload_differs(a, b));
    reasons
}

fn record_identity(r: &Record, strict: bool) -> Vec<&'static str> {
    let p = &r.provenance;
    let mut reasons = Vec::new();
    if known_revision(r).is_none() {
        reasons.push("git revision unavailable or inconsistent");
    }
    if device_identity(r).is_none() {
        reasons.push("device unavailable");
    }
    if present(&r.backend).is_none() {
        reasons.push("backend unavailable");
    }
    if !valid_hash(&r.model_sha256)
        || ((strict || r.schema_version >= 2) && p.model_sha256.value() != Some(&r.model_sha256))
    {
        reasons.push("model_sha256 unavailable or inconsistent");
    }
    if !valid_hash(&r.prompt_sha256)
        || ((strict || r.schema_version >= 2) && p.prompt_sha256.value() != Some(&r.prompt_sha256))
    {
        reasons.push("prompt_sha256 unavailable or inconsistent");
    }
    if (strict || r.schema_version >= 2) && p.evidence_classification.value() != Some(&r.evidence) {
        reasons.push("evidence classification unavailable or inconsistent");
    }
    if let Some(environment) = p.environment_class.value() {
        if let Some(expected) = expected_environment_class(r) {
            if environment != expected {
                reasons.push("environment class inconsistent with boot_env/evidence");
            }
        }
    }
    if let Some(digest) = p.prompt_token_ids.value() {
        if digest != &r.prompt_sha256 {
            reasons.push("prompt token ids digest inconsistent with prompt_sha256");
        }
    }
    if let Some(context_len) = p.context_len.value() {
        if *context_len != r.config.context_len {
            reasons.push("provenance context length inconsistent with config");
        }
    }
    if let Some(workers) = p.workers.value() {
        if *workers != r.config.workers {
            reasons.push("provenance worker count inconsistent with config");
        }
    }
    if let Some(backend) = p.backend.value() {
        if present(backend) != present(&r.backend) {
            reasons.push("provenance backend inconsistent with record backend");
        }
    }
    if let Some(fingerprint) = p.model_fingerprint.value() {
        if !fingerprint.starts_with("bmllm-fp-v1:") && fingerprint != &r.model_sha256 {
            reasons.push("model fingerprint inconsistent with model_sha256");
        }
    }
    if strict {
        if known_campaign(r).is_none() {
            reasons.push("campaign ID unavailable");
        }
        if p.source_tree_hash
            .value()
            .and_then(|hash| present(hash))
            .is_none()
        {
            reasons.push("source tree hash unavailable");
        }
        match p.source_tree_dirty.value() {
            Some(false) => {}
            Some(true) => reasons.push("source tree is dirty"),
            None => reasons.push("source tree dirty state unavailable"),
        }
        if p.build_profile
            .value()
            .and_then(|profile| present(profile))
            .is_none()
        {
            reasons.push("build profile unavailable");
        }
        if p.rustc_version
            .value()
            .and_then(|version| present(version))
            .is_none()
        {
            reasons.push("rustc version unavailable");
        }
        if p.build_features.value().is_none() {
            reasons.push("build features unavailable");
        }
        if p.build_target
            .value()
            .and_then(|target| present(target))
            .is_none()
        {
            reasons.push("build target unavailable");
        }
        if artifact(r).is_none() {
            reasons.push("binary or boot-image hash unavailable");
        }
    }
    reasons
}

fn artifact(r: &Record) -> Option<&str> {
    r.provenance
        .boot_image_sha256
        .value()
        .or_else(|| r.provenance.binary_sha256.value())
        .map(String::as_str)
        .filter(|hash| valid_hash(hash))
}

fn incompatible_pair(a: &Record, b: &Record, mode: ComparisonMode) -> Vec<&'static str> {
    let mut reasons = different_work(a, b);
    if device_identity(a) != device_identity(b) {
        reasons.push("device differs");
    }
    if matches!((&a.hardware_variant, &b.hardware_variant), (Some(x), Some(y)) if x != y) {
        reasons.push("hardware_variant differs");
    }
    if matches!((known_campaign(a), known_campaign(b)), (Some(x), Some(y)) if x != y) {
        reasons.push("campaign differs");
    }
    let same_platform = a.boot_env == b.boot_env;
    let same_side = (is_android(a) && is_android(b)) || (is_baremetal(a) && is_baremetal(b));
    if (same_platform || same_side)
        && provenance_differs(
            &a.provenance.environment_class,
            &b.provenance.environment_class,
        )
    {
        reasons.push("environment class differs");
    }
    if (mode == ComparisonMode::Strict || same_platform) && known_revision(a) != known_revision(b) {
        reasons.push("git revision differs");
    }
    if mode == ComparisonMode::Strict {
        if a.provenance.source_tree_hash.value() != b.provenance.source_tree_hash.value() {
            reasons.push("source tree hash differs");
        }
        if a.provenance.build_profile.value() != b.provenance.build_profile.value() {
            reasons.push("build profile differs");
        }
        if a.provenance.rustc_version.value() != b.provenance.rustc_version.value() {
            reasons.push("rustc version differs");
        }
        if a.target_features != b.target_features {
            reasons.push("target features differ");
        }
    }
    // Android and bare metal ship different artifacts. Require identity
    // within each platform before pooling separate records.
    if same_platform {
        if artifact(a).is_none() || artifact(b).is_none() {
            reasons.push("artifact hash unavailable for pooling");
        } else if artifact(a) != artifact(b) {
            reasons.push("artifact hash differs");
        }
        if a.provenance.worker_affinity.value() != b.provenance.worker_affinity.value() {
            reasons.push("worker affinity differs");
        }
        if a.firmware != b.firmware {
            reasons.push("firmware differs");
        }
        if a.provenance.build_features.value() != b.provenance.build_features.value() {
            reasons.push("build features differ");
        }
        if a.provenance.build_target.value() != b.provenance.build_target.value() {
            reasons.push("build target differs");
        }
    }
    reasons
}

fn group_refusal(
    records: &[Record],
    android: &[usize],
    baremetal: &[usize],
    mode: ComparisonMode,
) -> Option<String> {
    let members: Vec<_> = android
        .iter()
        .chain(baremetal)
        .map(|&i| &records[i])
        .collect();
    if members.is_empty() {
        return None;
    }
    let strict = mode == ComparisonMode::Strict;
    let mut reasons = Vec::new();
    for r in &members {
        reasons.extend(record_identity(r, strict));
        if !is_hardware_claim(r) {
            reasons.push("not a hardware comparison: physical-device evidence required");
        }
    }
    if !strict
        && members.iter().any(|r| known_campaign(r).is_none())
        && (members.len() > 2 || members.iter().any(|r| r.schema_version >= 2))
    {
        reasons.push("campaign ID unavailable for a historical comparison");
    }
    for (i, a) in members.iter().enumerate() {
        for b in &members[i + 1..] {
            reasons.extend(incompatible_pair(a, b, mode));
        }
    }
    let mut seen = BTreeSet::new();
    reasons.retain(|reason| seen.insert(*reason));
    (!reasons.is_empty()).then(|| reasons.join("; "))
}

pub fn analyze(records: &[Record]) -> Analysis {
    analyze_with_mode(records, ComparisonMode::Strict)
}

pub fn analyze_historical(records: &[Record]) -> Analysis {
    analyze_with_mode(records, ComparisonMode::Historical)
}

pub fn analyze_with_mode(records: &[Record], mode: ComparisonMode) -> Analysis {
    let mut notes = Vec::new();
    if mode.is_historical() {
        notes.push(String::from(
            "HISTORICAL MODE: cross-revision optimization comparisons are allowed; results are not equivalent-build speedups",
        ));
    }
    let mut map: BTreeMap<GroupKey, Vec<usize>> = BTreeMap::new();
    for (i, r) in records.iter().enumerate() {
        if r.is_failed() {
            notes.push(format!(
                "skipping failed record {}: failure={}",
                r.source,
                r.failure.as_deref().unwrap_or("unknown")
            ));
            continue;
        }
        map.entry(GroupKey::of(r)).or_default().push(i);
    }
    let mut groups = Vec::new();
    let mut refusals = Vec::new();
    for (key, all) in map {
        let mut android = Vec::new();
        let mut baremetal = Vec::new();
        let mut other = Vec::new();
        for &i in &all {
            if is_android(&records[i]) {
                android.push(i);
            } else if is_baremetal(&records[i]) {
                baremetal.push(i);
            } else {
                other.push(i);
            }
        }
        let prompt_len = records[all[0]].config.prompt_tokens.len();
        let android_env: BTreeSet<&str> = android
            .iter()
            .filter_map(|&i| records[i].provenance.environment_class.value())
            .map(String::as_str)
            .collect();
        let bare_env: BTreeSet<&str> = baremetal
            .iter()
            .filter_map(|&i| records[i].provenance.environment_class.value())
            .map(String::as_str)
            .collect();
        if !android_env.is_empty() && !bare_env.is_empty() && android_env != bare_env {
            let note = format!(
                "cross-platform comparison pairs different environment classes: {} vs {} (not identical execution environments)",
                android_env.iter().copied().collect::<Vec<_>>().join("/"),
                bare_env.iter().copied().collect::<Vec<_>>().join("/")
            );
            if !notes.contains(&note) {
                notes.push(note);
            }
        }
        let refusal = group_refusal(records, &android, &baremetal, mode);
        if let Some(reason) = &refusal {
            refusals.push(Refusal {
                files: all.iter().map(|&i| records[i].source.clone()).collect(),
                reason: reason.clone(),
            });
        }
        groups.push(Group {
            key,
            prompt_len,
            all,
            android,
            baremetal,
            other,
            refusal,
            mode,
        });
    }

    // Explain nearby Android/bare-metal matrix cells that were separated
    // by the workload key. Unrelated cells need no pairwise diagnostics.
    for android in records.iter().filter(|r| is_android(r) && !r.is_failed()) {
        for bare in records.iter().filter(|r| is_baremetal(r) && !r.is_failed()) {
            let differences = [
                android.model_sha256 != bare.model_sha256,
                android.quantization != bare.quantization,
                android.prompt_sha256 != bare.prompt_sha256,
                android.config.output_tokens != bare.config.output_tokens,
                android.config.workers != bare.config.workers,
                android.config.context_len != bare.config.context_len,
            ];
            if differences.into_iter().filter(|&differs| differs).count() != 1 {
                continue;
            }
            refusals.push(Refusal {
                files: vec![android.source.clone(), bare.source.clone()],
                reason: different_work(android, bare).join("; "),
            });
        }
    }

    Analysis {
        groups,
        refusals,
        notes,
        mode,
    }
}

fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    Some(if n % 2 == 1 {
        values[n / 2]
    } else {
        0.5 * (values[n / 2 - 1] + values[n / 2])
    })
}

/// Nearest-rank quantile (rank = ceil(q * n), clamped to 1..n).
fn quantile(values: &mut [f64], q: f64) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    let rank = ((q * n as f64).ceil() as usize).clamp(1, n);
    Some(values[rank - 1])
}

fn p95(values: &mut [f64]) -> Option<f64> {
    quantile(values, 0.95)
}

fn iqr(values: &mut [f64]) -> Option<f64> {
    let q25 = quantile(values, 0.25)?;
    let q75 = quantile(values, 0.75)?;
    Some(q75 - q25)
}

/// Population standard deviation (divides by n).
fn stdev(values: &[f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let var = values
        .iter()
        .map(|v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / values.len() as f64;
    Some(var.sqrt())
}

/// Coefficient of variation (stdev / mean); None when mean <= 0.
fn cv(values: &[f64]) -> Option<f64> {
    let sd = stdev(values)?;
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    (mean > 0.0).then_some(sd / mean)
}

#[derive(Clone, Debug, Default)]
pub struct PlatformMetrics {
    pub files: Vec<String>,
    pub boot_envs: Vec<String>,
    pub evidence: Vec<String>,
    pub backends: Vec<String>,
    pub prefill_tok_s: Option<f64>,
    pub prefill_tok_s_iqr: Option<f64>,
    pub prefill_tok_s_stdev: Option<f64>,
    pub prefill_tok_s_cv: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub decode_tok_s_iqr: Option<f64>,
    pub decode_tok_s_stdev: Option<f64>,
    pub decode_tok_s_cv: Option<f64>,
    /// Pooled sustained decode throughput: all decode steps / all decode time.
    pub sustained_decode_tok_s: Option<f64>,
    /// Pooled generated throughput: tokens / (TTFT + measured decode time).
    pub sustained_end_to_end_tok_s: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub ttft_ms_p90: Option<f64>,
    pub ttft_ms_p95: Option<f64>,
    pub ttft_ms_p99: Option<f64>,
    pub ttft_ms_iqr: Option<f64>,
    pub ttft_ms_stdev: Option<f64>,
    pub ttft_ms_cv: Option<f64>,
    pub decode_ms: Option<f64>,
    pub decode_ms_p90: Option<f64>,
    pub decode_ms_p95: Option<f64>,
    pub decode_ms_p99: Option<f64>,
    pub decode_ms_iqr: Option<f64>,
    pub decode_ms_stdev: Option<f64>,
    pub decode_ms_cv: Option<f64>,
    pub weight_bytes: Option<f64>,
    pub kv_cache_bytes: Option<f64>,
    pub scratch_bytes: Option<f64>,
    pub engine_memory_bytes: Option<f64>,
    pub peak_engine_alloc_bytes: Option<f64>,
}

pub fn platform_metrics(records: &[Record], indices: &[usize]) -> PlatformMetrics {
    let mut out = PlatformMetrics::default();
    if indices.is_empty() {
        return out;
    }
    let mut prefill_tps = Vec::new();
    let mut decode_tps = Vec::new();
    let mut ttft_ms = Vec::new();
    let mut lat_ms = Vec::new();
    let mut total_decode_steps = 0u128;
    let mut total_decode_ns = 0u128;
    let mut total_generated = 0u128;
    let mut total_e2e_ns = 0u128;
    let mut weight = Vec::new();
    let mut kv = Vec::new();
    let mut scratch = Vec::new();
    let mut engine_mem = Vec::new();
    let mut peak = Vec::new();
    let mut boot_envs = BTreeSet::new();
    let mut evidences = BTreeSet::new();
    let mut backends = BTreeSet::new();
    for &i in indices {
        let r = &records[i];
        out.files.push(r.source.clone());
        boot_envs.insert(r.boot_env.clone());
        evidences.insert(r.evidence.clone());
        backends.insert(r.backend.clone());
        weight.push(r.weight_bytes as f64);
        kv.push(r.kv_cache_bytes as f64);
        scratch.push(r.scratch_bytes as f64);
        if let Some(v) = r
            .weight_bytes
            .checked_add(r.kv_cache_bytes)
            .and_then(|x| x.checked_add(r.scratch_bytes))
        {
            engine_mem.push(v as f64);
        }
        if let Some(v) = r.peak_engine_alloc_bytes {
            peak.push(v as f64);
        }
        let prompt_len = r.config.prompt_tokens.len() as f64;
        for run in &r.runs {
            if run.cancelled {
                continue;
            }
            let steps = run.token_latencies_ns.len();
            let generated = run.generated.len();
            let total: u128 = run
                .token_latencies_ns
                .iter()
                .map(|&ns| u128::from(ns))
                .sum();
            let all_steps_timed = run.token_latencies_ns.iter().all(|&ns| ns > 0);
            if run.prefill_ns > 0 && prompt_len > 0.0 {
                prefill_tps.push(prompt_len * 1e9 / run.prefill_ns as f64);
            }
            if generated > 0 && run.ttft_ns > 0 {
                ttft_ms.push(run.ttft_ns as f64 / 1e6);
                if all_steps_timed && (generated - 1..=generated).contains(&steps) {
                    total_generated += generated as u128;
                    total_e2e_ns += u128::from(run.ttft_ns) + total;
                }
            }
            if steps > 0 && all_steps_timed {
                decode_tps.push(steps as f64 * 1e9 / total as f64);
                total_decode_steps += steps as u128;
                total_decode_ns += total;
            }
            for &ns in run.token_latencies_ns.iter().filter(|&&ns| ns > 0) {
                lat_ms.push(ns as f64 / 1e6);
            }
        }
    }
    out.boot_envs = boot_envs.into_iter().collect();
    out.evidence = evidences.into_iter().collect();
    out.backends = backends.into_iter().collect();
    out.prefill_tok_s = median(&mut prefill_tps.clone());
    out.prefill_tok_s_iqr = iqr(&mut prefill_tps.clone());
    out.prefill_tok_s_stdev = stdev(&prefill_tps);
    out.prefill_tok_s_cv = cv(&prefill_tps);
    out.decode_tok_s = median(&mut decode_tps.clone());
    out.decode_tok_s_iqr = iqr(&mut decode_tps.clone());
    out.decode_tok_s_stdev = stdev(&decode_tps);
    out.decode_tok_s_cv = cv(&decode_tps);
    out.sustained_decode_tok_s =
        (total_decode_ns > 0).then_some(total_decode_steps as f64 * 1e9 / total_decode_ns as f64);
    out.sustained_end_to_end_tok_s =
        (total_e2e_ns > 0).then_some(total_generated as f64 * 1e9 / total_e2e_ns as f64);
    out.ttft_ms = median(&mut ttft_ms.clone());
    out.ttft_ms_p90 = quantile(&mut ttft_ms.clone(), 0.90);
    out.ttft_ms_p95 = p95(&mut ttft_ms.clone());
    out.ttft_ms_p99 = quantile(&mut ttft_ms.clone(), 0.99);
    out.ttft_ms_iqr = iqr(&mut ttft_ms.clone());
    out.ttft_ms_stdev = stdev(&ttft_ms);
    out.ttft_ms_cv = cv(&ttft_ms);
    out.decode_ms = median(&mut lat_ms.clone());
    out.decode_ms_p90 = quantile(&mut lat_ms.clone(), 0.90);
    out.decode_ms_p95 = p95(&mut lat_ms.clone());
    out.decode_ms_p99 = quantile(&mut lat_ms.clone(), 0.99);
    out.decode_ms_iqr = iqr(&mut lat_ms.clone());
    out.decode_ms_stdev = stdev(&lat_ms);
    out.decode_ms_cv = cv(&lat_ms);
    out.weight_bytes = median(&mut weight);
    out.kv_cache_bytes = median(&mut kv);
    out.scratch_bytes = median(&mut scratch);
    out.engine_memory_bytes = median(&mut engine_mem);
    out.peak_engine_alloc_bytes = median(&mut peak);
    out
}

#[derive(Clone, Debug)]
pub struct Parity {
    pub status: String,
    pub first_divergence: Option<usize>,
    pub android_tokens: Option<usize>,
    pub baremetal_tokens: Option<usize>,
    pub android_file: Option<String>,
    pub baremetal_file: Option<String>,
    pub android_token: Option<u32>,
    pub baremetal_token: Option<u32>,
    /// SHA-256 of the first measured run's generated token ids (LE u32).
    pub android_token_sha256: Option<String>,
    pub baremetal_token_sha256: Option<String>,
}

/// Distinct SHA-256 digests of generated token sequences across every measured
/// run of the given records (sorted, empty if no runs exist).
pub fn token_hash_set(records: &[Record], indices: &[usize]) -> Vec<String> {
    let mut set = BTreeSet::new();
    for &i in indices {
        for run in &records[i].runs {
            set.insert(token_sha256(&run.generated));
        }
    }
    set.into_iter().collect()
}

/// A comparison requires one stable generated sequence across both sides.
pub fn divergent_token_hashes(
    records: &[Record],
    baseline: &[usize],
    candidate: &[usize],
) -> Option<(Vec<String>, Vec<String>)> {
    let left = token_hash_set(records, baseline);
    let right = token_hash_set(records, candidate);
    (!left.is_empty() && !right.is_empty() && (left.len() > 1 || left != right))
        .then_some((left, right))
}

fn complete_runs(r: &Record) -> bool {
    !r.runs.is_empty()
        && r.runs.len() as u64 == r.config.measured_runs
        && r.runs.iter().all(|run| {
            let generated = run.generated.len() as u64;
            !run.cancelled
                && generated <= r.config.output_tokens
                && (r.config.stop_at_eos || generated == r.config.output_tokens)
        })
}

impl Parity {
    pub fn naive() -> Self {
        Self {
            status: "N/A".to_string(),
            first_divergence: None,
            android_tokens: None,
            baremetal_tokens: None,
            android_file: None,
            baremetal_file: None,
            android_token: None,
            baremetal_token: None,
            android_token_sha256: None,
            baremetal_token_sha256: None,
        }
    }
}

pub fn parity(records: &[Record], android: &[usize], baremetal: &[usize]) -> Parity {
    let a = android
        .iter()
        .find_map(|&i| records[i].runs.first().map(|run| (i, run)));
    let b = baremetal
        .iter()
        .find_map(|&i| records[i].runs.first().map(|run| (i, run)));
    let (Some((ai, ar)), Some((bi, br))) = (a, b) else {
        return Parity::naive();
    };
    let av = &ar.generated;
    let bv = &br.generated;
    let mut p = Parity {
        status: "match".to_string(),
        first_divergence: None,
        android_tokens: Some(av.len()),
        baremetal_tokens: Some(bv.len()),
        android_file: Some(records[ai].source.clone()),
        baremetal_file: Some(records[bi].source.clone()),
        android_token: None,
        baremetal_token: None,
        android_token_sha256: Some(token_sha256(av)),
        baremetal_token_sha256: Some(token_sha256(bv)),
    };
    let n = av.len().min(bv.len());
    for k in 0..n {
        if av[k] != bv[k] {
            p.status = "diverge".to_string();
            p.first_divergence = Some(k);
            p.android_token = Some(av[k]);
            p.baremetal_token = Some(bv[k]);
            return p;
        }
    }
    if av.len() != bv.len() {
        p.status = "diverge".to_string();
        p.first_divergence = Some(n);
        p.android_token = av.get(n).copied();
        p.baremetal_token = bv.get(n).copied();
    }
    p
}

/// One record participating in cross-platform functional parity.
#[derive(Clone, Debug)]
pub struct CrossParityRecord {
    pub source: String,
    pub device: String,
    pub boot_env: String,
    pub evidence: String,
    pub backend: String,
    pub workers: u64,
    pub context_len: u64,
    pub token_count: Option<usize>,
    pub status: String,
    pub first_divergence: Option<usize>,
    pub token: Option<u32>,
    pub baseline_token: Option<u32>,
}

/// Functional token parity across records sharing model/prompt/gen/sampler,
/// independent of evidence level, device or backend. This is never a
/// performance/hardware claim.
#[derive(Clone, Debug)]
pub struct CrossParityGroup {
    pub model_sha256: String,
    pub quantization: String,
    pub prompt_sha256: String,
    pub prompt_len: usize,
    pub output_tokens: u64,
    pub sampler: Sampler,
    pub stop_at_eos: bool,
    pub records: Vec<CrossParityRecord>,
    pub baseline: Option<String>,
    pub status: String,
    pub first_divergence: Option<usize>,
    pub baseline_token: Option<u32>,
    pub other_token: Option<u32>,
    pub other_source: Option<String>,
}

fn compare_sequence(baseline: &[u32], other: &[u32]) -> (Option<usize>, Option<u32>, Option<u32>) {
    let n = baseline.len().min(other.len());
    for k in 0..n {
        if baseline[k] != other[k] {
            return (Some(k), Some(other[k]), Some(baseline[k]));
        }
    }
    if baseline.len() != other.len() {
        return (Some(n), other.get(n).copied(), baseline.get(n).copied());
    }
    (None, None, None)
}

/// Groups all non-failed records by functional work identity and compares
/// their first measured run's generated token ids. Evidence levels and
/// backends are reported per record; parity across them is functional only.
type CrossParityKey = (String, String, String, u64, String, bool);

pub fn cross_platform_parity(records: &[Record]) -> Vec<CrossParityGroup> {
    let mut map: BTreeMap<CrossParityKey, Vec<usize>> = BTreeMap::new();
    for (i, r) in records.iter().enumerate() {
        if r.is_failed() {
            continue;
        }
        let key = (
            r.model_sha256.clone(),
            r.quantization.clone(),
            r.prompt_sha256.clone(),
            r.config.output_tokens,
            sampler_key(&r.config.sampler),
            r.config.stop_at_eos,
        );
        map.entry(key).or_default().push(i);
    }
    let mut groups = Vec::new();
    for (_, indices) in map {
        let first = &records[indices[0]];
        let baseline_index = indices
            .iter()
            .find(|&&i| !records[i].runs.is_empty())
            .copied();
        let baseline_seq: Option<Vec<u32>> = baseline_index
            .and_then(|bi| records[bi].runs.first())
            .map(|run| run.generated.clone());
        let mut entries = Vec::with_capacity(indices.len());
        let mut any_diverge = false;
        let mut earliest: Option<(usize, Option<u32>, Option<u32>, String)> = None;
        for &i in &indices {
            let r = &records[i];
            let seq = r.runs.first().map(|run| &run.generated);
            let mut entry = CrossParityRecord {
                source: r.source.clone(),
                device: r.device.clone(),
                boot_env: r.boot_env.clone(),
                evidence: r.evidence.clone(),
                backend: r.backend.clone(),
                workers: r.config.workers,
                context_len: r.config.context_len,
                token_count: seq.map(|s| s.len()),
                status: String::from("N/A (no runs)"),
                first_divergence: None,
                token: None,
                baseline_token: None,
            };
            match (seq, &baseline_seq) {
                (Some(_s), Some(_b)) if Some(i) == baseline_index => {
                    entry.status = String::from("baseline");
                }
                (Some(s), Some(b)) => {
                    let (div, tok, btok) = compare_sequence(b, s);
                    entry.first_divergence = div;
                    entry.token = tok;
                    entry.baseline_token = btok;
                    if let Some(d) = div {
                        entry.status = String::from("diverge");
                        any_diverge = true;
                        let replace = match &earliest {
                            None => true,
                            Some((ed, ..)) => d < *ed,
                        };
                        if replace {
                            earliest = Some((d, tok, btok, r.source.clone()));
                        }
                    } else {
                        entry.status = String::from("match");
                    }
                }
                (Some(_), None) => {
                    entry.status = String::from("N/A (no baseline run)");
                }
                (None, _) => {}
            }
            entries.push(entry);
        }
        let compared = entries
            .iter()
            .filter(|e| matches!(e.status.as_str(), "match" | "baseline"))
            .count();
        let status = if baseline_index.is_none() || compared < 2 && !any_diverge {
            String::from("N/A")
        } else if any_diverge {
            String::from("diverge")
        } else {
            String::from("match")
        };
        let (first_divergence, other_token, baseline_token, other_source) = match earliest {
            Some((d, ot, bt, src)) => (Some(d), ot, bt, Some(src)),
            None => (None, None, None, None),
        };
        groups.push(CrossParityGroup {
            model_sha256: first.model_sha256.clone(),
            quantization: first.quantization.clone(),
            prompt_sha256: first.prompt_sha256.clone(),
            prompt_len: first.config.prompt_tokens.len(),
            output_tokens: first.config.output_tokens,
            sampler: first.config.sampler.clone(),
            stop_at_eos: first.config.stop_at_eos,
            records: entries,
            baseline: baseline_index.map(|i| records[i].source.clone()),
            status,
            first_divergence,
            baseline_token,
            other_token,
            other_source,
        });
    }
    groups
}

#[derive(Clone, Debug)]
pub struct Comparison {
    pub status: String,
    pub speedup_decode: Option<f64>,
    pub speedup_prefill: Option<f64>,
    pub latency_reduction_ttft: Option<f64>,
    pub latency_reduction_decode: Option<f64>,
    pub parity: Parity,
}

pub fn compare(
    g: &Group,
    records: &[Record],
    android: &PlatformMetrics,
    baremetal: &PlatformMetrics,
) -> Comparison {
    let par = parity(records, &g.android, &g.baremetal);
    if divergent_token_hashes(records, &g.android, &g.baremetal).is_some() {
        let mut status =
            String::from("refused: generated-token divergence (NOT EQUIVALENT INFERENCE)");
        if let Some(reason) = &g.refusal {
            status.push_str("; ");
            status.push_str(reason);
        }
        return Comparison::without_delta(
            status,
            Parity {
                status: "diverge".into(),
                ..par
            },
        );
    }
    if let Some(reason) = &g.refusal {
        return Comparison::without_delta(format!("refused: {reason}"), Parity::naive());
    }
    if g.android.is_empty() || g.baremetal.is_empty() {
        let missing = if g.android.is_empty() {
            "N/A (missing android-hosted record)"
        } else {
            "N/A (missing physical-bare-metal record)"
        };
        return Comparison::without_delta(missing.to_string(), par);
    }
    if g.android
        .iter()
        .chain(&g.baremetal)
        .any(|&i| !complete_runs(&records[i]))
    {
        return Comparison::without_delta("refused: incomplete measured runs".into(), par);
    }
    let ratio = |num: Option<f64>, den: Option<f64>| match (num, den) {
        (Some(n), Some(d)) if d > 0.0 => Some(n / d),
        _ => None,
    };
    let reduction =
        |android_v: Option<f64>, baremetal_v: Option<f64>| match (android_v, baremetal_v) {
            (Some(a), Some(b)) if a > 0.0 => Some((a - b) / a),
            _ => None,
        };
    Comparison {
        status: if g.mode.is_historical() {
            String::from(
                "ok (HISTORICAL: cross-revision optimization comparison, not equivalent-build)",
            )
        } else {
            String::from("ok")
        },
        speedup_decode: ratio(baremetal.decode_tok_s, android.decode_tok_s),
        speedup_prefill: ratio(baremetal.prefill_tok_s, android.prefill_tok_s),
        latency_reduction_ttft: reduction(android.ttft_ms, baremetal.ttft_ms),
        latency_reduction_decode: reduction(android.decode_ms, baremetal.decode_ms),
        parity: par,
    }
}

impl Comparison {
    fn without_delta(status: String, parity: Parity) -> Self {
        Self {
            status,
            speedup_decode: None,
            speedup_prefill: None,
            latency_reduction_ttft: None,
            latency_reduction_decode: None,
            parity,
        }
    }
}
