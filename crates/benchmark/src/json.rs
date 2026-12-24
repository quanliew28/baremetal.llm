//! Dependency-free JSON serialization of [`crate::BenchRecord`] (schema v2).
//! The authoritative field list is `docs/benchmark-schema.md`.
//! OWNER: Agent F.
//!
//! Output is deterministic: a single JSON object on one line, fields in the
//! fixed schema order, no insignificant whitespace, strings escaped per
//! RFC 8259, `None` and non-finite floats as `null`.

use crate::provenance::{
    CoreProvenance, FrequencyObservations, Provenance, ProvenanceField, ThermalObservations,
    WorkerAffinity,
};
use crate::{
    BenchConfig, BenchRecord, EnergyMethod, EnvironmentClass, EvidenceLevel, RunMeasurement,
    Workload,
};
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write;
use platform_api::BootEnvironment;

fn push_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_opt_str(out: &mut String, v: Option<&str>) {
    match v {
        Some(s) => push_str(out, s),
        None => out.push_str("null"),
    }
}

fn push_opt_u64(out: &mut String, v: Option<u64>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

fn push_opt_u32(out: &mut String, v: Option<u32>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

fn push_opt_i32(out: &mut String, v: Option<i32>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

fn push_opt_f64(out: &mut String, v: Option<f64>) {
    match v {
        Some(x) if x.is_finite() => {
            // Normalize -0.0 to 0 and use the shortest round-trip decimal.
            if x == 0.0 {
                out.push('0');
            } else {
                let _ = write!(out, "{x}");
            }
        }
        _ => out.push_str("null"),
    }
}

fn push_bool(out: &mut String, v: bool) {
    if v {
        out.push_str("true");
    } else {
        out.push_str("false");
    }
}

fn push_u64_vec(out: &mut String, v: &[u64]) {
    out.push('[');
    for (i, n) in v.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{n}");
    }
    out.push(']');
}

fn push_u32_vec(out: &mut String, v: &[u32]) {
    out.push('[');
    for (i, n) in v.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{n}");
    }
    out.push(']');
}

fn boot_env_str(v: BootEnvironment) -> &'static str {
    match v {
        BootEnvironment::MacosHosted => "macos-hosted",
        BootEnvironment::LinuxHosted => "linux-hosted",
        BootEnvironment::AndroidHosted => "android-hosted",
        BootEnvironment::QemuVirt => "qemu-virt",
        BootEnvironment::UefiApplication => "uefi-application",
        BootEnvironment::UefiExitedBootServices => "uefi-exited-boot-services",
        BootEnvironment::PhysicalBareMetal => "physical-bare-metal",
    }
}

fn energy_method_str(v: EnergyMethod) -> &'static str {
    match v {
        EnergyMethod::NotMeasured => "not-measured",
        EnergyMethod::AndroidBatteryTelemetry => "android-battery-telemetry",
        EnergyMethod::ExternalMeter => "external-meter",
    }
}

fn evidence_str(v: EvidenceLevel) -> &'static str {
    v.as_str()
}

fn push_sampler(out: &mut String, cfg: &BenchConfig) {
    out.push_str("\"sampler\":{\"temperature\":");
    let temp = cfg.sampler.temperature;
    if temp.is_finite() {
        if temp == 0.0 {
            out.push('0');
        } else {
            let _ = write!(out, "{temp}");
        }
    } else {
        out.push_str("null");
    }
    let _ = write!(out, ",\"top_k\":{},\"top_p\":", cfg.sampler.top_k);
    let top_p = cfg.sampler.top_p;
    if top_p.is_finite() {
        if top_p == 0.0 {
            out.push('0');
        } else {
            let _ = write!(out, "{top_p}");
        }
    } else {
        out.push_str("null");
    }
    let _ = write!(out, ",\"seed\":{}}}", cfg.sampler.seed);
}

fn push_config(out: &mut String, cfg: &BenchConfig) {
    out.push_str("\"config\":{\"prompt_tokens\":");
    push_u32_vec(out, &cfg.prompt_tokens);
    let _ = write!(
        out,
        ",\"output_tokens\":{},\"context_len\":{},\"workers\":{},\"warmup_runs\":{},\"measured_runs\":{},",
        cfg.output_tokens, cfg.context_len, cfg.workers, cfg.warmup_runs, cfg.measured_runs
    );
    push_sampler(out, cfg);
    out.push_str(",\"stop_at_eos\":");
    push_bool(out, cfg.stop_at_eos);
    out.push_str(",\"ui_enabled\":");
    push_bool(out, cfg.ui_enabled);
    out.push('}');
}

fn push_run(out: &mut String, r: &RunMeasurement) {
    out.push_str("{\"prefill_ns\":");
    let _ = write!(out, "{}", r.prefill_ns);
    out.push_str(",\"ttft_ns\":");
    let _ = write!(out, "{}", r.ttft_ns);
    out.push_str(",\"token_latencies_ns\":");
    push_u64_vec(out, &r.token_latencies_ns);
    out.push_str(",\"generated\":");
    push_u32_vec(out, &r.generated);
    out.push_str(",\"temperature_start_mc\":");
    push_opt_i32(out, r.temperature_start_mc);
    out.push_str(",\"temperature_end_mc\":");
    push_opt_i32(out, r.temperature_end_mc);
    out.push_str(",\"temperature_min_mc\":");
    push_opt_i32(out, r.temperature_min_mc);
    out.push_str(",\"temperature_max_mc\":");
    push_opt_i32(out, r.temperature_max_mc);
    let _ = write!(out, ",\"temperature_samples\":{}", r.temperature_samples);
    out.push_str(",\"cpu_khz_start\":");
    push_opt_u32(out, r.cpu_khz_start);
    out.push_str(",\"cpu_khz_end\":");
    push_opt_u32(out, r.cpu_khz_end);
    out.push_str(",\"cpu_khz_min\":");
    push_opt_u32(out, r.cpu_khz_min);
    out.push_str(",\"cpu_khz_max\":");
    push_opt_u32(out, r.cpu_khz_max);
    let _ = write!(out, ",\"cpu_khz_samples\":{}", r.cpu_khz_samples);
    out.push_str(",\"cancelled\":");
    push_bool(out, r.cancelled);
    out.push('}');
}

fn push_opt_u64_json(out: &mut String, v: Option<u64>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

fn push_opt_u32_json(out: &mut String, v: Option<u32>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

fn push_opt_i32_json(out: &mut String, v: Option<i32>) {
    match v {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

fn push_field_str(out: &mut String, f: &ProvenanceField<String>) {
    match f {
        ProvenanceField::Measured(v) => {
            out.push_str("{\"status\":\"measured\",\"value\":");
            push_str(out, v);
            out.push('}');
        }
        ProvenanceField::Unavailable(r) => {
            out.push_str("{\"status\":\"unavailable\",\"reason\":");
            push_str(out, r);
            out.push('}');
        }
    }
}

fn push_field_u64(out: &mut String, f: &ProvenanceField<u64>) {
    match f {
        ProvenanceField::Measured(v) => {
            out.push_str("{\"status\":\"measured\",\"value\":");
            let _ = write!(out, "{v}");
            out.push('}');
        }
        ProvenanceField::Unavailable(r) => {
            out.push_str("{\"status\":\"unavailable\",\"reason\":");
            push_str(out, r);
            out.push('}');
        }
    }
}

fn push_field_environment_class(out: &mut String, f: &ProvenanceField<EnvironmentClass>) {
    match f {
        ProvenanceField::Measured(v) => {
            out.push_str("{\"status\":\"measured\",\"value\":");
            push_str(out, v.as_str());
            out.push('}');
        }
        ProvenanceField::Unavailable(r) => {
            out.push_str("{\"status\":\"unavailable\",\"reason\":");
            push_str(out, r);
            out.push('}');
        }
    }
}

fn push_field_bool(out: &mut String, f: &ProvenanceField<bool>) {
    match f {
        ProvenanceField::Measured(v) => {
            out.push_str("{\"status\":\"measured\",\"value\":");
            push_bool(out, *v);
            out.push('}');
        }
        ProvenanceField::Unavailable(r) => {
            out.push_str("{\"status\":\"unavailable\",\"reason\":");
            push_str(out, r);
            out.push('}');
        }
    }
}

fn push_field_str_list(out: &mut String, f: &ProvenanceField<Vec<String>>) {
    match f {
        ProvenanceField::Measured(items) => {
            out.push_str("{\"status\":\"measured\",\"value\":[");
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_str(out, item);
            }
            out.push_str("]}");
        }
        ProvenanceField::Unavailable(r) => {
            out.push_str("{\"status\":\"unavailable\",\"reason\":");
            push_str(out, r);
            out.push('}');
        }
    }
}

fn push_core(out: &mut String, c: &CoreProvenance) {
    let _ = write!(out, "{{\"cpu\":{},\"mpidr\":", c.cpu);
    push_opt_u64_json(out, c.mpidr);
    out.push_str(",\"cluster\":");
    match c.cluster {
        Some(v) => {
            let _ = write!(out, "{v}");
        }
        None => out.push_str("null"),
    }
    out.push_str(",\"part\":");
    push_opt_str(out, c.part.as_deref());
    out.push_str(",\"max_khz\":");
    push_opt_u32_json(out, c.max_khz);
    out.push('}');
}

fn push_field_cores(out: &mut String, f: &ProvenanceField<Vec<CoreProvenance>>) {
    match f {
        ProvenanceField::Measured(cores) => {
            out.push_str("{\"status\":\"measured\",\"value\":[");
            for (i, c) in cores.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_core(out, c);
            }
            out.push_str("]}");
        }
        ProvenanceField::Unavailable(r) => {
            out.push_str("{\"status\":\"unavailable\",\"reason\":");
            push_str(out, r);
            out.push('}');
        }
    }
}

fn push_field_affinity(out: &mut String, f: &ProvenanceField<WorkerAffinity>) {
    match f {
        ProvenanceField::Measured(a) => {
            out.push_str("{\"status\":\"measured\",\"value\":{\"main_core\":");
            match a.main_core {
                Some(v) => {
                    let _ = write!(out, "{v}");
                }
                None => out.push_str("null"),
            }
            out.push_str(",\"pool_mask\":");
            match a.pool_mask {
                Some(v) => {
                    let _ = write!(out, "\"{:#x}\"", v);
                }
                None => out.push_str("null"),
            }
            let _ = write!(out, ",\"workers\":{}}}}}", a.workers);
        }
        ProvenanceField::Unavailable(r) => {
            out.push_str("{\"status\":\"unavailable\",\"reason\":");
            push_str(out, r);
            out.push('}');
        }
    }
}

fn push_field_freq(out: &mut String, f: &ProvenanceField<FrequencyObservations>) {
    match f {
        ProvenanceField::Measured(o) => {
            out.push_str("{\"status\":\"measured\",\"value\":{\"start_khz\":[");
            for (i, v) in o.start_khz.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_opt_u32_json(out, *v);
            }
            out.push_str("],\"end_khz\":[");
            for (i, v) in o.end_khz.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_opt_u32_json(out, *v);
            }
            out.push_str("],\"min_khz\":");
            push_opt_u32_json(out, o.min_khz);
            out.push_str(",\"max_khz\":");
            push_opt_u32_json(out, o.max_khz);
            out.push_str("}}");
        }
        ProvenanceField::Unavailable(r) => {
            out.push_str("{\"status\":\"unavailable\",\"reason\":");
            push_str(out, r);
            out.push('}');
        }
    }
}

fn push_field_thermal(out: &mut String, f: &ProvenanceField<ThermalObservations>) {
    match f {
        ProvenanceField::Measured(o) => {
            out.push_str("{\"status\":\"measured\",\"value\":{\"start_mc\":[");
            for (i, v) in o.start_mc.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_opt_i32_json(out, *v);
            }
            out.push_str("],\"end_mc\":[");
            for (i, v) in o.end_mc.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_opt_i32_json(out, *v);
            }
            out.push_str("],\"min_mc\":");
            push_opt_i32_json(out, o.min_mc);
            out.push_str(",\"max_mc\":");
            push_opt_i32_json(out, o.max_mc);
            out.push_str("}}");
        }
        ProvenanceField::Unavailable(r) => {
            out.push_str("{\"status\":\"unavailable\",\"reason\":");
            push_str(out, r);
            out.push('}');
        }
    }
}

fn push_provenance(out: &mut String, p: &Provenance) {
    out.push_str("{\"git_revision\":");
    push_field_str(out, &p.git_revision);
    out.push_str(",\"source_tree_hash\":");
    push_field_str(out, &p.source_tree_hash);
    out.push_str(",\"source_tree_dirty\":");
    push_field_bool(out, &p.source_tree_dirty);
    out.push_str(",\"build_profile\":");
    push_field_str(out, &p.build_profile);
    out.push_str(",\"build_features\":");
    push_field_str_list(out, &p.build_features);
    out.push_str(",\"build_target\":");
    push_field_str(out, &p.build_target);
    out.push_str(",\"rustc_version\":");
    push_field_str(out, &p.rustc_version);
    out.push_str(",\"model_sha256\":");
    push_field_str(out, &p.model_sha256);
    out.push_str(",\"prompt_sha256\":");
    push_field_str(out, &p.prompt_sha256);
    out.push_str(",\"binary_sha256\":");
    push_field_str(out, &p.binary_sha256);
    out.push_str(",\"boot_image_sha256\":");
    push_field_str(out, &p.boot_image_sha256);
    out.push_str(",\"campaign_id\":");
    push_field_str(out, &p.campaign_id);
    out.push_str(",\"cpu_topology\":");
    push_field_cores(out, &p.cpu_topology);
    out.push_str(",\"worker_affinity\":");
    push_field_affinity(out, &p.worker_affinity);
    out.push_str(",\"frequency_observations\":");
    push_field_freq(out, &p.frequency_observations);
    out.push_str(",\"thermal_observations\":");
    push_field_thermal(out, &p.thermal_observations);
    out.push_str(",\"evidence_classification\":");
    push_field_str(out, &p.evidence_classification);
    out.push_str(",\"environment_class\":");
    push_field_environment_class(out, &p.environment_class);
    out.push_str(",\"model_fingerprint\":");
    push_field_str(out, &p.model_fingerprint);
    out.push_str(",\"prompt_token_ids\":");
    push_field_str(out, &p.prompt_token_ids);
    out.push_str(",\"context_len\":");
    push_field_u64(out, &p.context_len);
    out.push_str(",\"workers\":");
    push_field_u64(out, &p.workers);
    out.push_str(",\"backend\":");
    push_field_str(out, &p.backend);
    out.push_str(",\"backend_fallback\":");
    push_field_bool(out, &p.backend_fallback);
    out.push_str(",\"weight_layout\":");
    push_field_str(out, &p.weight_layout);
    out.push_str(",\"cpu_affinity\":");
    push_field_str(out, &p.cpu_affinity);
    out.push_str(",\"thermal_sensor\":");
    push_field_str(out, &p.thermal_sensor);
    out.push_str(",\"thermal_boundary\":");
    push_field_str(out, &p.thermal_boundary);
    out.push('}');
}

fn push_workload(out: &mut String, w: Option<&Workload>) {
    let Some(w) = w else {
        out.push_str("null");
        return;
    };
    out.push_str("{\"name\":");
    push_opt_str(out, w.name.as_deref());
    out.push_str(",\"runner\":");
    push_opt_str(out, w.runner.as_deref());
    out.push_str(",\"variant\":");
    push_opt_str(out, w.variant.as_deref());
    out.push_str(",\"affinity\":");
    push_opt_str(out, w.affinity.as_deref());
    out.push_str(",\"load_mode\":");
    push_opt_str(out, w.load_mode.as_deref());
    out.push_str(",\"thermal_precondition\":");
    push_opt_str(out, w.thermal_precondition.as_deref());
    out.push_str(",\"battery_precondition\":");
    push_opt_str(out, w.battery_precondition.as_deref());
    out.push('}');
}

/// Serializes `r` as a single JSON object (schema v2, deterministic).
pub fn to_json(r: &BenchRecord) -> String {
    let mut out = String::with_capacity(1024);
    out.push_str("{\"schema_version\":");
    let _ = write!(out, "{}", r.schema_version);
    out.push_str(",\"device\":");
    push_str(&mut out, &r.device);
    out.push_str(",\"hardware_variant\":");
    push_opt_str(&mut out, r.hardware_variant.as_deref());
    out.push_str(",\"boot_env\":");
    push_str(&mut out, boot_env_str(r.boot_env));
    out.push_str(",\"firmware\":");
    push_opt_str(&mut out, r.firmware.as_deref());
    out.push_str(",\"git_commit\":");
    push_str(&mut out, &r.git_commit);
    out.push_str(",\"build_id\":");
    push_str(&mut out, &r.build_id);
    out.push_str(",\"compiler\":");
    push_str(&mut out, &r.compiler);
    out.push_str(",\"target_features\":");
    push_str(&mut out, &r.target_features);
    out.push_str(",\"cpu_features\":{\"neon\":");
    push_bool(&mut out, r.cpu_features.neon);
    out.push_str(",\"fp16\":");
    push_bool(&mut out, r.cpu_features.fp16);
    out.push_str(",\"dotprod\":");
    push_bool(&mut out, r.cpu_features.dotprod);
    out.push_str(",\"i8mm\":");
    push_bool(&mut out, r.cpu_features.i8mm);
    out.push_str(",\"sve\":");
    push_bool(&mut out, r.cpu_features.sve);
    out.push('}');
    out.push_str(",\"backend\":");
    push_str(&mut out, &r.backend);
    out.push_str(",\"model_sha256\":");
    push_str(&mut out, &r.model_sha256);
    out.push_str(",\"model_arch\":");
    push_str(&mut out, &r.model_arch);
    out.push_str(",\"quantization\":");
    push_str(&mut out, &r.quantization);
    out.push_str(",\"prompt_sha256\":");
    push_str(&mut out, &r.prompt_sha256);
    out.push(',');
    push_config(&mut out, &r.config);
    out.push_str(",\"model_load_ns\":");
    push_opt_u64(&mut out, r.model_load_ns);
    out.push_str(",\"engine_init_ns\":");
    push_opt_u64(&mut out, r.engine_init_ns);
    out.push_str(",\"weight_bytes\":");
    let _ = write!(out, "{}", r.weight_bytes);
    out.push_str(",\"kv_cache_bytes\":");
    let _ = write!(out, "{}", r.kv_cache_bytes);
    out.push_str(",\"scratch_bytes\":");
    let _ = write!(out, "{}", r.scratch_bytes);
    out.push_str(",\"peak_engine_alloc_bytes\":");
    push_opt_u64(&mut out, r.peak_engine_alloc_bytes);
    out.push_str(",\"system_available_bytes\":");
    push_opt_u64(&mut out, r.system_available_bytes);
    out.push_str(",\"runs\":[");
    for (i, run) in r.runs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_run(&mut out, run);
    }
    out.push(']');
    out.push_str(",\"energy_method\":");
    push_str(&mut out, energy_method_str(r.energy_method));
    out.push_str(",\"energy_boundary\":");
    push_opt_str(&mut out, r.energy_boundary.as_deref());
    out.push_str(",\"energy_joules\":");
    push_opt_f64(&mut out, r.energy_joules);
    out.push_str(",\"evidence\":");
    push_str(&mut out, evidence_str(r.evidence));
    out.push_str(",\"failure\":");
    push_opt_str(&mut out, r.failure.as_deref());
    out.push_str(",\"provenance\":");
    push_provenance(&mut out, &r.provenance);
    out.push_str(",\"workload\":");
    push_workload(&mut out, r.workload.as_ref());
    out.push_str(",\"kv_type\":");
    push_opt_str(&mut out, r.kv_type.as_deref());
    out.push_str(",\"prefill_batch\":");
    push_opt_u64(&mut out, r.prefill_batch.map(u64::from));
    out.push_str(",\"prefill_workers\":");
    push_opt_u64(&mut out, r.prefill_workers.map(u64::from));
    out.push_str(",\"decode_workers\":");
    push_opt_u64(&mut out, r.decode_workers.map(u64::from));
    out.push('}');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BenchConfig, BenchRecord, CpuFeatures, RunMeasurement};
    use alloc::vec;
    use inference_core::SamplerConfig;

    fn sample_record() -> BenchRecord {
        BenchRecord {
            schema_version: 2,
            device: "host \"quoted\"\nline\\slash\u{0001}".into(),
            hardware_variant: None,
            boot_env: BootEnvironment::MacosHosted,
            firmware: None,
            git_commit: "abc123".into(),
            build_id: "0.1.0+gabc123".into(),
            compiler: "rustc 1.94.1".into(),
            target_features: "none".into(),
            cpu_features: CpuFeatures {
                neon: false,
                fp16: false,
                dotprod: false,
                i8mm: false,
                sve: false,
            },
            backend: "scalar".into(),
            model_sha256: "00".repeat(32),
            model_arch: "llama".into(),
            quantization: "f32".into(),
            prompt_sha256: "11".repeat(32),
            config: BenchConfig {
                prompt_tokens: vec![1, 2, 3],
                output_tokens: 2,
                context_len: 16,
                workers: 1,
                warmup_runs: 1,
                measured_runs: 2,
                sampler: SamplerConfig::GREEDY,
                stop_at_eos: false,
                ui_enabled: false,
            },
            model_load_ns: Some(123),
            engine_init_ns: Some(456),
            weight_bytes: 1000,
            kv_cache_bytes: 200,
            scratch_bytes: 300,
            peak_engine_alloc_bytes: None,
            system_available_bytes: None,
            runs: vec![RunMeasurement {
                prefill_ns: 1000,
                ttft_ns: 1100,
                token_latencies_ns: vec![50],
                generated: vec![7, 8],
                temperature_start_mc: Some(30000),
                temperature_end_mc: None,
                temperature_min_mc: Some(30000),
                temperature_max_mc: Some(36000),
                temperature_samples: 3,
                cpu_khz_start: Some(1800000),
                cpu_khz_end: None,
                cpu_khz_min: Some(1800000),
                cpu_khz_max: Some(2400000),
                cpu_khz_samples: 4,
                cancelled: false,
            }],
            energy_method: EnergyMethod::NotMeasured,
            energy_boundary: None,
            energy_joules: None,
            evidence: EvidenceLevel::HostDevelopment,
            failure: None,
            provenance: crate::provenance::Provenance::all_unavailable("test fixture"),
            workload: None,
            kv_type: Some("f16".into()),
            prefill_batch: Some(64),
            prefill_workers: Some(4),
            decode_workers: None,
        }
    }

    #[test]
    fn run_settings_are_written_after_the_older_fields() {
        let json = to_json(&sample_record());
        assert!(json.ends_with(
            ",\"kv_type\":\"f16\",\"prefill_batch\":64,\"prefill_workers\":4,\"decode_workers\":null}"
        ));
        assert_eq!(crate::validate::validate_json(&json), Ok(()));
    }

    #[test]
    fn deterministic_and_escaped() {
        let r = sample_record();
        let a = to_json(&r);
        let b = to_json(&r);
        assert_eq!(a, b);
        assert!(a.starts_with(
            "{\"schema_version\":2,\"device\":\"host \\\"quoted\\\"\\nline\\\\slash\\u0001\""
        ));
        assert!(a.contains("\"provenance\":{\"git_revision\":{\"status\":\"unavailable\",\"reason\":\"test fixture\"}"));
        assert!(a.contains("\"source_tree_dirty\":{\"status\":\"unavailable\""));
        assert!(a.contains(
            "\"environment_class\":{\"status\":\"unavailable\",\"reason\":\"test fixture\"}"
        ));
        assert!(a.contains("\"thermal_boundary\":{\"status\":\"unavailable\""));
        assert!(a.contains("\"backend_fallback\":{\"status\":\"unavailable\""));
        assert!(a.contains("\"engine_init_ns\":456"));
        assert!(a.contains("\"temperature_start_mc\":30000"));
        assert!(a.contains("\"temperature_end_mc\":null"));
        assert!(a.contains("\"temperature_min_mc\":30000"));
        assert!(a.contains("\"temperature_max_mc\":36000"));
        assert!(a.contains("\"temperature_samples\":3"));
        assert!(a.contains("\"cpu_khz_min\":1800000"));
        assert!(a.contains("\"cpu_khz_max\":2400000"));
        assert!(a.contains("\"cpu_khz_samples\":4"));
        assert!(a.contains("\"energy_method\":\"not-measured\""));
        assert!(a.contains("\"evidence\":\"host-development\""));
        assert!(a.contains("\"failure\":null"));
        assert!(a.contains("\"workload\":null"));
    }

    #[test]
    fn f64_formatting_normalizes() {
        let mut s = String::new();
        push_opt_f64(&mut s, Some(-0.0));
        assert_eq!(s, "0");
        let mut s = String::new();
        push_opt_f64(&mut s, Some(f64::NAN));
        assert_eq!(s, "null");
        let mut s = String::new();
        push_opt_f64(&mut s, Some(12.5));
        assert_eq!(s, "12.5");
    }
}
