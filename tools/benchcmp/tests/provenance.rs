//! Provenance round-trip and backward-compatibility tests for schema v2.

use benchcmp::record::Record;
use benchcmp::ProvenanceField;
use benchmark::json::to_json;
use benchmark::provenance::{
    CoreProvenance, FrequencyObservations, Provenance, ProvenanceField as BenchField,
    ThermalObservations,
};
use benchmark::{
    BenchConfig, BenchRecord, EnergyMethod, EvidenceLevel, RunMeasurement, SCHEMA_VERSION,
};
use inference_core::SamplerConfig;
use platform_api::{BootEnvironment, CpuFeatures};
use std::path::{Path, PathBuf};

fn base_record() -> BenchRecord {
    let cfg = BenchConfig {
        prompt_tokens: vec![1, 2, 3, 4],
        output_tokens: 2,
        context_len: 64,
        workers: 4,
        warmup_runs: 1,
        measured_runs: 2,
        sampler: SamplerConfig::GREEDY,
        stop_at_eos: false,
        ui_enabled: false,
    };
    BenchRecord {
        schema_version: SCHEMA_VERSION,
        device: "provenance-roundtrip-device".into(),
        hardware_variant: None,
        boot_env: BootEnvironment::PhysicalBareMetal,
        firmware: None,
        git_commit: "0123456789abcdef".into(),
        build_id: "0.1.0+g0123456789ab-release".into(),
        compiler: "rustc test".into(),
        target_features: "neon".into(),
        cpu_features: CpuFeatures::default(),
        backend: "scalar".into(),
        model_sha256: "a".repeat(64),
        model_arch: "llama".into(),
        quantization: "q4_0".into(),
        prompt_sha256: benchmark::prompt_sha256(&cfg.prompt_tokens),
        config: cfg,
        model_load_ns: Some(10),
        engine_init_ns: Some(20),
        weight_bytes: 100,
        kv_cache_bytes: 200,
        scratch_bytes: 50,
        peak_engine_alloc_bytes: None,
        system_available_bytes: None,
        runs: vec![RunMeasurement {
            prefill_ns: 1000,
            ttft_ns: 1100,
            token_latencies_ns: vec![100],
            generated: vec![9, 10],
            temperature_start_mc: Some(30000),
            temperature_end_mc: Some(32000),
            temperature_min_mc: Some(29000),
            temperature_max_mc: Some(33000),
            temperature_samples: 4,
            cpu_khz_start: Some(1_800_000),
            cpu_khz_end: Some(2_000_000),
            cpu_khz_min: Some(1_700_000),
            cpu_khz_max: Some(2_100_000),
            cpu_khz_samples: 4,
            cancelled: false,
        }],
        energy_method: EnergyMethod::NotMeasured,
        energy_boundary: None,
        energy_joules: None,
        evidence: EvidenceLevel::PhysicalDevice,
        failure: None,
        provenance: Provenance::all_unavailable("unset"),
        workload: None,
        kv_type: None,
        prefill_batch: None,
        prefill_workers: None,
        decode_workers: None,
    }
}

#[test]
fn provenance_measured_and_unavailable_roundtrip() {
    let mut rec = base_record();
    let p = &mut rec.provenance;
    p.git_revision = BenchField::measured("0123456789abcdef".into());
    p.source_tree_hash = BenchField::measured("deadbeef".into());
    p.source_tree_dirty = BenchField::measured(false);
    p.build_profile = BenchField::measured("release".into());
    p.build_features = BenchField::measured(vec!["alioth".into(), "embed-model".into()]);
    p.build_target = BenchField::measured("aarch64-unknown-none".into());
    p.rustc_version = BenchField::measured("rustc 1.94.1".into());
    p.model_sha256 = BenchField::measured("a".repeat(64));
    p.prompt_sha256 = BenchField::measured(rec.prompt_sha256.clone());
    p.set_binary_sha256(Some(&"b".repeat(64)));
    p.set_boot_image_sha256(None);
    p.set_campaign_id(Some("campaign-2026-12-16"));
    p.set_cpu_topology_cores(vec![
        CoreProvenance {
            cpu: 7,
            mpidr: Some(0x8100_0000),
            cluster: Some(7),
            part: Some("Cortex-A77".into()),
            max_khz: Some(2_745_600),
        },
        CoreProvenance {
            cpu: 4,
            mpidr: Some(0x8000_0400),
            cluster: Some(4),
            part: None,
            max_khz: None,
        },
    ]);
    p.set_worker_affinity(Some(7), Some(0xf0), 4);
    p.frequency_observations = BenchField::measured(FrequencyObservations {
        start_khz: vec![Some(1_800_000)],
        end_khz: vec![Some(2_000_000)],
        min_khz: Some(1_800_000),
        max_khz: Some(2_000_000),
    });
    p.thermal_observations = BenchField::measured(ThermalObservations {
        start_mc: vec![Some(30000)],
        end_mc: vec![Some(32000)],
        min_mc: Some(30000),
        max_mc: Some(32000),
    });
    p.evidence_classification = BenchField::measured("physical-device".into());
    p.environment_class = BenchField::measured(benchmark::EnvironmentClass::PhysicalBareMetal);
    p.model_fingerprint = BenchField::measured("a".repeat(64));
    p.prompt_token_ids = BenchField::measured(rec.prompt_sha256.clone());
    p.context_len = BenchField::measured(64);
    p.workers = BenchField::measured(4);
    p.backend = BenchField::measured("scalar".into());
    p.backend_fallback = BenchField::measured(false);
    p.weight_layout = BenchField::measured("q4_0".into());
    p.cpu_affinity = BenchField::measured("0,1,2,3".into());
    p.thermal_sensor = BenchField::measured("thermal_zone0:soc-thermal".into());
    p.thermal_boundary =
        BenchField::measured("SoC zone before/after and at step boundaries".into());

    let text = to_json(&rec);
    let parsed = Record::from_json_str("roundtrip.json", &text).expect("parse v2 roundtrip");
    assert_eq!(parsed.schema_version, 2);
    let q = &parsed.provenance;
    assert_eq!(
        q.git_revision,
        ProvenanceField::Measured("0123456789abcdef".into())
    );
    assert_eq!(q.source_tree_dirty, ProvenanceField::Measured(false));
    assert_eq!(
        q.build_features,
        ProvenanceField::Measured(vec!["alioth".into(), "embed-model".into()])
    );
    assert_eq!(
        q.build_target,
        ProvenanceField::Measured("aarch64-unknown-none".into())
    );
    assert_eq!(q.binary_sha256, ProvenanceField::Measured("b".repeat(64)));
    assert_eq!(
        q.boot_image_sha256,
        ProvenanceField::Unavailable("boot-image hash was not measured by this caller".into())
    );
    assert_eq!(
        q.campaign_id,
        ProvenanceField::Measured("campaign-2026-12-16".into())
    );
    let cores = q.cpu_topology.value().expect("topology measured");
    assert_eq!(cores.len(), 2);
    assert_eq!(cores[0].cpu, 7);
    assert_eq!(cores[0].part.as_deref(), Some("Cortex-A77"));
    assert_eq!(cores[1].max_khz, None);
    let aff = q.worker_affinity.value().expect("affinity measured");
    assert_eq!(aff.main_core, Some(7));
    assert_eq!(aff.pool_mask, Some(0xf0));
    assert_eq!(aff.workers, 4);
    let freq = q.frequency_observations.value().expect("freq measured");
    assert_eq!(freq.start_khz, vec![Some(1_800_000)]);
    assert_eq!(freq.max_khz, Some(2_000_000));
    let thermal = q.thermal_observations.value().expect("thermal measured");
    assert_eq!(thermal.end_mc, vec![Some(32000)]);
    assert_eq!(
        q.evidence_classification,
        ProvenanceField::Measured("physical-device".into())
    );
    assert_eq!(
        q.environment_class,
        ProvenanceField::Measured("physical_bare_metal".into())
    );
    assert_eq!(
        q.model_fingerprint,
        ProvenanceField::Measured("a".repeat(64))
    );
    assert_eq!(
        q.prompt_token_ids,
        ProvenanceField::Measured(rec.prompt_sha256.clone())
    );
    assert_eq!(q.context_len, ProvenanceField::Measured(64));
    assert_eq!(q.workers, ProvenanceField::Measured(4));
    assert_eq!(q.backend, ProvenanceField::Measured("scalar".into()));
    assert_eq!(q.backend_fallback, ProvenanceField::Measured(false));
    assert_eq!(q.weight_layout, ProvenanceField::Measured("q4_0".into()));
    assert_eq!(q.cpu_affinity, ProvenanceField::Measured("0,1,2,3".into()));
    assert_eq!(
        q.thermal_sensor,
        ProvenanceField::Measured("thermal_zone0:soc-thermal".into())
    );
    assert_eq!(
        q.thermal_boundary,
        ProvenanceField::Measured("SoC zone before/after and at step boundaries".into())
    );
}

#[test]
fn v1_record_without_provenance_loads_all_unavailable() {
    let records = load_all_existing_records();
    let mut v1 = 0usize;
    for r in &records {
        if r.schema_version == 1 {
            v1 += 1;
            assert!(
                !r.provenance.campaign_id.is_measured(),
                "{}: v1 campaign must be unavailable",
                r.source
            );
            assert_eq!(
                r.provenance.git_revision.reason(),
                Some("not recorded in schema-v1 record"),
                "{}",
                r.source
            );
            assert!(!r.provenance.cpu_topology.is_measured());
        }
    }
    assert!(v1 > 0, "expected existing schema-v1 records");
}

fn collect_json(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries =
        std::fs::read_dir(dir).unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()));
    for entry in entries {
        let entry = entry.expect("dir entry");
        let path = entry.path();
        if path.is_dir() {
            collect_json(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("json") {
            out.push(path);
        }
    }
}

fn load_all_existing_records() -> Vec<Record> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let results = root.join("benchmarks/results");
    let mut paths = Vec::new();
    collect_json(&results, &mut paths);
    paths.sort();
    let mut records = Vec::new();
    let mut skipped_non_record = 0usize;
    for path in paths {
        let text = std::fs::read_to_string(&path).expect("read record");
        // Non-benchmark-schema JSON (device-info/meta, Phase 14 UI reports)
        // is not a benchmark result record.
        if !text.contains("\"schema_version\"") {
            skipped_non_record += 1;
            continue;
        }
        let rec = Record::from_json_str(&path.display().to_string(), &text)
            .unwrap_or_else(|e| panic!("failed to load {}: {e}", path.display()));
        records.push(rec);
    }
    assert!(
        records.len() >= 290,
        "expected all existing benchmark records to load, got {} (skipped {} non-record files)",
        records.len(),
        skipped_non_record
    );
    records
}

#[test]
fn loads_every_existing_record_under_benchmarks_results() {
    let records = load_all_existing_records();
    let mut v1 = 0;
    let mut v2 = 0;
    for r in &records {
        match r.schema_version {
            1 => v1 += 1,
            2 => v2 += 1,
            other => panic!("unexpected schema version {other} in {}", r.source),
        }
        assert!(
            r.provenance.model_sha256.is_measured() || r.schema_version == 1,
            "{}: v2 record must carry measured model hash provenance",
            r.source
        );
    }
    assert!(v1 > 0);
    assert_eq!(v1 + v2, records.len());
}

#[test]
fn build_time_provenance_is_populated_and_missing_facts_are_unavailable() {
    let run = RunMeasurement {
        prefill_ns: 100,
        ttft_ns: 120,
        token_latencies_ns: vec![10],
        generated: vec![1, 2],
        temperature_start_mc: Some(30000),
        temperature_end_mc: None,
        temperature_min_mc: Some(30000),
        temperature_max_mc: Some(30000),
        temperature_samples: 1,
        cpu_khz_start: None,
        cpu_khz_end: None,
        cpu_khz_min: None,
        cpu_khz_max: None,
        cpu_khz_samples: 0,
        cancelled: false,
    };
    let p = Provenance::from_build_and_runs(
        &"c".repeat(64),
        &"d".repeat(64),
        EvidenceLevel::HostDevelopment,
        &[run],
    );
    assert!(p.git_revision.is_measured(), "{:?}", p.git_revision);
    assert!(p.source_tree_hash.is_measured());
    assert!(p.source_tree_dirty.is_measured());
    assert!(p.build_profile.is_measured());
    assert!(p.build_target.is_measured());
    assert!(p.build_features.is_measured());
    assert!(p.rustc_version.is_measured());
    assert!(p.model_sha256.is_measured());
    assert!(p.prompt_sha256.is_measured());
    assert_eq!(
        p.evidence_classification,
        BenchField::Measured("host-development".into())
    );
    // No sensor/frequency samples -> unavailable, never a fabricated 0.
    assert!(!p.frequency_observations.is_measured());
    assert!(p.frequency_observations.reason().is_some());
    let t = p
        .thermal_observations
        .value()
        .expect("thermal measured once");
    assert_eq!(t.start_mc, vec![Some(30000)]);
    assert_eq!(t.end_mc, vec![None]);
    assert_eq!(t.min_mc, Some(30000));
    // Facts no caller supplied stay explicitly unavailable.
    assert!(!p.campaign_id.is_measured());
    assert!(!p.binary_sha256.is_measured());
    assert!(!p.cpu_topology.is_measured());
    assert!(!p.worker_affinity.is_measured());
    // And survive serialization/parse with the same unavailable reasons.
    let mut rec = base_record();
    rec.provenance = p;
    let text = to_json(&rec);
    let parsed = Record::from_json_str("build.json", &text).unwrap();
    assert!(!parsed.provenance.frequency_observations.is_measured());
    assert_eq!(
        parsed.provenance.frequency_observations.reason(),
        Some("no CPU frequency samples were recorded during the measured runs")
    );
    assert!(!parsed.provenance.campaign_id.is_measured());
}
