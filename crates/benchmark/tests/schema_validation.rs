use benchmark::json::to_json;
use benchmark::provenance::Provenance;
use benchmark::runner::{build_record, RecordMeta, RunOutput};
use benchmark::validate::validate_json;
use benchmark::{
    BenchConfig, BenchRecord, EnergyMethod, EnvironmentClass, EvidenceLevel, RunMeasurement,
    Workload, SCHEMA_VERSION,
};
use inference_core::SamplerConfig;
use platform_api::{BootEnvironment, CpuFeatures};

fn record(
    workload: Option<Workload>,
    failure: Option<&str>,
    runs: Vec<RunMeasurement>,
) -> BenchRecord {
    let cfg = BenchConfig {
        prompt_tokens: vec![1, 900, 30, 42],
        output_tokens: 2,
        context_len: 16,
        workers: 4,
        warmup_runs: 1,
        measured_runs: 5,
        sampler: SamplerConfig::GREEDY,
        stop_at_eos: false,
        ui_enabled: false,
    };
    let meta = RecordMeta {
        device: "xiaomi-alioth".into(),
        hardware_variant: Some("alioth/qcom/kona".into()),
        boot_env: BootEnvironment::PhysicalBareMetal,
        firmware: None,
        git_commit: benchmark::git_commit().to_string(),
        build_id: benchmark::build_id().to_string(),
        compiler: benchmark::compiler_version().to_string(),
        target_features: "neon,fp16,dotprod".into(),
        cpu_features: CpuFeatures {
            neon: true,
            fp16: true,
            dotprod: true,
            i8mm: false,
            sve: false,
        },
        model_sha256: "a".repeat(64),
        model_arch: "llama".into(),
        quantization: "f32,q4_0".into(),
        model_load_ns: Some(1000),
        weight_bytes: 1000,
        system_available_bytes: None,
        energy_method: EnergyMethod::NotMeasured,
        energy_boundary: None,
        energy_joules: None,
        evidence: EvidenceLevel::PhysicalDevice,
    };
    let mut r = build_record(
        meta,
        &cfg,
        RunOutput {
            runs,
            engine_init_ns: Some(10),
            kv_cache_bytes: 100,
            scratch_bytes: 50,
            peak_engine_alloc_bytes: Some(200),
            cancelled: false,
            kv_type: None,
            prefill_batch: None,
        },
    );
    r.failure = failure.map(str::to_string);
    r.workload = workload;
    r
}

fn sample_run() -> RunMeasurement {
    RunMeasurement {
        prefill_ns: 1000,
        ttft_ns: 1100,
        token_latencies_ns: vec![200],
        generated: vec![7, 8],
        temperature_start_mc: Some(30000),
        temperature_end_mc: Some(31000),
        temperature_min_mc: Some(30000),
        temperature_max_mc: Some(31000),
        temperature_samples: 2,
        cpu_khz_start: Some(1_800_000),
        cpu_khz_end: Some(1_800_000),
        cpu_khz_min: Some(1_800_000),
        cpu_khz_max: Some(1_800_000),
        cpu_khz_samples: 2,
        cancelled: false,
    }
}

#[test]
fn runner_record_variants_serialize_to_schema_valid_json() {
    let workload = Workload {
        name: Some("smollm2-135m-q4_0".into()),
        runner: Some("baremetal-llm-cpu".into()),
        variant: Some("cpu".into()),
        affinity: Some("platform-default".into()),
        load_mode: Some("warm".into()),
        thermal_precondition: Some("cool to touch".into()),
        battery_precondition: Some(">= 50%".into()),
    };
    let mut run = sample_run();
    run.prefill_ns = 1000;
    let kinds = [
        (
            "host-bmllm",
            EvidenceLevel::HostDevelopment,
            BootEnvironment::MacosHosted,
        ),
        (
            "baremetal-llm-cpu",
            EvidenceLevel::Emulated,
            BootEnvironment::QemuVirt,
        ),
        (
            "android-llamacpp-cpu",
            EvidenceLevel::PhysicalDevice,
            BootEnvironment::AndroidHosted,
        ),
        (
            "android-ounpu-cpu",
            EvidenceLevel::PhysicalDevice,
            BootEnvironment::AndroidHosted,
        ),
        (
            "baremetal-llm-optimized",
            EvidenceLevel::PhysicalDevice,
            BootEnvironment::PhysicalBareMetal,
        ),
    ];
    for (runner, evidence, env) in kinds {
        let mut r = record(
            Some(Workload {
                runner: Some(runner.into()),
                ..workload.clone()
            }),
            None,
            vec![run.clone(), run.clone()],
        );
        r.evidence = evidence;
        r.boot_env = env;
        r.provenance = Provenance::all_unavailable("test fixture");
        r.provenance.evidence_classification =
            benchmark::provenance::ProvenanceField::measured(evidence.as_str().to_string());
        let json = to_json(&r);
        assert_eq!(
            validate_json(&json),
            Ok(()),
            "runner {runner} JSON must be schema-valid: {json}"
        );
        assert!(json.contains(&format!("\"runner\":\"{runner}\"")));
        assert!(json.contains("\"load_mode\":\"warm\""));
        assert!(json.contains("\"affinity\":\"platform-default\""));
    }
}

#[test]
fn unavailable_runner_record_is_schema_valid() {
    let w = Workload {
        name: Some("smollm2-135m-q4_0".into()),
        runner: Some("android-ounpu-accelerated".into()),
        load_mode: Some("warm".into()),
        ..Default::default()
    };
    let r = record(
        Some(w),
        Some("unavailable: no FastRPC DSP device exposed by this Android build"),
        Vec::new(),
    );
    let json = to_json(&r);
    assert_eq!(validate_json(&json), Ok(()), "{json}");
    assert!(json.contains("\"runs\":[]"));
    assert!(json.contains("unavailable: no FastRPC"));
}

#[test]
fn validator_rejects_malformed_or_incomplete_records() {
    let r = record(None, None, vec![sample_run()]);
    let good = to_json(&r);
    assert_eq!(validate_json(&good), Ok(()));

    // Syntax errors.
    assert!(validate_json("").is_err());
    assert!(validate_json("{").is_err());
    assert!(validate_json(&good[..good.len() - 1]).is_err());
    assert!(validate_json("{} trailing").is_err());

    // Missing required field.
    let no_runs = good.replace("\"runs\":[", "\"runsX\":[");
    assert!(validate_json(&no_runs).is_err());

    // Context shorter than prompt + generated.
    let bad_ctx = good.replace("\"context_len\":16", "\"context_len\":4");
    let errs = validate_json(&bad_ctx).unwrap_err();
    assert!(errs.iter().any(|e| e.contains("context_len")), "{errs:?}");

    // Bad SHA-256.
    let bad_sha = good.replace(&"a".repeat(64), &"z".repeat(64));
    assert!(validate_json(&bad_sha).is_err());

    // Version rejected.
    let bad_ver = good.replace(
        &format!("\"schema_version\":{SCHEMA_VERSION}"),
        "\"schema_version\":99",
    );
    assert!(validate_json(&bad_ver).is_err());

    // A successful record cannot have zero runs.
    let empty = record(None, None, Vec::new());
    assert!(validate_json(&to_json(&empty)).is_err());

    // Invalid workload load_mode.
    let with_w = record(
        Some(Workload {
            load_mode: Some("lukewarm".into()),
            ..Default::default()
        }),
        None,
        vec![sample_run()],
    );
    assert!(validate_json(&to_json(&with_w)).is_err());
}

#[test]
fn provenance_environment_and_run_fields_round_trip() {
    let mut r = record(None, None, vec![sample_run()]);
    let prompt_tokens = r.config.prompt_tokens.clone();
    r.provenance
        .set_environment_class(Some(EnvironmentClass::AndroidPhysicalUserspace));
    r.provenance
        .set_model_fingerprint(Some(&format!("bmllm-fp-v1:{}", "c".repeat(64))));
    r.provenance.set_prompt_token_ids(&prompt_tokens);
    r.provenance.set_context_len(Some(16));
    r.provenance.set_workers(Some(4));
    r.provenance.set_backend(Some("aarch64-neon-dotprod"));
    r.provenance.set_backend_fallback(Some(false));
    r.provenance.set_weight_layout(Some("q4_0x4_repacked"));
    r.provenance.set_cpu_affinity(Some("0,1,2,3"));
    r.provenance
        .set_thermal_sensor(Some("thermal_zone0:soc-thermal"));
    r.provenance.set_thermal_boundary(Some(
        "SoC thermal zone 0 sampled before, after and at step boundaries",
    ));

    let json = to_json(&r);
    assert_eq!(validate_json(&json), Ok(()), "{json}");
    assert_eq!(to_json(&r), json);
    assert!(json.contains(
        "\"environment_class\":{\"status\":\"measured\",\"value\":\"android_physical_userspace\"}"
    ));
    assert!(json.contains(&format!(
        "\"model_fingerprint\":{{\"status\":\"measured\",\"value\":\"bmllm-fp-v1:{}\"}}",
        "c".repeat(64)
    )));
    assert!(json.contains(&format!(
        "\"prompt_token_ids\":{{\"status\":\"measured\",\"value\":\"{}\"}}",
        benchmark::prompt_sha256(&prompt_tokens)
    )));
    assert!(json.contains("\"context_len\":{\"status\":\"measured\",\"value\":16}"));
    assert!(json.contains("\"workers\":{\"status\":\"measured\",\"value\":4}"));
    assert!(
        json.contains("\"backend\":{\"status\":\"measured\",\"value\":\"aarch64-neon-dotprod\"}")
    );
    assert!(json.contains("\"backend_fallback\":{\"status\":\"measured\",\"value\":false}"));
    assert!(
        json.contains("\"weight_layout\":{\"status\":\"measured\",\"value\":\"q4_0x4_repacked\"}")
    );
    assert!(json.contains("\"cpu_affinity\":{\"status\":\"measured\",\"value\":\"0,1,2,3\"}"));

    // Every environment class value is accepted.
    for class in EnvironmentClass::ALL {
        r.provenance.set_environment_class(Some(class));
        let json = to_json(&r);
        assert_eq!(validate_json(&json), Ok(()), "{json}");
        assert!(json.contains(&format!(
            "\"environment_class\":{{\"status\":\"measured\",\"value\":\"{}\"}}",
            class.as_str()
        )));
    }

    // SHA-256 single-file model identity is also accepted.
    r.provenance.set_model_fingerprint(Some(&"a".repeat(64)));
    assert_eq!(validate_json(&to_json(&r)), Ok(()));

    // A caller that does not provide the fields gets explicit unavailable reasons.
    let old_style = to_json(&record(None, None, vec![sample_run()]));
    assert_eq!(validate_json(&old_style), Ok(()), "{old_style}");
    assert!(old_style.contains("\"environment_class\":{\"status\":\"unavailable\",\"reason\":"));
}

#[test]
fn validator_rejects_unknown_environment_class() {
    let mut r = record(None, None, vec![sample_run()]);
    r.provenance
        .set_environment_class(Some(EnvironmentClass::QemuBareMetal));
    let json = to_json(&r);
    assert_eq!(validate_json(&json), Ok(()));

    for bad_value in [
        "physical-device",
        "android-hosted",
        "physical_bare_metal ",
        "PhysicalBareMetal",
        "",
    ] {
        let bad = json.replace(
            "\"value\":\"qemu_bare_metal\"",
            &format!("\"value\":\"{bad_value}\""),
        );
        assert_ne!(bad, json);
        let errs = validate_json(&bad).unwrap_err();
        assert!(
            errs.iter().any(|e| e.contains("environment_class")),
            "{bad_value:?}: {errs:?}"
        );
    }

    // Old evidence_classification values remain readable on old records.
    let old_v2 = r#"{"schema_version":2,"device":"android-device","hardware_variant":null,"boot_env":"android-hosted","firmware":null,"git_commit":"abc","build_id":"0.1.0+gabc","compiler":"rustc","target_features":"neon","cpu_features":{"neon":true,"fp16":false,"dotprod":false,"i8mm":false,"sve":false},"backend":"aarch64-neon","model_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","model_arch":"llama","quantization":"q4_0","prompt_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","config":{"prompt_tokens":[1,2,3],"output_tokens":2,"context_len":16,"workers":1,"warmup_runs":1,"measured_runs":1,"sampler":{"temperature":0,"top_k":0,"top_p":1,"seed":0},"stop_at_eos":false,"ui_enabled":false},"model_load_ns":10,"engine_init_ns":5,"weight_bytes":100,"kv_cache_bytes":20,"scratch_bytes":30,"peak_engine_alloc_bytes":null,"system_available_bytes":null,"runs":[{"prefill_ns":100,"ttft_ns":110,"token_latencies_ns":[20],"generated":[4,5],"temperature_start_mc":null,"temperature_end_mc":null,"cpu_khz_start":null,"cpu_khz_end":null,"cancelled":false}],"energy_method":"not-measured","energy_boundary":null,"energy_joules":null,"evidence":"physical-device","failure":null,"provenance":{"git_revision":{"status":"measured","value":"abc"},"source_tree_hash":{"status":"unavailable","reason":"not recorded"},"source_tree_dirty":{"status":"unavailable","reason":"not recorded"},"build_profile":{"status":"measured","value":"release"},"build_features":{"status":"measured","value":[]},"build_target":{"status":"measured","value":"aarch64-linux-android"},"rustc_version":{"status":"measured","value":"rustc"},"model_sha256":{"status":"measured","value":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},"prompt_sha256":{"status":"measured","value":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"},"binary_sha256":{"status":"measured","value":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"},"boot_image_sha256":{"status":"unavailable","reason":"hosted app"},"campaign_id":{"status":"measured","value":"campaign-1"},"cpu_topology":{"status":"unavailable","reason":"not recorded"},"worker_affinity":{"status":"unavailable","reason":"not recorded"},"frequency_observations":{"status":"unavailable","reason":"not recorded"},"thermal_observations":{"status":"unavailable","reason":"not recorded"},"evidence_classification":{"status":"measured","value":"physical-device"}},"workload":null}"#;
    assert_eq!(validate_json(old_v2), Ok(()), "{old_v2}");
}

#[test]
fn legacy_v1_record_without_workload_or_provenance_validates() {
    let text = r#"{"schema_version":1,"device":"xiaomi-alioth","hardware_variant":null,"boot_env":"physical-bare-metal","firmware":null,"git_commit":"abc","build_id":"0.1.0+gabc","compiler":"rustc","target_features":"neon","cpu_features":{"neon":true,"fp16":false,"dotprod":false,"i8mm":false,"sve":false},"backend":"aarch64-neon","model_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","model_arch":"llama","quantization":"q4_0","prompt_sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","config":{"prompt_tokens":[1,2,3],"output_tokens":2,"context_len":16,"workers":1,"warmup_runs":1,"measured_runs":1,"sampler":{"temperature":0,"top_k":0,"top_p":1,"seed":0},"stop_at_eos":false,"ui_enabled":false},"model_load_ns":10,"engine_init_ns":5,"weight_bytes":100,"kv_cache_bytes":20,"scratch_bytes":30,"peak_engine_alloc_bytes":null,"system_available_bytes":null,"runs":[{"prefill_ns":100,"ttft_ns":110,"token_latencies_ns":[20],"generated":[4,5],"temperature_start_mc":null,"temperature_end_mc":null,"cpu_khz_start":null,"cpu_khz_end":null,"cancelled":false}],"energy_method":"not-measured","energy_boundary":null,"energy_joules":null,"evidence":"physical-device","failure":null}"#;
    assert_eq!(validate_json(text), Ok(()));
}
