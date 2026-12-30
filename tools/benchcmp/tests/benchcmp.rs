//! benchcmp tests over clearly synthetic fixtures in tests/fixtures.

use benchcmp::{
    analyze, compare, cross_platform_parity, evidence_label, is_hardware_claim, parity,
    platform_metrics, render_csv, render_markdown, render_parity_md, render_primary_comparison_csv,
    write_outputs, Record,
};
use std::path::{Path, PathBuf};
use std::process::Command;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn load(names: &[&str]) -> Vec<Record> {
    names
        .iter()
        .map(|n| {
            let path = fixture(n);
            let text = std::fs::read_to_string(&path).expect("read fixture");
            Record::from_json_str(n, &text).expect("parse fixture")
        })
        .collect()
}

fn tmp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "benchcmp-test-{}-{}-{}",
        std::process::id(),
        tag,
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    dir
}

#[test]
fn synthetic_pair_metrics_speedup_and_files() {
    let records = load(&["synthetic_android.json", "synthetic_baremetal.json"]);
    let analysis = analyze(&records);
    assert_eq!(analysis.groups.len(), 1);
    assert!(analysis.refusals.is_empty(), "{:?}", analysis.refusals);
    let g = &analysis.groups[0];
    let am = platform_metrics(&records, &g.android);
    let bm = platform_metrics(&records, &g.baremetal);
    assert!((am.prefill_tok_s.unwrap() - 1000.0).abs() < 1e-9);
    assert!((am.decode_tok_s.unwrap() - 500.0).abs() < 1e-9);
    assert!((am.ttft_ms.unwrap() - 4.1).abs() < 1e-9);
    assert!((am.decode_ms.unwrap() - 2.0).abs() < 1e-9);
    assert!((am.engine_memory_bytes.unwrap() - 7168.0).abs() < 1e-9);
    assert!((bm.prefill_tok_s.unwrap() - 2000.0).abs() < 1e-9);
    assert!((bm.decode_tok_s.unwrap() - 1000.0).abs() < 1e-9);
    assert!(bm.peak_engine_alloc_bytes.is_none(), "missing -> None/N/A");

    let cmp = compare(g, &records, &am, &bm);
    assert_eq!(cmp.status, "ok");
    assert!((cmp.speedup_decode.unwrap() - 2.0).abs() < 1e-9);
    assert!((cmp.speedup_prefill.unwrap() - 2.0).abs() < 1e-9);
    assert!((cmp.latency_reduction_ttft.unwrap() - (2.0 / 4.1)).abs() < 1e-9);
    assert!((cmp.latency_reduction_decode.unwrap() - 0.5).abs() < 1e-9);
    assert_eq!(cmp.parity.status, "match");
    assert_eq!(cmp.parity.first_divergence, None);

    let csv = render_csv(&records, &analysis);
    assert!(csv
        .lines()
        .next()
        .unwrap()
        .starts_with("model_sha256,quantization"));
    let row = csv.lines().nth(1).unwrap();
    assert!(
        row.contains(",2,"),
        "decode/prefill speedup 2 present: {row}"
    );
    assert!(row.contains(",N/A,"), "missing bare-metal peak is N/A");
    assert!(row.contains("android-hosted") || row.contains("physical-device"));
    let primary = render_primary_comparison_csv(&records, &analysis);
    let mut rows = primary.lines();
    let header: Vec<_> = rows.next().unwrap().split(',').collect();
    let row: Vec<_> = rows.next().unwrap().split(',').collect();
    assert_eq!(header.len(), row.len());
    assert_eq!(row.last(), Some(&"strict"));
    let hash = header
        .iter()
        .position(|&field| field == "parity_android_token_sha256")
        .unwrap();
    assert_eq!(row[hash].len(), 64);

    let md = render_markdown(&records, &analysis, "synthetic test");
    assert!(md.contains("NOT hardware"));
    assert!(md.contains("decode speedup (bare metal / android): 2.0000x"));
    assert!(md.contains("48.78%"));
    let parity_md = render_parity_md(&records, &analysis, "synthetic test");
    assert!(parity_md.contains("identical token sequences") || parity_md.contains("| match |"));

    let dir = tmp_dir("pair");
    let files = write_outputs(&records, &analysis, &dir, "synthetic test").unwrap();
    assert_eq!(files.len(), 9);
    for name in [
        "results.csv",
        "primary-comparison.csv",
        "report.md",
        "parity.md",
        "prefill.svg",
        "decode.svg",
        "ttft.svg",
        "memory.svg",
        "sustained.svg",
    ] {
        let p = dir.join(name);
        let text = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(!text.is_empty());
        if name.ends_with(".svg") {
            assert!(text.starts_with("<?xml"), "{name}");
            assert!(text.contains("<svg"));
            assert!(text.contains("</svg>"));
        }
    }
    let sustained = std::fs::read_to_string(dir.join("sustained.svg")).unwrap();
    assert!(sustained.contains("<polyline"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn refuses_backend_mismatch_and_prints_reason() {
    let records = load(&[
        "synthetic_android.json",
        "synthetic_baremetal.json",
        "synthetic_mismatch_backend.json",
    ]);
    let analysis = analyze(&records);
    assert!(!analysis.refusals.is_empty());
    assert!(analysis
        .refusals
        .iter()
        .any(|r| r.reason.contains("backend differs")));
    let g = &analysis.groups[0];
    assert!(g.refusal.as_deref().unwrap().contains("backend differs"));
    let am = platform_metrics(&records, &g.android);
    let bm = platform_metrics(&records, &g.baremetal);
    let cmp = compare(g, &records, &am, &bm);
    assert!(cmp.status.starts_with("refused:"));
    assert!(cmp.speedup_decode.is_none());
    assert_eq!(cmp.parity.status, "N/A");
    let csv = render_csv(&records, &analysis);
    assert!(csv.contains("refused: backend differs"));
    assert!(
        render_markdown(&records, &analysis, "synthetic test").contains("**Comparison refused:**")
    );

    let dir = tmp_dir("backend");
    let out = Command::new(env!("CARGO_BIN_EXE_benchcmp"))
        .args([
            "--out",
            dir.to_str().unwrap(),
            "--title",
            "synthetic cli",
            fixture("synthetic_android.json").to_str().unwrap(),
            fixture("synthetic_baremetal.json").to_str().unwrap(),
            fixture("synthetic_mismatch_backend.json").to_str().unwrap(),
        ])
        .output()
        .expect("run benchcmp");
    assert!(out.status.success(), "{:?}", out);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("refusing to compare") && stdout.contains("backend differs"),
        "stdout: {stdout}"
    );
    assert!(dir.join("report.md").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn refuses_quantization_mismatch_between_groups() {
    let records = load(&["synthetic_android.json", "synthetic_mismatch_quant.json"]);
    let analysis = analyze(&records);
    assert_eq!(analysis.groups.len(), 2);
    assert!(analysis
        .refusals
        .iter()
        .any(|r| r.reason.contains("quantization differs")));
    for g in &analysis.groups {
        let am = platform_metrics(&records, &g.android);
        let bm = platform_metrics(&records, &g.baremetal);
        let cmp = compare(g, &records, &am, &bm);
        assert!(cmp.speedup_decode.is_none());
        assert!(cmp.status.starts_with("N/A"));
    }
}

#[test]
fn parity_reports_first_divergence() {
    let records = load(&[
        "synthetic_divergent_android.json",
        "synthetic_divergent_baremetal.json",
    ]);
    let analysis = analyze(&records);
    let g = &analysis.groups[0];
    let p = parity(&records, &g.android, &g.baremetal);
    assert_eq!(p.status, "diverge");
    assert_eq!(p.first_divergence, Some(2));
    assert_eq!(p.android_token, Some(12));
    assert_eq!(p.baremetal_token, Some(99));
    let parity_md = render_parity_md(&records, &analysis, "synthetic parity");
    assert!(parity_md.contains("| 2 | diverge |"));
    let csv = render_csv(&records, &analysis);
    assert!(csv.contains("diverge"));
}

#[test]
fn host_and_qemu_are_never_hardware() {
    let records = load(&["synthetic_host.json", "synthetic_qemu.json"]);
    let analysis = analyze(&records);
    for r in &records {
        assert!(!is_hardware_claim(r));
        let label = evidence_label(r);
        assert!(label.contains("NOT hardware"), "{label}");
    }
    let md = render_markdown(&records, &analysis, "synthetic evidence");
    assert!(md.contains("host-development"));
    assert!(md.contains("emulated"));
    assert!(md.contains("NOT hardware"));
    assert!(md.contains("not yet measured — physical device required"));
    assert!(!md.contains("speedup (bare metal / android): 1"));
    let csv = render_csv(&records, &analysis);
    assert!(csv.contains("N/A (missing android-hosted record)"));
    assert!(!csv.contains(",ok,"));
    let pcsv = render_primary_comparison_csv(&records, &analysis);
    let prow = pcsv.lines().nth(1).unwrap();
    assert!(prow.starts_with("not yet measured — physical device required,"));
    assert!(!prow.contains("ok") && prow.matches("n/a (not measured)").count() >= 20);

    // Even a mislabelled QEMU record is never a hardware claim.
    let mut r = records[1].clone();
    r.evidence = "physical-device".to_string();
    assert!(!is_hardware_claim(&r));
    assert!(evidence_label(&r).contains("NOT hardware"));
}

#[test]
fn primary_comparison_and_cross_platform_parity() {
    let base = &load(&["synthetic_android.json"])[0];
    let mut host = base.clone();
    host.source = "synthetic_host_platform.json".into();
    host.device = "SYNTHETIC host".into();
    host.boot_env = "macos-hosted".into();
    host.evidence = "host-development".into();
    host.backend = "host-backend".into();
    let mut emu = base.clone();
    emu.source = "synthetic_emulator.json".into();
    emu.device = "android-emulator".into();
    emu.boot_env = "android-hosted".into();
    emu.evidence = "emulated".into();
    emu.backend = "emulator-backend".into();
    let mut qemu = base.clone();
    qemu.source = "synthetic_qemu_platform.json".into();
    qemu.device = "qemu-virt".into();
    qemu.boot_env = "qemu-virt".into();
    qemu.evidence = "emulated".into();
    qemu.backend = "qemu-backend".into();
    let records = vec![host, emu, qemu];
    let analysis = analyze(&records);
    let md = render_markdown(&records, &analysis, "synthetic cross-platform");
    assert!(md.contains("not yet measured — physical device required"));
    assert!(md.contains("Cross-platform token parity"));
    let pmd = render_parity_md(&records, &analysis, "synthetic cross-platform");
    assert!(pmd.contains("not yet measured — physical device required"));
    let pcsv = render_primary_comparison_csv(&records, &analysis);
    let prow = pcsv.lines().nth(1).unwrap();
    assert!(prow.starts_with(
        "not yet measured — physical device required,n/a (not measured),n/a (not measured)"
    ));
    let groups = cross_platform_parity(&records);
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].status, "match");
    assert_eq!(groups[0].first_divergence, None);
    assert_eq!(groups[0].records.len(), 3);
    assert!(groups[0].records.iter().all(|r| r.token_count == Some(4)));

    let dir = tmp_dir("cross");
    let files = write_outputs(&records, &analysis, &dir, "synthetic cross").unwrap();
    assert_eq!(files.len(), 9);
    let pcsv_file = std::fs::read_to_string(dir.join("primary-comparison.csv")).unwrap();
    assert!(pcsv_file.contains("not yet measured — physical device required"));
    assert!(std::fs::read_to_string(dir.join("parity.md"))
        .unwrap()
        .contains("| match |"));
    let _ = std::fs::remove_dir_all(&dir);

    // Divergence is still reported across evidence levels.
    let mut records = load(&[
        "synthetic_divergent_android.json",
        "synthetic_divergent_baremetal.json",
    ]);
    records[0].source = "synthetic_a.json".into();
    records[1].source = "synthetic_b.json".into();
    records[0].evidence = "host-development".into();
    records[1].evidence = "emulated".into();
    let groups = cross_platform_parity(&records);
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].status, "diverge");
    assert_eq!(groups[0].first_divergence, Some(2));
    assert_eq!(groups[0].baseline_token, Some(12));
    assert_eq!(groups[0].other_token, Some(99));
}

#[test]
fn missing_runs_and_values_render_as_na() {
    let mut records = load(&["synthetic_android.json", "synthetic_baremetal.json"]);
    for r in &mut records {
        r.runs.clear();
        r.peak_engine_alloc_bytes = None;
    }
    let analysis = analyze(&records);
    let g = &analysis.groups[0];
    let am = platform_metrics(&records, &g.android);
    let bm = platform_metrics(&records, &g.baremetal);
    assert!(am.prefill_tok_s.is_none());
    assert!(am.decode_tok_s.is_none());
    let cmp = compare(g, &records, &am, &bm);
    assert_eq!(cmp.status, "refused: incomplete measured runs");
    assert!(cmp.speedup_decode.is_none());
    assert!(cmp.latency_reduction_ttft.is_none());
    assert_eq!(cmp.parity.status, "N/A");
    let csv = render_csv(&records, &analysis);
    assert!(csv.contains("N/A"));
    let md = render_markdown(&records, &analysis, "synthetic missing");
    assert!(md.contains("N/A"));
    let dir = tmp_dir("missing");
    let files = write_outputs(&records, &analysis, &dir, "synthetic missing").unwrap();
    assert_eq!(files.len(), 9);
    let sustained = std::fs::read_to_string(dir.join("sustained.svg")).unwrap();
    assert!(sustained.contains("n/a (not measured)"));
    let prefill = std::fs::read_to_string(dir.join("prefill.svg")).unwrap();
    assert!(prefill.contains("n/a (not measured)"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn roundtrip_benchmark_to_json_is_parsed_by_benchcmp() {
    use benchmark::{
        json::to_json, BenchConfig, BenchRecord, EnergyMethod, EvidenceLevel, RunMeasurement,
        SCHEMA_VERSION,
    };
    use inference_core::SamplerConfig;
    use platform_api::{BootEnvironment, CpuFeatures};

    let cfg = BenchConfig {
        prompt_tokens: vec![1, 7, 403, 900],
        output_tokens: 2,
        context_len: 128,
        workers: 4,
        warmup_runs: 1,
        measured_runs: 1,
        sampler: SamplerConfig {
            temperature: 0.75,
            top_k: 40,
            top_p: 0.9,
            seed: 42,
        },
        stop_at_eos: false,
        ui_enabled: true,
    };
    let cpu = CpuFeatures {
        neon: true,
        fp16: false,
        dotprod: true,
        i8mm: false,
        sve: false,
    };
    let rec = BenchRecord {
        schema_version: SCHEMA_VERSION,
        device: "roundtrip \"quoted\"\nline".to_string(),
        hardware_variant: Some("synthetic-roundtrip".to_string()),
        boot_env: BootEnvironment::AndroidHosted,
        firmware: Some("fw".to_string()),
        git_commit: "abcdef".to_string(),
        build_id: "0.1.0+gabcdef".to_string(),
        compiler: "rustc -V synthetic".to_string(),
        target_features: "neon,dotprod".to_string(),
        cpu_features: cpu,
        backend: "scalar".to_string(),
        model_sha256: "1".repeat(64),
        model_arch: "llama".to_string(),
        quantization: "q4_0".to_string(),
        prompt_sha256: benchmark::prompt_sha256(&cfg.prompt_tokens),
        config: cfg.clone(),
        model_load_ns: Some(1234),
        engine_init_ns: Some(567),
        weight_bytes: 4096,
        kv_cache_bytes: 2048,
        scratch_bytes: 512,
        peak_engine_alloc_bytes: Some(9999),
        system_available_bytes: None,
        runs: vec![RunMeasurement {
            prefill_ns: 100,
            ttft_ns: 150,
            token_latencies_ns: vec![20],
            generated: vec![5, 6],
            temperature_start_mc: None,
            temperature_end_mc: Some(41000),
            temperature_min_mc: Some(39000),
            temperature_max_mc: Some(41000),
            temperature_samples: 2,
            cpu_khz_start: None,
            cpu_khz_end: Some(2400000),
            cpu_khz_min: Some(2200000),
            cpu_khz_max: Some(2400000),
            cpu_khz_samples: 2,
            cancelled: false,
        }],
        energy_method: EnergyMethod::ExternalMeter,
        energy_boundary: Some("synthetic boundary".to_string()),
        energy_joules: Some(1.25),
        evidence: EvidenceLevel::PhysicalDevice,
        failure: None,
        provenance: benchmark::provenance::Provenance::all_unavailable("synthetic roundtrip"),
        workload: None,
        kv_type: None,
        prefill_batch: None,
        prefill_workers: None,
        decode_workers: None,
    };
    let text = to_json(&rec);
    let parsed = Record::from_json_str("roundtrip.json", &text).expect("benchcmp parses to_json");
    assert_eq!(parsed.schema_version, 2);
    assert_eq!(
        parsed.provenance.campaign_id.reason(),
        Some("synthetic roundtrip")
    );
    assert_eq!(parsed.device, rec.device);
    assert_eq!(parsed.boot_env, "android-hosted");
    assert_eq!(parsed.backend, "scalar");
    assert_eq!(parsed.model_sha256, rec.model_sha256);
    assert_eq!(parsed.prompt_sha256, rec.prompt_sha256);
    assert_eq!(parsed.config.prompt_tokens, cfg.prompt_tokens);
    assert_eq!(parsed.config.output_tokens, 2);
    assert_eq!(parsed.config.workers, 4);
    assert_eq!(parsed.config.sampler.temperature, 0.75);
    assert_eq!(parsed.config.sampler.top_k, 40);
    assert_eq!(parsed.config.sampler.top_p, 0.9);
    assert_eq!(parsed.config.sampler.seed, 42);
    assert_eq!(parsed.runs.len(), 1);
    assert_eq!(parsed.runs[0].token_latencies_ns, vec![20]);
    assert_eq!(parsed.runs[0].generated, vec![5, 6]);
    assert_eq!(parsed.runs[0].temperature_end_mc, Some(41000));
    assert_eq!(parsed.runs[0].cpu_khz_end, Some(2400000));
    assert_eq!(parsed.energy_method, "external-meter");
    assert_eq!(
        parsed.energy_boundary.as_deref(),
        Some("synthetic boundary")
    );
    assert_eq!(parsed.energy_joules, Some(1.25));
    assert_eq!(parsed.evidence, "physical-device");
    assert_eq!(parsed.failure, None);
    assert_eq!(parsed.cpu_features.neon, cpu.neon);
    assert_eq!(parsed.cpu_features.dotprod, cpu.dotprod);
}

#[test]
fn fail_on_refusal_exits_nonzero_but_still_writes_reports() {
    let android = fixture("synthetic_android.json");
    let baremetal = fixture("synthetic_baremetal.json");
    let mismatch = fixture("synthetic_mismatch_backend.json");

    // Default: a refused comparison is reported but the tool still succeeds.
    let dir = tmp_dir("refuse-default");
    let ok = Command::new(env!("CARGO_BIN_EXE_benchcmp"))
        .arg("--out")
        .arg(&dir)
        .arg(&android)
        .arg(&baremetal)
        .arg(&mismatch)
        .output()
        .expect("run benchcmp");
    assert!(ok.status.success(), "default run should succeed: {ok:?}");
    assert!(dir.join("report.md").exists());
    let _ = std::fs::remove_dir_all(&dir);

    // --fail-on-refusal: exit non-zero, but the reports are still written.
    let dir = tmp_dir("refuse-strict");
    let failed = Command::new(env!("CARGO_BIN_EXE_benchcmp"))
        .arg("--fail-on-refusal")
        .arg("--out")
        .arg(&dir)
        .arg(&android)
        .arg(&baremetal)
        .arg(&mismatch)
        .output()
        .expect("run benchcmp");
    assert!(
        !failed.status.success(),
        "should fail on refusal: {failed:?}"
    );
    assert!(
        String::from_utf8_lossy(&failed.stderr).contains("refused"),
        "stderr: {}",
        String::from_utf8_lossy(&failed.stderr)
    );
    assert!(
        dir.join("report.md").exists(),
        "reports should still be written on refusal"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn accepts_equals_form_long_options() {
    // GNU-style "--flag=value" must work the same as "--flag value".
    let dir = tmp_dir("equals");
    let out = Command::new(env!("CARGO_BIN_EXE_benchcmp"))
        .arg(format!("--out={}", dir.to_str().unwrap()))
        .arg("--title=synthetic equals")
        .arg(fixture("synthetic_android.json"))
        .arg(fixture("synthetic_baremetal.json"))
        .output()
        .expect("run benchcmp");
    assert!(out.status.success(), "{out:?}");
    let report = dir.join("report.md");
    assert!(report.exists(), "--out=DIR should be honoured");
    let text = std::fs::read_to_string(&report).unwrap();
    assert!(
        text.contains("synthetic equals"),
        "--title=VALUE should be honoured, report was: {text}"
    );
    let _ = std::fs::remove_dir_all(&dir);
}
