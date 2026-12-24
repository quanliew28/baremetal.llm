//! Platform-independent benchmark runner, versioned result schema (JSON) and
//! the common instrumented allocator used by *every* edition so engine
//! memory numbers are comparable.
//!
//! `no_std + alloc`. The only `unsafe` is the `GlobalAlloc` forwarding in
//! [`alloc_counter`], inventoried in `docs/unsafe-inventory.md`.
//!
//! OWNER: Agent F. Breaking schema changes require bumping [`SCHEMA_VERSION`];
//! optional additive fields keep v2 records valid as long as old records load.
#![no_std]

extern crate alloc;

pub mod alloc_counter;
pub mod brake;
pub mod governor;
pub mod json;
#[cfg(test)]
mod phone_sim;
#[cfg(test)]
mod phone_sim_tests;
pub mod prompt;
pub mod provenance;
pub mod result_frame;
pub mod runner;
pub mod sha256;
pub mod stats;
pub mod thermal_gate;
pub mod thermal_guard;
pub mod validate;

use alloc::string::String;
use alloc::vec::Vec;
use platform_api::{BootEnvironment, CpuFeatures};

/// SHA-256 (lowercase hex) of the prompt tokens encoded as little-endian `u32`.
pub fn prompt_sha256(tokens: &[u32]) -> String {
    sha256::hex(&sha256::prompt_digest(tokens))
}

/// Git commit captured at build time by `build.rs` (`"unknown"` if unavailable).
pub fn git_commit() -> &'static str {
    env!("BMLLM_GIT_COMMIT")
}

/// `rustc -V` output captured at build time by `build.rs`.
pub fn compiler_version() -> &'static str {
    env!("BMLLM_RUSTC_VERSION")
}

/// Build identifier captured at build time (`<version>+g<commit12>-<profile>`).
pub fn build_id() -> &'static str {
    env!("BMLLM_BUILD_ID")
}

/// Version of the JSON schema in `docs/benchmark-schema.md`.
/// v2 adds the explicit `provenance` block (plus additive optional fields such
/// as `workload` and the Phase 20 H3 provenance fields); v1 records remain
/// loadable.
pub const SCHEMA_VERSION: u32 = 2;

/// How trustworthy a record is. Never upgrade a record's evidence level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvidenceLevel {
    /// Host development machine (macOS/x86-64).
    HostDevelopment,
    /// Emulated (QEMU): functional only, timings are not hardware claims.
    Emulated,
    /// Measured on the physical target device.
    PhysicalDevice,
}

impl EvidenceLevel {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HostDevelopment => "host-development",
            Self::Emulated => "emulated",
            Self::PhysicalDevice => "physical-device",
        }
    }
}

/// Environment classification recorded in the provenance block (Phase 20 H3).
///
/// Exactly these five values are valid; `evidence_classification` is retained
/// for legacy schema-v2 records and cannot distinguish an Android userspace run
/// on a physical device from a bare-metal run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnvironmentClass {
    HostDevelopment,
    AndroidEmulator,
    AndroidPhysicalUserspace,
    QemuBareMetal,
    PhysicalBareMetal,
}

impl EnvironmentClass {
    pub const ALL: [Self; 5] = [
        Self::HostDevelopment,
        Self::AndroidEmulator,
        Self::AndroidPhysicalUserspace,
        Self::QemuBareMetal,
        Self::PhysicalBareMetal,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::HostDevelopment => "host_development",
            Self::AndroidEmulator => "android_emulator",
            Self::AndroidPhysicalUserspace => "android_physical_userspace",
            Self::QemuBareMetal => "qemu_bare_metal",
            Self::PhysicalBareMetal => "physical_bare_metal",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "host_development" => Some(Self::HostDevelopment),
            "android_emulator" => Some(Self::AndroidEmulator),
            "android_physical_userspace" => Some(Self::AndroidPhysicalUserspace),
            "qemu_bare_metal" => Some(Self::QemuBareMetal),
            "physical_bare_metal" => Some(Self::PhysicalBareMetal),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnergyMethod {
    NotMeasured,
    /// Android BatteryManager counters: supplementary evidence only.
    AndroidBatteryTelemetry,
    /// Calibrated external meter; boundary described in `energy_boundary`.
    ExternalMeter,
}

/// Fixed-work benchmark configuration, identical across editions.
#[derive(Clone, Debug, PartialEq)]
pub struct BenchConfig {
    /// Pre-tokenized prompt (identical token ids on all platforms).
    pub prompt_tokens: Vec<u32>,
    pub output_tokens: usize,
    pub context_len: usize,
    pub workers: usize,
    pub warmup_runs: usize,
    pub measured_runs: usize,
    /// Greedy by default for parity; sampling settings recorded verbatim.
    pub sampler: inference_core::SamplerConfig,
    /// Stop at EOS (`false` for fixed-work runs: always emit `output_tokens`).
    pub stop_at_eos: bool,
    /// `true` when the UI is rendering during the run.
    pub ui_enabled: bool,
}

/// Measurements of one repetition. Times in nanoseconds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RunMeasurement {
    pub prefill_ns: u64,
    pub ttft_ns: u64,
    /// Per generated token decode latency.
    pub token_latencies_ns: Vec<u64>,
    pub generated: Vec<u32>,
    pub temperature_start_mc: Option<i32>,
    pub temperature_end_mc: Option<i32>,
    /// Minimum/maximum of all valid thermal samples taken during the run
    /// (start, intermediate steps, end); `None` when no sample was available.
    pub temperature_min_mc: Option<i32>,
    pub temperature_max_mc: Option<i32>,
    /// Number of valid thermal samples contributing to the min/max.
    pub temperature_samples: u32,
    pub cpu_khz_start: Option<u32>,
    pub cpu_khz_end: Option<u32>,
    /// Minimum/maximum of all CPU frequency samples taken during the run.
    pub cpu_khz_min: Option<u32>,
    pub cpu_khz_max: Option<u32>,
    /// Number of valid frequency samples contributing to the min/max.
    pub cpu_khz_samples: u32,
    pub cancelled: bool,
}

impl RunMeasurement {
    /// Folds one in-run sample pair into the min/max/sample accumulators.
    /// `None` readings are ignored (never coerced to zero).
    pub fn record_sample(&mut self, temperature_mc: Option<i32>, cpu_khz: Option<u32>) {
        if let Some(temp) = temperature_mc {
            self.temperature_min_mc =
                Some(self.temperature_min_mc.map_or(temp, |prev| prev.min(temp)));
            self.temperature_max_mc =
                Some(self.temperature_max_mc.map_or(temp, |prev| prev.max(temp)));
            self.temperature_samples = self.temperature_samples.saturating_add(1);
        }
        if let Some(khz) = cpu_khz {
            self.cpu_khz_min = Some(self.cpu_khz_min.map_or(khz, |prev| prev.min(khz)));
            self.cpu_khz_max = Some(self.cpu_khz_max.map_or(khz, |prev| prev.max(khz)));
            self.cpu_khz_samples = self.cpu_khz_samples.saturating_add(1);
        }
    }
}

/// Workload descriptor recorded by the Phase 18 harness (additive schema field).
/// Every field is optional: older producers emit `null` and readers treat a
/// missing block as `None`. The comparable work identity stays in
/// `model_sha256`, `quantization`, `config.prompt_tokens`, `config.context_len`
/// and `config.output_tokens`; this block carries the harness controls
/// (runner variant, affinity, load temperature, preconditions).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Workload {
    pub name: Option<String>,
    pub runner: Option<String>,
    pub variant: Option<String>,
    pub affinity: Option<String>,
    /// `"cold"` or `"warm"`.
    pub load_mode: Option<String>,
    pub thermal_precondition: Option<String>,
    pub battery_precondition: Option<String>,
}

/// One complete result file (schema v2).
#[derive(Clone, Debug, PartialEq)]
pub struct BenchRecord {
    pub schema_version: u32,
    pub device: String,
    pub hardware_variant: Option<String>,
    pub boot_env: BootEnvironment,
    pub firmware: Option<String>,
    pub git_commit: String,
    pub build_id: String,
    pub compiler: String,
    pub target_features: String,
    pub cpu_features: CpuFeatures,
    pub backend: String,
    pub model_sha256: String,
    pub model_arch: String,
    pub quantization: String,
    pub prompt_sha256: String,
    pub config: BenchConfig,
    pub model_load_ns: Option<u64>,
    /// `Session::new` time of the first run, ns; `null` when not measured.
    pub engine_init_ns: Option<u64>,
    pub weight_bytes: u64,
    pub kv_cache_bytes: u64,
    pub scratch_bytes: u64,
    pub peak_engine_alloc_bytes: Option<u64>,
    pub system_available_bytes: Option<u64>,
    pub runs: Vec<RunMeasurement>,
    pub energy_method: EnergyMethod,
    pub energy_boundary: Option<String>,
    pub energy_joules: Option<f64>,
    pub evidence: EvidenceLevel,
    /// `None` on success; otherwise a short failure description.
    pub failure: Option<String>,
    /// Schema-v2 explicit provenance block.
    pub provenance: provenance::Provenance,
    /// Additive Phase 18 workload descriptor; `None` for legacy records.
    pub workload: Option<Workload>,
    /// The K/V cache type (`f32`, `f16`, `q8_0`). This and the next three are
    /// additive: `None` where the producer does not know, and older readers
    /// ignore them.
    pub kv_type: Option<String>,
    /// Prompt tokens the session computes at once.
    pub prefill_batch: Option<u32>,
    /// Threads reading the prompt, the caller included.
    pub prefill_workers: Option<u32>,
    /// Threads writing the reply.
    pub decode_workers: Option<u32>,
}
