//! Renders synthetic TUI fixtures to dependency-free PPM files under
//! `target/tui-screens/`. Every fixture is visibly marked `SYNTHETIC FIXTURE`
//! in the image and uses the `-synthetic` filename suffix; all engine and
//! benchmark data here is deterministic demo data, never a measurement.
//!
//! Convert to PNG with `tools/ppm2png.py`.

use std::fs;
use std::path::{Path, PathBuf};

use compute::kv::KvCodec;
use inference_core::sampler::SamplerConfig;
use platform_api::{
    BootEnvironment, CoreInfo, CpuFeatures, CpuFrequency, CpuTopology, Framebuffer,
    FramebufferInfo, PixelFormat, PlatformInfo, Rect, WorkerPool, WorkerStat,
};
use telemetry::{History, InferenceMetrics, MemoryBreakdown, MemorySource};
use tui::app::{App, AppConfig, FontChoice, Screen};
use tui::context_memory::caps::HostFacts;
use tui::context_memory::config::{ArchKind, ContextConfig, ModelGeometry};
use tui::context_memory::metrics::ContextMetrics;
use tui::engine::{
    BenchRequest, BenchResult, BenchRunner, BenchStatus, ChatTokens, ContextPanel, Engine,
    EngineConfig, EngineError, EngineStats, EngineStep, ReconfigError, ReconfigOutcome,
};
use tui::input::{Gesture, UiAction};
use tui::layout::LayoutRequest;
use tui::render::{Theme, ThemeId};
use tui::screens::{Layout, LayoutOptions};

struct MemFb {
    info: FramebufferInfo,
    buf: Vec<u8>,
    presents: usize,
    last_dirty: Rect,
}

impl MemFb {
    fn new(width: u32, height: u32) -> Self {
        let info = FramebufferInfo {
            width,
            height,
            stride_bytes: width * 4,
            format: PixelFormat::Xrgb8888,
        };
        Self {
            buf: vec![0u8; (info.stride_bytes * height) as usize],
            info,
            presents: 0,
            last_dirty: Rect::default(),
        }
    }

    fn to_ppm(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity((self.info.width * self.info.height * 3) as usize + 32);
        out.extend_from_slice(
            format!("P6\n{} {}\n255\n", self.info.width, self.info.height).as_bytes(),
        );
        let stride = self.info.stride_bytes as usize;
        for y in 0..self.info.height as usize {
            let row = &self.buf[y * stride..];
            for x in 0..self.info.width as usize {
                let p = &row[x * 4..x * 4 + 4];
                out.push(p[2]);
                out.push(p[1]);
                out.push(p[0]);
            }
        }
        out
    }
}

impl Framebuffer for MemFb {
    fn info(&self) -> FramebufferInfo {
        self.info
    }

    fn pixels_mut(&mut self) -> &mut [u8] {
        &mut self.buf
    }

    fn present(&mut self, dirty: Rect) {
        self.presents += 1;
        self.last_dirty = dirty;
    }
}

const DEMO_REPLY: &[&str] = &[
    "NEON ",
    "is ",
    "the ",
    "ARM ",
    "SIMD ",
    "extension ",
    "used ",
    "by ",
    "the ",
    "scalar/quantized ",
    "matmul ",
    "kernels.",
];

const UNICODE_REPLY: &[&str] = &[
    "Box drawing: \u{250c}\u{2500}\u{252c}\u{2500}\u{2510} \u{2502} \u{2514}\u{2500}\u{2534}\u{2500}\u{2518}\n",
    "Punctuation: \u{201c}quoted\u{201d} \u{2014} dash \u{2026} ellipsis \u{2022} bullet\n",
    "Replacement glyph: \u{fffd} (U+FFFD) for unknown/malformed scalars\n",
    "CJK (with --features cjk): \u{4e2d}\u{6587} \u{65e5}\u{672c}\u{8a9e} \u{d55c}\u{ad6d}\u{c5b4}\n",
];

struct DemoEngine {
    active: bool,
    index: usize,
    reply: &'static [&'static str],
    config: EngineConfig,
    history_len: usize,
    stats: EngineStats,
}

impl DemoEngine {
    fn new() -> Self {
        let config = EngineConfig {
            context_len: 512,
            max_new_tokens: 64,
            workers: 4,
            backend: 0,
            sampler: SamplerConfig {
                temperature: 0.0,
                top_k: 0,
                top_p: 1.0,
                seed: 0,
            },
        };
        Self {
            active: false,
            index: 0,
            reply: DEMO_REPLY,
            config,
            history_len: 0,
            stats: EngineStats {
                context_limit: config.context_len,
                engine_memory_bytes: Some(3 * 1024 * 1024),
                kv_cache_bytes: Some(1024 * 1024),
                scratch_bytes: Some(2 * 1024 * 1024),
                weight_bytes: Some(512 * 1024 * 1024),
                ..EngineStats::default()
            },
        }
    }
}

impl Engine for DemoEngine {
    /// Made-up shape and counts, so that the Context screen has a fixture.
    fn context_panel(&self) -> Option<ContextPanel> {
        Some(ContextPanel {
            geometry: ModelGeometry {
                arch: ArchKind::Llama,
                attn_layers: 30,
                heads: 9,
                kv_heads: 3,
                head_dim: 64,
                rope_dims: 64,
                native_context: 8192,
                recurrent_bytes: 0,
                sliding_window: None,
                weights_bytes: 90 << 20,
                paged_weights: false,
            },
            host: HostFacts {
                free_ram: 2 << 30,
                ..HostFacts::default()
            },
            free_ram_measured: true,
            native: KvCodec::F16,
            config: {
                let mut c = ContextConfig::default();
                c.params.requested_tokens = 2048;
                c
            },
            fit: None,
            metrics: ContextMetrics {
                logical_tokens: 512,
                native_context: 8192,
                attention_slots: 512,
                exact_tokens: 512,
                window_bytes: 12 << 20,
                ..ContextMetrics::default()
            },
            history_tokens: 512,
            context_limit: 2048,
            lost: false,
        })
    }

    fn chat_tokens(&self) -> Option<ChatTokens> {
        Some(ChatTokens::default())
    }

    fn check_chat(&self, _tokens: &ChatTokens) -> Result<(), EngineError> {
        Ok(())
    }

    fn start(&mut self, prompt: &str, _now_ns: u64) -> Result<(), EngineError> {
        if self.active {
            return Err(EngineError::Busy);
        }
        if prompt.is_empty() {
            return Err(EngineError::EmptyInput);
        }
        self.active = true;
        self.index = 0;
        self.reply = if prompt.to_ascii_lowercase().contains("unicode") {
            UNICODE_REPLY
        } else {
            DEMO_REPLY
        };
        self.stats.context_used = prompt.chars().count();
        self.stats.generated_tokens = 0;
        self.stats.ttft_ms = None;
        self.stats.prefill_tok_s = None;
        self.stats.decode_tok_s = None;
        Ok(())
    }

    fn step(&mut self, _now_ns: u64) -> EngineStep {
        if !self.active {
            return EngineStep::Idle;
        }
        if self.index >= self.reply.len() {
            self.active = false;
            self.history_len = self.stats.context_used;
            return EngineStep::Done;
        }
        let text = self.reply[self.index];
        self.index += 1;
        self.stats.generated_tokens = self.index;
        self.stats.context_used += 1;
        // Synthetic demo numbers, clearly marked SYNTHETIC FIXTURE in output.
        self.stats.prefill_tok_s = Some(88.0);
        self.stats.decode_tok_s = Some(9.0 + (self.index % 5) as f32);
        self.stats.ttft_ms = Some(21.0);
        EngineStep::Token(text.into())
    }

    fn cancel(&mut self) {
        self.active = false;
        self.stats.context_used = 0;
    }

    fn reset(&mut self) {
        self.active = false;
        self.index = 0;
        self.history_len = 0;
        self.stats.context_used = 0;
        self.stats.generated_tokens = 0;
    }

    fn stats(&self) -> EngineStats {
        self.stats
    }

    fn backends(&self) -> &[&'static str] {
        &["scalar", "aarch64-neon-dotprod"]
    }

    fn config(&self) -> Option<EngineConfig> {
        Some(self.config)
    }

    fn reconfigure(&mut self, next: &EngineConfig) -> Result<ReconfigOutcome, ReconfigError> {
        if self.active {
            return Err(ReconfigError::Busy);
        }
        if next.context_len < self.history_len {
            return Err(ReconfigError::WouldDiscardHistory);
        }
        self.config = *next;
        self.stats.context_limit = next.context_len;
        Ok(ReconfigOutcome::Applied)
    }

    fn chat_template(&self) -> &'static str {
        "demo-chat"
    }

    fn metrics(&self, out: &mut InferenceMetrics) {
        let s = self.stats;
        out.prefill_tok_s = s.prefill_tok_s;
        out.decode_tok_s = s.decode_tok_s;
        out.e2e_tok_s = s.decode_tok_s.map(|v| v * 0.8);
        out.ttft_ms = s.ttft_ms;
        out.itl_p50_ms = s.decode_tok_s.map(|v| 1000.0 / v.max(0.1));
        out.itl_p95_ms = s.decode_tok_s.map(|v| 1300.0 / v.max(0.1));
        out.generated_tokens = s.generated_tokens as u32;
        out.context_used = s.context_used as u32;
        out.context_limit = self.config.context_len as u32;
        out.active_workers = self.config.workers as u32;
    }
}

struct DemoRunner {
    calls: usize,
}

impl DemoRunner {
    fn new() -> Self {
        Self { calls: 0 }
    }
}

impl BenchRunner for DemoRunner {
    fn start(&mut self, _request: &BenchRequest) -> Result<(), String> {
        self.calls = 0;
        Ok(())
    }

    fn step(&mut self, _now_ns: u64) -> BenchStatus {
        self.calls += 1;
        if self.calls >= 3 {
            BenchStatus::Finished(BenchResult {
                record_json: String::from("{\"schema_version\":1,\"demo\":true,\"synthetic\":true}"),
                summary: String::from(
                    "SYNTHETIC DEMO RESULT (not a measurement)\nevidence: demo fixture only\nprefill: N/A (synthetic fixture)\nttft: N/A (synthetic fixture)\ndecode: N/A (synthetic fixture)",
                ),
            })
        } else {
            BenchStatus::Running {
                completed: self.calls,
                total: 3,
                phase: String::from("synthetic demo"),
            }
        }
    }

    fn cancel(&mut self) {}
}

struct DemoLogSink;

impl platform_api::ResultSink for DemoLogSink {
    fn export(&mut self, _name: &str, _data: &[u8]) -> bool {
        true
    }

    fn last_export_status(&self) -> Option<&str> {
        Some("synthetic fixture: not saved")
    }
}

// Synthetic fixture sources (visible SYNTHETIC FIXTURE marker in every image).
struct DemoPool;
impl WorkerPool for DemoPool {
    fn workers(&self) -> usize {
        4
    }
    fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        for i in 0..n {
            f(i);
        }
    }
    fn worker_stats(&self, out: &mut [WorkerStat]) -> usize {
        let n = out.len().min(4);
        for (i, slot) in out.iter_mut().enumerate().take(n) {
            let active = i == 0 || i == 1;
            let busy = if active {
                80_000_000 + i as u64 * 5_000_000
            } else {
                45_000_000
            };
            let wait = if active { 20_000_000 } else { 55_000_000 };
            *slot = WorkerStat {
                worker: i as u16,
                cpu: Some(i as u16),
                runs: 12,
                tasks: 48,
                busy_ns: Some(busy),
                wait_ns: Some(wait),
                dispatch_ns: (i == 0).then_some(1_500_000),
                active,
            };
        }
        n
    }
}
struct DemoTopology;
impl CpuTopology for DemoTopology {
    fn cores(&self, out: &mut [CoreInfo]) -> usize {
        let parts = [
            "Cortex-A76 (demo)",
            "Cortex-A76 (demo)",
            "Cortex-A55 (demo)",
            "Cortex-A55 (demo)",
        ];
        let n = out.len().min(4);
        for (i, slot) in out.iter_mut().enumerate().take(n) {
            *slot = CoreInfo {
                cpu: i as u16,
                mpidr: Some(i as u64),
                cluster: Some((i >= 2) as u16),
                part: Some(parts[i]),
                max_khz: Some(if i >= 2 { 1_800_000 } else { 2_419_200 }),
            };
        }
        n
    }
}
struct DemoFreq;
impl CpuFrequency for DemoFreq {
    fn current_khz(&self, cpu: usize) -> Option<u32> {
        (cpu == 0).then_some(1_900_000)
    }
}
struct DemoMemory;
impl MemorySource for DemoMemory {
    fn fill_memory(&self, out: &mut MemoryBreakdown) {
        out.framebuffer_bytes = Some(10 * 1024 * 1024);
        out.kernel_runtime_bytes = Some(512 * 1024);
        out.firmware_reserved_bytes = Some(64 * 1024);
        out.heap_free_bytes = Some(800 * 1024 * 1024);
        out.heap_total_bytes = Some(1024 * 1024 * 1024);
    }
}
static DEMO_POOL: DemoPool = DemoPool;
static DEMO_TOPO: DemoTopology = DemoTopology;
static DEMO_FREQ: DemoFreq = DemoFreq;
static DEMO_MEMORY: DemoMemory = DemoMemory;

fn platform() -> PlatformInfo {
    PlatformInfo {
        device: "qemu-virt (synthetic fixture)",
        boot_env: BootEnvironment::QemuVirt,
        cpu_features: CpuFeatures {
            neon: true,
            fp16: true,
            dotprod: true,
            i8mm: false,
            sve: false,
        },
        cpu_count: 4,
        ram_total_bytes: Some(1024 * 1024 * 1024),
    }
}

fn demo_app() -> App {
    let mut cfg = AppConfig::new(
        platform(),
        Box::new(DemoEngine::new()),
        Box::new(DemoRunner::new()),
    );
    cfg.backend_name = String::from("scalar");
    cfg.engine_version = String::from("0.1.0-synthetic-fixture");
    cfg.model_name = String::from("demo-model.gguf (SYNTHETIC)");
    cfg.model_quant = Some(String::from("Q4_0"));
    cfg.models = vec![
        String::from("demo-model.gguf (SYNTHETIC)"),
        String::from("second-demo.gguf (SYNTHETIC)"),
    ];
    cfg.memory_map = vec![
        String::from("0x40000000-0x7fffffff RAM 1 GiB (synthetic example)"),
        String::from("0x09020000-0x09020017 fw_cfg MMIO (QEMU virt)"),
    ];
    cfg.initial_log = vec![String::from(
        "boot: synthetic fixture configuration (not measurements)",
    )];
    cfg.result_sink = Some(Box::new(DemoLogSink));
    cfg.worker_pool = Some(&DEMO_POOL);
    cfg.cpu_topology = Some(&DEMO_TOPO);
    cfg.cpu_frequency = Some(&DEMO_FREQ);
    cfg.memory_source = Some(&DEMO_MEMORY);
    cfg.synthetic_fixture = true;
    cfg.store_host = Some(Box::new(tui::storage::RamHost::new()));
    App::new(cfg)
}

fn target_dir() -> PathBuf {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let workspace_target = manifest.join("../../target/tui-screens");
    if workspace_target.parent().is_some_and(|p| p.exists()) {
        workspace_target
    } else {
        PathBuf::from("target/tui-screens")
    }
}

fn write_ppm(dir: &Path, name: &str, fb: &MemFb) -> String {
    let path = dir.join(format!("{}-synthetic.ppm", name));
    fs::write(&path, fb.to_ppm()).expect("write ppm");
    path.display().to_string()
}

fn tick(app: &mut App, now: &mut u64, count: usize) {
    for _ in 0..count {
        app.tick(*now);
        *now += 600_000_000;
    }
}

fn send_prompt(app: &mut App, now: &mut u64, prompt: &str, ticks: usize) {
    app.navigate(Screen::Chat);
    for ch in prompt.chars() {
        app.on_action(UiAction::Insert(ch));
    }
    app.on_action(UiAction::Submit);
    tick(app, now, ticks);
}

fn render_chat(width: u32, height: u32, theme: Option<ThemeId>, dir: &Path, name: &str) -> String {
    let mut app = demo_app();
    if let Some(id) = theme {
        app.set_theme(id);
    }
    let mut fb = MemFb::new(width, height);
    let mut now = 5_000_000_000u64;
    tick(&mut app, &mut now, 1);
    send_prompt(&mut app, &mut now, "Explain ARM NEON in one line.", 16);
    app.set_telemetry_expanded(true);
    app.render(&mut fb);
    write_ppm(dir, name, &fb)
}

fn render_chat_landscape(dir: &Path) -> String {
    let mut app = demo_app();
    let mut fb = MemFb::new(2400, 1080);
    let mut now = 5_000_000_000u64;
    tick(&mut app, &mut now, 1);
    send_prompt(&mut app, &mut now, "Explain ARM NEON in one line.", 16);
    app.on_action(UiAction::ToggleKeyboard);
    app.render(&mut fb);
    write_ppm(dir, "chat-landscape-split-2400x1080", &fb)
}

/// The chat with no panel open, a long prompt being typed, and the saved chats.
fn render_history(dir: &Path) -> Vec<String> {
    let mut app = demo_app();
    let mut now = 5_000_000_000u64;
    tick(&mut app, &mut now, 1);
    for prompt in [
        "Explain ARM NEON in one line.",
        "What is a page table?",
        "Write a short poem about a phone that runs its own model",
    ] {
        send_prompt(&mut app, &mut now, "/new", 1);
        send_prompt(&mut app, &mut now, prompt, 16);
        send_prompt(&mut app, &mut now, "And in other words?", 16);
    }
    for ch in "A longer question that does not fit on one line, so the box grows \
               with it instead of scrolling sideways."
        .chars()
    {
        app.on_action(UiAction::Insert(ch));
    }
    let mut out = Vec::new();
    for (w, h) in [(1080, 2400), (2400, 1080)] {
        let mut fb = MemFb::new(w, h);
        app.navigate(Screen::Chat);
        app.render(&mut fb);
        out.push(write_ppm(dir, &format!("chat-typing-{w}x{h}"), &fb));
        app.navigate(Screen::History);
        app.render(&mut fb);
        out.push(write_ppm(dir, &format!("history-{w}x{h}"), &fb));
    }
    out
}

fn render_benchmark(dir: &Path) -> String {
    let mut app = demo_app();
    let mut fb = MemFb::new(1080, 2400);
    let mut now = 5_000_000_000u64;
    tick(&mut app, &mut now, 1);
    app.navigate(Screen::Benchmark);
    app.on_action(UiAction::Submit);
    tick(&mut app, &mut now, 4);
    app.render(&mut fb);
    write_ppm(dir, "benchmark-portrait-1080x2400", &fb)
}

fn render_system(dir: &Path) -> String {
    let mut app = demo_app();
    let mut fb = MemFb::new(1080, 2400);
    let mut now = 5_000_000_000u64;
    tick(&mut app, &mut now, 1);
    send_prompt(&mut app, &mut now, "Explain ARM NEON in one line.", 16);
    app.navigate(Screen::System);
    app.render(&mut fb);
    write_ppm(dir, "system-portrait-1080x2400", &fb)
}

fn render_context(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    for (width, height, shape) in [(1080, 2400, "portrait"), (1024, 768, "landscape")] {
        for section in ["Overview", "Technology"] {
            let mut app = demo_app();
            let mut fb = MemFb::new(width, height);
            app.navigate(Screen::System);
            for name in ["system_context", &format!("context_Section({section})")] {
                app.render(&mut fb);
                let at = app.debug_hit_lines().into_iter().find_map(|line| {
                    let mut f = line.rsplitn(5, ' ');
                    let n = |s: Option<&str>| s?.parse::<u32>().ok();
                    let (h, w, y, x) = (n(f.next())?, n(f.next())?, n(f.next())?, n(f.next())?);
                    (f.next()? == format!("HIT {name}")).then_some((x + w / 2, y + h / 2))
                });
                let (x, y) = at.expect("a button of the Context screen");
                app.on_gesture(Gesture::Tap { x, y });
            }
            app.render(&mut fb);
            let name = format!("context-{section}-{shape}-{width}x{height}").to_lowercase();
            out.push(write_ppm(dir, &name, &fb));
        }
    }
    out
}

fn render_config(dir: &Path) -> String {
    let mut app = demo_app();
    let mut fb = MemFb::new(1080, 2400);
    let mut now = 5_000_000_000u64;
    tick(&mut app, &mut now, 1);
    // Exercise a real reconfigure outcome for the fixture screen.
    app.navigate(Screen::Config);
    // Move selection to context length and adjust once via keyboard action.
    for _ in 0..4 {
        app.on_action(UiAction::ScrollDown);
    }
    app.on_action(UiAction::CursorRight);
    app.render(&mut fb);
    write_ppm(dir, "config-portrait-1080x2400", &fb)
}

fn render_unicode(dir: &Path) -> Vec<String> {
    let mut out = Vec::new();
    let mut app = demo_app();
    let mut fb = MemFb::new(1080, 2400);
    let mut now = 5_000_000_000u64;
    tick(&mut app, &mut now, 1);
    send_prompt(&mut app, &mut now, "Show Unicode rendering", 12);
    app.render(&mut fb);
    let name = if cfg!(feature = "cjk") {
        "unicode-cjk-portrait-1080x2400"
    } else {
        "unicode-portrait-1080x2400"
    };
    out.push(write_ppm(dir, name, &fb));
    out
}

fn main() {
    let dir = target_dir();
    fs::create_dir_all(&dir).expect("create target/tui-screens");
    let mut writes = vec![
        render_chat(1080, 2400, None, &dir, "chat-portrait-1080x2400"),
        render_chat_landscape(&dir),
        render_benchmark(&dir),
        render_system(&dir),
        render_config(&dir),
    ];
    for id in ThemeId::ALL {
        let name = format!("theme-{}-chat-1080x2400", id.name().replace(' ', "-"));
        writes.push(render_chat(1080, 2400, Some(id), &dir, &name));
    }
    writes.extend(render_history(&dir));
    writes.extend(render_unicode(&dir));
    writes.extend(render_context(&dir));

    // Keep the layout helper/types referenced (compile-time check that the
    // example and the public layout API agree).
    let _ = LayoutRequest::new(1080, 2400, 16, 32, 108);
    let info = FramebufferInfo {
        width: 1080,
        height: 2400,
        stride_bytes: 1080 * 4,
        format: PixelFormat::Xrgb8888,
    };
    let _ = Layout::build(
        info,
        FontChoice::Auto,
        Theme::get(ThemeId::PhosphorGreen),
        &LayoutOptions::default(),
    );
    let _ = History::default();

    for path in writes {
        println!("{}", path);
    }
}
