//! Application state machine, input handling and dirty-region rendering.
//! OWNER: Agent A (Wave 2 integration).

use crate::commands::{self, Command};
use crate::engine::{
    BenchRequest, BenchRunner, BenchStatus, CancelOutcome, Engine, EngineConfig, EngineError,
    EngineStats, EngineStep, EngineStep::*, ReconfigError, ReconfigOutcome, StepSignal,
};
use crate::files_host::{DiskWish, FilesHost};
use crate::input::{
    ConfirmGesture, ConfirmOutcome, Gesture, KeyCap, PhysicalKeyboardState, UiAction,
    VirtualKeyboard, CONFIRM_TIMEOUT_NS,
};
pub use crate::model_host::ModelState;
use crate::model_host::{
    IntegrityState, LoadStep, ModelDetails, ModelErrorKind, ModelHost, ModelHostError,
    ModelListing, ModelSlot, SelectConfig, SelectedModel, VerifyStep,
};
use crate::power::{self, Heat, Profile, ScreenIdle, ScreenLevel};
use crate::render::{intersect, Canvas, TextGrid, Theme, ThemeId};
use crate::screens::{self, Layout, LayoutOptions};
use crate::storage::{self, StorageSnapshot, StoreHost};
mod api;
mod camera;
mod files;
mod guest;
mod history;
pub mod job;
pub(crate) mod settings;
#[cfg(feature = "tune")]
pub mod tune;
mod web;
pub(crate) mod wifi;

pub use api::{ApiHead, ApiPart, JobId};
pub(crate) use history::Resume;

use alloc::boxed::Box;
use alloc::collections::VecDeque;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use inference_core::chat::ChatTemplate;
use inference_core::sampler::SamplerConfig;
use platform_api::{
    Clock, CpuFrequency, CpuTopology, Framebuffer, FramebufferInfo, PlatformInfo, Rect, ResultSink,
    ThermalSensor, TouchPhase, WorkerPool,
};
use telemetry::{
    CoreView, History, InferenceMetrics, MemoryBreakdown, MemorySource, PlatformSources,
    ProfileSnapshot, Sampler, Snapshot, ThermalMetrics, MAX_CORES,
};

const LOG_CAPACITY: usize = 128;
const TITLE_CHARS: usize = 64;
const TRANSCRIPT_CAPACITY: usize = 1024;
const HISTORY_ROWS: usize = 512;
/// A touch that began this soon after Send is not a Stop: the two share a
/// button.
const STOP_GUARD_NS: u64 = 400_000_000;

/// Top-level persistent navigation tabs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Screen {
    Chat,
    Benchmark,
    System,
    Config,
    /// The saved chats, opened from Chat.
    History,
}

impl Screen {
    pub const ALL: [Self; 5] = [
        Self::Chat,
        Self::Benchmark,
        Self::System,
        Self::Config,
        Self::History,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Benchmark => "benchmark",
            Self::System => "system",
            Self::Config => "config",
            Self::History => "history",
        }
    }
}

/// System tab sub-view (old Home/Diagnostics folded in, plus Phase 17
/// Models and Storage management).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SystemView {
    Overview,
    Diagnostics,
    Models,
    Storage,
    /// Only when the platform shares files.
    Files,
    /// Only when the boot asked for Wi-Fi.
    Wifi,
    /// Only when the engine can change its context mode.
    Context,
}

impl SystemView {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Overview => "overview",
            Self::Diagnostics => "diagnostics",
            Self::Models => "models",
            Self::Storage => "storage",
            Self::Files => "files",
            Self::Wifi => "wifi",
            Self::Context => "context",
        }
    }
}

/// Font size selection in Config.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FontChoice {
    Auto,
    Small,
    Large,
}

impl FontChoice {
    pub const ALL: [Self; 3] = [Self::Auto, Self::Small, Self::Large];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Small => "8x16",
            Self::Large => "16x32",
        }
    }

    fn cycle(self, delta: i32) -> Self {
        let order = Self::ALL;
        let pos = order.iter().position(|&f| f == self).unwrap_or(0) as i32;
        let next = (pos + delta).rem_euclid(order.len() as i32) as usize;
        order[next]
    }
}

/// Every adjustable setting (engine, UI, thermal pacing or benchmark).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Setting {
    Temperature,
    TopK,
    TopP,
    Seed,
    ContextLen,
    MaxNewTokens,
    Workers,
    Backend,
    Theme,
    Font,
    TelemetryRefresh,
    PacingInterval,
    KeyboardLargeTargets,
    SplitPane,
    BenchModel,
    WarmupRuns,
    MeasuredRuns,
    PromptTokens,
    OutputTokens,
    StopAtEos,
    UiEnabled,
    /// Qwen3.5 reasoning ("thinking") chat turns; session-only, not
    /// persisted (the settings record format is unchanged).
    Thinking,
    /// Qwen3.5 history policy (Phase 20 D3): keep generated turns, or
    /// replay a template-rendered history; session-only like `Thinking`.
    ThinkingHistory,
    /// A [`Profile`]: sets workers, screen blank and telemetry refresh.
    PowerProfile,
    /// Minutes without input before the picture dims; twice that, black.
    ScreenBlank,
    /// Whether other programs may use the model, with a key; session-only.
    Api,
}

/// User-adjustable settings. Engine fields are desired/pending values; the
/// active values are read from `Engine::config()` and shown separately.
#[derive(Clone, Debug, PartialEq)]
pub struct Settings {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    pub context_len: usize,
    pub max_new_tokens: usize,
    pub workers: usize,
    pub backend: usize,
    pub font: FontChoice,
    pub theme: ThemeId,
    pub telemetry_refresh_ms: u32,
    pub pacing_interval_s: u32,
    /// 0: the picture is never dimmed or blanked.
    pub screen_minutes: u32,
    pub keyboard_large_targets: bool,
    pub split_pane: bool,
    pub bench_model: usize,
    pub warmup_runs: usize,
    pub measured_runs: usize,
    pub prompt_tokens: usize,
    pub output_tokens: usize,
    pub stop_at_eos: bool,
    pub ui_enabled: bool,
    /// Thinking mode for models that support it (session-only).
    pub thinking: bool,
    /// `ThinkingHistory::TemplateCompatible` when true (session-only).
    pub template_history: bool,
    /// Other programs may use the model (session-only).
    pub api: bool,
}

impl Settings {
    fn engine_config(&self) -> EngineConfig {
        EngineConfig {
            context_len: self.context_len,
            max_new_tokens: self.max_new_tokens,
            workers: self.workers,
            backend: self.backend,
            sampler: self.sampler_config(),
        }
    }

    pub fn default_for(platform: &PlatformInfo) -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
            context_len: 512,
            max_new_tokens: 64,
            workers: platform.cpu_count.max(1),
            backend: 0,
            font: FontChoice::Auto,
            theme: ThemeId::PhosphorGreen,
            telemetry_refresh_ms: 500,
            pacing_interval_s: 60,
            screen_minutes: 0,
            keyboard_large_targets: false,
            split_pane: true,
            bench_model: 0,
            warmup_runs: 1,
            measured_runs: 3,
            prompt_tokens: 32,
            output_tokens: 64,
            stop_at_eos: true,
            ui_enabled: true,
            thinking: false,
            template_history: false,
            api: false,
        }
    }

    pub fn sampler_config(&self) -> SamplerConfig {
        SamplerConfig {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            seed: self.seed,
        }
    }

    /// Flat `persist::TuiSettings` DTO matching `crates/persist/adapters.rs`.
    pub(crate) fn to_tui_settings(&self) -> persist::TuiSettings {
        let theme = match self.theme {
            ThemeId::PhosphorGreen => 0,
            ThemeId::AmberTerminal => 1,
            ThemeId::Monochrome => 2,
            ThemeId::Cyberpunk => 3,
        };
        let font = match self.font {
            FontChoice::Auto => 0,
            FontChoice::Small => 1,
            FontChoice::Large => 2,
        };
        persist::TuiSettings {
            temperature: self.temperature,
            top_k: u32::try_from(self.top_k).unwrap_or(u32::MAX),
            top_p: self.top_p,
            seed: self.seed,
            context_len: u32::try_from(self.context_len).unwrap_or(u32::MAX),
            max_new_tokens: u32::try_from(self.max_new_tokens).unwrap_or(u32::MAX),
            workers: u32::try_from(self.workers).unwrap_or(u32::MAX),
            backend: u32::try_from(self.backend).unwrap_or(u32::MAX),
            theme,
            font,
            telemetry_refresh_ms: self.telemetry_refresh_ms,
            pacing_interval_s: self.pacing_interval_s,
            screen_minutes: self.screen_minutes,
            keyboard_large_targets: self.keyboard_large_targets,
            split_pane: self.split_pane,
            bench_model: u32::try_from(self.bench_model).unwrap_or(u32::MAX),
            warmup_runs: u32::try_from(self.warmup_runs).unwrap_or(u32::MAX),
            measured_runs: u32::try_from(self.measured_runs).unwrap_or(u32::MAX),
            prompt_tokens: u32::try_from(self.prompt_tokens).unwrap_or(u32::MAX),
            output_tokens: u32::try_from(self.output_tokens).unwrap_or(u32::MAX),
            stop_at_eos: self.stop_at_eos,
            ui_enabled: self.ui_enabled,
        }
    }

    fn apply_persisted_ui(&mut self, p: &persist::TuiSettings) {
        self.theme = match p.theme {
            1 => ThemeId::AmberTerminal,
            2 => ThemeId::Monochrome,
            3 => ThemeId::Cyberpunk,
            _ => ThemeId::PhosphorGreen,
        };
        self.font = match p.font {
            1 => FontChoice::Small,
            2 => FontChoice::Large,
            _ => FontChoice::Auto,
        };
        self.telemetry_refresh_ms = p.telemetry_refresh_ms;
        self.pacing_interval_s = p.pacing_interval_s;
        self.screen_minutes = p.screen_minutes;
        self.keyboard_large_targets = p.keyboard_large_targets;
        self.split_pane = p.split_pane;
        self.bench_model = p.bench_model as usize;
        self.warmup_runs = p.warmup_runs as usize;
        self.measured_runs = p.measured_runs as usize;
        self.prompt_tokens = p.prompt_tokens as usize;
        self.output_tokens = p.output_tokens as usize;
        self.ui_enabled = p.ui_enabled;
    }

    /// Applies persisted engine and UI fields. Engine fields are later passed
    /// through `Engine::reconfigure`; on rejection `apply_persisted_ui` is
    /// re-applied so UI-only preferences still restore.
    pub(crate) fn apply_persisted(&mut self, p: &persist::TuiSettings) {
        self.temperature = p.temperature;
        self.top_k = p.top_k as usize;
        self.top_p = p.top_p;
        self.seed = p.seed;
        self.context_len = (p.context_len as usize).max(1);
        self.max_new_tokens = (p.max_new_tokens as usize).max(1);
        self.workers = (p.workers as usize).max(1);
        self.backend = p.backend as usize;
        self.stop_at_eos = p.stop_at_eos;
        self.apply_persisted_ui(p);
    }
}

fn step_list(values: &[usize], current: usize, dir: i32) -> usize {
    let pos = values
        .iter()
        .position(|&v| v == current)
        .unwrap_or_else(|| values.iter().position(|&v| v > current).unwrap_or(0));
    let next = (pos as i32 + dir).clamp(0, values.len() as i32 - 1) as usize;
    values[next]
}

/// Platform dependencies and static information supplied to [`App`].
pub struct AppConfig {
    pub platform: PlatformInfo,
    pub backend_name: String,
    pub engine_version: String,
    pub model_name: String,
    /// Stable catalogue id of the model loaded at boot (store path for disk
    /// files or embedded name); defaults to `model_name` when empty.
    pub model_id: String,
    pub model_quant: Option<String>,
    pub models: Vec<String>,
    /// Platform model catalogue service (kernel adapter or test fake).
    pub model_host: Option<Box<dyn ModelHost>>,
    /// Mount-on-demand persistent storage service.
    pub store_host: Option<Box<dyn StoreHost>>,
    /// The shared files and the USB disk; without it there is no Files page.
    pub files_host: Option<Box<dyn FilesHost>>,
    pub memory_map: Vec<String>,
    pub initial_log: Vec<String>,
    /// Explicit model lifecycle state (Ready holds the engine/bench/owner
    /// slot together; Unloading releases the old slot before Loading).
    pub(crate) state: ModelState,
    pub thermal: Option<Box<dyn ThermalSensor>>,
    pub result_sink: Option<Box<dyn ResultSink>>,
    /// Optional platform telemetry sources (Wave 2 frozen contracts).
    pub worker_pool: Option<&'static dyn WorkerPool>,
    pub cpu_frequency: Option<&'static dyn CpuFrequency>,
    pub cpu_topology: Option<&'static dyn CpuTopology>,
    /// Extra measured memory fields supplied by the platform. Unmeasured
    /// stays `None`.
    pub memory_extra: MemoryBreakdown,
    /// Live platform memory source (sampler fills framebuffer, kernel
    /// runtime, firmware reserved, heap free/total when provided).
    pub memory_source: Option<&'static dyn MemorySource>,
    /// Optional touch density for `min_touch_target_px`.
    pub dpi: Option<u32>,
    /// Marks fixture-only example renders visibly as `SYNTHETIC FIXTURE`.
    pub synthetic_fixture: bool,
    /// The platform can fulfill a confirmed reboot request.
    pub allow_reboot: bool,
    /// Show the power-off control (PSCI SYSTEM_OFF, never tried on alioth).
    pub allow_poweroff: bool,
}

impl AppConfig {
    pub fn new(
        platform: PlatformInfo,
        engine: Box<dyn Engine>,
        bench: Box<dyn BenchRunner>,
    ) -> Self {
        Self {
            platform,
            backend_name: String::from("N/A"),
            engine_version: String::from("N/A"),
            model_name: String::from("N/A"),
            model_id: String::new(),
            model_quant: None,
            models: Vec::new(),
            model_host: None,
            store_host: None,
            files_host: None,
            memory_map: Vec::new(),
            initial_log: Vec::new(),
            state: ModelState::Ready(ModelSlot::unowned(engine, Some(bench))),
            thermal: None,
            result_sink: None,
            worker_pool: None,
            cpu_frequency: None,
            cpu_topology: None,
            memory_extra: MemoryBreakdown::default(),
            memory_source: None,
            dpi: None,
            synthetic_fixture: false,
            allow_reboot: false,
            allow_poweroff: false,
        }
    }
}

impl AppConfig {
    /// Installs a successfully selected model slot as `Ready`.
    pub fn install_selected(&mut self, selected: SelectedModel) {
        let SelectedModel { slot, .. } = selected;
        self.install_slot(slot);
    }

    /// Puts the app into `Failed` with a display-ready reason (boot-load
    /// failure or tests).
    pub fn fail_model_load(&mut self, reason: impl Into<String>) {
        self.state = ModelState::Failed {
            reason: reason.into(),
        };
    }

    /// Current lifecycle state.
    pub fn model_state(&self) -> &ModelState {
        &self.state
    }

    pub(crate) fn install_slot(&mut self, mut slot: ModelSlot) {
        slot.fill_missing_bench(Box::new(crate::engine::NullBenchRunner));
        self.state = ModelState::Ready(slot);
    }

    pub(crate) fn engine(&self) -> Option<&dyn Engine> {
        match &self.state {
            ModelState::Ready(slot) => Some(slot.engine()),
            _ => None,
        }
    }

    pub(crate) fn engine_mut(&mut self) -> Option<&mut dyn Engine> {
        match &mut self.state {
            ModelState::Ready(slot) => Some(slot.engine_mut()),
            _ => None,
        }
    }

    pub(crate) fn bench_mut(&mut self) -> Option<&mut dyn BenchRunner> {
        match &mut self.state {
            ModelState::Ready(slot) => slot.bench_mut(),
            _ => None,
        }
    }
}

impl fmt::Debug for AppConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AppConfig")
            .field("platform", &self.platform)
            .field("backend_name", &self.backend_name)
            .field("engine_version", &self.engine_version)
            .field("model_name", &self.model_name)
            .field("model_quant", &self.model_quant)
            .field("models", &self.models)
            .field("memory_map", &self.memory_map)
            .field("state", &self.state)
            .finish_non_exhaustive()
    }
}

/// A model on its way in, a piece a turn.
#[derive(Clone, Debug)]
pub(crate) struct LoadJob {
    /// The one asked for, and its name.
    asked: usize,
    pub(crate) name: String,
    /// The one being loaded: the model before, after a failure.
    loading: usize,
    previous: Option<(usize, String)>,
    /// Why the one asked for is not being loaded, and which is instead.
    failed: Option<(ModelHostError, String)>,
    /// Percent shown; `u64::MAX` before the first.
    pub(crate) shown: u64,
}

/// Result of the last engine reconfiguration attempt (shown on Config).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReconfigStatus {
    pub message: String,
    /// True only for a rejected reconfigure (genuine error role).
    pub error: bool,
    /// True when the desired config differs from active and needs an explicit
    /// confirmed New Conversation.
    pub pending: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ChatRole {
    User,
    Assistant,
    Meta,
    Warning,
    Error,
}

impl ChatRole {
    pub(crate) fn color(self, theme: &Theme) -> u32 {
        match self {
            Self::User => theme.user_prompt,
            Self::Assistant => theme.text,
            Self::Meta => theme.text_dim,
            Self::Warning => theme.warning,
            Self::Error => theme.error,
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ChatLine {
    pub role: ChatRole,
    pub text: String,
    /// True when a rolled-back cancel left this line unsent/not in model
    /// memory: rendered greyed with a strikethrough overlay.
    pub struck: bool,
}

pub(crate) struct ChatState {
    pub grid: TextGrid,
    pub prompt: Vec<char>,
    pub cursor: usize,
    pub lines: Vec<ChatLine>,
    pub streaming: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HitAction {
    Navigate(Screen),
    ChatSend,
    ChatStop,
    ChatNew,
    ChatClear,
    ChatFocusPrompt,
    ChatToggleTelemetry,
    ChatMenu,
    ChatLatest,
    CameraOpen,
    CameraTake,
    CameraClose,
    CameraDrop,
    HistoryOpen(u32),
    HistoryDelete(u32),
    ConfigSelect(usize),
    ConfigAdjust {
        index: usize,
        delta: i32,
    },
    Reboot,
    PowerOff,
    BenchSelect(usize),
    BenchAdjust {
        index: usize,
        delta: i32,
    },
    BenchRun,
    BenchCancel,
    BenchView,
    BenchExport,
    SystemTab(SystemView),
    ModelRow(usize),
    ModelRefresh,
    ModelInspect,
    ModelVerify,
    ModelSelect,
    ModelLoadEmbedded,
    ModelBack,
    StorageRefresh,
    StorageClearHistory,
    StorageClearLogs,
    /// A row of the open folder, by its place on the page.
    FilesRow(usize),
    FilesUp,
    FilesPrev,
    FilesNext,
    FilesLoad,
    FilesDelete,
    FilesCancel(u32),
    FilesDisk(DiskWish),
    WifiPower,
    WifiScan,
    WifiLeave,
    /// Serve the settings page to the joined network, or no more.
    WifiPage,
    WifiApi,
    /// A network of the list, by its place in it.
    WifiRow(usize),
    WifiShow,
    WifiSubmit,
    WifiClose,
    WifiKeyboard,
    Context(screens::context::ContextAction),
}

impl HitAction {
    pub(crate) fn debug_name(&self) -> String {
        match self {
            Self::Navigate(screen) => format!("nav_{}", screen.as_str()),
            Self::ChatSend => String::from("chat_send"),
            Self::ChatStop => String::from("chat_stop"),
            Self::ChatNew => String::from("chat_new"),
            Self::ChatClear => String::from("chat_clear"),
            Self::ChatFocusPrompt => String::from("chat_prompt"),
            Self::ChatToggleTelemetry => String::from("chat_telem"),
            Self::ChatMenu => String::from("chat_menu"),
            Self::CameraOpen => String::from("camera_open"),
            Self::CameraTake => String::from("camera_take"),
            Self::CameraClose => String::from("camera_close"),
            Self::CameraDrop => String::from("camera_drop"),
            Self::ChatLatest => String::from("chat_latest"),
            Self::HistoryOpen(id) => format!("history_open_{id}"),
            Self::HistoryDelete(id) => format!("history_delete_{id}"),
            Self::ConfigSelect(i) => format!("config_select_{i}"),
            Self::ConfigAdjust { index, delta } => format!("config_adjust_{index}_{delta}"),
            Self::Reboot => String::from("reboot"),
            Self::PowerOff => String::from("power_off"),
            Self::BenchSelect(i) => format!("bench_select_{i}"),
            Self::BenchAdjust { index, delta } => format!("bench_adjust_{index}_{delta}"),
            Self::BenchRun => String::from("bench_run"),
            Self::BenchCancel => String::from("bench_cancel"),
            Self::BenchView => String::from("bench_view"),
            Self::BenchExport => String::from("bench_export"),
            Self::SystemTab(view) => format!("system_{}", view.as_str()),
            Self::ModelRow(id) => format!("model_row_{id}"),
            Self::ModelRefresh => String::from("model_refresh"),
            Self::ModelInspect => String::from("model_inspect"),
            Self::ModelVerify => String::from("model_verify"),
            Self::ModelSelect => String::from("model_select"),
            Self::ModelLoadEmbedded => String::from("model_load_embedded"),
            Self::ModelBack => String::from("model_back"),
            Self::StorageRefresh => String::from("storage_refresh"),
            Self::StorageClearHistory => String::from("storage_clear_history"),
            Self::StorageClearLogs => String::from("storage_clear_logs"),
            Self::FilesRow(i) => format!("files_row_{i}"),
            Self::FilesUp => String::from("files_up"),
            Self::FilesPrev => String::from("files_prev"),
            Self::FilesNext => String::from("files_next"),
            Self::FilesLoad => String::from("files_load"),
            Self::FilesDelete => String::from("files_delete"),
            Self::FilesCancel(id) => format!("files_cancel_{id}"),
            Self::FilesDisk(wish) => format!("files_disk_{}", wish.as_str()),
            Self::WifiPower => String::from("wifi_power"),
            Self::WifiScan => String::from("wifi_scan"),
            Self::WifiLeave => String::from("wifi_leave"),
            Self::WifiPage => String::from("wifi_page"),
            Self::WifiApi => String::from("wifi_api"),
            Self::WifiRow(i) => format!("wifi_row_{i}"),
            Self::WifiShow => String::from("wifi_show"),
            Self::WifiSubmit => String::from("wifi_submit"),
            Self::WifiClose => String::from("wifi_close"),
            Self::WifiKeyboard => String::from("wifi_keyboard"),
            Self::Context(action) => format!("context_{action:?}"),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Hit {
    pub rect: Rect,
    pub action: HitAction,
}

/// The text above the buttons, and how much of the prompt is read.
type WaitLine = (String, Option<(usize, usize)>);

/// Coordinating application state.
/// A list still moving after a flick.
#[derive(Clone, Copy, Debug)]
struct Glide {
    x: u32,
    y: u32,
    /// Pixels per second.
    velocity: i64,
    last_ns: u64,
}

const GLIDE_FRAME_NS: u64 = 33_000_000;
const GLIDE_BUSY_FRAME_NS: u64 = 150_000_000;
/// The speed falls by about two thirds in this time.
const GLIDE_DECAY_NS: i64 = 400_000_000;
/// Only a deliberate flick glides; an ordinary drag stops with the finger.
const GLIDE_START_PX_S: i64 = 2_000;
const GLIDE_STOP_PX_S: i64 = 80;
const GLIDE_MAX_PX_S: i64 = 6_000;

/// Quiet time after the last tap before the engine is reconfigured.
const CONFIG_APPLY_DELAY_NS: u64 = 500_000_000;

/// Buttons whose tap rules stay strict.
fn is_destructive(action: HitAction) -> bool {
    matches!(
        action,
        HitAction::ChatClear
            | HitAction::HistoryDelete(_)
            | HitAction::Reboot
            | HitAction::PowerOff
            | HitAction::ModelSelect
            | HitAction::StorageClearHistory
            | HitAction::StorageClearLogs
            | HitAction::FilesLoad
            | HitAction::FilesDelete
            | HitAction::FilesCancel(_)
            | HitAction::FilesDisk(DiskWish::Take | DiskWish::Force | DiskWish::Reformat)
    )
}

pub struct App {
    pub(crate) cfg: AppConfig,
    pub(crate) screen: Screen,
    pub(crate) system_view: SystemView,
    pub(crate) context_ui: screens::context::ContextUi,
    pub(crate) settings: Settings,
    pub(crate) config_selected: usize,
    /// First settings row shown, and whether the selected row must be brought
    /// into view: a key does that, a finger moves the list alone.
    pub(crate) config_top: usize,
    pub(crate) config_follow: bool,
    pub(crate) bench_selected: usize,
    pub(crate) chat: ChatState,
    pub(crate) now_ns: u64,
    pub(crate) temp_mc: Option<i32>,
    /// The battery in percent, and whether it charges.
    pub(crate) battery: Option<(u8, bool)>,
    pub(crate) engine_active: bool,
    pub(crate) stats: EngineStats,
    pub(crate) active_config: Option<EngineConfig>,
    pub(crate) active_backend_name: String,
    pub(crate) reconfig_status: Option<ReconfigStatus>,
    reconfig_epoch: u64,
    hits_epoch: u64,
    pub(crate) metrics: InferenceMetrics,
    pub(crate) memory: MemoryBreakdown,
    pub(crate) snapshot: Snapshot,
    pub(crate) history: History,
    pub(crate) sampler: Sampler,
    pub(crate) cores: [CoreView; MAX_CORES],
    pub(crate) core_count: usize,
    last_snapshot_display: Snapshot,
    pub(crate) bench_status: BenchStatus,
    pub(crate) bench_show_results: bool,
    pub(crate) bench_scroll: usize,
    pub(crate) bench_notice: Option<String>,
    pub(crate) log: VecDeque<String>,
    pub(crate) system_scroll: usize,
    /// Touch slot holding a key of the on-screen keyboard.
    key_slot: Option<u8>,
    /// What the System page showed at the last redraw.
    system_shown: Option<String>,
    /// Settings before the first unapplied tap, and when to apply.
    apply_due: Option<(Settings, u64)>,
    wait_shown: Option<WaitLine>,
    /// The toolbar shows Clear and Details.
    pub(crate) chat_menu: bool,
    latest_shown: bool,
    /// When the prompt was sent, and when a finger last went down.
    sent_ns: u64,
    touched_ns: Option<u64>,
    /// The web page's address and code, for the System page.
    pub(crate) web_line: Option<String>,
    /// What the voice conversation says above the composer.
    pub(crate) voice_line: Option<&'static str>,
    /// Goes with the next message.
    media: Option<crate::engine::Media>,
    camera: camera::CameraState,
    pub(crate) wifi: wifi::WifiView,
    /// The steps are those of a speech, not of a reply.
    speaking: bool,
    /// The last speech as a WAV file, and how many there were.
    said: Option<Vec<u8>>,
    said_count: u32,
    chats: Vec<persist::ConversationInfo>,
    history_notice: Option<String>,
    pub(crate) history_scroll: usize,
    /// Set while the model does not hold the open chat.
    resume: Option<Resume>,
    /// The API's jobs.
    api: api::Api,
    /// A guest's job for the model.
    job: Option<job::Lent>,
    last_stamp: u64,
    /// The prompt progress a frame has been left for.
    announced: Option<(usize, usize)>,
    glide: Option<Glide>,
    pub(crate) telemetry_expanded: bool,
    pub(crate) keycaps: Vec<KeyCap>,
    keyboard: Option<VirtualKeyboard>,
    keycaps_external: bool,
    keyboard_hidden: bool,
    physical_keyboard: bool,
    physical_state: PhysicalKeyboardState,
    pub(crate) confirm: ConfirmGesture,
    command_clear_until: Option<u64>,
    last_layout: Option<Layout>,
    pub(crate) dirty_full: bool,
    dirty_rects: Vec<Rect>,
    pub(crate) hits: Vec<Hit>,
    collecting_hits: bool,
    drag_accum: i32,
    last_clock_sec: u64,
    thermal_cooldown_until_ns: Option<u64>,
    thermal_prompt_queued: bool,
    /// Speech was asked for while the phone cools: it begins after that, with
    /// the reply that waits, or says the last one.
    speech_wanted: bool,
    /// The composer, its cursor and the picture that a question from outside
    /// took the place of, until it is sent or dropped.
    set_aside: Option<(Vec<char>, usize, Option<crate::engine::Media>)>,
    thermal_warning: Option<String>,
    pub(crate) heat: Heat,
    screen_idle: ScreenIdle,
    /// The level the framebuffer holds now.
    screen_shown: ScreenLevel,
    /// A warning or error line that no input has followed yet.
    attention: bool,
    /// A restart is on its way: nothing new is started.
    ending: bool,
    /// There is a server that can give the API to other programs.
    api_offered: bool,
    system_request: Option<crate::input::SystemRequest>,
    guest: guest::GuestCommand,
    pub(crate) last_info: Option<FramebufferInfo>,
    last_present_count: usize,
    pub(crate) models_listing: Option<ModelListing>,
    pub(crate) model_selected: usize,
    pub(crate) model_detail: Option<ModelDetails>,
    pub(crate) model_error: Option<String>,
    pub(crate) model_notice: Option<String>,
    /// The model being verified a piece at a time: its id, name and the last
    /// percentage shown.
    pub(crate) verifying: Option<(usize, String, u64)>,
    pub(crate) load_job: Option<LoadJob>,
    pub(crate) selected_model_id: String,
    model_epoch: u64,
    model_status: String,
    /// Latest profiler metrics merged from the model host, engine metrics and
    /// platform memory sources (shown on System -> Diagnostics).
    pub(crate) profile: ProfileSnapshot,
    pub(crate) files: files::FilesView,
    pub(crate) storage_snapshot: Option<StorageSnapshot>,
    pub(crate) storage_error: Option<String>,
    pub(crate) storage_notice: Option<String>,
    storage_epoch: u64,
    storage_status: String,
    pub(crate) current_conversation: Option<persist::ConversationRecord>,
    pub(crate) restored_model_selection: Option<persist::ModelSelection>,
    restored_from_storage: bool,
    restored_conversation_count: usize,
    persist_error: Option<String>,
    model_switches_this_boot: usize,
}

impl fmt::Debug for App {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("App")
            .field("screen", &self.screen)
            .field("now_ns", &self.now_ns)
            .field("engine_active", &self.engine_active)
            .field("settings", &self.settings)
            .field("bench_status", &self.bench_status)
            .finish_non_exhaustive()
    }
}

/// Begins a chat line: a message gets its own background, and an empty row
/// before it.
fn begin_block(grid: &mut TextGrid, role: ChatRole, theme: &Theme) {
    let band = match role {
        ChatRole::User => theme.user_band(),
        ChatRole::Assistant => theme.reply_band(),
        ChatRole::Meta | ChatRole::Warning | ChatRole::Error => theme.background,
    };
    if band != theme.background && !grid.is_fresh() {
        grid.set_band(theme.background);
        grid.write_styled("\n", theme.text, theme.background);
    }
    grid.set_band(band);
}

fn union_rect(a: Rect, b: Rect) -> Rect {
    let ax2 = a.x.saturating_add(a.w);
    let ay2 = a.y.saturating_add(a.h);
    let bx2 = b.x.saturating_add(b.w);
    let by2 = b.y.saturating_add(b.h);
    let x = a.x.min(b.x);
    let y = a.y.min(b.y);
    Rect {
        x,
        y,
        w: ax2.max(bx2).saturating_sub(x),
        h: ay2.max(by2).saturating_sub(y),
    }
}

fn overlaps(a: Rect, b: Rect) -> bool {
    if a.w == 0 || a.h == 0 || b.w == 0 || b.h == 0 {
        return false;
    }
    let ax2 = a.x.saturating_add(a.w);
    let ay2 = a.y.saturating_add(a.h);
    let bx2 = b.x.saturating_add(b.w);
    let by2 = b.y.saturating_add(b.h);
    a.x < bx2 && b.x < ax2 && a.y < by2 && b.y < ay2
}

impl App {
    pub fn new(mut config: AppConfig) -> Self {
        let mut settings = Settings::default_for(&config.platform);
        if config.thermal.is_none() {
            // No validated sensor: fixed pacing is off by default on QEMU/
            // sensorless platforms (configurable in Config).
            settings.pacing_interval_s = 0;
        }
        let active_config = config.engine().and_then(|engine| engine.config());
        if let Some(cfg) = active_config {
            settings.context_len = cfg.context_len;
            settings.max_new_tokens = cfg.max_new_tokens;
            settings.workers = cfg.workers;
            settings.backend = cfg.backend;
            settings.temperature = cfg.sampler.temperature;
            settings.top_k = cfg.sampler.top_k;
            settings.top_p = cfg.sampler.top_p;
            settings.seed = cfg.sampler.seed;
        } else if let Some(engine) = config.engine_mut() {
            let sampler = settings.sampler_config();
            engine.set_sampler(&sampler);
        }
        let active_backend_name = config
            .engine()
            .and_then(|engine| engine.backends().get(settings.backend).copied())
            .map(String::from)
            .unwrap_or_else(|| config.backend_name.clone());
        let temp_mc = config
            .thermal
            .as_ref()
            .and_then(|sensor| sensor.read_millicelsius());
        let mut log = VecDeque::with_capacity(LOG_CAPACITY);
        for line in config.initial_log.drain(..) {
            if log.len() >= LOG_CAPACITY {
                log.pop_front();
            }
            log.push_back(line);
        }
        let stats = config
            .engine()
            .map(|engine| engine.stats())
            .unwrap_or_default();
        let initial_model_status = match &config.state {
            ModelState::Ready(_) => String::from("idle"),
            ModelState::Failed { reason } => format!("failed reason={}", reason),
            ModelState::Loading | ModelState::Unloading => String::from("loading"),
            ModelState::Unloaded => String::from("unloaded"),
        };
        let theme = Theme::get(settings.theme);
        let memory = config.memory_extra;
        let snapshot = Snapshot {
            at_ns: 0,
            inference: InferenceMetrics::default(),
            memory,
            thermal: ThermalMetrics {
                temp_millicelsius: temp_mc,
                cooling_down: false,
            },
        };
        let initial_refresh_ms = settings.telemetry_refresh_ms;
        let initial_model_id = if config.model_id.is_empty() {
            config.model_name.clone()
        } else {
            config.model_id.clone()
        };
        let mut app = Self {
            cfg: config,
            screen: Screen::System,
            system_view: SystemView::Overview,
            context_ui: screens::context::ContextUi::default(),
            settings,
            config_selected: 0,
            config_top: 0,
            config_follow: false,
            bench_selected: 0,
            chat: ChatState {
                grid: TextGrid::new(80, 24, HISTORY_ROWS, theme.text, theme.background),
                prompt: Vec::new(),
                cursor: 0,
                lines: Vec::new(),
                streaming: false,
            },
            now_ns: 0,
            temp_mc,
            battery: None,
            engine_active: false,
            stats,
            active_config,
            active_backend_name,
            reconfig_status: None,
            reconfig_epoch: 0,
            hits_epoch: 0,
            metrics: InferenceMetrics::default(),
            memory,
            snapshot,
            history: History::default(),
            sampler: Sampler::new(initial_refresh_ms),
            cores: [CoreView::default(); MAX_CORES],
            core_count: 0,
            last_snapshot_display: Snapshot::default(),
            bench_status: BenchStatus::Idle,
            bench_show_results: false,
            bench_scroll: 0,
            bench_notice: None,
            log,
            system_scroll: 0,
            key_slot: None,
            system_shown: None,
            apply_due: None,
            wait_shown: None,
            chat_menu: false,
            latest_shown: false,
            sent_ns: 0,
            touched_ns: None,
            web_line: None,
            voice_line: None,
            media: None,
            camera: Default::default(),
            wifi: Default::default(),
            speaking: false,
            said: None,
            said_count: 0,
            chats: Vec::new(),
            history_notice: None,
            history_scroll: 0,
            resume: None,
            api: api::Api::default(),
            job: None,
            last_stamp: 0,
            announced: None,
            glide: None,
            telemetry_expanded: false,
            keycaps: Vec::new(),
            keyboard: None,
            keycaps_external: false,
            keyboard_hidden: false,
            physical_keyboard: false,
            physical_state: PhysicalKeyboardState::new(),
            confirm: ConfirmGesture::default(),
            command_clear_until: None,
            last_layout: None,
            dirty_full: true,
            dirty_rects: Vec::new(),
            hits: Vec::new(),
            collecting_hits: false,
            drag_accum: 0,
            last_clock_sec: 0,
            thermal_cooldown_until_ns: None,
            thermal_prompt_queued: false,
            speech_wanted: false,
            set_aside: None,
            last_info: None,
            last_present_count: 0,
            models_listing: None,
            model_selected: 0,
            model_detail: None,
            model_error: None,
            model_notice: None,
            verifying: None,
            load_job: None,
            selected_model_id: initial_model_id,
            model_epoch: 0,
            model_status: initial_model_status,
            profile: ProfileSnapshot::default(),
            files: files::FilesView::default(),
            storage_snapshot: None,
            storage_error: None,
            storage_notice: None,
            storage_epoch: 0,
            storage_status: String::from("idle"),
            current_conversation: None,
            restored_model_selection: None,
            restored_from_storage: false,
            restored_conversation_count: 0,
            persist_error: None,
            model_switches_this_boot: 0,
            thermal_warning: None,
            heat: Heat::SensorLost,
            screen_idle: ScreenIdle::default(),
            screen_shown: ScreenLevel::Normal,
            attention: false,
            ending: false,
            api_offered: false,
            system_request: None,
            guest: guest::GuestCommand::default(),
        };
        app.restore_persisted();
        app
    }

    pub fn screen(&self) -> Screen {
        self.screen
    }

    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    pub fn stats(&self) -> EngineStats {
        self.stats
    }

    pub fn theme(&self) -> Theme {
        Theme::get(self.settings.theme)
    }

    pub fn backend_name(&self) -> &str {
        self.active_backend_name.as_str()
    }

    /// Number of dirty rectangles presented by the most recent `render` call.
    pub fn last_present_count(&self) -> usize {
        self.last_present_count
    }

    /// A warning from outside the app, as a line of the conversation: for
    /// what the host finds out before the app exists.
    pub fn warn(&mut self, text: &str) {
        self.append_line(ChatRole::Warning, text);
        self.dirty_full = true;
    }

    /// The text of the conversation's lines, for tests.
    pub fn debug_chat_lines(&self) -> impl Iterator<Item = &str> {
        self.chat.lines.iter().map(|line| line.text.as_str())
    }

    /// Debug dump of current hit rectangles for scripted QEMU scenarios.
    pub fn debug_hit_lines(&self) -> Vec<String> {
        let mut out = Vec::new();
        for hit in &self.hits {
            out.push(format!(
                "HIT {} {} {} {} {}",
                hit.action.debug_name(),
                hit.rect.x,
                hit.rect.y,
                hit.rect.w,
                hit.rect.h
            ));
        }
        out
    }

    /// Chat geometry and state for the bare-metal diagnostic replay.
    pub fn debug_chat_view(&self) -> Option<(Rect, usize, usize, usize)> {
        let layout = self.last_layout.filter(|_| self.screen == Screen::Chat)?;
        Some((
            layout.plan.conversation,
            self.chat.prompt.len(),
            self.chat.grid.history_len(),
            self.chat.grid.scroll_offset(),
        ))
    }

    /// Debug status string for scripted QEMU benchmark waits.
    pub fn bench_debug_status(&self) -> String {
        match &self.bench_status {
            BenchStatus::Idle => String::from("idle"),
            BenchStatus::Running {
                completed,
                total,
                phase,
            } => format!("running {}/{} {}", completed, total, phase),
            BenchStatus::Finished(_) => String::from("finished"),
            BenchStatus::Failed(msg) => format!("failed {}", msg),
            BenchStatus::Cancelled => String::from("cancelled"),
        }
    }

    /// The context mode that runs, by name, for tests and diagnostics.
    pub fn debug_context_preset(&self) -> Option<&'static str> {
        screens::context::panel(self).map(|p| p.config.preset.name())
    }

    /// Back to the first line of a System page, for tests.
    pub fn system_scroll_top(&mut self) {
        self.system_scroll = 0;
        self.dirty_full = true;
    }

    pub fn reconfig_epoch(&self) -> u64 {
        self.reconfig_epoch
    }

    pub fn hits_epoch(&self) -> u64 {
        self.hits_epoch
    }

    /// Debug status string for Config reconfiguration waits.
    pub fn reconfig_debug_status(&self) -> String {
        match &self.reconfig_status {
            Some(st) => format!("{} pending={} error={}", st.message, st.pending, st.error),
            None => String::from("none"),
        }
    }

    pub fn model_name(&self) -> &str {
        self.cfg.model_name.as_str()
    }

    /// True only while a model slot is loaded and usable.
    pub fn is_model_ready(&self) -> bool {
        self.cfg.state.is_ready()
    }

    /// Lifecycle state of the active model.
    pub fn model_state(&self) -> &ModelState {
        &self.cfg.state
    }

    pub fn model_failed_reason(&self) -> Option<&str> {
        self.cfg.state.failed_reason()
    }

    /// User-visible model name/status: the active model name when Ready,
    /// otherwise `"no model (failed: <reason>)"` or `"loading…"`.
    pub fn model_display_name(&self) -> String {
        match &self.cfg.state {
            ModelState::Ready(_) => self.cfg.model_name.clone(),
            ModelState::Failed { reason } => format!("no model (failed: {})", reason),
            ModelState::Loading | ModelState::Unloading => String::from("loading…"),
            ModelState::Unloaded => String::from("no model"),
        }
    }

    /// Active model quantization label, or N/A when not Ready.
    pub fn model_quant_display(&self) -> &str {
        if self.is_model_ready() {
            self.cfg.model_quant.as_deref().unwrap_or("N/A")
        } else {
            "N/A"
        }
    }

    /// Active engine chat template; N/A while not Ready (no engine call).
    pub fn model_chat_template(&self) -> &'static str {
        self.cfg
            .engine()
            .map(|engine| engine.chat_template())
            .unwrap_or("N/A")
    }

    /// History policy selected in the settings (Phase 20 D3).
    pub fn history_policy(&self) -> inference_core::chat::ThinkingHistory {
        if self.settings.template_history {
            inference_core::chat::ThinkingHistory::TemplateCompatible
        } else {
            inference_core::chat::ThinkingHistory::RetainGenerated
        }
    }

    /// True when the active Ready engine supports thinking mode.
    pub fn model_supports_thinking(&self) -> bool {
        self.cfg
            .engine()
            .is_some_and(|engine| engine.supports_thinking())
    }

    /// True when a Failed state can recover by loading an embedded model.
    pub fn can_load_embedded_model(&self) -> bool {
        matches!(self.cfg.state, ModelState::Failed { .. })
            && self.models_listing.as_ref().is_some_and(|listing| {
                listing
                    .entries
                    .iter()
                    .any(|entry| entry.source == crate::model_host::ModelSourceKind::Embedded)
            })
    }

    pub fn selected_model_id(&self) -> &str {
        self.selected_model_id.as_str()
    }

    pub fn models_listing(&self) -> Option<&ModelListing> {
        self.models_listing.as_ref()
    }

    pub fn model_detail(&self) -> Option<&ModelDetails> {
        self.model_detail.as_ref()
    }

    pub fn model_error(&self) -> Option<&str> {
        self.model_error.as_deref()
    }

    pub fn model_epoch(&self) -> u64 {
        self.model_epoch
    }

    pub fn model_debug_status(&self) -> &str {
        self.model_status.as_str()
    }

    fn set_model_event(&mut self, status: String) {
        self.model_status = status;
        self.model_epoch = self.model_epoch.wrapping_add(1);
    }

    fn set_system_view(&mut self, view: SystemView) {
        let changed = self.system_view != view;
        if changed {
            self.system_view = view;
            self.system_scroll = 0;
            self.confirm.cancel();
            self.wifi_left();
            self.dirty_full = true;
        }
        match view {
            SystemView::Models => self.refresh_models(),
            SystemView::Storage => self.refresh_storage(),
            SystemView::Files => self.files_entered(),
            SystemView::Overview
            | SystemView::Diagnostics
            | SystemView::Wifi
            | SystemView::Context => {}
        }
    }

    fn selected_model_target(&self) -> Result<(usize, String, String), ModelHostError> {
        let listing = self.models_listing.as_ref().ok_or_else(|| {
            ModelHostError::new(ModelErrorKind::NoDisk, "no model catalogue loaded")
        })?;
        let entry = listing
            .entries
            .get(self.model_selected)
            .ok_or_else(|| ModelHostError::new(ModelErrorKind::Other, "no model selected"))?;
        Ok((entry.id, entry.name.clone(), entry.model_id.clone()))
    }

    fn model_fail(&mut self, op: &str, error: &ModelHostError) {
        let message = error.ui_message();
        self.model_error = Some(message.clone());
        self.model_notice = None;
        let line = format!("model: {} failed: {}", op, message);
        self.push_log(&line);
        self.set_model_event(format!(
            "{} error={} {}",
            op,
            error.kind.as_str(),
            error.message
        ));
        self.dirty_full = true;
    }

    fn refresh_models(&mut self) {
        // A list made during a load would move the ids under it.
        if self.is_loading() {
            return;
        }
        self.cancel_verify();
        let result = match self.cfg.model_host.as_mut() {
            Some(host) => host.list(),
            None => Err(ModelHostError::new(
                ModelErrorKind::NoDisk,
                "no model catalogue attached",
            )),
        };
        match result {
            Ok(listing) => {
                // By name: ids move when files come and go.
                let old = self
                    .models_listing
                    .as_ref()
                    .and_then(|old| old.entries.get(self.model_selected));
                let mut selected = old.and_then(|old| {
                    listing
                        .entries
                        .iter()
                        .position(|e| e.model_id == old.model_id)
                });
                if selected.is_none() {
                    selected = listing
                        .entries
                        .iter()
                        .position(|e| e.model_id == self.selected_model_id);
                }
                self.model_selected = selected.unwrap_or(0);
                let disk = if listing.disk_available {
                    "present"
                } else {
                    "no_storage"
                };
                let entries = listing.entries.len();
                let note = listing.note.clone();
                self.models_listing = Some(listing);
                self.model_error = None;
                self.model_notice = None;
                self.model_detail = None;
                let mut event = format!("list entries={} disk={}", entries, disk);
                if let Some(fs) = self.models_listing.as_ref().and_then(|l| l.filesystem) {
                    event.push_str(&format!(" fs={}", fs.as_str()));
                }
                if let Some(note) = note {
                    event.push_str(&format!(" note={}", note.replace(' ', "_")));
                }
                self.set_model_event(event);
                self.dirty_full = true;
            }
            Err(error) => {
                self.models_listing = None;
                self.model_detail = None;
                self.model_fail("list", &error);
            }
        }
    }

    fn inspect_selected_model(&mut self) {
        self.cancel_verify();
        let target = match self.selected_model_target() {
            Ok(target) => target,
            Err(error) => {
                self.model_fail("inspect", &error);
                return;
            }
        };
        let (id, name, _) = target;
        let result = match self.cfg.model_host.as_mut() {
            Some(host) => host.inspect(id),
            None => Err(ModelHostError::new(
                ModelErrorKind::NoDisk,
                "no model catalogue attached",
            )),
        };
        match result {
            Ok(details) => {
                let event = format!(
                    "inspect id={} name={} arch={} quant={} fs={} shards={} est_total={} supported={}",
                    details.id,
                    details.model_id,
                    details.arch.as_deref().unwrap_or("?"),
                    details.quant,
                    details.fs.map(|f| f.as_str()).unwrap_or("-"),
                    details.shard_count,
                    details.estimate.map(|e| e.total).unwrap_or(0),
                    details.supported
                );
                self.model_detail = Some(details);
                self.model_error = None;
                self.model_notice = Some(format!("inspected {}", name));
                self.set_model_event(event);
                self.dirty_full = true;
            }
            Err(error) => self.model_fail("inspect", &error),
        }
    }

    /// The Verify button, which is Cancel while a model is being verified.
    fn verify_selected_model(&mut self) {
        // Nothing else reads files while a model is coming in.
        if self.is_loading() {
            return;
        }
        if self.cancel_verify() {
            return;
        }
        let target = match self.selected_model_target() {
            Ok(target) => target,
            Err(error) => {
                self.model_fail("verify", &error);
                return;
            }
        };
        let (id, name, _) = target;
        self.verifying = Some((id, name, u64::MAX));
        self.advance_verify();
    }

    /// Give up a verification under way. False: there was none.
    fn cancel_verify(&mut self) -> bool {
        let Some((id, name, _)) = self.verifying.take() else {
            return false;
        };
        if let Some(host) = self.cfg.model_host.as_mut() {
            host.verify_cancel();
        }
        self.model_error = None;
        self.model_notice = Some(format!("{name} not verified: cancelled"));
        self.set_model_event(format!("verify id={id} name={name} cancelled"));
        self.dirty_full = true;
        true
    }

    /// One piece of the verification under way, if there is one.
    fn advance_verify(&mut self) {
        let Some((id, name, shown)) = self.verifying.clone() else {
            return;
        };
        let step = match self.cfg.model_host.as_mut() {
            Some(host) => host.verify_step(id),
            None => Err(ModelHostError::new(
                ModelErrorKind::NoDisk,
                "no model catalogue attached",
            )),
        };
        let result = match step {
            Ok(VerifyStep::Working { done, total }) => {
                let percent = done.saturating_mul(100) / total.max(1);
                // Not every piece is worth a new screen.
                if shown == u64::MAX || percent >= shown + 5 {
                    self.verifying = Some((id, name.clone(), percent));
                    self.model_error = None;
                    self.model_notice = Some(format!("verifying {name} {percent}%"));
                    self.dirty_full = true;
                }
                return;
            }
            Ok(VerifyStep::Done(state)) => Ok(state),
            Err(error) => Err(error),
        };
        self.verifying = None;
        match result {
            Ok(state) => {
                if let Some(listing) = self.models_listing.as_mut() {
                    if let Some(entry) = listing.entries.iter_mut().find(|e| e.id == id) {
                        entry.integrity = state.clone();
                    }
                }
                if let Some(detail) = self.model_detail.as_mut() {
                    if detail.id == id {
                        detail.integrity = Some(state.clone());
                    }
                }
                match &state {
                    IntegrityState::Mismatch { expected, actual } => {
                        let message =
                            format!("checksum mismatch: expected {} got {}", expected, actual);
                        self.model_error = Some(message.clone());
                        self.model_notice = None;
                        self.push_log(&format!("model: verify {}: {}", name, message));
                    }
                    IntegrityState::BadSidecar => {
                        let message = String::from("bad sidecar: malformed .sha256 sidecar");
                        self.model_error = Some(message.clone());
                        self.model_notice = None;
                        self.push_log(&format!("model: verify {}: {}", name, message));
                    }
                    _ => {
                        self.model_error = None;
                        self.model_notice = Some(format!(
                            "{} {} {}",
                            name,
                            state.label(),
                            state.sha256().unwrap_or("-")
                        ));
                    }
                }
                let event = format!(
                    "verify id={} name={} integrity={} sha256={}",
                    id,
                    name,
                    state.label(),
                    state.sha256().unwrap_or("-")
                );
                self.set_model_event(event);
                self.dirty_full = true;
            }
            Err(error) => self.model_fail("verify", &error),
        }
    }

    fn select_config(&self) -> SelectConfig {
        SelectConfig {
            context_len: self.settings.context_len,
            max_new_tokens: self.settings.max_new_tokens,
            workers: self.settings.workers,
            backend: self.settings.backend,
            sampler: self.settings.sampler_config(),
        }
    }

    fn confirm_model_select(&mut self) {
        self.api_yield();
        if self.ending {
            return;
        }
        self.cancel_verify();
        if self.engine_active || matches!(self.bench_status, BenchStatus::Running { .. }) {
            let error = ModelHostError::new(
                ModelErrorKind::Other,
                "stop generation or benchmark before selecting a model",
            );
            self.model_fail("select", &error);
            return;
        }
        let target = match self.selected_model_target() {
            Ok(target) => target,
            Err(error) => {
                self.model_fail("select", &error);
                return;
            }
        };
        let (id, name, _) = target;
        // Another choice while one is on its way takes its place.
        let replaced = self.load_job.take().and_then(|job| {
            if let Some(host) = self.cfg.model_host.as_mut() {
                host.load_cancel();
            }
            job.previous
        });
        // The model to go back to if this one cannot be loaded.
        let previous = self
            .is_model_ready()
            .then(|| {
                let listing = self.models_listing.as_ref()?;
                listing
                    .entries
                    .iter()
                    .find(|e| e.model_id == self.selected_model_id && e.id != id)
                    .map(|e| (e.id, e.name.clone()))
            })
            .flatten()
            .or(replaced.filter(|(old, _)| *old != id));
        // Lifecycle: Ready(old) -> Unloading (drop old engine/bench/owner as a
        // unit) -> Loading -> Ready(new) | Failed. The previous model is
        // released before the next load so two large models never coexist.
        self.cfg.state = ModelState::Unloading;
        self.engine_active = false;
        self.chat.streaming = false;
        self.chat.grid.set_cursor_visible(false);
        self.thermal_prompt_queued = false;
        self.speech_wanted = false;
        self.active_config = None;
        self.stats = EngineStats::default();
        self.camera_close();
        self.camera_drop();
        self.cfg.state = ModelState::Loading;
        self.set_model_event(String::from("state=loading"));
        self.dirty_full = true;
        self.load_job = Some(LoadJob {
            asked: id,
            name,
            loading: id,
            previous,
            failed: None,
            shown: u64::MAX,
        });
        self.advance_load();
    }

    /// Whether a model is on its way in.
    pub fn is_loading(&self) -> bool {
        self.load_job.is_some()
    }

    /// One piece of the load under way, if there is one.
    fn advance_load(&mut self) {
        let Some(mut job) = self.load_job.take() else {
            return;
        };
        let config = self.select_config();
        let result = match self.cfg.model_host.as_mut() {
            Some(host) => match host.load_step(job.loading, &config) {
                Ok(LoadStep::Working { done, total }) => {
                    let percent = done.saturating_mul(100) / total.max(1);
                    if job.shown == u64::MAX || percent >= job.shown + 5 {
                        job.shown = percent;
                        let name = match &job.failed {
                            Some((_, old)) => old,
                            None => &job.name,
                        };
                        self.model_error = None;
                        self.model_notice = Some(format!("loading {name} {percent}%"));
                        self.dirty_full = true;
                    }
                    self.load_job = Some(job);
                    return;
                }
                Ok(LoadStep::Ready) => host.select(job.loading, &config),
                Err(error) => Err(error),
            },
            None => Err(ModelHostError::new(
                ModelErrorKind::NoDisk,
                "no model catalogue attached",
            )),
        };
        match result {
            Ok(selected) => self.install_model(selected, job),
            Err(mut error) => {
                let back = self
                    .cfg
                    .model_host
                    .as_ref()
                    .is_some_and(|host| host.restores_previous());
                match (&job.failed, &job.previous) {
                    (None, Some((old, old_name))) if back => {
                        job.loading = *old;
                        job.failed = Some((error, old_name.clone()));
                        job.shown = u64::MAX;
                        self.load_job = Some(job);
                        self.advance_load();
                        return;
                    }
                    (Some((first, old)), _) => {
                        let mut first = first.clone();
                        first.message = format!(
                            "{}; {old} could not be loaded again: {}",
                            first.message, error.message
                        );
                        error = first;
                    }
                    _ => {}
                }
                self.cfg.fail_model_load(error.ui_message());
                self.model_fail("select", &error);
            }
        }
    }

    /// Give up the load under way and go back to the model before, if there
    /// was one. False: nothing was on its way.
    fn cancel_load(&mut self) -> bool {
        let Some(mut job) = self.load_job.take() else {
            return false;
        };
        if let Some(host) = self.cfg.model_host.as_mut() {
            host.load_cancel();
        }
        let why = ModelHostError::new(ModelErrorKind::Other, "loading was cancelled");
        match (&job.failed, job.previous.clone()) {
            (None, Some((old, old_name))) if !self.ending => {
                job.loading = old;
                job.failed = Some((why, old_name));
                job.shown = u64::MAX;
                self.load_job = Some(job);
                self.advance_load();
            }
            _ => {
                self.cfg.fail_model_load(why.ui_message());
                self.model_fail("select", &why);
            }
        }
        true
    }

    /// The new model is in: a fresh chat with it.
    fn install_model(&mut self, selected: SelectedModel, job: LoadJob) {
        let LoadJob {
            asked: id,
            name,
            failed,
            ..
        } = job;
        let SelectedModel {
            model_id,
            name: selected_name,
            quant,
            sha256,
            source,
            integrity,
            note,
            slot,
        } = selected;
        self.cfg.install_slot(slot);
        self.cfg.model_name = selected_name.clone();
        self.cfg.model_quant = Some(quant.clone());
        self.selected_model_id = model_id.clone();
        self.engine_active = false;
        self.chat.streaming = false;
        self.chat.grid.set_cursor_visible(false);
        self.chat.lines.clear();
        self.chat.grid.clear();
        self.chat.prompt.clear();
        self.chat.cursor = 0;
        self.set_current_chat(None);
        self.thermal_prompt_queued = false;
        self.speech_wanted = false;
        self.command_clear_until = None;
        self.confirm.cancel();
        self.active_config = self.cfg.engine().and_then(|engine| engine.config());
        self.stats = self
            .cfg
            .engine()
            .map(|engine| engine.stats())
            .unwrap_or_default();
        self.sampler.reset();
        self.model_detail = None;
        self.model_error = None;
        let mut notice = format!("selected {} ({} source)", selected_name, source.as_str());
        if let Some(note) = note {
            notice.push_str(": ");
            notice.push_str(&note);
        }
        self.model_notice = Some(notice);
        if let Some(listing) = self.models_listing.as_mut() {
            // The loaded one, which after a switch back is not the one asked for.
            let loaded = |e: &crate::model_host::ModelEntry| e.model_id == self.selected_model_id;
            if let Some(index) = listing
                .entries
                .iter()
                .position(loaded)
                .or_else(|| listing.entries.iter().position(|e| e.id == id))
            {
                self.model_selected = index;
            }
            if let Some(entry) = listing.entries.get_mut(self.model_selected) {
                if let Some(integrity) = integrity.clone() {
                    entry.integrity = integrity;
                }
            }
        }
        let event = format!(
            "selected id={} name={} quant={} source={} sha256={}",
            model_id,
            selected_name,
            quant,
            source.as_str(),
            sha256
        );
        self.push_log(&format!("model: selected {}", name));
        self.model_switches_this_boot = self.model_switches_this_boot.saturating_add(1);
        self.persist_model_selection(&model_id, &quant, source, &sha256);
        self.reconfig_status = Some(ReconfigStatus {
            message: format!("model selected: {}", selected_name),
            error: false,
            pending: false,
        });
        self.set_model_event(event);
        if let Some((error, old)) = failed {
            // Said after the switch back, which is otherwise a success.
            self.model_fail("select", &error);
            let message = format!("{}. {old} is loaded again.", error.ui_message());
            self.reconfig_status = Some(ReconfigStatus {
                message: format!("not loaded: {name}; {old} is loaded again"),
                error: true,
                pending: false,
            });
            self.model_error = Some(message);
        }
        self.dirty_full = true;
    }

    /// Recovery action for a Failed state: select the first embedded
    /// catalogue entry through the normal release-before-load switch.
    fn load_embedded_model(&mut self) {
        self.cancel_verify();
        if !self.can_load_embedded_model() {
            return;
        }
        let Some(index) = self.models_listing.as_ref().and_then(|listing| {
            listing
                .entries
                .iter()
                .position(|entry| entry.source == crate::model_host::ModelSourceKind::Embedded)
        }) else {
            return;
        };
        self.model_selected = index;
        self.model_detail = None;
        self.confirm.cancel();
        self.confirm_model_select();
    }

    fn persist_model_selection(
        &mut self,
        model_id: &str,
        quant: &str,
        source: crate::model_host::ModelSourceKind,
        sha256: &str,
    ) {
        let selection = persist::ModelSelection {
            model_id: String::from(model_id),
            quant: String::from(quant),
            source: match source {
                crate::model_host::ModelSourceKind::Disk
                | crate::model_host::ModelSourceKind::Memory
                | crate::model_host::ModelSourceKind::UsbDisk => persist::ModelSource::Filesystem,
                crate::model_host::ModelSourceKind::Embedded => persist::ModelSource::Embedded,
            },
            sha256_hex: String::from(sha256),
        };
        self.persist_record("model selection", move |store| {
            storage::save_model(store, &selection)
        });
    }

    /// Runs one persistence operation through the mount-on-demand host. No
    /// storage host (or no disk) is silently a no-op; a write failure is
    /// recorded as `persist_error` and logged.
    fn persist_record<F>(&mut self, what: &str, mut op: F)
    where
        F: FnMut(&mut dyn storage_api::FileStore) -> Result<(), String>,
    {
        let (mounted, outcome) = {
            let Some(host) = self.cfg.store_host.as_mut() else {
                return;
            };
            let mut outcome: Result<(), String> = Err(String::from("storage unavailable"));
            let mounted = host.with_store_persist(&mut |store| {
                outcome = op(store);
            });
            (mounted, outcome)
        };
        if !mounted {
            return;
        }
        match outcome {
            Ok(()) => self.persist_error = None,
            Err(error) => {
                let message = format!("{} not saved: {}", what, error);
                self.push_log(&format!("persist: {}", message));
                self.persist_error = Some(message);
                self.mark_content_or_full();
            }
        }
    }

    fn persist_settings(&mut self) {
        let dto = self.settings.to_tui_settings();
        self.persist_record("settings", move |store| storage::save_settings(store, &dto));
    }

    fn allocate_conversation_id(&mut self) -> Option<u32> {
        let mut outcome: Result<u32, String> = Err(String::from("storage unavailable"));
        let mounted = {
            let host = self.cfg.store_host.as_mut()?;
            host.with_store_persist(&mut |store| {
                outcome = storage::next_conversation_id(store);
            })
        };
        if mounted {
            outcome.ok()
        } else {
            None
        }
    }

    fn persist_current_conversation(&mut self) {
        self.sync_chat_tokens();
        // Without a number it would replace another chat.
        let Some(record) = self.current_conversation.clone().filter(|r| r.id != 0) else {
            return;
        };
        self.persist_record("conversation", move |store| {
            storage::save_conversation(store, &record, None)
        });
    }

    fn begin_persisted_turn(&mut self, prompt: &str) {
        if self.current_conversation.is_none() {
            let id = match self.cfg.store_host {
                Some(_) => self.allocate_conversation_id().unwrap_or(0),
                None => 1,
            };
            let template = match self.model_chat_template() {
                "chatml" => ChatTemplate::ChatMl,
                "zephyr" => ChatTemplate::Zephyr,
                _ => ChatTemplate::Raw,
            };
            let title: String = prompt
                .chars()
                .map(|ch| if ch.is_control() { ' ' } else { ch })
                .take(TITLE_CHARS)
                .collect();
            self.current_conversation = Some(persist::ConversationRecord::new_chat(
                id,
                title,
                self.selected_model_id.clone(),
                template,
                self.now_ns,
                self.now_ns,
            ));
        }
        let stamp = self.next_stamp();
        if let Some(record) = self.current_conversation.as_mut() {
            record.model_id = self.selected_model_id.clone();
            record.updated = stamp;
            record.messages.push(persist::Message {
                role: persist::Role::User,
                text: String::from(prompt),
                token_ids: Vec::new(),
            });
        }
        self.persist_current_conversation();
    }

    fn append_assistant_record_token(&mut self, text: &str) {
        if let Some(record) = self.current_conversation.as_mut() {
            if record.messages.last().map(|m| m.role) != Some(persist::Role::Assistant) {
                record.messages.push(persist::Message {
                    role: persist::Role::Assistant,
                    text: String::new(),
                    token_ids: Vec::new(),
                });
            }
            if let Some(last) = record.messages.last_mut() {
                last.text.push_str(text);
            }
        }
    }

    fn restore_conversation_record(&mut self, record: persist::ConversationRecord) {
        self.chat.lines.clear();
        self.chat.grid.clear();
        self.chat.prompt.clear();
        self.chat.cursor = 0;
        self.chat.streaming = false;
        self.chat.grid.set_cursor_visible(false);
        for turn in record.transcript() {
            match turn.role {
                persist::Role::User => {
                    let text = format!("> {}", turn.text);
                    self.append_line(ChatRole::User, &text);
                }
                persist::Role::Assistant => {
                    if !turn.text.is_empty() {
                        self.append_line(ChatRole::Assistant, &turn.text);
                    }
                }
                persist::Role::System => self.append_line(ChatRole::Meta, &turn.text),
            }
        }
        self.rebuild_chat_grid();
        self.push_log(&format!(
            "persist: restored conversation {} ({} messages)",
            record.id,
            record.messages.len()
        ));
        self.set_current_chat(Some(record));
    }

    /// Restores settings/theme, model selection and the most recently updated
    /// conversation from the mounted store at application start.
    fn restore_persisted(&mut self) {
        let mut restored: Option<storage::RestoredState> = None;
        let mounted = {
            let Some(host) = self.cfg.store_host.as_mut() else {
                return;
            };
            host.with_store(&mut |store| {
                restored = Some(storage::restore_state(store, persist::Quotas::default()));
            })
        };
        if !mounted {
            return;
        }
        let Some(restored) = restored else {
            return;
        };
        self.restored_from_storage = true;
        self.restored_conversation_count = restored.conversations.len();
        let stamps = restored.conversations.iter().map(|record| record.updated);
        self.last_stamp = stamps.max().unwrap_or(0);
        for issue in restored.issues {
            self.push_log(&format!("persist: {}", issue));
        }
        if let Some(persisted) = restored.settings.as_ref() {
            let previous = self.settings.clone();
            let mut next = previous.clone();
            next.apply_persisted(persisted);
            let engine_changed = previous.context_len != next.context_len
                || previous.max_new_tokens != next.max_new_tokens
                || previous.workers != next.workers
                || previous.backend != next.backend
                || previous.sampler_config() != next.sampler_config();
            self.settings = next;
            if engine_changed {
                let ok = self.try_reconfigure(previous.clone());
                if !ok {
                    self.settings = previous;
                    self.settings.apply_persisted_ui(persisted);
                    self.push_log("persist: engine settings rejected; previous config kept");
                }
            }
            self.sampler
                .set_interval_ms(self.settings.telemetry_refresh_ms);
            self.sampler.reset();
            self.push_log("persist: restored settings/theme");
            self.dirty_full = true;
        }
        if let Some(selection) = restored.model.clone() {
            self.restored_model_selection = Some(selection.clone());
            if selection.model_id == self.selected_model_id {
                // What the loaded model says is this boot's (its K/V storage
                // included); the saved label stands in only without one.
                self.cfg
                    .model_quant
                    .get_or_insert_with(|| selection.quant.clone());
                self.model_notice =
                    Some(format!("restored model selection: {}", selection.model_id));
            } else {
                self.push_log(&format!(
                    "persist: saved model {} not active (boot model {} keeps priority)",
                    selection.model_id, self.selected_model_id
                ));
            }
        }
        if let Some(record) = restored
            .conversations
            .into_iter()
            .max_by_key(|record| (record.updated, record.id))
        {
            self.restore_conversation_record(record);
        }
        self.dirty_full = true;
    }

    pub fn restored_from_storage(&self) -> bool {
        self.restored_from_storage
    }

    pub fn restored_model_selection(&self) -> Option<&persist::ModelSelection> {
        self.restored_model_selection.as_ref()
    }

    pub fn current_conversation_id(&self) -> Option<u32> {
        self.current_conversation.as_ref().map(|record| record.id)
    }

    pub fn current_conversation_turns(&self) -> usize {
        self.current_conversation
            .as_ref()
            .map(|record| record.messages.len())
            .unwrap_or(0)
    }

    pub fn restored_conversation_count(&self) -> usize {
        self.restored_conversation_count
    }

    pub fn model_switches_this_boot(&self) -> usize {
        self.model_switches_this_boot
    }

    pub fn persist_error(&self) -> Option<&str> {
        self.persist_error.as_deref()
    }

    /// One-line restore summary for serial logs and QEMU scenarios.
    pub fn debug_restore_status(&self) -> String {
        let model_restored = self
            .restored_model_selection
            .as_ref()
            .is_some_and(|selection| selection.model_id == self.selected_model_id);
        let (conversation, turns) = match self.current_conversation_id() {
            Some(id) => (format!("{}", id), self.current_conversation_turns()),
            None => (String::from("none"), 0),
        };
        format!(
            "storage={} model={} model_restored={} conversation_id={} turns={} conversations={} theme={}",
            if self.restored_from_storage {
                "present"
            } else {
                "no_storage"
            },
            self.selected_model_id,
            model_restored,
            conversation,
            turns,
            self.restored_conversation_count,
            self.settings.theme.name()
        )
    }

    pub fn storage_snapshot(&self) -> Option<&StorageSnapshot> {
        self.storage_snapshot.as_ref()
    }

    pub fn storage_error(&self) -> Option<&str> {
        self.storage_error.as_deref()
    }

    pub fn storage_notice(&self) -> Option<&str> {
        self.storage_notice.as_deref()
    }

    pub fn storage_epoch(&self) -> u64 {
        self.storage_epoch
    }

    pub fn storage_debug_status(&self) -> &str {
        self.storage_status.as_str()
    }

    fn set_storage_event(&mut self, status: String) {
        self.storage_status = status;
        self.storage_epoch = self.storage_epoch.wrapping_add(1);
    }

    fn refresh_storage(&mut self) {
        let mut snapshot: Option<StorageSnapshot> = None;
        let mounted = match self.cfg.store_host.as_mut() {
            Some(host) => {
                let out = &mut snapshot;
                host.with_store(&mut |store| {
                    *out = Some(storage::storage_snapshot(store, persist::Quotas::default()));
                })
            }
            None => false,
        };
        if mounted {
            self.storage_snapshot = snapshot;
            self.storage_error = None;
            self.storage_notice = None;
            let line = match self.storage_snapshot.as_ref() {
                Some(s) => format!(
                    "refresh disk=present read_only={} conv={} bench={} logs={}",
                    s.read_only, s.conversations.files, s.benchmarks.files, s.logs.files
                ),
                None => String::from("refresh disk=no_storage"),
            };
            self.set_storage_event(line);
        } else {
            self.storage_snapshot = None;
            self.storage_error = None;
            self.storage_notice = None;
            self.set_storage_event(String::from("refresh disk=no_storage"));
        }
        self.dirty_full = true;
    }

    fn handle_storage_clear(&mut self, action: HitAction) {
        if self.screen != Screen::System || self.system_view != SystemView::Storage {
            return;
        }
        let Some(rect) = self
            .hits
            .iter()
            .find(|h| h.action == action)
            .map(|h| h.rect)
        else {
            return;
        };
        match self.confirm.on_tap(rect, self.now_ns) {
            ConfirmOutcome::Confirmed => {
                let history = action == HitAction::StorageClearHistory;
                let mut outcome: Result<u64, String> = Err(String::from("no storage"));
                let mounted = match self.cfg.store_host.as_mut() {
                    Some(host) => {
                        let out = &mut outcome;
                        host.with_store(&mut |store| {
                            *out = if history {
                                storage::clear_benchmarks(store)
                            } else {
                                storage::clear_logs(store)
                            };
                        })
                    }
                    None => false,
                };
                let op = if history { "history" } else { "logs" };
                self.refresh_storage();
                match (mounted, outcome) {
                    (true, Ok(removed)) => {
                        let notice = format!("cleared {} ({} files removed)", op, removed);
                        self.push_log(&format!("storage: {}", notice));
                        self.storage_error = None;
                        self.storage_notice = Some(notice);
                        self.set_storage_event(format!("clear_{} removed={}", op, removed));
                    }
                    (true, Err(error)) => {
                        let message = format!("clear {} failed: {}", op, error);
                        self.push_log(&format!("storage: {}", message));
                        self.storage_notice = None;
                        self.storage_error = Some(message);
                        self.set_storage_event(format!("clear_{} error=io", op));
                    }
                    (false, _) => {
                        let message = format!("no storage: unable to clear {}", op);
                        self.push_log(&format!("storage: {}", message));
                        self.storage_notice = None;
                        self.storage_error = Some(message.clone());
                        self.set_storage_event(format!("clear_{} error=no_storage", op));
                    }
                }
                self.dirty_full = true;
            }
            ConfirmOutcome::Armed | ConfirmOutcome::ExpiredAndArmed => {
                self.push_log("storage: tap again to confirm clear");
                self.mark_rect(rect);
            }
            _ => {}
        }
    }

    pub fn active_config(&self) -> Option<EngineConfig> {
        self.active_config
    }

    pub fn metrics(&self) -> telemetry::InferenceMetrics {
        self.metrics
    }

    pub fn profile(&self) -> ProfileSnapshot {
        self.profile
    }

    pub fn history(&self) -> &telemetry::History {
        &self.history
    }

    /// True while a generation is running (kernel thermal gate uses this).
    /// Whether the model computes a reply, the user's or an API job's.
    pub fn is_generating(&self) -> bool {
        self.engine_active || self.api_holds() || self.job_holds()
    }

    pub fn keycaps(&self) -> &[KeyCap] {
        &self.keycaps
    }

    pub fn set_keycaps(&mut self, keycaps: Vec<KeyCap>) {
        self.keycaps = keycaps;
        self.keycaps_external = true;
        self.mark_chat_keyboard_or_full();
    }

    pub fn invalidate_all(&mut self) {
        self.dirty_full = true;
        self.chat.grid.invalidate();
    }

    /// Fixed post-generation pacing interval currently configured (0 = off).
    pub fn pacing_interval_ns(&self) -> u64 {
        (self.settings.pacing_interval_s as u64).saturating_mul(1_000_000_000)
    }

    /// Physical keyboard activity signal from the input layer / kernel.
    pub fn set_telemetry_expanded(&mut self, expanded: bool) {
        if self.telemetry_expanded != expanded {
            self.telemetry_expanded = expanded;
            self.dirty_full = true;
        }
    }

    pub fn set_physical_keyboard(&mut self, active: bool) {
        if self.physical_keyboard != active {
            self.physical_keyboard = active;
            if self.screen == Screen::Chat {
                self.dirty_full = true;
            }
        }
    }

    /// Kernel helper: record a physical key event for auto-hide.
    pub fn record_physical_key(&mut self, key: platform_api::Key, pressed: bool, now_ns: u64) {
        self.physical_state.record_event(key, pressed, now_ns);
        let active = self.physical_state.physical_keyboard_active(now_ns);
        self.set_physical_keyboard(active);
    }

    pub fn set_thermal_cooldown(&mut self, remaining_ns: u64) {
        self.set_thermal_cooldown_at(self.now_ns, remaining_ns);
    }

    pub fn set_thermal_cooldown_at(&mut self, now_ns: u64, remaining_ns: u64) {
        let until = if remaining_ns == 0 {
            None
        } else {
            Some(now_ns.saturating_add(remaining_ns))
        };
        if self.thermal_cooldown_until_ns == until {
            return;
        }
        let old_notice = self.thermal_notice();
        self.thermal_cooldown_until_ns = until;
        let new_notice = self.thermal_notice();
        if old_notice.is_none() && new_notice.is_some() {
            let sensor_based = self.cfg.thermal.is_some() && self.temp_mc.is_some();
            let msg = if sensor_based {
                format!(
                    "thermal: cooling down ({} s)",
                    self.thermal_seconds_at(until.unwrap_or(self.now_ns))
                )
            } else {
                format!(
                    "pacing: {} s (fixed interval, no thermal sensor)",
                    self.thermal_seconds_at(until.unwrap_or(self.now_ns))
                )
            };
            self.push_log(&msg);
        } else if old_notice.is_some() && new_notice.is_none() {
            self.push_log("thermal: cool-down complete");
        }
        if old_notice != new_notice {
            self.mark_status();
            self.mark_chat_metrics();
            self.mark_prompt();
        }
    }

    /// Sets (or clears) the thermal warning banner fed by the platform's
    /// thermal policy (over-temperature, stop reason). It takes precedence
    /// over the cool-down countdown in [`Self::thermal_notice`].
    pub fn set_thermal_warning(&mut self, warning: Option<String>) {
        if self.thermal_warning == warning {
            return;
        }
        if let Some(w) = warning.as_ref() {
            self.push_log(&format!("thermal: {}", w));
        }
        self.thermal_warning = warning;
        self.mark_status();
        self.mark_chat_metrics();
        self.mark_prompt();
    }

    /// Adds a line under the reply saying why it ended.
    pub fn note_reply_end(&mut self, line: &str) {
        self.append_line(ChatRole::Warning, line);
    }

    /// Whether something is under way that the loop must not wait in, or that
    /// the screen must show.
    pub fn is_working(&self) -> bool {
        self.is_generating()
            || matches!(self.bench_status, BenchStatus::Running { .. })
            || self.verifying.is_some()
            || self.load_job.is_some()
            || self.apply_due.is_some()
    }

    fn screen_must_stay(&self) -> bool {
        self.is_working()
            || self.camera_open()
            || self.ending
            || self.attention
            || self.thermal_prompt_queued
            || self.thermal_warning.is_some()
            || self.thermal_cooldown_until_ns.is_some()
            || self.model_error.is_some()
            || self.persist_error.is_some()
    }

    /// How the picture is shown now.
    pub fn screen_level(&self) -> ScreenLevel {
        self.screen_idle.level()
    }

    /// A finger on the glass. False: the touch only woke the screen, and must
    /// reach no control.
    pub fn touch_passes(&mut self, slot: u8, phase: TouchPhase, now_ns: u64) -> bool {
        let down = phase == TouchPhase::Down;
        let passes = self
            .screen_idle
            .touch(now_ns, slot, down, phase == TouchPhase::Up);
        self.attention &= !(down && passes);
        passes
    }

    /// Any other input: a key, a command from the computer.
    pub fn wake_screen(&mut self, now_ns: u64) {
        self.screen_idle.wake(now_ns);
        self.attention = false;
    }

    /// Before a restart or power off: stops what is computed, saves the chat
    /// and the settings, and starts nothing new. Never waits.
    pub fn prepare_end(&mut self) {
        if self.ending {
            return;
        }
        self.ending = true;
        self.cancel_load();
        self.on_action(UiAction::Cancel);
        self.cancel_verify();
        self.flush_config();
        self.persist_settings();
        self.persist_current_conversation();
        self.wake_screen(self.now_ns);
        self.append_line(ChatRole::Warning, "restarting: saving and ending");
        self.dirty_full = true;
    }

    /// The end was not reached: power off came back.
    pub fn end_failed(&mut self, why: &str) {
        self.ending = false;
        self.append_line(ChatRole::Warning, why);
        self.dirty_full = true;
    }

    /// Takes the pending platform request (reboot) raised by an on-screen
    /// control; the kernel loop carries it out.
    pub fn take_system_request(&mut self) -> Option<crate::input::SystemRequest> {
        self.system_request.take()
    }

    /// The thermal state, for the System screen.
    pub fn set_heat(&mut self, heat: Heat) {
        if self.heat != heat {
            self.heat = heat;
            self.dirty_full |= self.screen == Screen::System;
        }
    }

    /// The minutes without input before the screen dims, until someone sets
    /// others: for a board whose screen costs the same in black.
    pub fn suggest_screen_minutes(&mut self, minutes: u32) {
        if self.settings.screen_minutes == 0 {
            self.settings.screen_minutes = minutes;
        }
    }

    /// The battery in percent and whether it charges, for the top line; a
    /// board without a gauge leaves it out.
    pub fn set_battery(&mut self, battery: Option<(u8, bool)>) {
        if self.battery != battery {
            self.battery = battery;
            self.mark_status();
            self.mark_chat_metrics();
        }
    }

    pub fn thermal_warning(&self) -> Option<&str> {
        self.thermal_warning.as_deref()
    }

    pub fn thermal_cooldown_remaining_ns(&self, now_ns: u64) -> u64 {
        self.thermal_cooldown_until_ns
            .map(|until| until.saturating_sub(now_ns))
            .unwrap_or(0)
    }

    fn thermal_seconds_at(&self, deadline_ns: u64) -> u64 {
        let remaining = deadline_ns.saturating_sub(self.now_ns);
        remaining.saturating_add(999_999_999) / 1_000_000_000
    }

    /// Visible notice: "cooling down (N s)" only with a real thermal sensor
    /// reading; otherwise a fixed pacing interval is labelled "pacing N s".
    pub fn thermal_notice(&self) -> Option<String> {
        if let Some(w) = self.thermal_warning.as_ref() {
            return Some(w.clone());
        }
        let remaining = self.thermal_cooldown_remaining_ns(self.now_ns);
        if remaining == 0 {
            return None;
        }
        let secs = remaining.saturating_add(999_999_999) / 1_000_000_000;
        let sensor_based = self.cfg.thermal.is_some() && self.temp_mc.is_some();
        if sensor_based {
            Some(format!("cooling down ({} s)", secs))
        } else {
            Some(format!("pacing {} s", secs))
        }
    }

    /// The line above the composer while a prompt waits to be sent or is being
    /// read. It says
    /// "cooling down" only with a real sensor reading, like the notice.
    fn wait_line_now(&self) -> Option<WaitLine> {
        if let Some(line) = self.voice_line {
            return Some((line.into(), None));
        }
        let remaining = self.thermal_cooldown_remaining_ns(self.now_ns);
        if !self.thermal_prompt_queued || remaining == 0 {
            if let Some((read, total)) = self.prompt_progress() {
                let text = format!("Reading your message {read}/{total}");
                return Some((text, Some((read, total))));
            }
            let why = self.read_only_reason()?;
            return Some((format!("Read only: {why}"), None));
        }
        let secs = remaining.saturating_add(999_999_999) / 1_000_000_000;
        let why = if self.cfg.thermal.is_some() && self.temp_mc.is_some() {
            "Cooling down"
        } else {
            "Waiting between answers"
        };
        Some((format!("{why}, sends in {secs} s"), None))
    }

    pub(crate) fn wait_line(&self) -> Option<(&str, Option<(usize, usize)>)> {
        self.wait_shown
            .as_ref()
            .map(|(text, progress)| (text.as_str(), *progress))
    }

    pub(crate) fn prompt_progress(&self) -> Option<(usize, usize)> {
        // Not the prompt of a job.
        if self.api_holds() || self.job_holds() {
            return None;
        }
        self.cfg.engine()?.prompt_progress()
    }

    pub(crate) fn latest_shown(&self) -> bool {
        self.latest_shown
    }

    pub(crate) fn keyboard_shown(&self) -> bool {
        !self.keyboard_hidden && !self.physical_keyboard
    }

    pub(crate) fn history_notice(&self) -> Option<&str> {
        self.history_notice.as_deref()
    }

    /// Whether the chats are lost at a restart.
    pub(crate) fn chats_are_volatile(&self) -> bool {
        self.cfg
            .store_host
            .as_ref()
            .is_some_and(|h| h.is_volatile())
    }

    pub fn thermal_prompt_queued(&self) -> bool {
        self.thermal_prompt_queued
    }

    pub fn navigate(&mut self, screen: Screen) {
        if self.screen != screen {
            self.camera_close();
            self.flush_config();
            let msg = format!("ui: open {}", screen.as_str());
            self.screen = screen;
            self.drag_accum = 0;
            self.key_slot = None;
            self.glide = None;
            if let Some(kb) = self.keyboard.as_mut() {
                kb.press_cancel();
            }
            self.confirm.cancel();
            self.wifi_left();
            self.dirty_full = true;
            if screen == Screen::System {
                self.system_scroll = 0;
            }
            if screen == Screen::History {
                self.history_scroll = 0;
                self.refresh_history();
            }
            self.push_log(&msg);
        }
    }

    pub(crate) fn push_log(&mut self, line: &str) {
        let stamped = format!("{} {}", screens::format_clock(self.now_ns), line);
        if self.log.len() >= LOG_CAPACITY {
            self.log.pop_front();
        }
        self.log.push_back(stamped);
        if self.screen == Screen::System && self.system_view == SystemView::Diagnostics {
            self.mark_content_or_full();
        }
    }

    fn mark_conversation(&mut self) {
        match self.last_layout {
            Some(layout) => self.mark_rect(layout.plan.conversation),
            None => self.dirty_full = true,
        }
    }

    fn mark_rect(&mut self, rect: Rect) {
        if self.dirty_full {
            return;
        }
        if rect.w == 0 || rect.h == 0 {
            return;
        }
        let screen_rect = match self.last_layout {
            Some(layout) => layout.plan.screen,
            None => {
                self.dirty_full = true;
                return;
            }
        };
        let Some(clipped) = intersect(rect, screen_rect) else {
            return;
        };
        // Coalesce only overlapping rects: adjacent metrics/status/grid bands
        // stay separate presents instead of being unioned into a large rect.
        for existing in self.dirty_rects.iter_mut() {
            if overlaps(*existing, clipped) {
                *existing = union_rect(*existing, clipped);
                return;
            }
        }
        if self.dirty_rects.len() >= 12 {
            let mut all = self.dirty_rects[0];
            for r in self.dirty_rects.iter().skip(1) {
                all = union_rect(all, *r);
            }
            self.dirty_rects.clear();
            self.dirty_rects.push(union_rect(all, clipped));
        } else {
            self.dirty_rects.push(clipped);
        }
    }

    fn mark_content_or_full(&mut self) {
        match self.last_layout {
            Some(layout) => {
                let content = layout.content_rect();
                self.mark_rect(content);
            }
            None => self.dirty_full = true,
        }
    }

    fn mark_status(&mut self) {
        if let Some(layout) = self.last_layout {
            let r = layout.plan.status;
            self.mark_rect(r);
        } else {
            self.dirty_full = true;
        }
    }

    fn mark_chat_metrics(&mut self) {
        if self.screen != Screen::Chat {
            return;
        }
        if let Some(layout) = self.last_layout {
            let r = layout.plan.perf_strip;
            self.mark_rect(r);
            self.mark_status();
        } else {
            self.dirty_full = true;
        }
    }

    fn mark_prompt(&mut self) {
        if self.screen == Screen::Chat {
            if let Some(layout) = self.last_layout {
                self.mark_rect(layout.plan.composer);
            } else {
                self.dirty_full = true;
            }
        }
    }

    /// The chat, or a page that asks for something typed.
    fn keyboard_in_use(&self) -> bool {
        self.screen == Screen::Chat || self.wifi_typing()
    }

    pub(crate) fn keyboard_hidden(&self) -> bool {
        self.keyboard_hidden
    }

    fn mark_chat_keyboard_or_full(&mut self) {
        if self.screen == Screen::Chat {
            if let Some(layout) = self.last_layout {
                let r = layout.plan.keyboard;
                if r.w > 0 && r.h > 0 {
                    self.mark_rect(r);
                    return;
                }
            }
        }
        self.dirty_full = true;
    }

    fn mark_chat_grid(&mut self) {
        if self.screen != Screen::Chat {
            return;
        }
        let (Some(layout), Some((first, last))) = (self.last_layout, self.chat.grid.dirty_bounds())
        else {
            if self.last_layout.is_none() {
                self.dirty_full = true;
            }
            return;
        };
        let rect = self.grid_rows_rect(&layout, first, last);
        self.mark_rect(rect);
    }

    fn grid_rows_rect(&self, layout: &Layout, first: usize, last: usize) -> Rect {
        let fh = layout.font_h.max(1);
        let conv = layout.plan.conversation;
        Rect {
            x: conv.x,
            y: conv.y.saturating_add((first as u32).saturating_mul(fh)),
            w: conv.w,
            h: ((last.saturating_sub(first) as u32).saturating_add(1)).saturating_mul(fh),
        }
    }

    fn refresh_stats(&mut self) {
        let mut backend = None;
        if let Some(engine) = self.cfg.engine() {
            self.stats = engine.stats();
            backend = engine.active_backend_name();
        }
        if let Some(name) = backend {
            if name != self.active_backend_name {
                self.active_backend_name = String::from(name);
                self.mark_status();
            }
        }
    }

    // ------------------------------------------------------------- telemetry

    fn refresh_telemetry(&mut self, now_ns: u64, record_decode: bool) {
        struct TickClock(u64);
        impl Clock for TickClock {
            fn now_ns(&self) -> u64 {
                self.0
            }
        }
        let mut host_profile = match self.cfg.model_host.as_mut() {
            Some(host) => host.profile_snapshot(),
            None => ProfileSnapshot::default(),
        };
        let mut inference = InferenceMetrics::default();
        if let Some(engine) = self.cfg.engine() {
            engine.metrics(&mut inference);
        }
        let stats = self.stats;
        if inference.prefill_tok_s.is_none() {
            inference.prefill_tok_s = stats.prefill_tok_s;
        }
        if inference.decode_tok_s.is_none() {
            inference.decode_tok_s = stats.decode_tok_s;
        }
        if inference.ttft_ms.is_none() {
            inference.ttft_ms = stats.ttft_ms;
        }
        if inference.generated_tokens == 0 {
            inference.generated_tokens = stats.generated_tokens as u32;
        }
        if inference.context_used == 0 {
            inference.context_used = stats.context_used as u32;
        }
        if inference.context_limit == 0 {
            inference.context_limit = stats.context_limit as u32;
        }
        if inference.active_workers == 0 {
            if let Some(cfg) = self.active_config {
                inference.active_workers = cfg.workers as u32;
            }
        }

        let mut snapshot = self.snapshot;
        let mut mem = self.cfg.memory_extra;
        if let Some(b) = stats.weight_bytes {
            mem.weights_bytes = Some(b);
        }
        if let Some(b) = stats.kv_cache_bytes {
            mem.kv_cache_bytes = Some(b);
        }
        if let Some(b) = stats.scratch_bytes {
            mem.scratch_bytes = Some(b);
        }
        if let Some(b) = stats.engine_memory_bytes {
            mem.engine_current_bytes = Some(b);
        }
        if let Some(info) = self.last_info {
            let fb_bytes = (info.stride_bytes as u64).saturating_mul(info.height as u64);
            if fb_bytes > 0 {
                mem.framebuffer_bytes = Some(fb_bytes);
            }
        }
        snapshot.memory = mem;
        let sensor_reading = self.cfg.thermal.is_some() && self.temp_mc.is_some();
        let cooling_down = sensor_reading && self.thermal_cooldown_remaining_ns(self.now_ns) > 0;

        let clock = TickClock(now_ns);
        let sources = PlatformSources {
            clock: &clock,
            pool: self.cfg.worker_pool,
            topology: self.cfg.cpu_topology,
            frequency: self.cfg.cpu_frequency,
            thermal: self.cfg.thermal.as_deref(),
            memory: self.cfg.memory_source,
            cooling_down,
        };
        let mut cores = self.cores;
        let Some(n_cores) =
            self.sampler
                .sample(&sources, &mut inference, &mut snapshot, &mut cores)
        else {
            return;
        };
        self.cores = cores;
        self.core_count = n_cores;
        self.metrics = snapshot.inference;
        self.memory = snapshot.memory;
        self.snapshot = snapshot;
        self.temp_mc = snapshot.thermal.temp_millicelsius;
        let m = self.metrics;
        let mem = self.memory;
        // Merge measured TUI metrics into the host profiler snapshot; unmeasured
        // fields stay None (rendered N/A) rather than being invented.
        if host_profile.ttft_ms.is_none() {
            host_profile.ttft_ms = m.ttft_ms.or(stats.ttft_ms).map(|v| v as f64);
        }
        if host_profile.ttft_ns.is_none() {
            host_profile.ttft_ns = host_profile.ttft_ms.map(|ms| (ms * 1_000_000.0) as u64);
        }
        if host_profile.prompt_tok_s.is_none() {
            host_profile.prompt_tok_s = m.prefill_tok_s.or(stats.prefill_tok_s).map(|v| v as f64);
        }
        if host_profile.decode_tok_s.is_none() {
            host_profile.decode_tok_s = m.decode_tok_s.or(stats.decode_tok_s).map(|v| v as f64);
        }
        if mem.engine_peak_bytes.is_some() {
            host_profile.peak_heap_bytes = mem.engine_peak_bytes;
        }
        let kv_bytes = self.stats.kv_cache_bytes.or(mem.kv_cache_bytes);
        if kv_bytes.is_some() {
            host_profile.kv_cache_bytes = kv_bytes;
        }
        if host_profile.kv_cache_bytes.is_some()
            && host_profile.kv_cache_capacity_tokens.is_none()
            && m.context_limit > 0
        {
            let used = m.context_used;
            let cap = m.context_limit;
            host_profile.kv_cache_used_tokens = Some(used);
            host_profile.kv_cache_capacity_tokens = Some(cap);
            host_profile.kv_cache_used_permille = Some(((used as u64 * 1000) / cap as u64) as u32);
        }
        self.profile = host_profile;

        // Bounded history: only measured, non-duplicate samples. Decode/ITL
        // are recorded only while a generation is active so idle repeats do
        // not fabricate a flat throughput trace.
        let active = record_decode;
        let mut history_changed = false;
        if active {
            if let Some(v) = m.decode_tok_s.filter(|v| v.is_finite() && *v > 0.0) {
                let v = if v >= u32::MAX as f32 {
                    u32::MAX
                } else {
                    (v * 1000.0) as u32
                };
                self.history.decode_mtok_s.push(v);
                history_changed = true;
            }
            if let Some(v) = m.itl_p50_ms.filter(|v| v.is_finite() && *v > 0.0) {
                let v = if v >= u32::MAX as f32 {
                    u32::MAX
                } else {
                    (v * 1000.0) as u32
                };
                self.history.itl_us.push(v);
                history_changed = true;
            }
        }
        if let Some(t) = self.temp_mc {
            if self.history.temp_mc.latest() != Some(t) {
                self.history.temp_mc.push(t);
                history_changed = true;
            }
        }
        if let Some(b) = mem.engine_current_bytes {
            let kib = u32::try_from(b / 1024).unwrap_or(u32::MAX);
            if self.history.mem_kib.latest() != Some(kib) {
                self.history.mem_kib.push(kib);
                history_changed = true;
            }
        }
        let values_changed =
            snapshot_without_time(&snapshot) != snapshot_without_time(&self.last_snapshot_display);
        self.last_snapshot_display = snapshot;
        if values_changed || history_changed {
            self.mark_telemetry_regions();
        }
    }

    /// Marks the System page only if it would look different.
    fn mark_system_if_changed(&mut self) {
        let same = self.last_layout.is_some_and(|layout| {
            screens::system::shown_text(self, &layout)
                .is_some_and(|text| Some(text) == self.system_shown)
        });
        if !same {
            self.mark_content_or_full();
        }
    }

    fn mark_telemetry_regions(&mut self) {
        if self.last_layout.is_none() {
            self.dirty_full = true;
            return;
        }
        match self.screen {
            Screen::System => self.mark_system_if_changed(),
            Screen::Chat => {
                self.mark_chat_metrics();
                if let Some(layout) = self.last_layout {
                    if layout.plan.perf_panel.w > 0 && layout.plan.perf_panel.h > 0 {
                        self.mark_rect(layout.plan.perf_panel);
                    }
                    if layout.plan.telemetry.w > 0 && layout.plan.telemetry.h > 0 {
                        self.mark_rect(layout.plan.telemetry);
                    }
                }
            }
            _ => {}
        }
    }

    // --------------------------------------------------------------- chat

    fn write_grid_keep_scroll(&mut self, text: &str, fg: u32, bg: u32) {
        let offset = self.chat.grid.scroll_offset();
        let hist = self.chat.grid.history_len();
        self.chat.grid.write_styled(text, fg, bg);
        if offset > 0 {
            let added = self.chat.grid.history_len().saturating_sub(hist);
            self.chat.grid.scroll_up(offset.saturating_add(added));
        }
    }

    fn append_line(&mut self, role: ChatRole, text: &str) {
        if self.chat.lines.len() >= TRANSCRIPT_CAPACITY {
            self.chat.lines.remove(0);
        }
        self.attention |= role == ChatRole::Warning;
        self.chat.lines.push(ChatLine {
            role,
            text: String::from(text),
            struck: false,
        });
        self.begin_line(role);
        let theme = self.theme();
        let fg = role.color(&theme);
        let bg = theme.background;
        self.write_grid_keep_scroll(text, fg, bg);
        self.write_grid_keep_scroll("\n", fg, bg);
        self.mark_chat_grid();
    }

    /// [`begin_block`] on the shown grid, for a line of `role`.
    fn begin_line(&mut self, role: ChatRole) {
        let theme = self.theme();
        let offset = self.chat.grid.scroll_offset();
        let before = self.chat.grid.history_len();
        begin_block(&mut self.chat.grid, role, &theme);
        if offset > 0 {
            let added = self.chat.grid.history_len().saturating_sub(before);
            self.chat.grid.scroll_up(offset.saturating_add(added));
        }
    }

    fn rebuild_chat_grid(&mut self) {
        let theme = self.theme();
        let (cols, rows) = self
            .last_layout
            .map(|l| {
                let text = screens::chat::text_rect(l.plan.conversation, l.font_w);
                (
                    (text.w / l.font_w.max(1)).max(1) as usize,
                    (l.plan.conversation.h / l.font_h.max(1)).max(1) as usize,
                )
            })
            .unwrap_or((80, 24));
        let mut grid = TextGrid::new(cols, rows, HISTORY_ROWS, theme.text, theme.background);
        let n = self.chat.lines.len();
        for (i, line) in self.chat.lines.iter().enumerate() {
            let fg = if line.struck {
                theme.text_dim
            } else {
                line.role.color(&theme)
            };
            let bg = if line.struck {
                theme.surface
            } else {
                theme.background
            };
            if line.text.is_empty() && line.role == ChatRole::Assistant && i + 1 < n {
                continue;
            }
            begin_block(&mut grid, line.role, &theme);
            if !line.text.is_empty() {
                grid.write_styled(&line.text, fg, bg);
            }
            let is_streaming_tail =
                self.chat.streaming && i + 1 == n && line.role == ChatRole::Assistant;
            if !is_streaming_tail {
                grid.write_styled("\n", fg, bg);
            }
        }
        grid.set_cursor_visible(self.chat.streaming);
        self.chat.grid = grid;
        self.mark_chat_grid();
    }

    pub fn set_theme(&mut self, theme: ThemeId) {
        if self.settings.theme == theme {
            return;
        }
        self.settings.theme = theme;
        self.rebuild_chat_grid();
        self.dirty_full = true;
        self.persist_settings();
    }

    fn clear_conversation(&mut self) {
        self.api_yield();
        if self.engine_active {
            self.cancel_generation();
        }
        if let Some(engine) = self.cfg.engine_mut() {
            engine.reset();
        }
        self.refresh_stats();
        self.thermal_prompt_queued = false;
        self.speech_wanted = false;
        self.chat.lines.clear();
        self.chat.grid.clear();
        self.chat.prompt.clear();
        self.chat.cursor = 0;
        self.chat.streaming = false;
        self.chat.grid.set_cursor_visible(false);
        self.set_current_chat(None);
        self.confirm.cancel();
        self.command_clear_until = None;
        self.mark_chat_grid();
        self.mark_prompt();
        self.mark_chat_metrics();
        self.push_log("chat: cleared");
    }

    fn new_conversation(&mut self) {
        self.camera_close();
        self.camera_drop();
        self.api_yield();
        if self.engine_active {
            self.cancel_generation();
        }
        // Not one that was just deleted, nor one the model has not read yet.
        let keep = self.current_conversation.is_some() && self.resume.is_none();
        if let Some(engine) = self.cfg.engine_mut() {
            if keep {
                engine.park_chat();
            }
            engine.reset();
        }
        self.chat.lines.clear();
        self.chat.grid.clear();
        self.chat.prompt.clear();
        self.chat.cursor = 0;
        self.chat.streaming = false;
        self.chat.grid.set_cursor_visible(false);
        self.set_current_chat(None);
        self.thermal_prompt_queued = false;
        self.speech_wanted = false;
        self.command_clear_until = None;
        self.confirm.cancel();
        // A pending engine config that failed with WouldDiscardHistory can now
        // be applied to the fresh conversation.
        if self.reconfig_status.as_ref().is_some_and(|s| s.pending) {
            let prev = self.settings.clone();
            let _ = self.try_reconfigure(prev);
            self.sync_reconfig_notice();
        }
        self.refresh_stats();
        self.mark_chat_grid();
        self.mark_prompt();
        self.mark_chat_metrics();
        self.push_log("chat: new conversation");
    }

    fn submit_prompt(&mut self) {
        if self.ending {
            return;
        }
        self.camera_close();
        // A prompt never runs with a setting that is shown but not applied.
        self.flush_config();
        if self.chat.prompt.is_empty() {
            return;
        }
        if !self.is_model_ready() {
            let msg = format!("cannot send: {}", self.model_display_name());
            self.append_line(ChatRole::Warning, &msg);
            self.push_log(&format!("chat: refused: {}", msg));
            self.chat.prompt.clear();
            self.chat.cursor = 0;
            self.mark_prompt();
            self.dirty_full = true;
            return;
        }
        if self.engine_active || matches!(self.bench_status, BenchStatus::Running { .. }) {
            return;
        }
        let prompt: String = self.chat.prompt.iter().collect();
        let trimmed = prompt.trim();
        if trimmed.starts_with('/') {
            self.chat.prompt.clear();
            self.chat.cursor = 0;
            self.mark_prompt();
            self.handle_command_line(trimmed);
            return;
        }
        if let Some(why) = self.read_only_reason() {
            self.say_read_only(&why);
            return;
        }
        self.api_yield();
        if self.thermal_cooldown_remaining_ns(self.now_ns) > 0 {
            if !self.thermal_prompt_queued {
                self.thermal_prompt_queued = true;
                self.set_aside = None;
                self.push_log("thermal: prompt queued");
                self.mark_status();
                self.mark_chat_metrics();
                self.mark_prompt();
            }
            return;
        }
        self.chat.prompt.clear();
        self.chat.cursor = 0;
        self.mark_prompt();
        if self.chat.lines.len() >= TRANSCRIPT_CAPACITY {
            self.chat.lines.remove(0);
        }
        let theme = self.theme();
        let media = self.media.take();
        // The camera's button says whether a picture waits.
        self.dirty_full |= media.is_some();
        let shown = match &media {
            Some(crate::engine::Media::Picture(_)) => "[picture] ",
            Some(crate::engine::Media::Sound(_)) => "[sound] ",
            None => "",
        };
        let user_line = format!("> {shown}{prompt}");
        self.append_line(ChatRole::User, &user_line);
        // Begin an assistant line (no newline yet); streaming tokens append.
        if self.chat.lines.len() >= TRANSCRIPT_CAPACITY {
            self.chat.lines.remove(0);
        }
        self.chat.lines.push(ChatLine {
            role: ChatRole::Assistant,
            text: String::new(),
            struck: false,
        });
        // The engine may have been replaced by a model switch since the
        // setting changed; apply it to every turn.
        let policy = self.history_policy();
        let restored = self.restore_to_engine();
        let started = match self.cfg.engine_mut() {
            Some(_) if restored.is_err() => restored,
            Some(engine) => {
                engine.set_thinking(self.settings.thinking);
                engine.set_thinking_history(policy);
                match media {
                    Some(media) => engine.start_with(media, &prompt, self.now_ns),
                    None => engine.start(&prompt, self.now_ns),
                }
            }
            None => Err(EngineError::LoadFailed("no model ready")),
        };
        match started {
            Ok(()) => {
                self.resume = None;
                self.sent_ns = self.now_ns;
                self.begin_line(ChatRole::Assistant);
                self.engine_active = true;
                self.chat.streaming = true;
                self.chat.grid.set_cursor_visible(true);
                self.mark_chat_grid();
                self.mark_prompt();
                self.mark_chat_metrics();
                self.mark_status();
                self.push_log("chat: generation started");
                self.begin_persisted_turn(&prompt);
            }
            Err(err) => {
                // Remove the empty assistant line; report genuine error in red.
                self.chat.lines.pop();
                let line = format!("error: {}", err.message());
                self.append_line(ChatRole::Error, &line);
                if err == EngineError::ContextExhausted {
                    self.append_line(
                        ChatRole::Meta,
                        "(not sent: the context is full; /new starts a new chat)",
                    );
                }
                let msg = format!("chat: start failed: {}", err.message());
                self.push_log(&msg);
                self.chat.streaming = false;
                self.chat.grid.set_cursor_visible(false);
                let _ = theme;
            }
        }
        self.refresh_stats();
        self.mark_chat_metrics();
    }

    fn cancel_generation(&mut self) {
        if !self.engine_active {
            return;
        }
        if let Some(engine) = self.cfg.engine_mut() {
            engine.cancel();
        }
        self.engine_active = false;
        if core::mem::take(&mut self.speaking) {
            self.push_log("speech: cancelled");
            self.mark_prompt();
            return;
        }
        self.chat.grid.set_cursor_visible(false);
        self.chat.streaming = false;
        self.finish_cancelled_turn();
        self.note_history_reset();
        self.push_log("chat: cancelled");
        if let Some(record) = self.current_conversation.as_mut() {
            if record.messages.last().map(|m| m.role) == Some(persist::Role::Assistant)
                && record.messages.last().is_some_and(|m| m.text.is_empty())
            {
                record.messages.pop();
            }
        }
        self.drop_unsent_message();
        self.persist_current_conversation();
        self.refresh_stats();
        self.sampler.reset();
        self.refresh_telemetry(self.now_ns, true);
        self.mark_prompt();
        self.mark_chat_metrics();
        self.mark_status();
        if self.screen == Screen::System && self.system_view == SystemView::Diagnostics {
            self.mark_content_or_full();
        }
    }

    /// Recurrent models (Qwen3.5) cannot drop a discarded turn from their
    /// state; the engine then resets the whole conversation. Earlier turns
    /// stay on screen, so say plainly that the model no longer has them.
    fn note_history_reset(&mut self) {
        if self
            .cfg
            .engine_mut()
            .is_some_and(|engine| engine.take_history_reset())
        {
            self.append_line(
                ChatRole::Warning,
                "[conversation reset — earlier turns are no longer in the model's context]",
            );
            self.push_log("chat: conversation reset (model state cannot rewind)");
        }
    }

    fn finish_assistant_neutral(&mut self, label: &str) {
        let theme = self.theme();
        let bg = theme.background;
        self.write_grid_keep_scroll("\n", theme.text, bg);
        self.append_line(ChatRole::Meta, label);
    }

    /// Applies the engine's cancel outcome to the transcript:
    /// * CommittedPartial -> keep the partial assistant turn and add a neutral
    ///   "[cancelled — kept N tokens]" label;
    /// * RolledBack (or unknown default) -> grey/strike the user prompt (and
    ///   any partial assistant text so the transcript matches model memory)
    ///   and add "[cancelled during prompt — not sent]".
    fn finish_cancelled_turn(&mut self) {
        let outcome = self
            .cfg
            .engine()
            .and_then(|engine| engine.last_cancel_outcome())
            .unwrap_or(CancelOutcome::RolledBack);
        match outcome {
            CancelOutcome::CommittedPartial { assistant_tokens } => {
                let label = format!("[cancelled — kept {} tokens]", assistant_tokens);
                self.finish_assistant_neutral(&label);
            }
            CancelOutcome::RolledBack => {
                // Remove an empty streaming assistant line or grey/strike any
                // partial assistant text that the model rolled back.
                let mut assistant_removed = false;
                if let Some(last) = self.chat.lines.last_mut() {
                    if last.role == ChatRole::Assistant && !self.chat.streaming {
                        if last.text.is_empty() {
                            assistant_removed = true;
                        } else {
                            last.struck = true;
                        }
                    }
                }
                if assistant_removed {
                    self.chat.lines.pop();
                }
                if let Some(user) = self
                    .chat
                    .lines
                    .iter_mut()
                    .rev()
                    .find(|l| l.role == ChatRole::User)
                {
                    user.struck = true;
                }
                // Rebuild grid from transcript so the existing prompt text is
                // recoloured greyed/struck.
                let old_offset = self.chat.grid.scroll_offset();
                self.rebuild_chat_grid();
                if old_offset > 0 {
                    self.chat.grid.scroll_up(old_offset);
                }
                self.append_line(ChatRole::Meta, "[cancelled during prompt — not sent]");
            }
        }
    }

    fn handle_engine_step(&mut self, step: EngineStep) {
        let theme = self.theme();
        let bg = theme.background;
        match step {
            Idle => {
                if self.engine_active {
                    self.engine_active = false;
                    self.chat.streaming = false;
                    self.chat.grid.set_cursor_visible(false);
                    self.push_log("engine: idle");
                    self.mark_chat_grid();
                    self.mark_prompt();
                }
            }
            Progress => {
                self.mark_chat_metrics();
            }
            Token(text) => {
                if !text.is_empty() {
                    if let Some(last) = self.chat.lines.last_mut() {
                        if last.role == ChatRole::Assistant {
                            last.text.push_str(&text);
                        }
                    }
                    self.write_grid_keep_scroll(&text, theme.text, bg);
                    self.mark_chat_grid();
                    self.append_assistant_record_token(&text);
                }
                self.mark_chat_metrics();
                self.mark_status();
            }
            Done => {
                self.engine_active = false;
                self.chat.streaming = false;
                self.chat.grid.set_cursor_visible(false);
                self.refresh_stats();
                let generated = self.stats.generated_tokens;
                let limit = self
                    .cfg
                    .engine()
                    .and_then(|engine| engine.turn_limit())
                    .or(self.active_config.map(|c| c.max_new_tokens))
                    .unwrap_or(0);
                let label = if limit > 0 && generated >= limit {
                    self.note_reply_end("(reply limit reached)");
                    format!("[end: limit {}]", limit)
                } else {
                    String::from("[end: EOS]")
                };
                self.finish_assistant_neutral(&label);
                self.push_log("chat: generation complete");
                self.persist_current_conversation();
                self.mark_prompt();
                self.mark_chat_metrics();
                self.mark_status();
            }
            Error(err) => {
                self.engine_active = false;
                self.chat.streaming = false;
                self.chat.grid.set_cursor_visible(false);
                if err == EngineError::Cancelled {
                    self.finish_cancelled_turn();
                    self.drop_unsent_message();
                } else {
                    let fg = theme.error;
                    self.write_grid_keep_scroll("\n", fg, bg);
                    let line = format!("error: {}", err.message());
                    self.append_line(ChatRole::Error, &line);
                    if err == EngineError::ContextExhausted {
                        self.note_reply_end(
                            "(reply stopped: the context is full; /new starts a new chat)",
                        );
                    }
                    let msg = format!("chat: engine error: {}", err.message());
                    self.push_log(&msg);
                }
                self.note_history_reset();
                self.persist_current_conversation();
                self.mark_prompt();
                self.mark_chat_metrics();
                self.mark_status();
            }
        }
        self.refresh_stats();
    }

    // ------------------------------------------------------------- commands

    fn handle_command_line(&mut self, line: &str) {
        if self.guest_command(line) {
            return;
        }
        match commands::parse(line) {
            Ok(cmd) => self.dispatch_command(cmd),
            Err(err) => {
                let text = format!("command error: {}", err);
                self.append_line(ChatRole::Warning, &text);
                self.mark_chat_metrics();
                self.push_log(&text);
            }
        }
    }

    fn dispatch_command(&mut self, cmd: Command) {
        let previous_settings = self.settings.clone();
        let is_theme_command = matches!(&cmd, Command::Theme(_));
        match cmd {
            Command::Help => {
                self.append_line(ChatRole::Meta, commands::HELP_TEXT);
                for line in self.guest_help() {
                    self.append_line(ChatRole::Meta, &line);
                }
            }
            Command::Stats | Command::Memory => {
                self.system_view = SystemView::Overview;
                self.navigate(Screen::System);
                self.system_scroll = 0;
                self.dirty_full = true;
            }
            Command::Bench => {
                self.navigate(Screen::Benchmark);
            }
            Command::Clear => {
                // Destructive: requires confirmation (second /clear within
                // the confirm window) unless triggered through the UI
                // ConfirmGesture path.
                let now = self.now_ns;
                let confirmed = self.command_clear_until.is_some_and(|until| now <= until);
                if confirmed {
                    self.clear_conversation();
                } else {
                    self.command_clear_until = Some(now.saturating_add(CONFIRM_TIMEOUT_NS));
                    let msg = "clear needs confirmation: type /clear again (or tap Clear twice)";
                    self.append_line(ChatRole::Warning, msg);
                }
            }
            Command::New => self.new_conversation(),
            Command::Model(arg) => self.handle_model_command(arg),
            Command::Ctx(tokens) => {
                let prev = self.settings.clone();
                self.settings.context_len = tokens as usize;
                let _ = self.try_reconfigure(prev);
                self.sync_reconfig_notice();
            }
            Command::Threads(count) => {
                let prev = self.settings.clone();
                self.settings.workers = count as usize;
                let _ = self.try_reconfigure(prev);
                self.sync_reconfig_notice();
            }
            Command::Backend(arg) => self.handle_backend_command(arg),
            Command::Theme(id) => {
                let mapped = map_theme(id);
                self.set_theme(mapped);
                let msg = format!("theme: {}", mapped.name());
                self.append_line(ChatRole::Meta, &msg);
            }
            Command::Temp(t) => {
                let prev = self.settings.clone();
                self.settings.temperature = t;
                let _ = self.try_reconfigure(prev);
                self.sync_reconfig_notice();
            }
            Command::Diag => {
                self.system_view = SystemView::Diagnostics;
                self.navigate(Screen::System);
                self.dirty_full = true;
            }
        }
        if self.settings != previous_settings && !is_theme_command {
            self.persist_settings();
        }
        self.mark_chat_metrics();
        self.mark_status();
    }

    fn sync_reconfig_notice(&mut self) {
        if let Some(status) = &self.reconfig_status {
            let msg = format!("config: {}", status.message);
            let role = if status.error {
                ChatRole::Error
            } else if status.pending {
                ChatRole::Warning
            } else {
                ChatRole::Meta
            };
            self.append_line(role, &msg);
        }
    }

    fn handle_model_command(&mut self, arg: Option<String>) {
        let available = self.available_models();
        match arg {
            None => {
                let msg = if available.is_empty() {
                    String::from("models: N/A")
                } else {
                    format!("models: {}", available.join(", "))
                };
                self.append_line(ChatRole::Meta, &msg);
            }
            Some(name) => {
                if available.len() <= 1 {
                    let only = available
                        .first()
                        .cloned()
                        .unwrap_or_else(|| String::from("N/A"));
                    let msg = format!("model: only one model available ({}); not switched", only);
                    self.append_line(ChatRole::Warning, &msg);
                    return;
                }
                if let Some(idx) = available.iter().position(|m| m == &name) {
                    self.settings.bench_model = idx;
                    let msg = format!(
                        "model selected for benchmark: {} (active chat engine model: {})",
                        name, self.cfg.model_name
                    );
                    self.append_line(ChatRole::Meta, &msg);
                } else {
                    let msg = format!(
                        "model: unknown model '{}'; available: {}",
                        name,
                        available.join(", ")
                    );
                    self.append_line(ChatRole::Warning, &msg);
                }
            }
        }
    }

    fn available_models(&self) -> Vec<String> {
        if self.cfg.models.is_empty() {
            if self.cfg.model_name != "N/A" {
                alloc::vec![self.cfg.model_name.clone()]
            } else {
                Vec::new()
            }
        } else {
            self.cfg.models.clone()
        }
    }

    fn handle_backend_command(&mut self, arg: Option<String>) {
        let backends: Vec<String> = self
            .cfg
            .engine()
            .map(|engine| engine.backends())
            .unwrap_or(&[])
            .iter()
            .map(|s| String::from(*s))
            .collect();
        match arg {
            None => {
                let msg = if backends.is_empty() {
                    format!("backend: {}", self.cfg.backend_name)
                } else {
                    format!("backends: {}", backends.join(", "))
                };
                self.append_line(ChatRole::Meta, &msg);
            }
            Some(name) => {
                if let Some(idx) = backends.iter().position(|b| b.eq_ignore_ascii_case(&name)) {
                    let prev = self.settings.clone();
                    self.settings.backend = idx;
                    let _ = self.try_reconfigure(prev);
                    self.sync_reconfig_notice();
                } else if name.eq_ignore_ascii_case(&self.cfg.backend_name) && backends.is_empty() {
                    let msg = format!("backend: {} (only one available)", self.cfg.backend_name);
                    self.append_line(ChatRole::Meta, &msg);
                } else {
                    let list = if backends.is_empty() {
                        self.cfg.backend_name.clone()
                    } else {
                        backends.join(", ")
                    };
                    let msg = format!("backend: unknown '{}'; available: {}", name, list);
                    self.append_line(ChatRole::Warning, &msg);
                }
            }
        }
    }

    // ------------------------------------------------------------- settings

    pub(crate) fn pending_config(&self) -> EngineConfig {
        self.engine_config_from_settings()
    }

    pub(crate) fn desired_setting_label(&self) -> String {
        let c = self.engine_config_from_settings();
        format!(
            "ctx {} max {} workers {} backend {} temp {:.2} top_k {} top_p {:.2} seed {}",
            c.context_len,
            c.max_new_tokens,
            c.workers,
            self.backend_for_index(c.backend),
            c.sampler.temperature,
            c.sampler.top_k,
            c.sampler.top_p,
            c.sampler.seed
        )
    }

    pub(crate) fn backend_for_index(&self, index: usize) -> String {
        self.cfg
            .engine()
            .and_then(|engine| engine.backends().get(index).copied())
            .map(String::from)
            .unwrap_or_else(|| self.cfg.backend_name.clone())
    }

    fn engine_config_from_settings(&self) -> EngineConfig {
        self.settings.engine_config()
    }

    fn try_reconfigure(&mut self, mut previous: Settings) -> bool {
        self.api_yield();
        // Settings that were still waiting are applied with these: a rejection
        // goes back to the last values the engine accepted.
        if let Some((before, _)) = self.apply_due.take() {
            previous = self.settings.clone();
            previous.context_len = before.context_len;
            previous.max_new_tokens = before.max_new_tokens;
            previous.workers = before.workers;
            previous.backend = before.backend;
            previous.temperature = before.temperature;
            previous.top_k = before.top_k;
            previous.top_p = before.top_p;
            previous.seed = before.seed;
        }
        self.reconfig_epoch = self.reconfig_epoch.wrapping_add(1);
        let next = self.engine_config_from_settings();
        let outcome = match self.cfg.engine_mut() {
            Some(engine) => engine.reconfigure(&next),
            None => {
                self.settings = previous;
                self.reconfig_status = Some(ReconfigStatus {
                    message: String::from("no model ready"),
                    error: true,
                    pending: false,
                });
                self.dirty_full = true;
                return false;
            }
        };
        match outcome {
            Ok(outcome) => {
                self.active_config = self
                    .cfg
                    .engine()
                    .and_then(|engine| engine.config())
                    .or(Some(next));
                if let Some(name) = self
                    .cfg
                    .engine()
                    .and_then(|engine| engine.backends().get(self.settings.backend).copied())
                {
                    self.active_backend_name = String::from(name);
                }
                let message = match outcome {
                    ReconfigOutcome::Applied => String::from("engine config applied"),
                    ReconfigOutcome::SessionRebuilt { history_restored } => {
                        if history_restored {
                            String::from("engine session rebuilt (history restored)")
                        } else {
                            String::from("engine session rebuilt")
                        }
                    }
                };
                self.reconfig_status = Some(ReconfigStatus {
                    message,
                    error: false,
                    pending: false,
                });
                self.dirty_full = true;
                true
            }
            Err(ReconfigError::WouldDiscardHistory) => {
                self.reconfig_status = Some(ReconfigStatus {
                    message: String::from(
                        "pending change: conversation does not fit; reset required (New Conversation)",
                    ),
                    error: false,
                    pending: true,
                });
                self.dirty_full = true;
                false
            }
            Err(err) => {
                let msg = err.message();
                self.settings = previous;
                self.sampler
                    .set_interval_ms(self.settings.telemetry_refresh_ms);
                if let Some(config) = self.cfg.engine().and_then(|engine| engine.config()) {
                    self.active_config = Some(config);
                }
                self.reconfig_status = Some(ReconfigStatus {
                    message: format!("change rejected: {} (previous config kept)", msg),
                    error: true,
                    pending: false,
                });
                self.dirty_full = true;
                false
            }
        }
    }

    /// The profile the settings are, if they are one.
    pub(crate) fn power_profile(&self) -> Option<Profile> {
        let values = power::ProfileValues {
            workers: self.settings.workers,
            screen_minutes: self.settings.screen_minutes,
            telemetry_ms: self.settings.telemetry_refresh_ms,
        };
        Profile::of(values, self.worker_limit())
    }

    /// The most workers a setting may ask for.
    fn worker_limit(&self) -> usize {
        let engine = self.cfg.engine().and_then(|engine| engine.max_workers());
        engine.unwrap_or(self.cfg.platform.cpu_count).max(1)
    }

    /// Changes a setting and applies it at once.
    #[cfg(test)]
    pub(crate) fn adjust_setting(&mut self, setting: Setting, delta: i32) -> bool {
        self.change_setting(setting, delta, false)
    }

    /// A tap or key on a control: the value changes at once, the engine is
    /// reconfigured once the taps stop. Rebuilding a session takes long, and
    /// taps made meanwhile are queued, not lost.
    fn adjust_setting_later(&mut self, setting: Setting, delta: i32) -> bool {
        // While answering, the engine refuses at once, as before.
        self.change_setting(setting, delta, !self.engine_active)
    }

    /// Applies settings that are still waiting. Called after a pause in the
    /// taps, on leaving the page, and before anything uses the engine.
    fn flush_config(&mut self) {
        if self.apply_due.is_none() {
            return;
        }
        let current = self.settings.clone();
        // Takes `apply_due`, which holds what to go back to on a rejection.
        self.try_reconfigure(current);
        self.persist_settings();
        self.sync_reconfig_notice();
    }

    fn change_setting(&mut self, setting: Setting, delta: i32, later: bool) -> bool {
        if delta == 0 {
            return false;
        }
        let sign = delta.signum();
        let previous = self.settings.clone();
        let mut engine_changed = false;
        match setting {
            Setting::Temperature => {
                let v = (self.settings.temperature * 100.0 + 0.5) as i32;
                let next = (v + sign * 5).clamp(0, 200);
                self.settings.temperature = next as f32 / 100.0;
                engine_changed = true;
            }
            Setting::TopK => {
                self.settings.top_k =
                    step_list(settings::values(setting), self.settings.top_k, sign);
                engine_changed = true;
            }
            Setting::TopP => {
                let v = (self.settings.top_p * 100.0 + 0.5) as i32;
                let next = (v + sign * 5).clamp(5, 100);
                self.settings.top_p = next as f32 / 100.0;
                engine_changed = true;
            }
            Setting::Seed => {
                self.settings.seed = if sign > 0 {
                    self.settings.seed.saturating_add(1)
                } else {
                    self.settings.seed.saturating_sub(1)
                };
                engine_changed = true;
            }
            Setting::ContextLen => {
                self.settings.context_len =
                    step_list(settings::values(setting), self.settings.context_len, sign);
                engine_changed = true;
            }
            Setting::MaxNewTokens => {
                self.settings.max_new_tokens = step_list(
                    settings::values(setting),
                    self.settings.max_new_tokens,
                    sign,
                );
                engine_changed = true;
            }
            Setting::Workers => {
                let max = self.worker_limit() as i32;
                let cur = self.settings.workers.max(1) as i32;
                self.settings.workers = (cur + sign).clamp(1, max) as usize;
                engine_changed = self.settings.workers != previous.workers;
            }
            Setting::Backend => {
                let count = self
                    .cfg
                    .engine()
                    .map(|engine| engine.backends().len())
                    .unwrap_or(0)
                    .max(1);
                if count > 1 {
                    let cur = self.settings.backend.min(count - 1) as i32;
                    let next = (cur + sign).rem_euclid(count as i32) as usize;
                    self.settings.backend = next;
                    engine_changed = next != previous.backend;
                }
            }
            Setting::Theme => {
                let next = if sign > 0 {
                    self.settings.theme.next()
                } else {
                    self.settings.theme.prev()
                };
                self.set_theme(next);
                self.dirty_full = true;
            }
            Setting::Font => {
                self.settings.font = self.settings.font.cycle(sign);
                self.dirty_full = true;
            }
            Setting::TelemetryRefresh => {
                let cur = self.settings.telemetry_refresh_ms as usize;
                let next = step_list(settings::values(setting), cur, sign) as u32;
                if next != self.settings.telemetry_refresh_ms {
                    self.settings.telemetry_refresh_ms = next;
                    self.sampler.set_interval_ms(next);
                    self.sampler.reset();
                    self.dirty_full = true;
                }
            }
            Setting::ScreenBlank => {
                let cur = self.settings.screen_minutes as usize;
                let next = step_list(settings::values(setting), cur, sign) as u32;
                if next != self.settings.screen_minutes {
                    self.settings.screen_minutes = next;
                    self.dirty_full = true;
                }
            }
            Setting::PowerProfile => {
                let all = self.worker_limit();
                let names = Profile::ALL.len() as i32;
                let next = match self.power_profile() {
                    Some(p) => {
                        let at = Profile::ALL.iter().position(|&q| q == p).unwrap_or(0);
                        (at as i32 + sign).rem_euclid(names)
                    }
                    // From settings of the person's own: the first or last.
                    None if sign > 0 => 0,
                    None => names - 1,
                };
                let values = Profile::ALL[next as usize].values(all);
                self.settings.workers = values.workers;
                self.settings.screen_minutes = values.screen_minutes;
                self.settings.telemetry_refresh_ms = values.telemetry_ms;
                self.sampler.set_interval_ms(values.telemetry_ms);
                self.sampler.reset();
                engine_changed = values.workers != previous.workers;
                self.dirty_full = true;
            }
            Setting::PacingInterval => {
                let cur = self.settings.pacing_interval_s as usize;
                let next = step_list(settings::values(setting), cur, sign) as u32;
                if next != self.settings.pacing_interval_s {
                    self.settings.pacing_interval_s = next;
                    self.dirty_full = true;
                }
            }
            Setting::KeyboardLargeTargets => {
                self.settings.keyboard_large_targets = !self.settings.keyboard_large_targets;
                self.dirty_full = true;
            }
            Setting::Api => {
                self.settings.api = !self.settings.api && self.api_offered;
                self.dirty_full = true;
            }
            Setting::SplitPane => {
                self.settings.split_pane = !self.settings.split_pane;
                self.dirty_full = true;
            }
            Setting::BenchModel => {
                let count = self.cfg.models.len();
                if count > 1 {
                    let cur = self.settings.bench_model.min(count - 1) as i32;
                    self.settings.bench_model = (cur + sign).rem_euclid(count as i32) as usize;
                    self.dirty_full = true;
                }
            }
            Setting::WarmupRuns => {
                self.settings.warmup_runs =
                    (self.settings.warmup_runs as i32 + sign).clamp(0, 10) as usize;
                self.dirty_full = true;
            }
            Setting::MeasuredRuns => {
                self.settings.measured_runs =
                    (self.settings.measured_runs as i32 + sign).clamp(1, 50) as usize;
                self.dirty_full = true;
            }
            Setting::PromptTokens => {
                self.settings.prompt_tokens =
                    (self.settings.prompt_tokens as i32 + sign * 4).clamp(4, 2048) as usize;
                self.dirty_full = true;
            }
            Setting::OutputTokens => {
                self.settings.output_tokens =
                    (self.settings.output_tokens as i32 + sign * 4).clamp(4, 2048) as usize;
                self.dirty_full = true;
            }
            Setting::StopAtEos => {
                self.settings.stop_at_eos = !self.settings.stop_at_eos;
                self.dirty_full = true;
            }
            Setting::UiEnabled => {
                self.settings.ui_enabled = !self.settings.ui_enabled;
                self.dirty_full = true;
            }
            Setting::Thinking => {
                if self.model_supports_thinking() {
                    self.api_yield();
                    self.settings.thinking = !self.settings.thinking;
                    if let Some(engine) = self.cfg.engine_mut() {
                        engine.set_thinking(self.settings.thinking);
                    }
                    self.dirty_full = true;
                }
            }
            Setting::ThinkingHistory => {
                if self.model_supports_thinking() {
                    self.api_yield();
                    self.settings.template_history = !self.settings.template_history;
                    let policy = self.history_policy();
                    if let Some(engine) = self.cfg.engine_mut() {
                        engine.set_thinking_history(policy);
                    }
                    self.dirty_full = true;
                }
            }
        }
        if engine_changed && later {
            let before = self
                .apply_due
                .take()
                .map_or_else(|| previous.clone(), |(before, _)| before);
            self.apply_due = Some((before, self.now_ns.saturating_add(CONFIG_APPLY_DELAY_NS)));
            self.reconfig_status = Some(ReconfigStatus {
                message: String::from("applying..."),
                error: false,
                pending: false,
            });
            self.dirty_full = true;
        } else if engine_changed {
            let ok = self.try_reconfigure(previous.clone());
            if !ok {
                // try_reconfigure already restored previous on rejection and
                // left pending on WouldDiscardHistory.
            }
        }
        if self.settings != previous || engine_changed {
            // For UI-only settings mark current screen dirty.
            if !engine_changed {
                self.dirty_full = true;
            }
            if self.settings != previous
                && !(engine_changed && later)
                && !matches!(
                    setting,
                    Setting::Theme | Setting::Thinking | Setting::ThinkingHistory
                )
            {
                self.persist_settings();
            }
            true
        } else {
            false
        }
    }

    // ------------------------------------------------------------ benchmark

    fn start_bench(&mut self) {
        self.api_yield();
        self.flush_config();
        if matches!(self.bench_status, BenchStatus::Running { .. }) || self.engine_active {
            return;
        }
        if !self.is_model_ready() {
            let msg = format!("benchmark unavailable: {}", self.model_display_name());
            self.push_log(&format!("bench: refused: {}", msg));
            self.bench_status = BenchStatus::Failed(msg);
            self.dirty_full = true;
            return;
        }
        let model_name = if self.cfg.models.is_empty() {
            self.cfg.model_name.clone()
        } else {
            let idx = self.settings.bench_model.min(self.cfg.models.len() - 1);
            self.cfg.models[idx].clone()
        };
        let backend = self
            .cfg
            .engine()
            .and_then(|engine| engine.backends().get(self.settings.backend).copied())
            .map(String::from)
            .unwrap_or_else(|| self.cfg.backend_name.clone());
        let request = BenchRequest {
            model_name,
            backend,
            context_len: self.settings.context_len,
            prompt_tokens: self.settings.prompt_tokens,
            output_tokens: self.settings.output_tokens,
            workers: self.settings.workers,
            measured_runs: self.settings.measured_runs,
            warmup_runs: self.settings.warmup_runs,
            stop_at_eos: self.settings.stop_at_eos,
            ui_enabled: self.settings.ui_enabled,
            sampler: self.settings.sampler_config(),
        };
        // The benchmark's session is made in its first step.
        self.lend_engine_memory(true);
        let started = match self.cfg.bench_mut() {
            Some(bench) => bench.start(&request),
            None => Err(String::from("N/A (no benchmark runner configured)")),
        };
        match started {
            Ok(()) => {
                let total = request.measured_runs.saturating_add(request.warmup_runs);
                self.bench_status = BenchStatus::Running {
                    completed: 0,
                    total,
                    phase: String::from("starting"),
                };
                self.bench_show_results = false;
                self.bench_scroll = 0;
                self.bench_notice = None;
                self.push_log("bench: started");
            }
            Err(msg) => {
                self.lend_engine_memory(false);
                let line = format!("bench: failed: {}", msg);
                self.push_log(&line);
                self.bench_status = BenchStatus::Failed(msg);
            }
        }
        self.dirty_full = true;
    }

    fn lend_engine_memory(&mut self, lend: bool) {
        if let Some(engine) = self.cfg.engine_mut() {
            engine.lend_memory(lend);
        }
    }

    fn cancel_bench(&mut self) {
        if !matches!(self.bench_status, BenchStatus::Running { .. }) {
            return;
        }
        if let Some(bench) = self.cfg.bench_mut() {
            bench.cancel();
        }
        self.lend_engine_memory(false);
        self.bench_status = BenchStatus::Cancelled;
        self.push_log("bench: cancelled");
        self.dirty_full = true;
    }

    fn step_bench(&mut self, now_ns: u64, cancel: &mut dyn FnMut() -> bool) {
        let old = self.bench_status.clone();
        let next = match self.cfg.bench_mut() {
            Some(bench) => bench.step_polled(now_ns, cancel),
            None => BenchStatus::Failed(String::from("N/A (no benchmark runner configured)")),
        };
        if next != old {
            if !matches!(next, BenchStatus::Running { .. }) {
                self.lend_engine_memory(false);
            }
            match &next {
                BenchStatus::Finished(_) => self.push_log("bench: complete"),
                BenchStatus::Failed(msg) => {
                    let line = format!("bench: failed: {}", msg);
                    self.push_log(&line);
                }
                _ => {}
            }
            self.bench_status = next;
            self.dirty_full = true;
        }
    }

    fn export_bench(&mut self) {
        let BenchStatus::Finished(result) = &self.bench_status else {
            self.bench_notice = Some(String::from("N/A (no result)"));
            self.dirty_full = true;
            return;
        };
        let data = result.record_json.clone();
        let outcome = match self.cfg.result_sink.as_mut() {
            Some(sink) => {
                let ok = sink.export("benchmark.json", data.as_bytes());
                // Show E's sink status text verbatim (never "saved" for serial).
                match sink.last_export_status() {
                    Some(status) => String::from(status),
                    None if ok => String::from("exported benchmark.json"),
                    None => String::from("failed to export benchmark.json"),
                }
            }
            None => String::from("N/A (no result sink)"),
        };
        let line = format!("bench: export: {}", outcome);
        self.push_log(&line);
        self.bench_notice = Some(outcome);
        self.dirty_full = true;
    }

    // -------------------------------------------------------------- input

    pub(crate) fn hit(&mut self, rect: Rect, action: HitAction) {
        if self.collecting_hits && rect.w > 0 && rect.h > 0 {
            self.hits.push(Hit { rect, action });
        }
    }

    fn handle_hit(&mut self, action: HitAction) {
        match action {
            HitAction::Navigate(screen) => self.navigate(screen),
            HitAction::CameraOpen => self.camera_press_open(),
            HitAction::CameraTake => self.camera_press_take(),
            HitAction::CameraClose => self.camera_close(),
            HitAction::CameraDrop => self.camera_drop(),
            HitAction::ChatSend => {
                if self.screen == Screen::Chat {
                    self.submit_prompt();
                }
            }
            HitAction::ChatStop => {
                // The second tap of a double tap on Send.
                let guard = self.sent_ns.saturating_add(STOP_GUARD_NS);
                let too_soon = self.engine_active && self.touched_ns.is_some_and(|t| t < guard);
                if self.screen == Screen::Chat && !too_soon {
                    self.on_action(UiAction::Cancel);
                }
            }
            HitAction::ChatNew => {
                if self.screen == Screen::Chat {
                    self.new_conversation();
                }
            }
            HitAction::ChatClear => {
                if self.screen == Screen::Chat {
                    let rect = self
                        .last_layout
                        .map(|l| l.plan.composer)
                        .unwrap_or_default();
                    // Use the actual Clear button rect recorded by the screen;
                    // fall back to the composer rect if none recorded.
                    let clear_rect = self
                        .hits
                        .iter()
                        .rev()
                        .find(|h| matches!(h.action, HitAction::ChatClear))
                        .map(|h| h.rect)
                        .unwrap_or(rect);
                    match self.confirm.on_tap(clear_rect, self.now_ns) {
                        ConfirmOutcome::Confirmed => self.clear_conversation(),
                        ConfirmOutcome::Armed | ConfirmOutcome::ExpiredAndArmed => {
                            let msg = "clear: tap Clear again to confirm";
                            self.push_log(msg);
                            self.mark_rect(clear_rect);
                        }
                        _ => {}
                    }
                }
            }
            HitAction::ChatFocusPrompt => {
                if self.screen == Screen::Chat && self.keyboard_hidden {
                    self.keyboard_hidden = false;
                    if let Some(kb) = self.keyboard.as_mut() {
                        kb.set_hidden(false);
                    }
                    self.dirty_full = true;
                }
            }
            HitAction::ChatToggleTelemetry => {
                if self.screen == Screen::Chat {
                    self.telemetry_expanded = !self.telemetry_expanded;
                    self.dirty_full = true;
                }
            }
            HitAction::ChatMenu => {
                self.chat_menu = !self.chat_menu;
                self.confirm.cancel();
                self.dirty_full = true;
            }
            HitAction::ChatLatest => {
                self.stop_glide();
                self.chat.grid.scroll_to_bottom();
                self.dirty_full = true;
            }
            HitAction::HistoryOpen(id) => self.open_chat(id),
            HitAction::HistoryDelete(id) => {
                let button = self.hits.iter().rev().find(|h| h.action == action);
                if let Some(button) = button.map(|h| h.rect) {
                    self.tap_delete_chat(id, button);
                }
            }
            HitAction::ConfigSelect(index) => {
                if self.screen == Screen::Config {
                    self.config_selected = index;
                    self.dirty_full = true;
                }
            }
            HitAction::ConfigAdjust { index, delta } => {
                if self.screen == Screen::Config {
                    self.config_selected = index;
                    if let Some(setting) = screens::config::row_setting(index) {
                        self.adjust_setting_later(setting, delta);
                    }
                }
            }
            HitAction::PowerOff => {
                if self.screen == Screen::Config && self.cfg.allow_poweroff {
                    if let Some(rect) = self
                        .hits
                        .iter()
                        .find(|h| h.action == HitAction::PowerOff)
                        .map(|h| h.rect)
                    {
                        match self.confirm.on_tap(rect, self.now_ns) {
                            ConfirmOutcome::Confirmed => {
                                self.system_request = Some(crate::input::SystemRequest::PowerOff);
                            }
                            ConfirmOutcome::Armed | ConfirmOutcome::ExpiredAndArmed => {
                                self.mark_rect(rect);
                            }
                            _ => {}
                        }
                    }
                }
            }
            HitAction::Reboot => {
                if self.screen == Screen::Config && self.cfg.allow_reboot {
                    if let Some(rect) = self
                        .hits
                        .iter()
                        .find(|h| h.action == HitAction::Reboot)
                        .map(|h| h.rect)
                    {
                        if self.confirm.on_tap(rect, self.now_ns) == ConfirmOutcome::Confirmed {
                            self.system_request = Some(crate::input::SystemRequest::Reboot);
                        }
                        self.mark_rect(rect);
                    }
                }
            }
            HitAction::BenchSelect(index) => {
                if self.screen == Screen::Benchmark {
                    self.bench_selected = index;
                    self.dirty_full = true;
                }
            }
            HitAction::BenchAdjust { index, delta } => {
                if self.screen == Screen::Benchmark {
                    self.bench_selected = index;
                    if let Some(setting) = screens::benchmark::row_setting(index) {
                        self.adjust_setting_later(setting, delta);
                    }
                }
            }
            HitAction::BenchRun => {
                if self.screen == Screen::Benchmark {
                    self.start_bench();
                }
            }
            HitAction::BenchCancel => {
                if self.screen == Screen::Benchmark {
                    self.cancel_bench();
                }
            }
            HitAction::BenchView => {
                if self.screen == Screen::Benchmark
                    && matches!(self.bench_status, BenchStatus::Finished(_))
                {
                    self.bench_show_results = !self.bench_show_results;
                    self.bench_scroll = 0;
                    self.dirty_full = true;
                }
            }
            HitAction::BenchExport => {
                if self.screen == Screen::Benchmark {
                    self.export_bench();
                }
            }
            HitAction::SystemTab(view) => {
                if self.screen == Screen::System {
                    self.set_system_view(view);
                }
            }
            HitAction::Context(action) => {
                if self.screen == Screen::System && self.system_view == SystemView::Context {
                    screens::context::act(self, action);
                }
            }
            HitAction::ModelRow(id) => {
                if self.screen == Screen::System && self.system_view == SystemView::Models {
                    if let Some(listing) = self.models_listing.as_ref() {
                        if let Some(index) = listing.entries.iter().position(|e| e.id == id) {
                            self.model_selected = index;
                        }
                    }
                    self.model_detail = None;
                    self.model_error = None;
                    self.model_notice = None;
                    self.dirty_full = true;
                }
            }
            HitAction::ModelRefresh => {
                if self.screen == Screen::System && self.system_view == SystemView::Models {
                    self.refresh_models();
                }
            }
            HitAction::ModelInspect => {
                if self.screen == Screen::System && self.system_view == SystemView::Models {
                    self.inspect_selected_model();
                }
            }
            HitAction::ModelVerify => {
                if self.screen == Screen::System && self.system_view == SystemView::Models {
                    // The one button gives up whatever is under way.
                    let loading = self.cancel_load();
                    if !loading {
                        self.verify_selected_model();
                    }
                }
            }
            HitAction::ModelSelect => {
                if self.screen == Screen::System && self.system_view == SystemView::Models {
                    if let Some(rect) = self
                        .hits
                        .iter()
                        .find(|h| h.action == HitAction::ModelSelect)
                        .map(|h| h.rect)
                    {
                        match self.confirm.on_tap(rect, self.now_ns) {
                            ConfirmOutcome::Confirmed => self.confirm_model_select(),
                            ConfirmOutcome::Armed | ConfirmOutcome::ExpiredAndArmed => {
                                self.push_log("model: tap Select again to confirm");
                                self.mark_rect(rect);
                            }
                            _ => {}
                        }
                    }
                }
            }
            HitAction::ModelLoadEmbedded => {
                if self.screen == Screen::System && self.system_view == SystemView::Models {
                    self.load_embedded_model();
                }
            }
            HitAction::ModelBack => {
                if self.screen == Screen::System && self.system_view == SystemView::Models {
                    self.model_detail = None;
                    self.model_error = None;
                    self.model_notice = None;
                    self.confirm.cancel();
                    self.dirty_full = true;
                }
            }
            HitAction::StorageRefresh => {
                if self.screen == Screen::System && self.system_view == SystemView::Storage {
                    self.refresh_storage();
                }
            }
            HitAction::StorageClearHistory | HitAction::StorageClearLogs => {
                self.handle_storage_clear(action);
            }
            HitAction::FilesRow(_)
            | HitAction::FilesUp
            | HitAction::FilesPrev
            | HitAction::FilesNext
            | HitAction::FilesLoad
            | HitAction::FilesDelete
            | HitAction::FilesCancel(_)
            | HitAction::FilesDisk(_) => self.handle_files_hit(action),
            HitAction::WifiPower
            | HitAction::WifiScan
            | HitAction::WifiLeave
            | HitAction::WifiPage
            | HitAction::WifiApi
            | HitAction::WifiRow(_)
            | HitAction::WifiShow
            | HitAction::WifiSubmit
            | HitAction::WifiClose
            | HitAction::WifiKeyboard => self.handle_wifi_hit(action),
        }
    }

    /// Records the Send button, which is Stop during a reply. The other
    /// buttons change only with a full redraw.
    pub(crate) fn set_send_button(&mut self, rect: Rect, action: HitAction) {
        let send = |a| matches!(a, HitAction::ChatSend | HitAction::ChatStop);
        match self.hits.iter_mut().find(|h| send(h.action)) {
            Some(hit) if hit.action != action => {
                *hit = Hit { rect, action };
                self.hits_epoch = self.hits_epoch.wrapping_add(1);
            }
            Some(_) => {}
            None => self.hit(rect, action),
        }
    }

    /// Copies the keyboard's key state for drawing and marks it dirty.
    fn keyboard_changed(&mut self) {
        if let Some(kb) = self.keyboard.as_ref() {
            if !self.keycaps_external {
                self.keycaps.clear();
                self.keycaps.extend_from_slice(kb.keycaps());
            }
        }
        self.mark_chat_keyboard_or_full();
    }

    /// A finger went down at `(x, y)`. Returns true if it is on the on-screen
    /// keyboard, which then owns that finger: the key lights up now and is
    /// entered on release. A key still held by the other finger is entered
    /// first (rollover).
    pub fn key_touch_down(&mut self, slot: u8, x: u32, y: u32, t_ns: u64) -> bool {
        let on_keyboard = self.keyboard_in_use()
            && !self.keyboard_hidden
            && self
                .keyboard
                .as_ref()
                .is_some_and(|kb| screens::contains(kb.rect(), x, y) && kb.rect().h > 0);
        if !on_keyboard {
            return false;
        }
        self.cancel_touch_confirmation();
        self.command_clear_until = None;
        if self.key_slot.take().is_some() {
            if let Some(action) = self.keyboard.as_mut().and_then(|kb| kb.press_commit(t_ns)) {
                self.on_action(action);
            }
        }
        if let Some(kb) = self.keyboard.as_mut() {
            if kb.press_start(x, y, t_ns) {
                self.key_slot = Some(slot);
            }
        }
        self.keyboard_changed();
        true
    }

    /// The finger in `slot` moved; only the one holding a key matters.
    pub fn key_touch_move(&mut self, slot: u8, x: u32, y: u32) {
        if self.key_slot != Some(slot) {
            return;
        }
        if !self.keyboard.as_mut().is_some_and(|kb| kb.press_move(x, y)) {
            self.key_slot = None;
            self.keyboard_changed();
        }
    }

    /// The finger in `slot` lifted.
    pub fn key_touch_up(&mut self, slot: u8, x: u32, y: u32, t_ns: u64) {
        if self.key_slot != Some(slot) {
            return;
        }
        self.key_slot = None;
        let action = self
            .keyboard
            .as_mut()
            .and_then(|kb| kb.press_end(x, y, t_ns));
        self.keyboard_changed();
        if let Some(action) = action {
            self.on_action(action);
        }
    }

    /// True if a tap at `(x, y)` would hit a button that destroys something.
    pub fn is_destructive_at(&self, x: u32, y: u32) -> bool {
        self.hits
            .iter()
            .rev()
            .find(|hit| screens::contains(hit.rect, x, y))
            .is_some_and(|hit| is_destructive(hit.action))
    }

    /// Scrolls the list under `(x, y)` by a vertical finger movement, in
    /// whole text lines; the remainder is carried over.
    fn scroll_drag(&mut self, x: u32, y: u32, dy: i32) {
        let Some(layout) = self.last_layout else {
            return;
        };
        let fh = layout.font_h.max(1) as i32;
        match self.screen {
            Screen::Chat => {
                if screens::contains(layout.plan.conversation, x, y) && dy != 0 {
                    self.drag_accum = self.drag_accum.saturating_add(dy);
                    let mut changed = false;
                    while self.drag_accum >= fh {
                        self.drag_accum -= fh;
                        self.chat.grid.scroll_up(1);
                        changed = true;
                    }
                    while self.drag_accum <= -fh {
                        self.drag_accum += fh;
                        self.chat.grid.scroll_down(1);
                        changed = true;
                    }
                    if changed {
                        let conv = layout.plan.conversation;
                        self.mark_rect(conv);
                    }
                }
            }
            Screen::System => {
                // Swipe up (dy negative) reveals later content, swipe
                // down returns towards the top.
                self.drag_accum = self.drag_accum.saturating_add(dy);
                while self.drag_accum >= fh {
                    self.drag_accum -= fh;
                    self.system_scroll = self.system_scroll.saturating_sub(1);
                    self.dirty_full = true;
                }
                while self.drag_accum <= -fh {
                    self.drag_accum += fh;
                    self.system_scroll = self.system_scroll.saturating_add(1);
                    self.dirty_full = true;
                }
            }
            Screen::Benchmark => {
                if self.bench_show_results && dy != 0 {
                    self.drag_accum = self.drag_accum.saturating_add(dy);
                    while self.drag_accum >= fh {
                        self.drag_accum -= fh;
                        self.bench_scroll = self.bench_scroll.saturating_add(1);
                        self.dirty_full = true;
                    }
                    while self.drag_accum <= -fh {
                        self.drag_accum += fh;
                        self.bench_scroll = self.bench_scroll.saturating_sub(1);
                        self.dirty_full = true;
                    }
                }
            }
            Screen::History => {
                let max = screens::history::max_scroll(&layout, self.chats.len());
                self.drag_accum = self.drag_accum.saturating_add(dy);
                let rows = self.drag_accum / (3 * fh);
                self.drag_accum -= rows * 3 * fh;
                let old = self.history_scroll;
                self.history_scroll = old.saturating_add_signed(-rows as isize).min(max);
                self.dirty_full |= old != self.history_scroll;
            }
            Screen::Config => {
                let row_h = layout.row_height().max(1) as i32;
                self.drag_accum = self.drag_accum.saturating_add(dy);
                let rows = self.drag_accum / row_h;
                self.drag_accum -= rows * row_h;
                if rows != 0 {
                    // The screen knows how many rows it shows, and ends it there.
                    self.config_top = self.config_top.saturating_add_signed(-rows as isize);
                    self.config_follow = false;
                    self.dirty_full = true;
                }
            }
        }
    }

    /// Lets the list under `(x, y)` carry on scrolling after a flick at
    /// `velocity` pixels per second (positive is downwards).
    pub fn start_glide(&mut self, x: u32, y: u32, velocity: i64, now_ns: u64) {
        let velocity = velocity.clamp(-GLIDE_MAX_PX_S, GLIDE_MAX_PX_S);
        self.glide = (velocity.abs() >= GLIDE_START_PX_S).then_some(Glide {
            x,
            y,
            velocity,
            last_ns: now_ns,
        });
    }

    /// A finger went down.
    pub fn touch_down(&mut self, t_ns: u64) {
        self.touched_ns = Some(t_ns);
        self.stop_glide();
    }

    /// Any glide ends where it is.
    pub fn stop_glide(&mut self) {
        self.glide = None;
    }

    pub fn is_gliding(&self) -> bool {
        self.glide.is_some()
    }

    /// Advances the glide, losing speed steadily. While the model is answering
    /// it redraws less often, so that it does not take time from the tokens.
    fn tick_glide(&mut self, now_ns: u64) {
        let Some(mut glide) = self.glide else {
            return;
        };
        let interval = if self.engine_active {
            GLIDE_BUSY_FRAME_NS
        } else {
            GLIDE_FRAME_NS
        };
        let elapsed = now_ns.saturating_sub(glide.last_ns);
        if elapsed < interval {
            return;
        }
        // A long step must not turn into one long jump.
        let dt = elapsed.min(GLIDE_BUSY_FRAME_NS) as i64;
        let distance = glide.velocity * dt / 1_000_000_000;
        glide.velocity -= glide.velocity * dt / GLIDE_DECAY_NS;
        glide.last_ns = now_ns;
        self.glide = (glide.velocity.abs() >= GLIDE_STOP_PX_S).then_some(glide);
        self.scroll_drag(glide.x, glide.y, distance as i32);
    }

    /// Handles a recognized gesture from Agent C's recognizer.
    pub fn on_gesture(&mut self, gesture: Gesture) {
        match gesture {
            Gesture::Tap { x, y } => {
                if self.keyboard_in_use() {
                    let inside = self
                        .keyboard
                        .as_ref()
                        .is_some_and(|kb| screens::contains(kb.rect(), x, y) && kb.rect().h > 0);
                    if inside && !self.keyboard_hidden {
                        let action = self
                            .keyboard
                            .as_mut()
                            .and_then(|kb| kb.press_at(x, y, self.now_ns));
                        if let Some(kb) = self.keyboard.as_ref() {
                            if !self.keycaps_external {
                                self.keycaps.clear();
                                self.keycaps.extend_from_slice(kb.keycaps());
                            }
                        }
                        self.mark_chat_keyboard_or_full();
                        if let Some(action) = action {
                            self.on_action(action);
                        }
                        return;
                    }
                }
                let action = self
                    .hits
                    .iter()
                    .rev()
                    .find(|hit| screens::contains(hit.rect, x, y))
                    .map(|hit| hit.action);
                if !action.is_some_and(is_destructive) {
                    self.cancel_touch_confirmation();
                    self.command_clear_until = None;
                }
                if let Some(action) = action {
                    self.handle_hit(action);
                }
            }
            Gesture::Drag { x, y, dx: _, dy } => {
                self.cancel_touch_confirmation();
                self.scroll_drag(x, y, dy);
            }
            Gesture::DragEnd => {
                self.drag_accum = 0;
            }
            Gesture::LongPress { x, y } => {
                if self.keyboard_in_use() && !self.keyboard_hidden {
                    let inside = self
                        .last_layout
                        .is_some_and(|l| screens::contains(l.plan.keyboard, x, y));
                    if inside {
                        let action = self.keyboard.as_mut().and_then(|kb| kb.long_press_at(x, y));
                        if let Some(kb) = self.keyboard.as_ref() {
                            if !self.keycaps_external {
                                self.keycaps.clear();
                                self.keycaps.extend_from_slice(kb.keycaps());
                            }
                        }
                        self.mark_chat_keyboard_or_full();
                        if let Some(action) = action {
                            self.on_action(action);
                        }
                    }
                }
                self.drag_accum = 0;
            }
        }
    }

    /// Handles editing/navigation actions from hardware or the virtual
    /// keyboard.
    pub fn on_action(&mut self, action: UiAction) {
        match action {
            UiAction::ToggleKeyboard => {
                self.keyboard_hidden = !self.keyboard_hidden;
                if !self.keyboard_hidden {
                    if let Some(kb) = self.keyboard.as_mut() {
                        kb.set_hidden(false);
                    }
                }
                self.dirty_full = true;
                return;
            }
            UiAction::Back | UiAction::Cancel if self.wifi_typing() => {
                return self.wifi_type(action);
            }
            UiAction::Back => {
                if self.screen != Screen::Chat {
                    self.navigate(Screen::Chat);
                }
                return;
            }
            UiAction::CameraOpen => self.camera_press_open(),
            UiAction::CameraTake => self.camera_press_take(),
            UiAction::CameraClose => self.camera_close(),
            UiAction::Cancel if self.camera_open() => self.camera_close(),
            UiAction::Cancel => {
                self.api_yield();
                self.speech_wanted = false;
                self.cancel_touch_confirmation();
                if self.cancel_load() {
                } else if self.engine_active {
                    self.cancel_generation();
                } else if matches!(self.bench_status, BenchStatus::Running { .. }) {
                    self.cancel_bench();
                } else if self.thermal_prompt_queued {
                    self.thermal_prompt_queued = false;
                    // Its sound or picture must not go with the next one.
                    self.media = None;
                    self.put_back();
                    self.dirty_full = true;
                    self.mark_status();
                    self.mark_prompt();
                    self.mark_chat_metrics();
                }
                return;
            }
            _ => {}
        }
        if self.wifi_typing() {
            return self.wifi_type(action);
        }
        match self.screen {
            Screen::Chat => match action {
                UiAction::Insert(ch) => {
                    if ch == '\n' || ch == '\r' {
                        self.submit_prompt();
                        return;
                    }
                    let pos = self.chat.cursor.min(self.chat.prompt.len());
                    self.chat.prompt.insert(pos, ch);
                    self.chat.cursor = pos + 1;
                    self.mark_prompt();
                }
                UiAction::Backspace => {
                    if self.chat.cursor > 0 && !self.chat.prompt.is_empty() {
                        let pos = (self.chat.cursor - 1).min(self.chat.prompt.len() - 1);
                        self.chat.prompt.remove(pos);
                        self.chat.cursor = pos;
                        self.mark_prompt();
                    }
                }
                UiAction::Delete => {
                    let pos = self.chat.cursor;
                    if pos < self.chat.prompt.len() {
                        self.chat.prompt.remove(pos);
                        self.mark_prompt();
                    }
                }
                UiAction::CursorLeft => {
                    let old = self.chat.cursor;
                    self.chat.cursor = self.chat.cursor.saturating_sub(1);
                    if self.chat.cursor != old {
                        self.mark_prompt();
                    }
                }
                UiAction::CursorRight => {
                    if self.chat.cursor < self.chat.prompt.len() {
                        self.chat.cursor += 1;
                        self.mark_prompt();
                    }
                }
                UiAction::CursorHome => {
                    if self.chat.cursor != 0 {
                        self.chat.cursor = 0;
                        self.mark_prompt();
                    }
                }
                UiAction::CursorEnd => {
                    let end = self.chat.prompt.len();
                    if self.chat.cursor != end {
                        self.chat.cursor = end;
                        self.mark_prompt();
                    }
                }
                UiAction::Submit => self.submit_prompt(),
                UiAction::ScrollUp => {
                    self.chat.grid.scroll_up(3);
                    if let Some(layout) = self.last_layout {
                        let conv = layout.plan.conversation;
                        self.mark_rect(conv);
                    }
                }
                UiAction::ScrollDown => {
                    self.chat.grid.scroll_down(3);
                    if let Some(layout) = self.last_layout {
                        let conv = layout.plan.conversation;
                        self.mark_rect(conv);
                    }
                }
                _ => {}
            },
            Screen::History => {
                if let Some(layout) = self.last_layout {
                    let max = screens::history::max_scroll(&layout, self.chats.len());
                    match action {
                        UiAction::ScrollUp => {
                            self.history_scroll = self.history_scroll.saturating_sub(3);
                        }
                        UiAction::ScrollDown => {
                            self.history_scroll = (self.history_scroll + 3).min(max);
                        }
                        _ => return,
                    }
                    self.dirty_full = true;
                }
            }
            Screen::Benchmark => match action {
                UiAction::Submit => self.start_bench(),
                UiAction::ScrollUp => {
                    if self.bench_selected > 0 {
                        self.bench_selected -= 1;
                        self.dirty_full = true;
                    }
                }
                UiAction::ScrollDown => {
                    if self.bench_selected + 1 < screens::benchmark::ROWS.len() {
                        self.bench_selected += 1;
                        self.dirty_full = true;
                    }
                }
                UiAction::CursorLeft => {
                    let idx = self.bench_selected;
                    if let Some(setting) = screens::benchmark::row_setting(idx) {
                        self.adjust_setting_later(setting, -1);
                    }
                }
                UiAction::CursorRight => {
                    let idx = self.bench_selected;
                    if let Some(setting) = screens::benchmark::row_setting(idx) {
                        self.adjust_setting_later(setting, 1);
                    }
                }
                _ => {}
            },
            Screen::System => match action {
                UiAction::ScrollUp => {
                    self.system_scroll = self.system_scroll.saturating_sub(3);
                    self.dirty_full = true;
                }
                UiAction::ScrollDown => {
                    self.system_scroll = self.system_scroll.saturating_add(3);
                    self.dirty_full = true;
                }
                UiAction::CursorLeft => {
                    self.system_view = SystemView::Overview;
                    self.system_scroll = 0;
                    self.dirty_full = true;
                }
                UiAction::CursorRight | UiAction::Submit => {
                    self.system_view = match self.system_view {
                        SystemView::Overview => SystemView::Diagnostics,
                        SystemView::Diagnostics => SystemView::Models,
                        SystemView::Models => SystemView::Storage,
                        SystemView::Storage if self.has_files() => SystemView::Files,
                        SystemView::Storage | SystemView::Files if self.wifi.offered => {
                            SystemView::Wifi
                        }
                        SystemView::Storage | SystemView::Files | SystemView::Wifi
                            if screens::context::panel(self).is_some() =>
                        {
                            SystemView::Context
                        }
                        SystemView::Storage
                        | SystemView::Files
                        | SystemView::Wifi
                        | SystemView::Context => SystemView::Overview,
                    };
                    if self.system_view == SystemView::Models {
                        self.refresh_models();
                    } else if self.system_view == SystemView::Storage {
                        self.refresh_storage();
                    } else if self.system_view == SystemView::Files {
                        self.files_entered();
                    }
                    self.system_scroll = 0;
                    self.dirty_full = true;
                }
                _ => {}
            },
            Screen::Config => match action {
                UiAction::ScrollUp => {
                    if self.config_selected > 0 {
                        self.config_selected -= 1;
                        self.config_follow = true;
                        self.dirty_full = true;
                    }
                }
                UiAction::ScrollDown => {
                    if self.config_selected + 1 < settings::ITEMS.len() {
                        self.config_selected += 1;
                        self.config_follow = true;
                        self.dirty_full = true;
                    }
                }
                UiAction::CursorLeft => {
                    let idx = self.config_selected;
                    if let Some(setting) = screens::config::row_setting(idx) {
                        self.adjust_setting_later(setting, -1);
                    }
                }
                UiAction::CursorRight | UiAction::Submit => {
                    let idx = self.config_selected;
                    if let Some(setting) = screens::config::row_setting(idx) {
                        self.adjust_setting_later(setting, 1);
                    }
                }
                UiAction::CursorHome => {
                    self.config_selected = 0;
                    self.config_follow = true;
                    self.dirty_full = true;
                }
                UiAction::CursorEnd => {
                    self.config_selected = settings::ITEMS.len() - 1;
                    self.config_follow = true;
                    self.dirty_full = true;
                }
                _ => {}
            },
        }
    }

    fn cancel_touch_confirmation(&mut self) {
        if let Some(armed) = self.confirm.armed() {
            self.confirm.cancel();
            self.mark_rect(armed.rect);
        }
    }

    /// Advances time and performs at most one bounded engine/benchmark step.
    pub fn tick(&mut self, now_ns: u64) {
        self.tick_with_chat_guard(now_ns, |_| {});
    }

    /// Lets the platform admit or cancel a turn before the next inference
    /// step, including a turn just released from the cooldown queue.
    pub fn tick_with_chat_guard(&mut self, now_ns: u64, before_step: impl FnOnce(&mut Self)) {
        self.tick_with_stop_probe(now_ns, before_step, &mut |_| false);
    }

    /// [`App::tick_with_chat_guard`] that lets the engine step ask, between
    /// model layers, whether a tap on Stop is waiting. `stop_tapped` gets the
    /// Stop button's rectangle and must answer true only for a tap that will
    /// be dispatched before the next tick.
    pub fn tick_with_stop_probe(
        &mut self,
        now_ns: u64,
        before_step: impl FnOnce(&mut Self),
        stop_tapped: &mut dyn FnMut(Rect) -> bool,
    ) {
        self.tick_gated(
            now_ns,
            &mut (),
            |_, app| before_step(app),
            &mut |_, stop| {
                if stop.is_some_and(&mut *stop_tapped) {
                    StepSignal::Stop
                } else {
                    StepSignal::Go
                }
            },
        );
    }

    /// See [`Engine::set_clock_mhz`].
    pub fn set_engine_clock_mhz(&mut self, mhz: u32) {
        if let Some(engine) = self.cfg.engine_mut() {
            engine.set_clock_mhz(mhz);
        }
    }

    /// [`Self::tick_with_chat_guard`] for a guard that must also be heard
    /// inside a long step. `between_layers` gets the Stop control's rectangle,
    /// when it is on screen, and says whether to go on.
    pub fn tick_gated<G>(
        &mut self,
        now_ns: u64,
        gate: &mut G,
        before_step: impl FnOnce(&mut G, &mut Self),
        between_layers: &mut dyn FnMut(&mut G, Option<Rect>) -> StepSignal,
    ) {
        self.now_ns = now_ns;
        self.camera_tick(now_ns);
        self.poll_files();
        self.tick_wifi();
        self.advance_verify();
        self.advance_load();
        let keep = self.screen_must_stay();
        self.screen_idle
            .update(now_ns, self.settings.screen_minutes, keep);
        let sec = now_ns / 1_000_000_000;
        if sec != self.last_clock_sec {
            self.last_clock_sec = sec;
            self.mark_status();
        }
        if self.thermal_cooldown_until_ns.is_some()
            && self.thermal_cooldown_remaining_ns(now_ns) == 0
        {
            self.thermal_cooldown_until_ns = None;
            self.push_log("thermal: cool-down complete");
            self.mark_status();
            self.mark_chat_metrics();
            self.mark_prompt();
        }
        if self.thermal_prompt_queued && self.thermal_cooldown_remaining_ns(now_ns) == 0 {
            self.thermal_prompt_queued = false;
            self.submit_prompt();
            self.put_back();
            self.mark_prompt();
        }
        if self.speech_wanted
            && !self.thermal_prompt_queued
            && self.thermal_cooldown_remaining_ns(now_ns) == 0
        {
            self.speech_wanted = false;
            // Why not is in the log.
            let _ = self.web_speak();
        }
        if let Some(armed) = self.confirm.armed() {
            if self.confirm.poll(now_ns) {
                self.mark_rect(armed.rect);
            }
        }
        if let Some(until) = self.command_clear_until {
            if now_ns > until {
                self.command_clear_until = None;
            }
        }
        if self.physical_keyboard {
            let active = self.physical_state.physical_keyboard_active(now_ns);
            if !active {
                self.set_physical_keyboard(false);
            }
        }
        // Virtual keyboard Backspace auto-repeat.
        if self.keyboard_in_use() && !self.keyboard_hidden && !self.physical_keyboard {
            let repeat = self.keyboard.as_mut().and_then(|kb| kb.tick(now_ns));
            if let Some(action) = repeat {
                if let Some(kb) = self.keyboard.as_ref() {
                    if !self.keycaps_external {
                        self.keycaps.clear();
                        self.keycaps.extend_from_slice(kb.keycaps());
                    }
                }
                self.mark_chat_keyboard_or_full();
                self.on_action(action);
            }
        }
        let sample_due = self.sampler.due(now_ns);
        if sample_due && self.cfg.thermal.is_some() {
            let reading = self
                .cfg
                .thermal
                .as_ref()
                .and_then(|s| s.read_millicelsius());
            if reading != self.temp_mc {
                self.temp_mc = reading;
                self.mark_status();
                self.mark_chat_metrics();
                self.mark_telemetry_regions();
            }
        }
        self.tick_glide(now_ns);
        if self
            .apply_due
            .as_ref()
            .is_some_and(|(_, due)| now_ns >= *due)
        {
            self.flush_config();
        }
        let before_stats = self.stats;
        self.api_poll();
        let was_active = self.is_generating();
        if was_active {
            before_step(gate, self);
        }
        // A prompt step can take seconds: it is not started before the line
        // saying how far the prompt is has had a frame.
        let progress = self.cfg.engine().and_then(|e| e.prompt_progress());
        if self.engine_active && progress.is_some() && progress != self.announced {
            self.announced = progress;
        } else if self.engine_active {
            let stop = self
                .hits
                .iter()
                .rev()
                .find(|h| h.action == HitAction::ChatStop)
                .map(|h| h.rect)
                .filter(|_| self.screen == Screen::Chat)
                .filter(|_| now_ns >= self.sent_ns.saturating_add(STOP_GUARD_NS));
            if let Some(step) = self
                .cfg
                .engine_mut()
                .map(|engine| engine.step_signalled(now_ns, &mut || between_layers(gate, stop)))
            {
                match self.speaking {
                    true => self.handle_speech_step(step),
                    false => self.handle_engine_step(step),
                }
            } else {
                self.engine_active = false;
            }
        } else if self.job_holds() {
            self.job_step(now_ns, &mut || between_layers(gate, None));
        } else if self.api_holds() {
            self.api_step(now_ns, &mut || between_layers(gate, None));
        } else if matches!(self.bench_status, BenchStatus::Running { .. }) {
            self.step_bench(now_ns, &mut || between_layers(gate, None) != StepSignal::Go);
        }
        self.refresh_stats();
        if self.stats != before_stats {
            self.mark_chat_metrics();
            self.mark_status();
            if self.screen == Screen::System && self.system_view == SystemView::Diagnostics {
                self.mark_system_if_changed();
            }
        }
        let just_finished = was_active && !self.is_generating();
        if just_finished {
            // Record one measured history sample at generation end even when
            // the interval elapsed during a short turn.
            self.sampler.reset();
            self.refresh_telemetry(now_ns, true);
        } else if sample_due {
            let record_decode = self.engine_active;
            self.refresh_telemetry(now_ns, record_decode);
        }
    }

    fn sync_chat_layout(&mut self, layout: &Layout) {
        let text = screens::chat::text_rect(layout.plan.conversation, layout.font_w);
        let cols = (text.w / layout.font_w.max(1)).max(1) as usize;
        let rows = (layout.plan.conversation.h / layout.font_h.max(1)).max(1) as usize;
        if self.chat.grid.cols() != cols || self.chat.grid.rows() != rows {
            let theme = self.theme();
            self.chat.grid.resize(cols, rows, HISTORY_ROWS);
            // `resize` preserves existing cell colours; a theme swap rebuilds
            // the grid separately, so only default colours for empty rows
            // need to be current here.
            let _ = theme;
        }
        // Configure the virtual keyboard for the current layout.
        if !self.keycaps_external {
            let kb_rect = layout.plan.keyboard;
            let cfg = crate::input::KeyboardConfig::with_min_target(layout.min_touch);
            match self.keyboard.as_mut() {
                Some(kb) => {
                    kb.set_config(cfg);
                    if kb.rect() != kb_rect || (kb_rect.h == 0 && !kb.is_hidden()) {
                        kb.set_rect(kb_rect);
                    }
                }
                None => {
                    let mut kb = VirtualKeyboard::with_config(kb_rect, cfg);
                    if self.keyboard_hidden {
                        kb.set_hidden(true);
                    }
                    self.keyboard = Some(kb);
                }
            }
            self.keycaps.clear();
            if layout.plan.keyboard_shown() {
                if let Some(kb) = self.keyboard.as_ref() {
                    self.keycaps.extend_from_slice(kb.keycaps());
                }
            }
        }
    }

    /// Renders dirty regions into `fb`, presenting each dirty rect separately.
    pub fn render(&mut self, fb: &mut dyn Framebuffer) {
        // Dimmed or black, the picture is left as it is: nothing on it is
        // needed, and drawing would light it again.
        let level = self.screen_idle.level();
        if level != ScreenLevel::Normal {
            self.last_present_count = usize::from(level != self.screen_shown);
            if level != self.screen_shown {
                power::shade(fb, level);
                self.screen_shown = level;
            }
            return;
        }
        if core::mem::take(&mut self.screen_shown) != ScreenLevel::Normal {
            self.dirty_full = true;
        }
        self.refresh_stats();
        let info = fb.info();
        let theme = self.theme();
        let is_chat = self.screen == Screen::Chat;
        let live = self.camera_open();
        let mut opts = LayoutOptions {
            composer_rows: 1,
            telemetry_expanded: is_chat && self.telemetry_expanded,
            split_pane: is_chat && self.settings.split_pane,
            keyboard_visible: (is_chat && !live || self.wifi_typing()) && !self.keyboard_hidden,
            physical_keyboard: self.physical_keyboard,
            min_touch_target_px: None,
            dpi: self.cfg.dpi,
        };
        let mut layout = Layout::build(info, self.settings.font, theme, &opts);
        if is_chat {
            opts.composer_rows = screens::chat::prompt_rows(self, &layout);
            if opts.composer_rows > 1 {
                layout = Layout::build(info, self.settings.font, theme, &opts);
            }
        }
        let latest = is_chat && self.chat.grid.scroll_offset() > 0;
        self.dirty_full |= latest != self.latest_shown;
        self.latest_shown = latest;
        let layout_changed = self.last_layout != Some(layout);
        if layout_changed {
            self.sync_chat_layout(&layout);
            self.last_layout = Some(layout);
            self.dirty_full = true;
            self.drag_accum = 0;
        }

        // Only the waiting line is redrawn as it counts down.
        let wait = self.wait_line_now();
        if wait != self.wait_shown {
            self.wait_shown = wait;
            if is_chat {
                self.mark_rect(screens::chat::wait_line_rect(&layout));
            }
        }

        if info.width == 0 || info.height == 0 {
            self.dirty_full = false;
            self.dirty_rects.clear();
            self.last_present_count = 0;
            return;
        }

        if is_chat {
            if let Some((first, last)) = self.chat.grid.dirty_bounds() {
                let r = self.grid_rows_rect(&layout, first, last);
                self.mark_rect(r);
            }
        }

        let full = self.dirty_full;
        let mut rects: Vec<Rect> = if full {
            self.hits.clear();
            alloc::vec![layout.plan.screen]
        } else {
            let mut v = core::mem::take(&mut self.dirty_rects);
            // Normalize order and coalesce overlaps (keep bands separate).
            let mut normalized: Vec<Rect> = Vec::new();
            for r in v.drain(..) {
                if let Some(clipped) = intersect(r, layout.plan.screen) {
                    if clipped.w == 0 || clipped.h == 0 {
                        continue;
                    }
                    let mut merged = false;
                    for existing in normalized.iter_mut() {
                        if overlaps(*existing, clipped) {
                            *existing = union_rect(*existing, clipped);
                            merged = true;
                            break;
                        }
                    }
                    if !merged {
                        normalized.push(clipped);
                    }
                }
            }
            normalized
        };

        if rects.is_empty() {
            self.dirty_full = false;
            self.last_present_count = 0;
            return;
        }
        if full {
            // Full background fill overwrites the grid; repaint every row.
            self.chat.grid.invalidate();
        }

        let mut presented = 0usize;
        for rect in rects.drain(..) {
            self.collecting_hits = full;
            {
                let pixels = fb.pixels_mut();
                let mut canvas = Canvas::new(pixels, info);
                canvas.set_clip(rect);
                canvas.fill_rect(rect, theme.background);
                screens::render(self, &mut canvas, &layout);
            }
            fb.present(rect);
            presented += 1;
        }
        self.last_present_count = presented;
        self.system_shown = (self.screen == Screen::System)
            .then(|| screens::system::shown_text(self, &layout))
            .flatten();
        if full {
            self.hits_epoch = self.hits_epoch.wrapping_add(1);
        }
        self.collecting_hits = false;
        self.dirty_full = false;
        self.dirty_rects.clear();
        self.last_info = Some(info);
    }
}

fn snapshot_without_time(s: &Snapshot) -> Snapshot {
    let mut out = *s;
    out.at_ns = 0;
    out
}

fn map_theme(id: commands::ThemeId) -> ThemeId {
    match id {
        commands::ThemeId::PhosphorGreen => ThemeId::PhosphorGreen,
        commands::ThemeId::AmberTerminal => ThemeId::AmberTerminal,
        commands::ThemeId::Monochrome => ThemeId::Monochrome,
        commands::ThemeId::Cyberpunk => ThemeId::Cyberpunk,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{BenchResult, ChatTokens};
    use crate::input::UiAction;
    use alloc::rc::Rc;
    use alloc::vec;
    use core::cell::{Cell, RefCell};
    use core::ops::{Deref, DerefMut};
    use platform_api::{
        BootEnvironment, CpuFeatures, Framebuffer, FramebufferInfo, PixelFormat, WorkerStat,
    };

    #[derive(Default)]
    struct Counts {
        start: usize,
        step: usize,
        apply: usize,
        reset: usize,
        cancel: usize,
        set_sampler: usize,
        park: usize,
        forget: usize,
    }

    #[derive(Default)]
    struct BenchState {
        last_request: Option<BenchRequest>,
        cancelled: usize,
    }

    struct Harness {
        app: App,
        counts: Rc<RefCell<Counts>>,
        bench_state: Rc<RefCell<BenchState>>,
    }

    impl Deref for Harness {
        type Target = App;
        fn deref(&self) -> &App {
            &self.app
        }
    }
    impl DerefMut for Harness {
        fn deref_mut(&mut self) -> &mut App {
            &mut self.app
        }
    }

    struct FakeEngine {
        tokens: Vec<String>,
        index: usize,
        active: bool,
        stats: EngineStats,
        config: Option<EngineConfig>,
        backends: Vec<&'static str>,
        history_tokens: usize,
        counts: Rc<RefCell<Counts>>,
        force_oom: bool,
        fail_next: Option<ReconfigError>,
        metrics_override: Option<InferenceMetrics>,
        error_after: Option<(usize, EngineError)>,
        cancel_outcome: CancelOutcome,
        start_error: Option<EngineError>,
        computing_on: Option<&'static str>,
        /// Whether it takes pictures, and the sizes it was given.
        sees: Option<bool>,
        given: Rc<RefCell<Vec<(usize, usize)>>>,
        /// Workers it has, if fewer than the device has cores.
        pool: Option<usize>,
        committed_ctx: usize,
        /// A step of several layer groups that each take this long on this
        /// clock, with the between-layers question after each.
        slow: Option<(Rc<Cell<u64>>, u32, u64)>,
        reading: Rc<Cell<Option<(usize, usize)>>>,
        /// One entry per finished turn, then its reply's length.
        chat: Vec<u32>,
    }

    impl FakeEngine {
        fn new(tokens: &[&str]) -> Self {
            Self {
                tokens: tokens.iter().map(|s| String::from(*s)).collect(),
                index: 0,
                active: false,
                stats: EngineStats {
                    context_limit: 512,
                    engine_memory_bytes: Some(3 * 1024 * 1024),
                    kv_cache_bytes: Some(1024 * 1024),
                    scratch_bytes: Some(2048 * 1024),
                    weight_bytes: Some(512 * 1024 * 1024),
                    ..EngineStats::default()
                },
                config: Some(EngineConfig {
                    context_len: 512,
                    max_new_tokens: 64,
                    workers: 4,
                    backend: 0,
                    sampler: SamplerConfig::GREEDY,
                }),
                backends: vec!["scalar", "aarch64-neon-dotprod"],
                history_tokens: 0,
                counts: Rc::new(RefCell::new(Counts::default())),
                force_oom: false,
                fail_next: None,
                metrics_override: None,
                error_after: None,
                start_error: None,
                computing_on: None,
                cancel_outcome: CancelOutcome::RolledBack,
                slow: None,
                reading: Rc::default(),
                chat: Vec::new(),
                committed_ctx: 0,
                sees: None,
                given: Rc::default(),
                pool: None,
            }
        }
    }

    impl Engine for FakeEngine {
        fn chat_tokens(&self) -> Option<ChatTokens> {
            Some(ChatTokens {
                generated: self.chat.clone(),
                template: Vec::new(),
            })
        }

        fn check_chat(&self, tokens: &ChatTokens) -> Result<(), EngineError> {
            if tokens.generated.len() >= self.stats.context_limit {
                return Err(EngineError::ContextExhausted);
            }
            Ok(())
        }

        fn max_workers(&self) -> Option<usize> {
            self.pool
        }

        fn sees(&self) -> Option<bool> {
            self.sees
        }

        fn start_with(
            &mut self,
            media: crate::engine::Media,
            prompt: &str,
            now_ns: u64,
        ) -> Result<(), EngineError> {
            if let crate::engine::Media::Picture(p) = media {
                self.given.borrow_mut().push((p.width, p.height));
            }
            self.start(prompt, now_ns)
        }

        fn park_chat(&mut self) {
            self.counts.borrow_mut().park += 1;
        }

        fn forget_chats(&mut self) {
            self.counts.borrow_mut().forget += 1;
        }

        fn restore_chat(&mut self, tokens: &ChatTokens) -> Result<(), EngineError> {
            self.check_chat(tokens)?;
            self.reset();
            self.chat = tokens.generated.clone();
            Ok(())
        }

        fn start(&mut self, prompt: &str, _now_ns: u64) -> Result<(), EngineError> {
            if let Some(error) = self.start_error {
                return Err(error);
            }
            if self.active {
                return Err(EngineError::Busy);
            }
            if prompt.is_empty() {
                return Err(EngineError::EmptyInput);
            }
            self.active = true;
            self.index = 0;
            self.counts.borrow_mut().start += 1;
            self.stats.context_used = prompt.len();
            self.stats.generated_tokens = 0;
            self.stats.decode_tok_s = None;
            self.stats.prefill_tok_s = Some(80.0);
            self.stats.ttft_ms = Some(12.0);
            Ok(())
        }

        fn step(&mut self, _now_ns: u64) -> EngineStep {
            if !self.active {
                return EngineStep::Idle;
            }
            self.counts.borrow_mut().step += 1;
            if let Some((at, err)) = self.error_after {
                if self.counts.borrow().step >= at {
                    self.active = false;
                    return EngineStep::Error(err);
                }
            }
            if self.index >= self.tokens.len() {
                self.active = false;
                self.committed_ctx = self.stats.context_used;
                self.chat.push(self.stats.generated_tokens as u32);
                self.history_tokens += self.stats.context_used + self.stats.generated_tokens;
                return EngineStep::Done;
            }
            let text = self.tokens[self.index].clone();
            self.index += 1;
            self.stats.generated_tokens += 1;
            self.stats.context_used += 1;
            self.stats.decode_tok_s = Some(10.0 + self.index as f32);
            EngineStep::Token(text)
        }

        fn prompt_progress(&self) -> Option<(usize, usize)> {
            self.reading.get()
        }

        fn step_signalled(
            &mut self,
            now_ns: u64,
            signal: &mut dyn FnMut() -> StepSignal,
        ) -> EngineStep {
            if let Some((clock, groups, group_ns)) = self.slow.clone() {
                for _ in 0..groups {
                    clock.set(clock.get() + group_ns);
                    if signal() != StepSignal::Go {
                        return EngineStep::Progress;
                    }
                }
            }
            self.step(now_ns)
        }

        fn cancel(&mut self) {
            self.counts.borrow_mut().cancel += 1;
            self.active = false;
            match self.cancel_outcome {
                CancelOutcome::RolledBack => {
                    self.stats.context_used = self.committed_ctx;
                    self.stats.generated_tokens = 0;
                }
                CancelOutcome::CommittedPartial { .. } => {
                    self.committed_ctx = self.stats.context_used;
                }
            }
        }

        fn last_cancel_outcome(&self) -> Option<CancelOutcome> {
            Some(self.cancel_outcome)
        }

        fn reset(&mut self) {
            self.counts.borrow_mut().reset += 1;
            self.chat.clear();
            self.active = false;
            self.index = 0;
            self.history_tokens = 0;
            self.stats.context_used = 0;
            self.stats.generated_tokens = 0;
        }

        fn stats(&self) -> EngineStats {
            self.stats
        }

        fn set_sampler(&mut self, _config: &SamplerConfig) {
            self.counts.borrow_mut().set_sampler += 1;
        }

        fn backends(&self) -> &[&'static str] {
            &self.backends
        }

        fn active_backend_name(&self) -> Option<&'static str> {
            self.computing_on
        }

        fn config(&self) -> Option<EngineConfig> {
            self.config
        }

        fn reconfigure(&mut self, next: &EngineConfig) -> Result<ReconfigOutcome, ReconfigError> {
            if self.active {
                return Err(ReconfigError::Busy);
            }
            if let Some(err) = self.fail_next.take() {
                return Err(err);
            }
            if self.force_oom {
                return Err(ReconfigError::OutOfMemory);
            }
            if self.pool.is_some_and(|pool| next.workers > pool) {
                return Err(ReconfigError::Invalid("workers"));
            }
            if next.context_len < self.history_tokens {
                return Err(ReconfigError::WouldDiscardHistory);
            }
            self.config = Some(*next);
            self.stats.context_limit = next.context_len;
            self.counts.borrow_mut().apply += 1;
            Ok(ReconfigOutcome::Applied)
        }

        fn chat_template(&self) -> &'static str {
            "raw"
        }

        fn metrics(&self, out: &mut InferenceMetrics) {
            if let Some(m) = self.metrics_override {
                *out = m;
            } else {
                out.prefill_tok_s = self.stats.prefill_tok_s;
                out.decode_tok_s = self.stats.decode_tok_s;
                out.ttft_ms = self.stats.ttft_ms;
                out.itl_p50_ms = self.stats.decode_tok_s.map(|v| 1000.0 / v.max(0.1));
                out.generated_tokens = self.stats.generated_tokens as u32;
                out.context_used = self.stats.context_used as u32;
                out.context_limit = self
                    .config
                    .map(|c| c.context_len)
                    .unwrap_or(self.stats.context_limit) as u32;
            }
        }
    }

    struct FakeBench {
        calls: usize,
        result_calls: usize,
        running: bool,
        fail_start: Option<String>,
        state: Rc<RefCell<BenchState>>,
    }

    impl FakeBench {
        fn new() -> Self {
            Self {
                calls: 0,
                result_calls: 2,
                running: false,
                fail_start: None,
                state: Rc::new(RefCell::new(BenchState::default())),
            }
        }
    }

    impl BenchRunner for FakeBench {
        fn start(&mut self, request: &BenchRequest) -> Result<(), String> {
            if let Some(msg) = &self.fail_start {
                return Err(msg.clone());
            }
            self.state.borrow_mut().last_request = Some(request.clone());
            self.calls = 0;
            self.running = true;
            Ok(())
        }

        fn step(&mut self, _now_ns: u64) -> BenchStatus {
            if !self.running {
                return BenchStatus::Idle;
            }
            self.calls += 1;
            if self.calls >= self.result_calls {
                self.running = false;
                BenchStatus::Finished(BenchResult {
                    record_json: String::from("{\"schema_version\":1}"),
                    summary: String::from("demo summary\nsecond line"),
                })
            } else {
                BenchStatus::Running {
                    completed: self.calls,
                    total: self.result_calls,
                    phase: String::from("phase"),
                }
            }
        }

        fn cancel(&mut self) {
            self.state.borrow_mut().cancelled += 1;
            self.running = false;
        }
    }

    struct TestThermal(Option<i32>);
    impl ThermalSensor for TestThermal {
        fn read_millicelsius(&self) -> Option<i32> {
            self.0
        }
    }

    struct FailingSink {
        status: &'static str,
    }
    impl ResultSink for FailingSink {
        fn export(&mut self, _name: &str, _data: &[u8]) -> bool {
            false
        }
        fn last_export_status(&self) -> Option<&str> {
            Some(self.status)
        }
    }

    struct MemFb {
        info: FramebufferInfo,
        buf: Vec<u8>,
        presents: Vec<Rect>,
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
                presents: Vec::new(),
            }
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
            self.presents.push(dirty);
        }
    }

    fn platform() -> PlatformInfo {
        PlatformInfo {
            device: "test-device",
            boot_env: BootEnvironment::QemuVirt,
            cpu_features: CpuFeatures::default(),
            cpu_count: 4,
            ram_total_bytes: Some(1024 * 1024 * 1024),
        }
    }

    fn make_app(engine: FakeEngine) -> Harness {
        make_app_with(engine, |_| {})
    }

    fn make_app_with(engine: FakeEngine, setup: impl FnOnce(&mut AppConfig)) -> Harness {
        let counts = engine.counts.clone();
        let bench = FakeBench::new();
        let bench_state = bench.state.clone();
        let mut cfg = AppConfig::new(platform(), Box::new(engine), Box::new(bench));
        cfg.backend_name = String::from("scalar");
        cfg.engine_version = String::from("test");
        cfg.model_name = String::from("model-a.gguf");
        cfg.model_quant = Some(String::from("Q4_0"));
        cfg.models = vec![String::from("model-a.gguf"), String::from("model-b.gguf")];
        cfg.memory_map = vec![String::from("RAM 1 GiB")];
        setup(&mut cfg);
        Harness {
            app: App::new(cfg),
            counts,
            bench_state,
        }
    }

    fn type_line(app: &mut App, text: &str) {
        for ch in text.chars() {
            app.on_action(UiAction::Insert(ch));
        }
        app.on_action(UiAction::Submit);
    }

    fn pixel(fb: &MemFb, x: u32, y: u32) -> u32 {
        let i = (y * fb.info.stride_bytes + x * 4) as usize;
        let b = fb.buf[i] as u32;
        let g = fb.buf[i + 1] as u32;
        let r = fb.buf[i + 2] as u32;
        (r << 16) | (g << 8) | b
    }

    fn count_pixel_color(fb: &MemFb, color: u32) -> usize {
        let mut n = 0;
        for y in 0..fb.info.height {
            for x in 0..fb.info.width {
                if pixel(fb, x, y) == color {
                    n += 1;
                }
            }
        }
        n
    }

    fn tap_hit(app: &mut App, action: HitAction) -> bool {
        if let Some(hit) = app.hits.iter().find(|h| h.action == action).copied() {
            app.on_gesture(Gesture::Tap {
                x: hit.rect.x + hit.rect.w / 2,
                y: hit.rect.y + hit.rect.h / 2,
            });
            true
        } else {
            false
        }
    }

    #[test]
    fn nav_touch_targets_switch_four_tabs() {
        let mut app = make_app(FakeEngine::new(&[]));
        let mut fb = MemFb::new(1024, 768);
        app.tick(0);
        app.render(&mut fb);
        for (tab, expected) in [
            (crate::layout::NavTab::Chat, Screen::Chat),
            (crate::layout::NavTab::Benchmark, Screen::Benchmark),
            (crate::layout::NavTab::System, Screen::System),
            (crate::layout::NavTab::Config, Screen::Config),
        ] {
            let layout = app.last_layout.unwrap();
            let rect = layout.plan.nav_item(tab);
            assert!(rect.w >= layout.min_touch && rect.h >= layout.min_touch);
            let x = rect.x + rect.w / 2;
            let y = rect.y + rect.h / 2;
            app.on_gesture(Gesture::Tap { x, y });
            assert_eq!(app.screen, expected);
            app.render(&mut fb);
        }
    }

    #[test]
    fn layouts_render_at_narrow_large_portrait_landscape_and_font_change() {
        for (w, h) in [(320u32, 480u32), (1024, 768), (1080, 2400), (2400, 1080)] {
            let mut app = make_app(FakeEngine::new(&["hello "]));
            let mut fb = MemFb::new(w, h);
            app.tick(1_000_000_000);
            for screen in Screen::ALL {
                app.navigate(screen);
                app.render(&mut fb);
            }
            app.navigate(Screen::Chat);
            app.render(&mut fb);
            let before_cols = app.chat.grid.cols();
            app.adjust_setting(Setting::Font, 1); // Auto -> Small/Large cycle
            app.render(&mut fb);
            assert!(app.last_layout.is_some());
            let small_cols = app.chat.grid.cols();
            app.adjust_setting(Setting::Font, 1);
            app.render(&mut fb);
            let large_cols = app.chat.grid.cols();
            // Changing font recomputes cell size and conversation grid width.
            assert!(before_cols > 0 && small_cols > 0 && large_cols > 0);
            assert!(small_cols != large_cols || w < 100);
        }
    }

    #[test]
    fn theme_switch_repaints_and_never_touches_engine_state() {
        let mut app = make_app(FakeEngine::new(&["Muted ", "phosphor ", "reply."]));
        let mut fb = MemFb::new(1080, 2400);
        let mut now = 1_000_000_000u64;
        app.tick(now);
        app.navigate(Screen::Chat);
        type_line(&mut app, "hi");
        app.set_theme(ThemeId::AmberTerminal);
        now += 100_000_000;
        app.tick(now);
        app.render(&mut fb);
        let start_count = app.counts.borrow().start;
        let step_count = app.counts.borrow().step;
        let apply_count = app.counts.borrow().apply;
        let reset_count = app.counts.borrow().reset;
        let cancel_count = app.counts.borrow().cancel;
        let set_sampler_count = app.counts.borrow().set_sampler;
        let active_config = app.active_config;
        let lines_before: Vec<(ChatRole, String)> = app
            .chat
            .lines
            .iter()
            .map(|l| (l.role, l.text.clone()))
            .collect();

        for id in ThemeId::ALL {
            app.set_theme(id);
            fb.presents.clear();
            app.render(&mut fb);
            let theme = Theme::get(id);
            assert!(!fb.presents.is_empty());
            assert!(count_pixel_color(&fb, theme.background) > 0);
            assert!(count_pixel_color(&fb, theme.user_prompt) > 0);
            assert!(count_pixel_color(&fb, theme.text) > 0);
            assert_eq!(app.active_config, active_config);
            assert_eq!(app.counts.borrow().start, start_count);
            assert_eq!(app.counts.borrow().step, step_count);
            assert_eq!(app.counts.borrow().apply, apply_count);
            assert_eq!(app.counts.borrow().reset, reset_count);
            assert_eq!(app.counts.borrow().cancel, cancel_count);
            assert_eq!(app.counts.borrow().set_sampler, set_sampler_count);
            let lines_after: Vec<(ChatRole, String)> = app
                .chat
                .lines
                .iter()
                .map(|l| (l.role, l.text.clone()))
                .collect();
            assert_eq!(lines_before, lines_after);
        }
    }

    #[test]
    fn token_append_dirty_rects_are_small_and_separate_and_idle_presents_nothing() {
        let mut app = make_app(FakeEngine::new(&[
            "one ", "two ", "three ", "four ", "five ",
        ]));
        let mut fb = MemFb::new(1080, 2400);
        app.tick(1_000_000_000);
        app.navigate(Screen::Chat);
        type_line(&mut app, "prompt");
        app.tick(1_100_000_000);
        app.render(&mut fb);
        fb.presents.clear();
        let before = app.chat.grid.dirty_bounds();
        app.tick(1_200_000_000);
        app.render(&mut fb);
        assert!(!fb.presents.is_empty(), "token append must present");
        let screen_area = 1080u64 * 2400;
        let total_area: u64 = fb.presents.iter().map(|r| r.w as u64 * r.h as u64).sum();
        assert!(
            total_area < screen_area / 2,
            "token append presented too much area: {} of {} rects {:?} bounds {:?}",
            total_area,
            screen_area,
            fb.presents,
            before
        );
        for r in &fb.presents {
            assert!(
                !(r.w == 1080 && r.h == 2400),
                "token append must not present a full-screen union"
            );
        }
        // Multiple distinct regions: conversation row band, perf strip and
        // status are separate rects rather than one union.
        assert!(
            fb.presents.len() >= 2,
            "expected separate dirty rects: {:?}",
            fb.presents
        );
        let layout = app.last_layout.unwrap();
        let fh = layout.font_h;
        assert!(fb
            .presents
            .iter()
            .any(|r| r.h == fh && r.w <= layout.plan.conversation.w));
        // No state change -> no present.
        fb.presents.clear();
        app.render(&mut fb);
        assert!(
            fb.presents.is_empty(),
            "render with no changes must not present"
        );
        // Same timestamp idle tick also presents nothing once generation is
        // no longer active.
        app.on_action(UiAction::Cancel);
        app.render(&mut fb);
        fb.presents.clear();
        app.tick(1_200_000_000);
        app.render(&mut fb);
        assert!(fb.presents.is_empty(), "idle same-tick must not present");
    }

    #[test]
    fn long_conversation_scrollback_stays_put_while_streaming() {
        let tokens: Vec<String> = (0..1000).map(|i| format!("abcdefghij{}\n", i)).collect();
        let token_refs: Vec<&str> = tokens.iter().map(String::as_str).collect();
        let mut engine = FakeEngine::new(&token_refs);
        engine.tokens.insert(0, String::from("start "));
        let mut app = make_app(engine);
        let mut fb = MemFb::new(1080, 2400);
        let mut now = 1_000_000_000u64;
        app.tick(now);
        app.navigate(Screen::Chat);
        type_line(&mut app, "long");
        for _ in 0..300 {
            now += 100_000_000;
            app.tick(now);
        }
        app.render(&mut fb);
        assert!(
            app.chat.grid.history_len() > 0,
            "conversation must have scrollback"
        );
        app.on_action(UiAction::ScrollUp);
        assert!(app.chat.grid.scroll_offset() > 0);
        let top_before = app.chat.grid.row_text(0);
        let offset_before = app.chat.grid.scroll_offset();
        for _ in 0..20 {
            now += 100_000_000;
            app.tick(now);
        }
        app.render(&mut fb);
        assert!(
            app.chat.grid.scroll_offset() >= offset_before,
            "streaming must not yank the user back to the bottom"
        );
        assert_eq!(
            app.chat.grid.row_text(0),
            top_before,
            "viewed history row must remain stable while streaming"
        );
        // History is bounded.
        assert!(app.chat.grid.history_len() <= 512);
    }

    #[test]
    fn neutral_end_labels_and_error_colour() {
        let mut app = make_app(FakeEngine::new(&["a", "b"]));
        app.active_config = Some(EngineConfig {
            context_len: 512,
            max_new_tokens: 2,
            workers: 4,
            backend: 0,
            sampler: SamplerConfig::GREEDY,
        });
        if let Some(cfg) = app.cfg.engine().and_then(|engine| engine.config()) {
            let mut cfg = cfg;
            cfg.max_new_tokens = 2;
            if let Some(engine) = app.cfg.engine_mut() {
                let _ = engine.reconfigure(&cfg);
            }
        }
        let mut fb = MemFb::new(1024, 768);
        app.tick(1_000_000_000);
        app.navigate(Screen::Chat);
        type_line(&mut app, "go");
        for i in 0..4 {
            app.tick(1_100_000_000 + i * 100_000_000);
        }
        let last = app.chat.lines.last().unwrap();
        assert_eq!(last.role, ChatRole::Meta);
        assert_eq!(last.text, "[end: limit 2]");
        assert_ne!(last.role.color(&app.theme()), app.theme().error);
        app.render(&mut fb);

        // User cancellation is neutral, not red.
        let mut engine2 = FakeEngine::new(&["a", "b", "c"]);
        engine2.cancel_outcome = CancelOutcome::CommittedPartial {
            assistant_tokens: 1,
        };
        let mut app2 = make_app(engine2);
        app2.tick(1_000_000_000);
        app2.navigate(Screen::Chat);
        type_line(&mut app2, "cancel me");
        app2.tick(1_100_000_000);
        app2.on_action(UiAction::Cancel);
        let last2 = app2.chat.lines.last().unwrap();
        assert_eq!(last2.role, ChatRole::Meta);
        assert_eq!(last2.text, "[cancelled — kept 1 tokens]");
        // Genuine engine error is red.
        let mut engine = FakeEngine::new(&["a"]);
        engine.error_after = Some((1, EngineError::StepFailed("boom")));
        let mut app3 = make_app(engine);
        app3.tick(1_000_000_000);
        app3.navigate(Screen::Chat);
        type_line(&mut app3, "fail");
        app3.tick(1_100_000_000);
        let last3 = app3.chat.lines.last().unwrap();
        assert_eq!(last3.role, ChatRole::Error);
        assert!(last3.text.contains("error:"));
        assert_eq!(last3.role.color(&app3.theme()), app3.theme().error);
    }

    #[test]
    fn a_reply_says_when_the_limit_or_a_full_context_ended_it() {
        let mut limited = make_app(FakeEngine::new(&["a", "b"]));
        limited.active_config = Some(EngineConfig {
            context_len: 512,
            max_new_tokens: 2,
            workers: 4,
            backend: 0,
            sampler: SamplerConfig::GREEDY,
        });
        let mut full = FakeEngine::new(&["a", "b"]);
        full.error_after = Some((1, EngineError::ContextExhausted));
        for (mut app, want) in [
            (limited, "(reply limit reached)"),
            (make_app(full), "context is full"),
        ] {
            app.tick(1_000_000_000);
            app.navigate(Screen::Chat);
            type_line(&mut app, "go");
            for i in 0..4 {
                app.tick(1_100_000_000 + i * 100_000_000);
            }
            assert!(
                app.chat.lines.iter().any(|l| l.text.contains(want)),
                "{want}"
            );
        }
    }

    #[test]
    fn a_prompt_refused_by_a_full_context_says_what_to_do() {
        let mut engine = FakeEngine::new(&["a"]);
        engine.start_error = Some(EngineError::ContextExhausted);
        let mut app = make_app(engine);
        app.tick(1_000_000_000);
        app.navigate(Screen::Chat);
        type_line(&mut app, "go");
        assert!(app
            .chat
            .lines
            .iter()
            .any(|l| l.text.contains("/new starts a new chat")));
        type_line(&mut app, "/new");
        assert!(app.chat.lines.is_empty());
    }

    #[test]
    fn the_backend_shown_is_the_one_computing() {
        let mut engine = FakeEngine::new(&["a"]);
        engine.computing_on = Some("cpu-after-the-gpu-stopped");
        let mut app = make_app(engine);
        app.tick(1_000_000_000);
        assert_eq!(app.backend_name(), "cpu-after-the-gpu-stopped");
    }

    #[test]
    fn reconfigure_failures_are_displayed_and_previous_config_kept() {
        // WouldDiscardHistory: pending value, active unchanged, needs New
        // Conversation confirmation.
        let mut engine = FakeEngine::new(&["x"]);
        engine.history_tokens = 300;
        let mut app = make_app(engine);
        let mut fb = MemFb::new(1080, 2400);
        app.tick(1_000_000_000);
        app.navigate(Screen::Config);
        app.adjust_setting(Setting::ContextLen, -1); // 512 -> 256 < history 300
        let status = app.reconfig_status.clone().unwrap();
        assert!(status.pending && !status.error);
        assert!(status.message.contains("New Conversation"));
        assert_eq!(app.settings.context_len, 256);
        assert_eq!(app.active_config.unwrap().context_len, 512);
        app.render(&mut fb);
        let last = app.chat.lines.last();
        let _ = last;
        // New conversation resets history and applies the pending config.
        app.new_conversation();
        assert_eq!(app.counts.borrow().reset, 1);
        assert_eq!(app.active_config.unwrap().context_len, 256);
        assert_eq!(app.settings.context_len, 256);
        let status = app.reconfig_status.clone().unwrap();
        assert!(!status.pending && !status.error);
        app.render(&mut fb);

        // OutOfMemory: previous config kept and error shown.
        let mut app = make_app(FakeEngine::new(&[]));
        app.tick(1_000_000_000);
        app.navigate(Screen::Config);
        // Downcast unavailable through Box<dyn Engine>: use a fresh app where
        // force_oom is set before boxing.
        let mut engine = FakeEngine::new(&[]);
        engine.force_oom = true;
        let mut app = App::new({
            let mut cfg = AppConfig::new(platform(), Box::new(engine), Box::new(FakeBench::new()));
            cfg.model_name = String::from("m");
            cfg.models = vec![String::from("m")];
            cfg
        });
        app.tick(1_000_000_000);
        app.navigate(Screen::Config);
        app.adjust_setting(Setting::Temperature, 1);
        let status = app.reconfig_status.clone().unwrap();
        assert!(status.error && !status.pending);
        assert!(status.message.contains("previous config kept"));
        assert_eq!(app.settings.temperature, 0.0);
        assert_eq!(app.active_config.unwrap().sampler.temperature, 0.0);
        app.render(&mut fb);
    }

    fn run_cmd(app: &mut Harness, text: &str) {
        app.app.navigate(Screen::Chat);
        type_line(&mut app.app, text);
    }

    #[test]
    fn commands_dispatch_through_typed_interfaces() {
        let mut app = make_app(FakeEngine::new(&[]));
        let mut fb = MemFb::new(1024, 768);
        app.tick(1_000_000_000);
        app.navigate(Screen::Chat);
        app.render(&mut fb);

        run_cmd(&mut app, "/help");
        assert!(app.chat.lines.last().unwrap().text.contains("Commands:"));

        run_cmd(&mut app, "/theme amber");
        assert_eq!(app.settings.theme, ThemeId::AmberTerminal);

        run_cmd(&mut app, "/ctx 1024");
        assert_eq!(app.settings.context_len, 1024);
        assert_eq!(app.active_config.unwrap().context_len, 1024);

        run_cmd(&mut app, "/threads 2");
        assert_eq!(app.settings.workers, 2);
        assert_eq!(app.active_config.unwrap().workers, 2);

        run_cmd(&mut app, "/backend aarch64-neon-dotprod");
        assert_eq!(app.settings.backend, 1);
        assert_eq!(app.active_config.unwrap().backend, 1);
        assert_eq!(app.backend_name(), "aarch64-neon-dotprod");

        run_cmd(&mut app, "/temp 0.7");
        assert!((app.settings.temperature - 0.7).abs() < 1e-6);

        run_cmd(&mut app, "/model");
        assert!(app.chat.lines.last().unwrap().text.contains("model-a.gguf"));
        assert!(app.chat.lines.last().unwrap().text.contains("model-b.gguf"));
        run_cmd(&mut app, "/model model-b.gguf");
        assert_eq!(app.settings.bench_model, 1);

        run_cmd(&mut app, "/stats");
        assert_eq!(app.screen, Screen::System);
        assert_eq!(app.system_view, SystemView::Overview);
        run_cmd(&mut app, "/bench");
        assert_eq!(app.screen, Screen::Benchmark);
        app.navigate(Screen::Chat);
        run_cmd(&mut app, "/memory");
        assert_eq!(app.screen, Screen::System);
        run_cmd(&mut app, "/diag");
        assert_eq!(app.screen, Screen::System);
        assert_eq!(app.system_view, SystemView::Diagnostics);
        app.navigate(Screen::Chat);

        // /new resets the engine; /clear needs a second confirmation.
        let resets = app.counts.borrow().reset;
        run_cmd(&mut app, "/new");
        assert_eq!(app.counts.borrow().reset, resets + 1);
        run_cmd(&mut app, "/clear");
        assert_eq!(app.counts.borrow().reset, resets + 1);
        assert!(app.chat.lines.last().unwrap().text.contains("confirmation"));
        run_cmd(&mut app, "/clear");
        assert_eq!(app.counts.borrow().reset, resets + 2);
        assert!(app.chat.lines.is_empty());

        // Parse errors report clearly and do not execute anything.
        run_cmd(&mut app, "/frobnicate");
        assert!(app
            .chat
            .lines
            .last()
            .unwrap()
            .text
            .contains("unknown command"));
        run_cmd(&mut app, "/ctx banana");
        assert!(app
            .chat
            .lines
            .last()
            .unwrap()
            .text
            .contains("invalid argument"));
        let resets = app.counts.borrow().reset;
        run_cmd(&mut app, "/shell");
        assert!(app
            .chat
            .lines
            .last()
            .unwrap()
            .text
            .contains("unknown command"));
        assert_eq!(app.counts.borrow().reset, resets);
    }

    #[test]
    fn model_command_does_not_switch_with_single_model() {
        let mut app = App::new({
            let mut cfg = AppConfig::new(
                platform(),
                Box::new(FakeEngine::new(&[])),
                Box::new(FakeBench::new()),
            );
            cfg.model_name = String::from("only.gguf");
            cfg.models = vec![String::from("only.gguf")];
            cfg
        });
        app.tick(1_000_000_000);
        app.navigate(Screen::Chat);
        type_line(&mut app, "/model only.gguf");
        assert!(app
            .chat
            .lines
            .last()
            .unwrap()
            .text
            .contains("only one model"));
        assert_eq!(app.settings.bench_model, 0);
    }

    #[test]
    fn benchmark_fields_feed_request_cancel_and_export_failure_is_verbatim() {
        let mut app = make_app(FakeEngine::new(&[]));
        let mut fb = MemFb::new(1024, 768);
        app.tick(1_000_000_000);
        app.navigate(Screen::Benchmark);
        app.render(&mut fb);
        // Edit benchmark fields through the public setting adjustment path.
        app.adjust_setting(Setting::PromptTokens, 1);
        app.adjust_setting(Setting::OutputTokens, 1);
        app.adjust_setting(Setting::MeasuredRuns, 1);
        app.adjust_setting(Setting::WarmupRuns, 1);
        app.adjust_setting(Setting::StopAtEos, 1);
        app.adjust_setting(Setting::UiEnabled, 1);
        app.adjust_setting(Setting::Temperature, 1);
        app.adjust_setting(Setting::TopK, 1);
        app.adjust_setting(Setting::TopP, -1);
        app.adjust_setting(Setting::Seed, 1);
        app.adjust_setting(Setting::BenchModel, 1);
        let before_temp = app.settings.temperature;
        assert_eq!(app.settings.bench_model, 1);
        app.render(&mut fb);
        app.on_action(UiAction::Submit); // run
        assert!(matches!(app.bench_status, BenchStatus::Running { .. }));
        // Export while running is N/A.
        app.export_bench();
        assert_eq!(app.bench_notice.as_deref(), Some("N/A (no result)"));
        // Run to completion via ticks.
        app.tick(1_100_000_000);
        app.tick(1_200_000_000);
        match &app.bench_status {
            BenchStatus::Finished(_) => {}
            other => panic!("expected finished, got {other:?}"),
        }
        // Verify the request carried the edited fields.
        // (access through the concrete bench runner is impossible after boxing;
        // covered by the separate fake-bench request test below.)
        app.render(&mut fb);
        // View results via touch hit.
        assert!(tap_hit(&mut app, HitAction::BenchView));
        app.render(&mut fb);
        // Export failure status is displayed verbatim (never "saved").
        app.cfg.result_sink = Some(Box::new(FailingSink {
            status: "unavailable (no verified export transport)",
        }));
        assert!(tap_hit(&mut app, HitAction::BenchExport));
        assert_eq!(
            app.bench_notice.as_deref(),
            Some("unavailable (no verified export transport)")
        );
        let notice = app.bench_notice.clone().unwrap();
        assert!(!notice.contains("saved"));
        app.render(&mut fb);

        // Cancel a running benchmark.
        let mut app2 = make_app(FakeEngine::new(&[]));
        app2.tick(1_000_000_000);
        app2.navigate(Screen::Benchmark);
        app2.render(&mut fb);
        app2.on_action(UiAction::Submit);
        assert!(matches!(app2.bench_status, BenchStatus::Running { .. }));
        app2.on_action(UiAction::Cancel);
        assert_eq!(app2.bench_status, BenchStatus::Cancelled);
        app2.render(&mut fb);
        let _ = before_temp;
    }

    #[test]
    fn benchmark_request_has_all_fields_and_edits_flow_through() {
        let mut app = make_app(FakeEngine::new(&[]));
        app.tick(1_000_000_000);
        app.navigate(Screen::Benchmark);
        app.adjust_setting(Setting::BenchModel, 1);
        app.adjust_setting(Setting::PromptTokens, 1);
        app.adjust_setting(Setting::OutputTokens, 1);
        app.adjust_setting(Setting::Workers, -1);
        app.adjust_setting(Setting::MeasuredRuns, 1);
        app.adjust_setting(Setting::WarmupRuns, 1);
        app.adjust_setting(Setting::StopAtEos, 1);
        app.adjust_setting(Setting::UiEnabled, 1);
        app.adjust_setting(Setting::Temperature, 1);
        app.adjust_setting(Setting::TopK, 1);
        app.adjust_setting(Setting::TopP, -1);
        app.adjust_setting(Setting::Seed, 1);
        app.start_bench();
        let req = app
            .bench_state
            .borrow()
            .last_request
            .clone()
            .expect("bench runner received request");
        assert_eq!(req.model_name, "model-b.gguf");
        assert_eq!(req.backend, "scalar");
        assert_eq!(req.context_len, 512);
        assert_eq!(req.prompt_tokens, 36);
        assert_eq!(req.output_tokens, 68);
        assert_eq!(req.workers, 3);
        assert_eq!(req.measured_runs, 4);
        assert_eq!(req.warmup_runs, 2);
        assert!(!req.stop_at_eos);
        assert!(!req.ui_enabled);
        assert_eq!(req.sampler.temperature, 0.05);
        assert_eq!(req.sampler.top_k, 1);
        assert_eq!(req.sampler.top_p, 0.95);
        assert_eq!(req.sampler.seed, 1);
        let mut fb = MemFb::new(1024, 768);
        app.render(&mut fb);
    }

    #[test]
    fn thermal_wording_honest_with_and_without_sensor() {
        // No sensor: default pacing off, never says "cooling down".
        let mut app = make_app(FakeEngine::new(&[]));
        app.tick(0);
        assert_eq!(app.settings.pacing_interval_s, 0);
        assert_eq!(app.pacing_interval_ns(), 0);
        app.set_thermal_cooldown(5_000_000_000);
        let notice = app.thermal_notice().unwrap();
        assert!(notice.starts_with("pacing 5 s"), "notice: {notice}");
        assert!(!notice.contains("cooling"));
        // Configurable pacing interval, including 0 = off.
        app.set_thermal_cooldown(0);
        app.navigate(Screen::Config);
        app.adjust_setting(Setting::PacingInterval, 1);
        assert_eq!(app.settings.pacing_interval_s, 5);
        assert_eq!(app.pacing_interval_ns(), 5_000_000_000);
        app.set_thermal_cooldown(2_000_000_000);
        assert_eq!(app.thermal_notice().as_deref(), Some("pacing 2 s"));

        // Sensor present with reading: thermal wording is allowed.
        let mut cfg = AppConfig::new(
            platform(),
            Box::new(FakeEngine::new(&[])),
            Box::new(FakeBench::new()),
        );
        cfg.thermal = Some(Box::new(TestThermal(Some(42_300))));
        cfg.model_name = String::from("m");
        cfg.models = vec![String::from("m")];
        let mut app = App::new(cfg);
        app.tick(0);
        assert_eq!(app.settings.pacing_interval_s, 60);
        app.set_thermal_cooldown(5_000_000_000);
        assert_eq!(app.thermal_notice().as_deref(), Some("cooling down (5 s)"));
        // Sensor present but no reading -> still N/A, not thermal wording.
        let mut cfg2 = AppConfig::new(
            platform(),
            Box::new(FakeEngine::new(&[])),
            Box::new(FakeBench::new()),
        );
        cfg2.thermal = Some(Box::new(TestThermal(None)));
        cfg2.model_name = String::from("m");
        cfg2.models = vec![String::from("m")];
        let mut app2 = App::new(cfg2);
        app2.tick(0);
        app2.set_thermal_cooldown(3_000_000_000);
        let notice2 = app2.thermal_notice().unwrap();
        assert!(!notice2.contains("cooling"));
        assert!(notice2.starts_with("pacing 3 s"));
    }

    #[test]
    fn the_battery_stands_beside_the_temperature() {
        let mut app = App::new(AppConfig::new(
            platform(),
            Box::new(FakeEngine::new(&[])),
            Box::new(FakeBench::new()),
        ));
        app.temp_mc = Some(37_800);
        assert_eq!(crate::screens::condition(&app), "37.8C");
        app.set_battery(Some((81, true)));
        assert_eq!(crate::screens::condition(&app), "37.8C  81%+");
        app.set_battery(Some((80, false)));
        assert_eq!(crate::screens::condition(&app), "37.8C  80%");
    }

    #[test]
    fn missing_and_extreme_telemetry_render_without_panics() {
        let mut app = make_app(FakeEngine::new(&[]));
        let mut fb = MemFb::new(1080, 2400);
        app.tick(1_000_000_000);
        app.navigate(Screen::System);
        app.render(&mut fb);
        assert_eq!(app.metrics.decode_tok_s, None);
        assert_eq!(app.memory.engine_peak_bytes, None);
        assert_eq!(app.core_count, 0);
        assert!(app.history.decode_mtok_s.is_empty());
        assert!(app.history.temp_mc.is_empty());
        assert_eq!(app.temp_mc, None);
        // Switch System diagnostics and render.
        app.on_action(UiAction::CursorRight);
        app.render(&mut fb);
        // Extreme metrics values and temperatures must not panic.
        let mut engine = FakeEngine::new(&["x"]);
        engine.metrics_override = Some(InferenceMetrics {
            prefill_tok_s: Some(f32::MAX),
            decode_tok_s: Some(f32::INFINITY),
            e2e_tok_s: Some(f32::NAN),
            ttft_ms: Some(f32::MAX),
            itl_p50_ms: Some(f32::MAX),
            itl_p95_ms: Some(0.0),
            render_ms_per_token: Some(f32::MIN),
            idle_ms: Some(f32::MAX),
            generated_tokens: u32::MAX,
            context_used: u32::MAX,
            context_limit: u32::MAX,
            active_workers: u32::MAX,
        });
        let mut cfg = AppConfig::new(platform(), Box::new(engine), Box::new(FakeBench::new()));
        cfg.thermal = Some(Box::new(TestThermal(Some(i32::MAX))));
        cfg.model_name = String::from("m");
        cfg.models = vec![String::from("m")];
        let mut app = App::new(cfg);
        app.tick(1_000_000_000);
        app.navigate(Screen::System);
        app.render(&mut fb);
        app.navigate(Screen::Chat);
        app.render(&mut fb);
        app.navigate(Screen::Config);
        app.render(&mut fb);
        app.navigate(Screen::Benchmark);
        app.render(&mut fb);
    }

    #[test]
    fn clear_uses_confirm_gesture() {
        let mut app = make_app(FakeEngine::new(&[]));
        let mut fb = MemFb::new(1024, 768);
        let now = 1_000_000_000u64;
        app.tick(now);
        app.navigate(Screen::Chat);
        type_line(&mut app, "hello");
        app.tick(now + 100_000_000);
        app.render(&mut fb);
        assert!(!app.chat.lines.is_empty());
        let resets = app.counts.borrow().reset;
        assert!(tap_hit(&mut app, HitAction::ChatMenu));
        app.render(&mut fb);
        // First tap arms; second tap within timeout clears.
        assert!(tap_hit(&mut app, HitAction::ChatClear));
        assert_eq!(app.counts.borrow().reset, resets);
        app.tick(now + 200_000_000);
        app.render(&mut fb);
        assert!(tap_hit(&mut app, HitAction::ChatClear));
        assert_eq!(app.counts.borrow().reset, resets + 1);
        assert!(app.chat.lines.is_empty());
        let _ = now;
    }

    #[test]
    fn highlight_telemetry_panel_collapses_and_recomputes_layout() {
        let mut app = make_app(FakeEngine::new(&[]));
        let mut fb = MemFb::new(1080, 2400);
        app.tick(1_000_000_000);
        app.navigate(Screen::Chat);
        app.render(&mut fb);
        let before = app.last_layout.unwrap();
        assert!(!before.plan.telemetry_shown());
        app.telemetry_expanded = true;
        app.dirty_full = true;
        app.render(&mut fb);
        let after = app.last_layout.unwrap();
        assert!(after.plan.telemetry_shown());
        assert!(after.plan.telemetry.h > 0);
        assert!(after.plan.conversation.h < before.plan.conversation.h);
        app.telemetry_expanded = false;
        app.dirty_full = true;
        app.render(&mut fb);
        let collapsed = app.last_layout.unwrap();
        assert!(!collapsed.plan.telemetry_shown());
        assert_eq!(collapsed.plan.conversation.h, before.plan.conversation.h);
    }

    #[test]
    fn landscape_split_pane_renders_perf_monitor_and_keyboard_hides_for_physical() {
        let mut app = make_app(FakeEngine::new(&[]));
        let mut fb = MemFb::new(2400, 1080);
        app.tick(1_000_000_000);
        app.navigate(Screen::Chat);
        app.render(&mut fb);
        let layout = app.last_layout.unwrap();
        assert!(layout.plan.split_pane);
        assert!(layout.plan.perf_panel.w > 0 && layout.plan.perf_panel.h > 0);
        assert!(layout.plan.keyboard_shown());
        app.set_physical_keyboard(true);
        app.render(&mut fb);
        let layout = app.last_layout.unwrap();
        assert!(!layout.plan.keyboard_shown());
        assert!(!layout.plan.keyboard_shown());
    }

    #[test]
    fn theme_cyclic_ui_setting_and_font_settings_are_ui_only() {
        let mut app = make_app(FakeEngine::new(&[]));
        let apply_count = app.counts.borrow().apply;
        let set_sampler = app.counts.borrow().set_sampler;
        app.adjust_setting(Setting::Theme, 1);
        app.adjust_setting(Setting::Font, 1);
        app.adjust_setting(Setting::TelemetryRefresh, 1);
        app.adjust_setting(Setting::KeyboardLargeTargets, 1);
        app.adjust_setting(Setting::SplitPane, 1);
        assert_eq!(app.counts.borrow().apply, apply_count);
        assert_eq!(app.counts.borrow().set_sampler, set_sampler);
        assert_ne!(app.settings.theme, ThemeId::PhosphorGreen);
        assert_ne!(app.settings.font, FontChoice::Auto);
        assert_eq!(app.settings.telemetry_refresh_ms, 1000);
        assert!(app.settings.keyboard_large_targets);
    }

    #[test]
    fn tick_never_presents_when_idle_and_nothing_changes() {
        let mut app = make_app(FakeEngine::new(&[]));
        let mut fb = MemFb::new(1024, 768);
        app.tick(1_000_000_000);
        app.render(&mut fb);
        fb.presents.clear();
        for _ in 0..5 {
            app.tick(1_000_000_000);
            app.render(&mut fb);
        }
        assert!(
            fb.presents.is_empty(),
            "idle same timestamp changed nothing"
        );
    }

    #[test]
    fn unicode_prompt_and_theme_render_safely() {
        let mut app = make_app(FakeEngine::new(&[
            "\u{250c}\u{2500}\u{2510}\n",
            "\u{4e2d}\u{6587} ",
            "\u{fffd}",
        ]));
        let mut fb = MemFb::new(1024, 768);
        let mut now = 1_000_000_000u64;
        app.tick(now);
        app.navigate(Screen::Chat);
        type_line(&mut app, "unicode \u{4e2d}\u{6587} \u{2014} ok");
        for _ in 0..5 {
            now += 100_000_000;
            app.tick(now);
        }
        app.set_theme(ThemeId::Monochrome);
        app.render(&mut fb);
        assert!(app.chat.lines.iter().any(|l| l.text.contains('\u{fffd}')));
    }
    struct FakePool;
    impl WorkerPool for FakePool {
        fn workers(&self) -> usize {
            2
        }
        fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
            for i in 0..n {
                f(i);
            }
        }
        fn worker_stats(&self, out: &mut [WorkerStat]) -> usize {
            let n = out.len().min(2);
            if n >= 1 {
                out[0] = WorkerStat {
                    worker: 0,
                    cpu: Some(0),
                    runs: 4,
                    tasks: 12,
                    busy_ns: Some(80_000_000),
                    wait_ns: Some(20_000_000),
                    dispatch_ns: Some(1_000_000),
                    active: true,
                };
            }
            if n >= 2 {
                out[1] = WorkerStat {
                    worker: 1,
                    cpu: Some(1),
                    runs: 4,
                    tasks: 8,
                    busy_ns: Some(50_000_000),
                    wait_ns: Some(50_000_000),
                    dispatch_ns: None,
                    active: false,
                };
            }
            n
        }
    }
    struct FakeTopology;
    impl CpuTopology for FakeTopology {
        fn cores(&self, out: &mut [platform_api::CoreInfo]) -> usize {
            let n = out.len().min(2);
            if n >= 1 {
                out[0] = platform_api::CoreInfo {
                    cpu: 0,
                    mpidr: Some(0),
                    cluster: None,
                    part: Some("Cortex-A76"),
                    max_khz: Some(2_000_000),
                };
            }
            if n >= 2 {
                out[1] = platform_api::CoreInfo {
                    cpu: 1,
                    mpidr: Some(1),
                    cluster: None,
                    part: Some("Cortex-A55"),
                    max_khz: None,
                };
            }
            n
        }
    }
    struct FakeFreq;
    impl CpuFrequency for FakeFreq {
        fn current_khz(&self, cpu: usize) -> Option<u32> {
            (cpu == 0).then_some(1_800_000)
        }
    }

    static POOL: FakePool = FakePool;
    static TOPO: FakeTopology = FakeTopology;
    static FREQ: FakeFreq = FakeFreq;

    #[test]
    fn system_uses_sampler_coreview_memory_topology_sources() {
        let mem: &'static dyn MemorySource = Box::leak(Box::new(telemetry::PlatformMemory {
            framebuffer_bytes: Some(3 * 1024 * 1024),
            kernel_runtime_bytes: Some(512 * 1024),
            firmware_reserved_bytes: Some(64 * 1024),
            heap_free_bytes: Some(64 * 1024 * 1024),
            heap_total_bytes: Some(128 * 1024 * 1024),
        }));
        let mut cfg = AppConfig::new(
            platform(),
            Box::new(FakeEngine::new(&["ok"])),
            Box::new(FakeBench::new()),
        );
        cfg.worker_pool = Some(&POOL);
        cfg.cpu_topology = Some(&TOPO);
        cfg.cpu_frequency = Some(&FREQ);
        cfg.memory_source = Some(mem);
        cfg.model_name = String::from("m");
        cfg.models = vec![String::from("m")];
        let mut app = App::new(cfg);
        let mut fb = MemFb::new(1080, 2400);
        app.tick(1_000_000_000);
        assert_eq!(app.core_count, 2);
        assert_eq!(app.cores[0].info.part, Some("Cortex-A76"));
        assert_eq!(app.cores[0].current_khz, Some(1_800_000));
        assert_eq!(app.cores[1].current_khz, None);
        assert_eq!(app.cores[0].worker.map(|w| w.worker), Some(0));
        assert_eq!(app.cores[1].worker.map(|w| w.worker), Some(1));
        assert_eq!(app.metrics.active_workers, 1);
        assert_eq!(app.memory.kernel_runtime_bytes, Some(512 * 1024));
        assert_eq!(app.memory.firmware_reserved_bytes, Some(64 * 1024));
        assert_eq!(app.memory.heap_total_bytes, Some(128 * 1024 * 1024));
        assert_eq!(app.memory.engine_current_bytes, Some(3 * 1024 * 1024));
        app.navigate(Screen::System);
        app.render(&mut fb);
        // Engine-worker wording is present in the System model lines.
        let lines = screens::system::worker_activity_lines(&app);
        let joined = lines.join("\n");
        assert!(joined.contains("ENGINE WORKER ACTIVITY"));
        assert!(joined.contains("not system CPU utilisation"));
        assert!(joined.contains("Cortex-A76"));
        assert!(joined.contains("busy-fraction"));
        assert!(joined.contains("pool engine-worker busy: 65.0%"));
        // Missing sources still render N/A safely.
        let app2 = make_app(FakeEngine::new(&[]));
        let lines2 = screens::system::worker_activity_lines(&app2);
        assert!(lines2.join("\n").contains("N/A"));
    }
    #[test]
    fn sparkline_history_records_during_generation_and_at_generation_end() {
        // Short generation shorter than the sampling interval: one sample is
        // forced at generation end so the sparkline gets the measured rate.
        let mut app = make_app(FakeEngine::new(&["a", "b"]));
        let mut fb = MemFb::new(1080, 2400);
        app.tick(1_000_000_000);
        app.navigate(Screen::Chat);
        type_line(&mut app, "short");
        // Finish within < 500 ms so no interval sample fires mid-turn.
        app.tick(1_050_000_000);
        app.tick(1_100_000_000);
        app.tick(1_150_000_000);
        assert!(!app.engine_active);
        assert_eq!(app.history.decode_mtok_s.len(), 1);
        assert_eq!(app.history.decode_mtok_s.latest(), Some(12_000));
        assert!(!app.history.itl_us.is_empty());
        // Single-sample history renders its value without a flat line.
        app.set_telemetry_expanded(true);
        app.render(&mut fb);

        // Long generation: samples are recorded at the refresh interval while
        // the generation is still active.
        let mut app = make_app(FakeEngine::new(&["a", "b", "c", "d", "e", "f", "g", "h"]));
        app.tick(2_000_000_000);
        app.navigate(Screen::Chat);
        type_line(&mut app, "long");
        let mut now = 2_100_000_000u64;
        for _ in 0..4 {
            app.tick(now);
            now += 600_000_000;
        }
        assert!(app.engine_active);
        assert!(
            app.history.decode_mtok_s.len() >= 2,
            "expected in-generation samples, got {}",
            app.history.decode_mtok_s.len()
        );
        for _ in 0..8 {
            if !app.engine_active {
                break;
            }
            app.tick(now);
            now += 600_000_000;
        }
        assert!(!app.engine_active);
        assert!(app.history.decode_mtok_s.len() >= 3);
        app.set_telemetry_expanded(true);
        app.render(&mut fb);
    }

    #[test]
    fn short_heights_landscape_chat_renders_without_panic() {
        for (w, h) in [
            (1024u32, 300u32),
            (1024, 400),
            (1024, 600),
            (1024, 768),
            (640, 360),
            (2400, 1080),
        ] {
            let mut app = make_app(FakeEngine::new(&["ok "]));
            let mut fb = MemFb::new(w, h);
            app.tick(1_000_000_000);
            app.navigate(Screen::Chat);
            app.render(&mut fb);
            app.set_telemetry_expanded(true);
            app.dirty_full = true;
            app.render(&mut fb);
            let layout = app.last_layout.unwrap();
            // Compute the actual perf-monitor plot cells for this layout and
            // verify no text/graph rectangles overlap.
            let view = layout.plan.perf_panel;
            if view.w > 0 && view.h > 0 {
                let pad = layout.font_w / 2;
                let inner_w = view.w.saturating_sub(pad);
                let title_h = layout.font_h;
                let unit = (layout.font_h / 16).max(1);
                let gap = (layout.font_w / 2).max(2);
                let cols: u32 = if inner_w >= 800 { 4 } else { 2 };
                let rows = 4u32.div_ceil(cols.max(1));
                let tile_h = layout
                    .font_h
                    .saturating_mul(2)
                    .saturating_add(unit.saturating_mul(4))
                    .saturating_add(2);
                let tiles_h = rows
                    .saturating_mul(tile_h)
                    .saturating_add(rows.saturating_sub(1).saturating_mul(gap));
                let y = view
                    .y
                    .saturating_add(title_h)
                    .saturating_add(tiles_h.min(view.h.saturating_sub(title_h)))
                    .saturating_add(layout.font_h / 2);
                let bottom = view.y.saturating_add(view.h);
                if y < bottom {
                    let remaining = bottom.saturating_sub(y);
                    let spark_cols: u32 = if inner_w >= 560 { 2 } else { 1 };
                    let spark_rows = 4u32.div_ceil(spark_cols.max(1));
                    let min_spark_h = layout.font_h.saturating_mul(4).saturating_mul(spark_rows);
                    let info_h = if remaining
                        >= min_spark_h.saturating_add(layout.font_h.saturating_mul(3))
                    {
                        remaining
                            .saturating_sub(min_spark_h)
                            .min(layout.font_h.saturating_mul(5).saturating_add(gap))
                    } else {
                        0
                    };
                    let spark_gap = if info_h > 0 { layout.font_h / 2 } else { 0 };
                    let spark_h = remaining.saturating_sub(info_h.saturating_add(spark_gap));
                    let rect = Rect {
                        x: view.x.saturating_add(pad / 2),
                        y,
                        w: inner_w,
                        h: spark_h,
                    };
                    let cells =
                        screens::system::sparkline_cells(rect, layout.font_h, gap, spark_cols, 4);
                    for i in 0..cells.len() {
                        for j in (i + 1)..cells.len() {
                            let a = cells[i].0;
                            let b = cells[j].0;
                            let overlap = a.x < b.x + b.w
                                && b.x < a.x + a.w
                                && a.y < b.y + b.h
                                && b.y < a.y + a.h;
                            assert!(!overlap, "sparkline labels overlap at {w}x{h}");
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn cancel_labels_and_transcript_match_engine_outcome() {
        // CommittedPartial: partial assistant turn kept, neutral label with N.
        let mut engine = FakeEngine::new(&["a", "b", "c", "d"]);
        engine.cancel_outcome = CancelOutcome::CommittedPartial {
            assistant_tokens: 2,
        };
        let mut app = make_app(engine);
        let mut fb = MemFb::new(1024, 768);
        app.tick(1_000_000_000);
        app.navigate(Screen::Chat);
        type_line(&mut app, "hi");
        app.tick(1_100_000_000);
        app.tick(1_200_000_000);
        let ctx_before_cancel = app.stats().context_used;
        app.on_action(UiAction::Cancel);
        let last = app.chat.lines.last().unwrap();
        assert_eq!(last.role, ChatRole::Meta);
        assert_eq!(last.text, "[cancelled — kept 2 tokens]");
        assert_ne!(last.role.color(&app.theme()), app.theme().error);
        assert!(app
            .chat
            .lines
            .iter()
            .any(|l| l.role == ChatRole::Assistant && l.text == "ab"));
        assert!(app
            .chat
            .lines
            .iter()
            .any(|l| l.role == ChatRole::User && !l.struck));
        assert_eq!(app.stats().context_used, ctx_before_cancel);
        app.render(&mut fb);

        // RolledBack during prefill: user prompt greyed/struck, no empty
        // assistant line, neutral not-sent label, header ctx unchanged.
        let mut engine = FakeEngine::new(&["a", "b"]);
        engine.cancel_outcome = CancelOutcome::RolledBack;
        let mut app = make_app(engine);
        app.tick(1_000_000_000);
        app.navigate(Screen::Chat);
        type_line(&mut app, "hello");
        // No step called: cancel while still in the prefill/queued phase.
        assert!(app.engine_active);
        let ctx_before = app.stats().context_used;
        app.on_action(UiAction::Cancel);
        assert_eq!(app.stats().context_used, 0);
        assert!(ctx_before > 0);
        let lines: Vec<(ChatRole, String, bool)> = app
            .chat
            .lines
            .iter()
            .map(|l| (l.role, l.text.clone(), l.struck))
            .collect();
        assert!(lines
            .iter()
            .any(|(r, t, struck)| *r == ChatRole::User && t == "> hello" && *struck));
        assert!(!lines.iter().any(|(r, _, _)| *r == ChatRole::Assistant));
        let last = app.chat.lines.last().unwrap();
        assert_eq!(last.text, "[cancelled during prompt — not sent]");
        assert_ne!(last.role.color(&app.theme()), app.theme().error);
        // The transcript matches model memory: no committed turn, ctx 0.
        assert_eq!(app.stats().context_used, 0);
        app.render(&mut fb);
        let theme = app.theme();
        // Greyed user cells carry the struck background; the screen overlay
        // draws the strike in text_dim over that row.
        let struck_row = (0..app.chat.grid.rows() as u32).find(|&r| {
            (0..app.chat.grid.cols() as u32)
                .filter_map(|c| app.chat.grid.cell(r as usize, c as usize))
                .any(|cell| cell.bg == theme.surface)
        });
        assert!(struck_row.is_some(), "struck prompt cells must be greyed");
        let mut strike_pixels = 0;
        let conv = app.last_layout.unwrap().plan.conversation;
        let y = conv.y
            + struck_row.unwrap() * app.last_layout.unwrap().font_h
            + app.last_layout.unwrap().font_h / 2;
        for x in conv.x..conv.x.saturating_add(conv.w) {
            let i = (y * fb.info.stride_bytes + x * 4) as usize;
            if i + 2 < fb.buf.len() {
                let b = fb.buf[i] as u32;
                let g = fb.buf[i + 1] as u32;
                let r = fb.buf[i + 2] as u32;
                if ((r << 16) | (g << 8) | b) == theme.text_dim {
                    strike_pixels += 1;
                }
            }
        }
        assert!(strike_pixels > 0, "strikethrough overlay must be drawn");
    }
    #[test]
    fn system_content_rects_never_intersect_nav_and_scroll() {
        let sizes = [(768u32, 1024u32), (1024, 768), (1080, 2400), (720, 1280)];
        for (w, h) in sizes {
            let mut app = make_app(FakeEngine::new(&["ok"]));
            let mut fb = MemFb::new(w, h);
            app.tick(1_000_000_000);
            app.navigate(Screen::System);
            app.render(&mut fb);
            let layout = app.last_layout.unwrap();
            let body =
                crate::screens::system::system_body_rect(&layout).expect("system body visible");
            let nav = layout.plan.nav;
            assert!(!overlaps(body, nav), "body overlaps nav at {w}x{h}");
            for tab in crate::layout::NAV_TABS {
                assert!(
                    !overlaps(body, layout.plan.nav_item(tab)),
                    "body overlaps nav item at {w}x{h}"
                );
            }
            let mut max_scroll = 0usize;
            for scroll in [0usize, 1, 2, 10, 100, 1000] {
                let rects =
                    crate::screens::system::system_visible_content_rects(&app, &layout, scroll);
                for rect in &rects {
                    assert!(rect.w > 0 && rect.h > 0);
                    assert!(
                        rect.x + rect.w <= w && rect.y + rect.h <= h,
                        "content rect {rect:?} outside screen at {w}x{h}"
                    );
                    assert!(
                        !overlaps(*rect, nav),
                        "content rect {rect:?} intersects nav at {w}x{h}"
                    );
                    for tab in crate::layout::NAV_TABS {
                        assert!(
                            !overlaps(*rect, layout.plan.nav_item(tab)),
                            "content rect {rect:?} intersects nav item at {w}x{h}"
                        );
                    }
                    assert!(
                        rect.y >= body.y && rect.y + rect.h <= body.y + body.h,
                        "content rect {rect:?} escapes body {body:?} at {w}x{h}"
                    );
                    let _ = max_scroll;
                }
                max_scroll = max_scroll.max(scroll);
            }
            // Portrait 768x1024 needs scrolling: content is taller than body,
            // and scrolling to the bottom still yields visible rects above nav.
            if (w, h) == (768, 1024) {
                let top = crate::screens::system::system_visible_content_rects(&app, &layout, 0);
                let bottom =
                    crate::screens::system::system_visible_content_rects(&app, &layout, 1000);
                assert!(!top.is_empty() && !bottom.is_empty());
                assert_ne!(
                    top.iter().map(|r| r.y).min(),
                    bottom.iter().map(|r| r.y).min()
                );
            }
            // Drag scroll moves System content and keeps it above the nav.
            let fh = layout.font_h.max(1) as i32;
            app.on_gesture(Gesture::Drag {
                x: body.x + 10,
                y: body.y + 10,
                dx: 0,
                dy: -fh * 2,
            });
            assert!(
                app.system_scroll > 0,
                "drag should scroll System at {w}x{h}"
            );
            app.render(&mut fb);
            let layout2 = app.last_layout.unwrap();
            for rect in crate::screens::system::system_visible_content_rects(
                &app,
                &layout2,
                app.system_scroll,
            ) {
                assert!(!overlaps(rect, layout2.plan.nav));
            }
        }
    }

    // ----- Phase 16 Agent E: event-driven physical TUI ------------------

    use crate::input::source::{ByteSource, InputBackend, InputItem, InputOrigin, SerialInput};
    use crate::input::InputRouter;
    use alloc::collections::VecDeque;

    struct ScriptBytes(VecDeque<u8>);
    impl ByteSource for ScriptBytes {
        fn read_byte(&mut self) -> Option<u8> {
            self.0.pop_front()
        }
    }

    /// Feeds scripted serial lines through the same router the kernel loop uses.
    struct SerialRig {
        serial: SerialInput<ScriptBytes>,
        router: InputRouter,
    }

    impl SerialRig {
        fn new() -> Self {
            Self {
                serial: SerialInput::new(ScriptBytes(VecDeque::new()), 1080, 2400),
                router: InputRouter::new(),
            }
        }
        /// Sends one line and applies the resulting events at `now`.
        fn send(&mut self, app: &mut App, line: &str, now: u64) {
            self.serial.bytes_mut().0.extend(line.bytes());
            self.serial.bytes_mut().0.push_back(b'\n');
            let origin = self.serial.origin();
            let mut items: Vec<InputItem> = Vec::new();
            self.serial.poll(now, &mut |i| items.push(i));
            for item in items {
                self.router.dispatch(app, origin, item, now);
            }
        }

        fn tap(&mut self, app: &mut App, action: HitAction, now: u64) {
            let (x, y) = hit_center(app, action);
            self.send(app, &format!("tap {x} {y}"), now);
        }
    }

    fn hit_center(app: &App, action: HitAction) -> (u32, u32) {
        let hit = app
            .hits
            .iter()
            .find(|h| h.action == action)
            .copied()
            .unwrap_or_else(|| panic!("no hit for {:?}", action));
        (hit.rect.x + hit.rect.w / 2, hit.rect.y + hit.rect.h / 2)
    }

    #[test]
    fn one_token_redraws_rows_touched_not_the_screen() {
        // 1080x2400 portrait, a long streamed reply: every token must present
        // only the changed grid rows plus the thin status/perf bands.
        let toks: Vec<&str> = (0..40).map(|_| "word ").collect();
        let mut app = make_app(FakeEngine::new(&toks));
        let mut fb = MemFb::new(1080, 2400);
        let mut now = 1_000_000_000u64;
        app.tick(now);
        app.navigate(Screen::Chat);
        type_line(&mut app, "hello");
        now += 100_000_000;
        app.tick(now);
        app.render(&mut fb);
        let layout = app.last_layout.unwrap();
        let fh = layout.font_h;
        let mut worst_rows = 0u32;
        for _ in 0..30 {
            fb.presents.clear();
            now += 100_000_000;
            app.tick(now);
            app.render(&mut fb);
            let rows: u32 = fb.presents.iter().map(|r| r.h).sum();
            worst_rows = worst_rows.max(rows);
            // At most: a few text rows of grid + status + perf strip bands.
            let area: u64 = fb.presents.iter().map(|r| r.w as u64 * r.h as u64).sum();
            assert!(
                area * 10 < 1080u64 * 2400,
                "token presented {area} px (rects {:?})",
                fb.presents
            );
            for r in &fb.presents {
                assert!(r.h < 2400 / 4, "tall rect {:?}", r);
            }
        }
        // O(rows touched): the summed presented height is bounded by a small
        // multiple of the font height, independent of screen height.
        assert!(
            worst_rows <= fh * 8 + layout.plan.status.h + layout.plan.perf_strip.h,
            "worst presented rows {worst_rows} (font_h {fh})"
        );
        assert!(worst_rows > 0);
    }

    // ----- touch: two thumbs, slips and strict destructive buttons -------

    fn prompt(app: &App) -> String {
        app.chat.prompt.iter().collect()
    }

    fn finger(
        router: &mut InputRouter,
        app: &mut App,
        slot: u8,
        phase: platform_api::TouchPhase,
        at: (u32, u32),
        t_ms: u64,
    ) {
        let t_ns = t_ms * 1_000_000;
        let item = InputItem::Event(platform_api::InputEvent::Touch {
            slot,
            phase,
            x: at.0,
            y: at.1,
            t_ns,
        });
        router.dispatch(app, InputOrigin::Touchscreen, item, t_ns);
    }

    fn keyboard_app() -> (Harness, MemFb, InputRouter) {
        keyboard_app_with(&[])
    }

    fn keyboard_app_with(tokens: &[&str]) -> (Harness, MemFb, InputRouter) {
        let mut app = make_app(FakeEngine::new(tokens));
        let mut fb = MemFb::new(1080, 2400);
        app.tick(0);
        app.navigate(Screen::Chat);
        app.render(&mut fb);
        (app, fb, InputRouter::for_screen(1080))
    }

    fn key_center(app: &App, label: &str) -> (u32, u32) {
        let cap = app
            .keycaps()
            .iter()
            .find(|c| c.label == label)
            .expect(label);
        (cap.rect.x + cap.rect.w / 2, cap.rect.y + cap.rect.h / 2)
    }

    fn lit(app: &App) -> Vec<&'static str> {
        let keys = app.keycaps().iter();
        keys.filter(|c| c.active).map(|c| c.label).collect()
    }

    fn scrollable_app() -> (Harness, MemFb, InputRouter, (u32, u32)) {
        let (mut app, mut fb, router) = keyboard_app();
        for i in 0..200 {
            let line = format!("line {i}");
            app.append_line(ChatRole::Warning, &line);
        }
        app.render(&mut fb);
        let conv = app.last_layout.unwrap().plan.conversation;
        (app, fb, router, (conv.x + conv.w / 2, conv.y + conv.h / 4))
    }

    /// A 300 px downward movement over 50 ms, lifting `rest_ms` later.
    fn drag(router: &mut InputRouter, app: &mut App, from: (u32, u32), rest_ms: u64) {
        use platform_api::TouchPhase::{Down, Move, Up};
        finger(router, app, 0, Down, from, 1000);
        for i in 1..=5 {
            let at = (from.0, from.1 + 60 * i);
            finger(router, app, 0, Move, at, 1000 + 10 * u64::from(i));
        }
        finger(router, app, 0, Up, (from.0, from.1 + 300), 1050 + rest_ms);
    }

    fn scrolled(app: &App) -> usize {
        app.chat.grid.scroll_offset()
    }

    #[test]
    fn a_flick_glides_to_a_stop_and_a_resting_finger_does_not() {
        let (mut app, _fb, mut router, at) = scrollable_app();
        drag(&mut router, &mut app, at, 300);
        assert!(!app.is_gliding());

        drag(&mut router, &mut app, at, 0);
        assert!(app.is_gliding());
        let released = scrolled(&app);
        let mut now = 1_050_000_000;
        for _ in 0..100 {
            now += 40_000_000;
            app.tick(now);
        }
        assert!(!app.is_gliding());
        assert!(scrolled(&app) > released + 5);
    }

    #[test]
    fn an_ordinary_drag_released_on_the_move_does_not_glide() {
        use platform_api::TouchPhase::{Down, Move, Up};
        let (mut app, _fb, mut router, at) = scrollable_app();
        finger(&mut router, &mut app, 0, Down, at, 1000);
        for i in 1..=10 {
            let to = (at.0, at.1 + 30 * i);
            finger(&mut router, &mut app, 0, Move, to, 1000 + 30 * u64::from(i));
        }
        finger(&mut router, &mut app, 0, Up, (at.0, at.1 + 300), 1310);
        assert!(!app.is_gliding());
    }

    #[test]
    fn a_new_touch_stops_the_glide() {
        use platform_api::TouchPhase::Down;
        let (mut app, _fb, mut router, at) = scrollable_app();
        drag(&mut router, &mut app, at, 0);
        app.tick(1_100_000_000);
        finger(&mut router, &mut app, 0, Down, at, 1120);
        assert!(!app.is_gliding());
        let held = scrolled(&app);
        app.tick(1_200_000_000);
        assert_eq!(scrolled(&app), held);
    }

    #[test]
    fn a_long_step_does_not_turn_the_glide_into_a_jump() {
        let (mut app, _fb, mut router, at) = scrollable_app();
        drag(&mut router, &mut app, at, 0);
        let released = scrolled(&app);
        app.tick(4_000_000_000);
        let fh = app.last_layout.unwrap().font_h as usize;
        // At most one busy frame at the top speed.
        assert!(scrolled(&app) - released <= 6_000 * 150 / 1000 / fh + 1);
    }

    #[test]
    fn an_idle_system_page_is_not_redrawn_again() {
        let (mut app, mut fb, _router) = keyboard_app();
        app.navigate(Screen::System);
        app.render(&mut fb);
        // The first samples fill in values; after that nothing changes.
        for i in 1..=20u64 {
            if i == 11 {
                fb.presents.clear();
            }
            app.tick(i * 600_000_000);
            app.render(&mut fb);
        }
        let status = app.last_layout.unwrap().plan.status;
        assert!(fb.presents.iter().all(|r| r.y + r.h <= status.y + status.h));
    }

    #[test]
    fn a_shadowed_app_shows_the_same_pixels_as_a_direct_one() {
        let (mut app, mut direct, _router) = keyboard_app();
        app.navigate(Screen::System);
        app.render(&mut direct);
        let (w, h) = (direct.info.width, direct.info.height);
        let mut shadowed = crate::shadow::ShadowFramebuffer::new(
            MemFb::new(w, h),
            crate::shadow::ShadowBuffers::try_new(w as usize * 4, h as usize),
        );
        app.navigate(Screen::Chat);
        app.render(&mut shadowed);
        app.navigate(Screen::System);
        app.render(&mut shadowed);
        assert!(shadowed.inner().buf == direct.buf);
    }

    #[test]
    fn two_thumb_rollover_types_both_letters_in_order() {
        use platform_api::TouchPhase::{Down, Up};
        let (mut app, _fb, mut router) = keyboard_app();
        let (t, h) = (key_center(&app, "t"), key_center(&app, "h"));
        finger(&mut router, &mut app, 0, Down, t, 100);
        assert_eq!(lit(&app), ["t"], "a key lights up on touch");
        assert_eq!(prompt(&app), "");
        // The second thumb lands before the first lifts.
        finger(&mut router, &mut app, 1, Down, h, 150);
        assert_eq!(prompt(&app), "t");
        assert_eq!(lit(&app), ["h"]);
        finger(&mut router, &mut app, 0, Up, t, 200);
        assert_eq!(prompt(&app), "t", "the first key is not entered twice");
        finger(&mut router, &mut app, 1, Up, h, 250);
        assert_eq!(prompt(&app), "th");
        assert!(lit(&app).is_empty());
        assert_eq!(router.taps(), 2);
    }

    #[test]
    fn the_second_thumb_can_land_while_the_first_holds_in_either_release_order() {
        use platform_api::TouchPhase::{Down, Up};
        let (mut app, _fb, mut router) = keyboard_app();
        let (a, b) = (key_center(&app, "a"), key_center(&app, "b"));
        for (first_up, t) in [(0u8, 1000), (1, 2000)] {
            finger(&mut router, &mut app, 0, Down, a, t);
            finger(&mut router, &mut app, 1, Down, b, t + 50);
            let at = [a, b];
            for (n, slot) in [first_up, 1 - first_up].into_iter().enumerate() {
                let t = t + 100 + 50 * n as u64;
                finger(&mut router, &mut app, slot, Up, at[usize::from(slot)], t);
            }
        }
        assert_eq!(prompt(&app), "abab");
    }

    #[test]
    fn both_thumbs_in_one_report_type_both_letters() {
        use platform_api::TouchPhase::{Down, Up};
        let (mut app, _fb, mut router) = keyboard_app();
        let (a, b) = (key_center(&app, "a"), key_center(&app, "b"));
        finger(&mut router, &mut app, 0, Down, a, 1000);
        finger(&mut router, &mut app, 1, Down, b, 1000);
        finger(&mut router, &mut app, 0, Up, a, 1080);
        finger(&mut router, &mut app, 1, Up, b, 1080);
        assert_eq!(prompt(&app), "ab");
    }

    #[test]
    fn a_resting_thumb_does_not_block_typing() {
        use platform_api::TouchPhase::{Down, Up};
        // Resting on the conversation, then on a key; either contact id rests.
        for rest_slot in [0u8, 1] {
            let other = 1 - rest_slot;
            let (mut app, _fb, mut router) = keyboard_app();
            let conv = app.last_layout.unwrap().plan.conversation;
            let empty = (conv.x + conv.w / 2, conv.y + conv.h / 2);
            for (rest, expected) in [(empty, "bcb"), (key_center(&app, "a"), "abcb")] {
                app.chat.prompt.clear();
                app.chat.cursor = 0;
                finger(&mut router, &mut app, rest_slot, Down, rest, 1000);
                for (n, ch) in ["b", "c", "b"].into_iter().enumerate() {
                    let (at, t) = (key_center(&app, ch), 1500 + 200 * n as u64);
                    finger(&mut router, &mut app, other, Down, at, t);
                    finger(&mut router, &mut app, other, Up, at, t + 80);
                }
                finger(&mut router, &mut app, rest_slot, Up, rest, 2500);
                assert_eq!(prompt(&app), expected, "resting contact {rest_slot}");
            }
        }
    }

    #[test]
    fn contact_zero_lifting_leaves_contact_one_working() {
        use platform_api::TouchPhase::{Down, Move, Up};
        let (mut app, _fb, mut router) = keyboard_app();
        let (a, b) = (key_center(&app, "a"), key_center(&app, "b"));
        finger(&mut router, &mut app, 0, Down, a, 1000);
        finger(&mut router, &mut app, 1, Down, b, 1050);
        finger(&mut router, &mut app, 0, Up, a, 1100);
        finger(&mut router, &mut app, 1, Move, (b.0 + 1, b.1), 1150);
        finger(&mut router, &mut app, 0, Down, a, 1200);
        finger(&mut router, &mut app, 0, Up, a, 1280);
        finger(&mut router, &mut app, 1, Up, b, 1300);
        assert_eq!(prompt(&app), "aba");
    }

    #[test]
    fn debounce_is_per_contact_not_global() {
        use platform_api::TouchPhase::{Down, Up};
        let (mut app, _fb, mut router) = keyboard_app();
        let a = key_center(&app, "a");
        // Alternating thumbs on one key, 20 ms apart: every tap counts.
        for n in 0..4u64 {
            let slot = (n % 2) as u8;
            finger(&mut router, &mut app, slot, Down, a, 1000 + 30 * n);
            finger(&mut router, &mut app, slot, Up, a, 1010 + 30 * n);
        }
        assert_eq!(prompt(&app), "aaaa");
        // The same contact again 10 ms later on the same spot is bounce.
        finger(&mut router, &mut app, 1, Down, a, 1110);
        finger(&mut router, &mut app, 1, Up, a, 1120);
        assert_eq!(prompt(&app), "aaaa");
    }

    /// The Config page and the centre of its context-length `+` button.
    fn config_context_plus() -> (Harness, MemFb, (u32, u32)) {
        let mut app = make_app(FakeEngine::new(&["ok"]));
        let mut fb = MemFb::new(1080, 2400);
        app.navigate(Screen::Config);
        app.tick(1_000_000_000);
        app.render(&mut fb);
        let want = settings::ITEMS
            .iter()
            .position(|i| i.setting == Setting::ContextLen)
            .unwrap();
        let hit = app
            .hits
            .iter()
            .find(|h| {
                matches!(h.action, HitAction::ConfigAdjust { index, delta }
                    if index == want && delta > 0)
            })
            .expect("context + button");
        let at = (hit.rect.x + hit.rect.w / 2, hit.rect.y + hit.rect.h / 2);
        (app, fb, at)
    }

    #[test]
    fn a_finger_reaches_every_setting_and_a_key_brings_its_row_back() {
        let last = settings::ITEMS.len() - 1;
        for (w, h) in [(1024, 768), (1080, 2400), (2400, 1080)] {
            let mut app = make_app(FakeEngine::new(&["ok"]));
            let mut fb = MemFb::new(w, h);
            app.navigate(Screen::Config);
            app.tick(1_000_000_000);
            app.render(&mut fb);
            let shown = |app: &App| -> Vec<usize> {
                let rows = app.hits.iter().filter_map(|h| match h.action {
                    HitAction::ConfigSelect(index) => Some(index),
                    _ => None,
                });
                rows.collect()
            };
            assert_eq!(shown(&app)[0], 0);
            let drag = |app: &mut App, fb: &mut MemFb, dy| {
                let at = (w / 2, h / 2);
                app.on_gesture(Gesture::Drag {
                    x: at.0,
                    y: at.1,
                    dx: 0,
                    dy,
                });
                app.on_gesture(Gesture::DragEnd);
                app.render(fb);
            };
            // Far past the end: the last row is shown, and the way back is not
            // longer for it.
            for _ in 0..20 {
                drag(&mut app, &mut fb, -(h as i32) / 2);
            }
            let end = shown(&app);
            assert_eq!(end.last(), Some(&last), "{w}x{h}");
            assert_eq!(app.config_selected, 0, "a drag selects nothing");
            for _ in 0..last {
                let row = app.last_layout.unwrap().row_height() as i32;
                drag(&mut app, &mut fb, row);
            }
            assert_eq!(shown(&app)[0], 0, "{w}x{h}");
            // A key moves the selection, and the list with it.
            app.on_action(UiAction::CursorEnd);
            app.render(&mut fb);
            assert_eq!(shown(&app).last(), Some(&last));
            app.on_action(UiAction::CursorHome);
            app.render(&mut fb);
            assert_eq!(shown(&app)[0], 0);
        }
    }

    fn tap(app: &mut App, at: (u32, u32)) {
        app.on_gesture(Gesture::Tap { x: at.0, y: at.1 });
    }

    #[test]
    fn eight_quick_taps_on_context_length_rebuild_once() {
        let (mut app, mut fb, at) = config_context_plus();
        app.settings.context_len = 128;
        let (epoch, first) = (app.reconfig_epoch(), app.settings.context_len);
        for i in 0..8u64 {
            app.tick(1_000_000_000 + i * 50_000_000);
            tap(&mut app, at);
            app.render(&mut fb);
        }
        assert!(app.settings.context_len > first);
        assert_eq!(app.reconfig_epoch(), epoch);
        let status = app.reconfig_status.clone().unwrap();
        assert_eq!(status.message, "applying...");
        app.tick(1_800_000_000);
        assert_eq!(app.reconfig_epoch(), epoch);
        app.tick(1_850_000_000);
        app.tick(9_000_000_000);
        assert_eq!(app.reconfig_epoch(), epoch + 1);
        assert_eq!(
            app.active_config.unwrap().context_len,
            app.settings.context_len
        );
    }

    #[test]
    fn leaving_config_or_sending_a_prompt_applies_the_waiting_setting() {
        for leave_by_prompt in [false, true] {
            let (mut app, _fb, at) = config_context_plus();
            app.settings.context_len = 128;
            tap(&mut app, at);
            let epoch = app.reconfig_epoch();
            if leave_by_prompt {
                // Enter on the Config page changes a control, so this calls
                // the send path itself.
                app.chat.prompt = "hi".chars().collect();
                app.submit_prompt();
            } else {
                app.navigate(Screen::Chat);
            }
            assert_eq!(app.reconfig_epoch(), epoch + 1, "{leave_by_prompt}");
            assert_eq!(app.active_config.unwrap().context_len, 256);
        }
    }

    #[test]
    fn a_small_slip_stays_on_its_key_and_a_long_one_cancels() {
        use platform_api::TouchPhase::{Down, Move, Up};
        let (mut app, _fb, mut router) = keyboard_app();
        let a = key_center(&app, "a");
        let cap = *app.keycaps().iter().find(|c| c.label == "a").unwrap();
        // Just over the key's right edge.
        let slip = (cap.rect.x + cap.rect.w + cap.rect.h / 4, a.1);
        finger(&mut router, &mut app, 0, Down, a, 0);
        finger(&mut router, &mut app, 0, Move, slip, 50);
        // 450 ms: between the old tap limit and the long press.
        finger(&mut router, &mut app, 0, Up, slip, 450);
        assert_eq!(prompt(&app), "a");
        let far = (a.0 + 3 * cap.rect.w, a.1);
        finger(&mut router, &mut app, 0, Down, a, 1000);
        finger(&mut router, &mut app, 0, Move, far, 1050);
        finger(&mut router, &mut app, 0, Up, far, 1100);
        assert_eq!(prompt(&app), "a");
    }

    #[test]
    fn a_held_backspace_repeats_and_its_release_adds_nothing() {
        use platform_api::TouchPhase::{Down, Up};
        let (mut app, _fb, mut router) = keyboard_app();
        for ch in "abc".chars() {
            app.on_action(UiAction::Insert(ch));
        }
        let del = key_center(&app, "DEL");
        finger(&mut router, &mut app, 0, Down, del, 0);
        app.tick(500_000_000);
        router.tick(&mut app, 500_000_000);
        assert_eq!(prompt(&app), "ab", "one repeat, not a long press too");
        finger(&mut router, &mut app, 0, Up, del, 550);
        assert_eq!(prompt(&app), "ab");
    }

    #[test]
    fn a_destructive_button_ignores_a_tap_that_moved_more_than_before() {
        use platform_api::TouchPhase::{Down, Up};
        let (mut app, mut fb, mut router) = keyboard_app();
        assert!(tap_hit(&mut app, HitAction::ChatMenu));
        app.render(&mut fb);
        let (clear, send) = (
            hit_center(&app, HitAction::ChatClear),
            hit_center(&app, HitAction::ChatSend),
        );
        // 16 px of movement: inside the new tolerance, outside the old one.
        finger(&mut router, &mut app, 0, Down, (clear.0 - 16, clear.1), 0);
        finger(&mut router, &mut app, 0, Up, clear, 50);
        assert!(!app.confirm.is_armed());
        finger(&mut router, &mut app, 0, Down, clear, 200);
        finger(&mut router, &mut app, 0, Up, clear, 250);
        assert!(app.confirm.is_armed());
        // Other buttons accept the same slip.
        let before = router.taps();
        finger(&mut router, &mut app, 0, Down, (send.0 - 16, send.1), 400);
        finger(&mut router, &mut app, 0, Up, send, 450);
        assert_eq!(router.taps(), before + 1);
    }

    #[test]
    fn a_tab_tapped_during_a_long_prompt_step_switches_page_and_the_answer_runs_on() {
        use platform_api::{InputEvent, TouchPhase};
        let toks: Vec<&str> = (0..40).map(|_| "tok ").collect();
        let (mut app, mut fb, mut router) = keyboard_app_with(&toks);
        type_line(&mut app, "hi");
        app.render(&mut fb);
        let tab = app
            .last_layout
            .unwrap()
            .plan
            .nav_item(crate::layout::NavTab::System);
        let (x, y) = (tab.x + tab.w / 2, tab.y + tab.h / 2);
        // Tapped while a 3 s step ran: queued with the times of the tap.
        let queued = [(TouchPhase::Down, 1_000_000), (TouchPhase::Up, 1_080_000)].map(
            |(phase, t_us): (TouchPhase, u64)| InputEvent::Touch {
                slot: 0,
                phase,
                x,
                y,
                t_ns: t_us * 1_000,
            },
        );
        // It is not a Stop tap, so it does not interrupt the step.
        app.tick_with_stop_probe(1_000_000_000, |_| {}, &mut |stop| {
            router.queued_tap_in(stop, queued).is_some()
        });
        for event in queued {
            let item = InputItem::Event(event);
            router.dispatch(&mut app, InputOrigin::Touchscreen, item, 3_000_000_000);
        }
        assert_eq!(app.screen, Screen::System);
        assert!(app.is_generating());
        let before = app.stats().generated_tokens;
        app.tick(3_100_000_000);
        assert!(app.stats().generated_tokens > before);
    }

    #[test]
    fn cancel_mid_generation_through_router_and_serial() {
        let toks: Vec<&str> = (0..40).map(|_| "tok ").collect();
        let mut app = make_app(FakeEngine::new(&toks));
        let mut fb = MemFb::new(1080, 2400);
        let mut rig = SerialRig::new();
        let mut now = 1_000_000_000u64;
        app.tick(now);
        app.navigate(Screen::Chat);
        app.render(&mut fb);
        rig.send(&mut app, "key hi", now);
        rig.send(&mut app, "enter", now);
        for _ in 0..3 {
            now += 100_000_000;
            app.tick(now);
            app.render(&mut fb);
        }
        assert!(app.is_generating());
        assert!(app.stats().generated_tokens > 0);
        // One poll later the serial cancel lands between decode steps.
        let steps_at_cancel = app.counts.borrow().step;
        rig.send(&mut app, "cancel", now);
        assert!(!app.is_generating(), "cancel must stop generation at once");
        assert_eq!(app.counts.borrow().cancel, 1);
        let after_cancel = app.stats().generated_tokens;
        now += 100_000_000;
        app.tick(now);
        app.render(&mut fb);
        assert_eq!(app.stats().generated_tokens, after_cancel);
        assert_eq!(app.counts.borrow().step, steps_at_cancel);
    }

    #[test]
    fn serial_text_edits_prompt_and_send_runs_engine() {
        let mut app = make_app(FakeEngine::new(&["ok "]));
        let mut fb = MemFb::new(1080, 2400);
        let mut rig = SerialRig::new();
        let now = 1_000_000_000u64;
        app.tick(now);
        app.navigate(Screen::Chat);
        app.render(&mut fb);
        rig.send(&mut app, "key helo", now);
        rig.send(&mut app, "backspace", now);
        rig.send(&mut app, "key lo", now);
        assert_eq!(app.chat.prompt.iter().collect::<String>(), "hello");
        rig.send(&mut app, "enter", now);
        assert_eq!(app.counts.borrow().start, 1);
        // Serial keys are diagnostic, not a physical keyboard: the soft
        // keyboard must stay visible.
        assert!(!app.physical_keyboard);
        assert!(!app.keyboard_hidden);
    }

    #[test]
    fn serial_taps_navigate_tabs_via_hit_rects() {
        let mut app = make_app(FakeEngine::new(&[]));
        let mut fb = MemFb::new(1080, 2400);
        let mut rig = SerialRig::new();
        let mut now = 1_000_000_000u64;
        app.tick(now);
        app.render(&mut fb);
        for (tab, screen) in [
            (Screen::Benchmark, Screen::Benchmark),
            (Screen::System, Screen::System),
            (Screen::Config, Screen::Config),
            (Screen::Chat, Screen::Chat),
        ] {
            let (x, y) = hit_center(&app, HitAction::Navigate(tab));
            now += 300_000_000;
            rig.send(&mut app, &format!("tap {x} {y}"), now);
            app.tick(now);
            app.render(&mut fb);
            assert_eq!(app.screen(), screen);
        }
    }

    #[test]
    fn portrait_keyboard_send_multiturn_and_swipe_history() {
        let reply = "a line of streamed text\n".repeat(80);
        let mut app = make_app(FakeEngine::new(&["start ", reply.as_str()]));
        let mut fb = MemFb::new(1080, 2400);
        let mut rig = SerialRig::new();
        let mut now = 1_000_000_000;
        app.navigate(Screen::Chat);
        app.tick(now);
        app.render(&mut fb);
        let key = app.keycaps.iter().find(|key| key.label == "h").unwrap();
        let (x, y) = (key.rect.x + key.rect.w / 2, key.rect.y + key.rect.h / 2);
        rig.send(&mut app, &format!("tap {x} {y}"), now);
        rig.send(&mut app, "key i", now);
        assert_eq!(app.chat.prompt.iter().collect::<String>(), "hi");
        now += 300_000_000;
        rig.tap(&mut app, HitAction::ChatSend, now);
        app.tick(now);
        app.render(&mut fb);
        assert!(app.is_generating());
        assert_eq!(app.chat.lines.last().unwrap().text, "start ");
        for _ in 0..2 {
            now += 100_000_000;
            app.tick(now);
            app.render(&mut fb);
        }
        assert!(!app.is_generating());
        assert!(app.chat.grid.history_len() > 0);
        let rect = app.last_layout.unwrap().plan.conversation;
        let x = rect.x + rect.w / 2;
        let y = rect.y + rect.h / 4;
        now += 300_000_000;
        rig.send(
            &mut app,
            &format!("swipe {x} {y} {x} {}", y + rect.h / 2),
            now,
        );
        assert!(app.chat.grid.scroll_offset() > 0);
        rig.send(&mut app, "key follow-up", now);
        rig.send(&mut app, "enter", now);
        for _ in 0..3 {
            now += 100_000_000;
            app.tick(now);
        }
        assert!(!app.is_generating());
        let prompts: Vec<_> = app
            .chat
            .lines
            .iter()
            .filter(|line| line.role == ChatRole::User)
            .map(|line| line.text.as_str())
            .collect();
        assert_eq!(prompts, ["> hi", "> follow-up"]);
        assert_eq!(app.counts.borrow().start, 2);
    }

    #[test]
    fn portrait_benchmark_telemetry_settings_and_reboot() {
        let mut app = make_app(FakeEngine::new(&[]));
        app.cfg.allow_reboot = true;
        let mut fb = MemFb::new(1080, 2400);
        let mut rig = SerialRig::new();
        let mut now = 1_000_000_000;
        app.tick(now);
        app.render(&mut fb);
        for action in [
            HitAction::SystemTab(SystemView::Diagnostics),
            HitAction::SystemTab(SystemView::Overview),
            HitAction::Navigate(Screen::Benchmark),
            HitAction::BenchRun,
            HitAction::BenchView,
            HitAction::Navigate(Screen::Config),
            HitAction::ConfigAdjust { index: 8, delta: 1 },
        ] {
            now += 300_000_000;
            rig.tap(&mut app, action, now);
            app.tick(now);
            app.tick(now + 1);
            app.render(&mut fb);
            match action {
                HitAction::SystemTab(view) => {
                    assert_eq!(app.system_view, view);
                    if view == SystemView::Overview {
                        assert_eq!(app.model_name(), "model-a.gguf");
                    }
                }
                HitAction::BenchRun => assert_eq!(app.bench_debug_status(), "finished"),
                HitAction::BenchView => assert!(app.bench_show_results),
                HitAction::ConfigAdjust { .. } => {
                    assert_ne!(app.settings.theme, ThemeId::PhosphorGreen);
                }
                _ => {}
            }
        }
        now += 300_000_000;
        rig.tap(&mut app, HitAction::Reboot, now);
        assert!(app.confirm.is_armed());
        assert_eq!(app.take_system_request(), None);
        now += crate::input::CONFIRM_TIMEOUT_NS + 1;
        app.tick(now);
        assert!(!app.confirm.is_armed());
        rig.tap(&mut app, HitAction::Reboot, now);
        assert_eq!(app.take_system_request(), None);
        now += 300_000_000;
        app.tick(now);
        rig.tap(&mut app, HitAction::Reboot, now);
        assert_eq!(
            app.take_system_request(),
            Some(crate::input::SystemRequest::Reboot)
        );
        assert_eq!(app.take_system_request(), None);
    }

    #[test]
    fn a_queued_prompt_counts_down_above_the_composer_and_only_that_line_redraws() {
        let mut app = make_app(FakeEngine::new(&["ok"]));
        let mut fb = MemFb::new(1080, 2400);
        let mut rig = SerialRig::new();
        app.navigate(Screen::Chat);
        app.tick(1_000_000_000);
        app.set_thermal_cooldown(42_000_000_000);
        rig.send(&mut app, "key hello", 1_000_000_000);
        rig.send(&mut app, "enter", 1_000_000_000);
        app.render(&mut fb);
        assert_eq!(
            app.wait_line(),
            Some(("Waiting between answers, sends in 42 s", None))
        );

        fb.presents.clear();
        app.tick(2_000_000_000);
        app.render(&mut fb);
        assert_eq!(
            app.wait_line(),
            Some(("Waiting between answers, sends in 41 s", None))
        );
        let layout = app.last_layout.unwrap();
        let line = crate::screens::chat::wait_line_rect(&layout);
        assert!(fb.presents.contains(&line), "{:?}", fb.presents);
        // Not the conversation or the whole screen.
        let conv = layout.plan.conversation;
        assert!(fb.presents.iter().all(|r| r.h < conv.h / 2));

        // Sent when the wait ends; the line goes away.
        app.tick(44_000_000_000);
        app.render(&mut fb);
        assert_eq!(app.wait_line(), None);
        assert!(app.is_generating());
    }

    #[test]
    fn a_prompt_step_waits_for_its_progress_line() {
        let engine = FakeEngine::new(&["a"]);
        let reading = engine.reading.clone();
        let counts = engine.counts.clone();
        let mut app = make_app(engine);
        app.navigate(Screen::Chat);
        type_line(&mut app, "hi");
        let steps = || counts.borrow().step;
        reading.set(Some((0, 55)));
        app.tick(1);
        assert_eq!(steps(), 0);
        app.tick(2);
        assert_eq!(steps(), 1);
        reading.set(Some((8, 55)));
        app.tick(3);
        assert_eq!(steps(), 1);
        app.tick(4);
        assert_eq!(steps(), 2);
    }

    #[test]
    fn a_prompt_being_read_shows_how_far_it_is() {
        let engine = FakeEngine::new(&["a"]);
        let reading = engine.reading.clone();
        let mut app = make_app(engine);
        app.navigate(Screen::Chat);
        let mut fb = MemFb::new(480, 800);
        reading.set(Some((32, 55)));
        app.render(&mut fb);
        assert_eq!(
            app.wait_line(),
            Some(("Reading your message 32/55", Some((32, 55))))
        );
        reading.set(None);
        app.render(&mut fb);
        assert_eq!(app.wait_line(), None);
    }

    mod slow_step_brake {
        extern crate std;
        use super::*;
        use benchmark::brake::{
            BrakeEvent, BrakeEventKind, BrakeHooks, BrakeLimits, ClockReadback,
        };
        use benchmark::thermal_guard::{ThermalGuard, ThermalPolicy, ThermalReason};
        use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

        static CONFIRMED: AtomicU32 = AtomicU32::new(0);
        static RECOVERING: AtomicU32 = AtomicU32::new(0);
        static NEVER_LOW: AtomicBool = AtomicBool::new(false);
        /// The hooks are plain functions: one test at a time.
        static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

        struct Clock(Rc<Cell<u64>>);
        impl platform_api::Clock for Clock {
            fn now_ns(&self) -> u64 {
                self.0.get()
            }
        }
        struct Sensor(Cell<i32>);
        impl ThermalSensor for Sensor {
            fn read_millicelsius(&self) -> Option<i32> {
                Some(self.0.get())
            }
        }

        /// One long step: the temperature jumps in its second layer group,
        /// and each group takes 2.5 s, longer than the brake's 2 s limit.
        fn run_one_step(never_low: bool) -> (Option<ThermalReason>, u32) {
            let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
            CONFIRMED.store(0, Ordering::SeqCst);
            RECOVERING.store(0, Ordering::SeqCst);
            NEVER_LOW.store(never_low, Ordering::SeqCst);
            let time = Rc::new(Cell::new(1_000_000_000));
            let clock = Clock(time.clone());
            let sensor = Sensor(Cell::new(40_000));
            let mut guard = ThermalGuard::new(ThermalPolicy::default(), Some(&sensor), &clock);
            guard.set_brake_hooks(BrakeHooks {
                readback: || ClockReadback::Controlled {
                    low: !NEVER_LOW.load(Ordering::SeqCst),
                    top_row: 10,
                },
                set_row_cap: |_| {},
                event: |e: BrakeEvent| match e.kind {
                    BrakeEventKind::Confirmed => {
                        CONFIRMED.fetch_add(1, Ordering::SeqCst);
                    }
                    BrakeEventKind::Recovering => {
                        RECOVERING.fetch_add(1, Ordering::SeqCst);
                    }
                    _ => {}
                },
                limits: BrakeLimits::FAST,
            });
            let mut engine = FakeEngine::new(&["a", "b"]);
            engine.slow = Some((time.clone(), 8, 2_500_000_000));
            let mut app = make_app(engine);
            app.navigate(Screen::Chat);
            type_line(&mut app, "hi");
            let mut groups = 0;
            app.tick_gated(
                time.get(),
                &mut guard,
                |guard, _| guard.begin_now(64, 0).expect("admitted"),
                &mut |guard, _| {
                    groups += 1;
                    sensor.0.set(match groups {
                        1 => 40_000,
                        2 => 48_000,
                        _ => 44_000,
                    });
                    if guard.check_now() {
                        StepSignal::Go
                    } else {
                        StepSignal::Abort
                    }
                },
            );
            (guard.stop_reason(), groups)
        }

        #[test]
        fn a_brake_inside_a_long_step_is_confirmed_and_recovers_within_it() {
            let (stopped, groups) = run_one_step(false);
            assert_eq!(stopped, None);
            assert_eq!(groups, 8);
            assert_eq!(CONFIRMED.load(Ordering::SeqCst), 1);
            assert_eq!(RECOVERING.load(Ordering::SeqCst), 1);
        }

        #[test]
        fn a_brake_that_never_reads_back_low_stops_inside_the_step() {
            let (stopped, groups) = run_one_step(true);
            assert_eq!(stopped, Some(ThermalReason::BrakeUnconfirmed));
            assert_eq!(CONFIRMED.load(Ordering::SeqCst), 0);
            assert!(groups < 8, "the step is abandoned: {groups}");
        }
    }

    #[test]
    fn thermal_guard_refuses_queued_turn_before_prefill_and_draws_warning() {
        use benchmark::thermal_guard::{ThermalGuard, ThermalPolicy};
        struct HotSensor;
        impl ThermalSensor for HotSensor {
            fn read_millicelsius(&self) -> Option<i32> {
                Some(71_000)
            }
        }
        struct FixedClock;
        impl platform_api::Clock for FixedClock {
            fn now_ns(&self) -> u64 {
                1_000_000_000
            }
        }
        let mut app = make_app(FakeEngine::new(&["unexpected"]));
        let mut fb = MemFb::new(1080, 2400);
        let mut rig = SerialRig::new();
        let now = 1_000_000_000;
        app.navigate(Screen::Chat);
        app.tick(now);
        app.set_thermal_cooldown(100_000_000);
        rig.send(&mut app, "key hello", now);
        rig.send(&mut app, "enter", now);
        assert!(app.thermal_prompt_queued());
        app.render(&mut fb);
        fb.presents.clear();
        let mut guard = ThermalGuard::new(ThermalPolicy::default(), Some(&HotSensor), &FixedClock);
        app.tick_with_chat_guard(now + 100_000_000, |app| {
            let Err(refusal) = guard.begin_now(64, 0) else {
                panic!("over-temperature turn was admitted");
            };
            app.on_action(UiAction::Cancel);
            app.set_thermal_warning(Some(format!("refused: {}", refusal.reason())));
        });
        app.render(&mut fb);
        assert!(!app.is_generating());
        assert_eq!(app.counts.borrow().step, 0);
        assert_eq!(
            app.thermal_notice().as_deref(),
            Some("refused: OverTemperature")
        );
        assert!(fb
            .presents
            .iter()
            .any(|r| overlaps(*r, app.last_layout.unwrap().status)));
        assert!(count_pixel_color(&fb, app.theme().warning) > 0);
    }

    // ----- Phase 17 Agent E: Models screen host tests ---------------------

    use crate::model_host::{
        ModelDetails, ModelEntry, ModelHost, ModelHostError, ModelListing, ModelSlot,
        ModelSourceKind, SelectConfig, SelectedModel,
    };

    fn fake_entries() -> Vec<ModelEntry> {
        use crate::model_host::IntegrityState;
        vec![
            ModelEntry {
                id: 0,
                model_id: String::from("stories15M.gguf"),
                name: String::from("stories15M.gguf"),
                path: None,
                arch: Some(String::from("llama")),
                quant: String::from("Q4_0"),
                size: 1024,
                fs: None,
                shard_count: 1,
                source: ModelSourceKind::Embedded,
                integrity: IntegrityState::Unchecked,
                supported: true,
                note: None,
            },
            ModelEntry {
                id: 1,
                model_id: String::from("models/smollm2.gguf"),
                name: String::from("smollm2.gguf"),
                path: Some(String::from("models/smollm2.gguf")),
                arch: Some(String::from("llama")),
                quant: String::from("Q4_0"),
                size: 4096,
                fs: Some(crate::model_host::FilesystemKind::Fat32),
                shard_count: 1,
                source: ModelSourceKind::Disk,
                integrity: IntegrityState::Unchecked,
                supported: true,
                note: None,
            },
        ]
    }

    struct FakeHostState {
        entries: Vec<ModelEntry>,
        list_error: Option<ModelHostError>,
        inspect_error: Option<ModelHostError>,
        verify_error: Option<ModelHostError>,
        select_error: Option<ModelHostError>,
        /// The one id whose select fails, with a host that goes back.
        refused: Option<usize>,
        verify_mismatch: bool,
        /// Steps a verification takes before it is done.
        verify_steps: u64,
        verify_cancels: usize,
        /// Steps a load takes before `select` may be called.
        load_steps: u64,
        load_cancels: usize,
        disk_available: bool,
        note: Option<String>,
        select_calls: usize,
        last_config: Option<SelectConfig>,
        owner_drops: Rc<core::cell::Cell<usize>>,
        drops_seen_at_select: Vec<usize>,
        profile: Option<ProfileSnapshot>,
    }

    struct DropCounter(Rc<core::cell::Cell<usize>>);

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }

    impl Default for FakeHostState {
        fn default() -> Self {
            Self {
                entries: fake_entries(),
                list_error: None,
                inspect_error: None,
                verify_error: None,
                select_error: None,
                refused: None,
                verify_mismatch: false,
                verify_steps: 0,
                verify_cancels: 0,
                load_steps: 0,
                load_cancels: 0,
                disk_available: true,
                note: None,
                select_calls: 0,
                last_config: None,
                owner_drops: Rc::new(core::cell::Cell::new(0)),
                drops_seen_at_select: Vec::new(),
                profile: None,
            }
        }
    }

    struct FakeModelHost {
        state: Rc<RefCell<FakeHostState>>,
    }

    impl FakeModelHost {
        fn new(state: Rc<RefCell<FakeHostState>>) -> Self {
            Self { state }
        }
    }

    impl ModelHost for FakeModelHost {
        fn restores_previous(&self) -> bool {
            self.state.borrow().refused.is_some()
        }

        fn list(&mut self) -> Result<ModelListing, ModelHostError> {
            let st = self.state.borrow();
            if let Some(err) = &st.list_error {
                return Err(err.clone());
            }
            Ok(ModelListing {
                entries: st.entries.clone(),
                disk_available: st.disk_available,
                filesystem: if st.disk_available {
                    Some(crate::model_host::FilesystemKind::Fat32)
                } else {
                    None
                },
                note: st.note.clone(),
            })
        }

        fn inspect(&mut self, id: usize) -> Result<ModelDetails, ModelHostError> {
            let st = self.state.borrow();
            if let Some(err) = &st.inspect_error {
                return Err(err.clone());
            }
            let entry = st
                .entries
                .iter()
                .find(|e| e.id == id)
                .ok_or_else(|| ModelHostError::new(ModelErrorKind::Other, "no such model"))?;
            Ok(ModelDetails {
                id: entry.id,
                model_id: entry.model_id.clone(),
                name: entry.name.clone(),
                path: entry.path.clone(),
                source: entry.source,
                fs: entry.fs,
                shard_count: entry.shard_count,
                size: entry.size,
                gguf_version: 3,
                arch: entry.arch.clone(),
                quant: entry.quant.clone(),
                file_type: Some(2),
                params: 134_515_008,
                context_len: Some(8192),
                embedding: Some(576),
                layers: Some(30),
                vocab: Some(49_152),
                tokenizer: Some(String::from("gpt2")),
                tensor_count: 272,
                kv_count: 24,
                data_offset: 4096,
                supported: entry.supported,
                unsupported_reason: entry.note.clone(),
                integrity: Some(entry.integrity.clone()),
                estimate: Some(crate::model_host::MemoryEstimateView {
                    weights: 4096,
                    kv_cache: 2048,
                    runtime_buffers: 1024,
                    tokenizer: 512,
                    temporary: 256,
                    platform_reserve: 64 << 20,
                    total: 4096 + 2048 + 1024 + 512 + 256 + (64 << 20),
                    storage: entry.size,
                    context_len: 2048,
                    available: 128 << 20,
                    fits: true,
                }),
                estimate_error: None,
            })
        }

        fn load_step(
            &mut self,
            _id: usize,
            _config: &SelectConfig,
        ) -> Result<LoadStep, ModelHostError> {
            let mut st = self.state.borrow_mut();
            if st.load_steps == 0 {
                return Ok(LoadStep::Ready);
            }
            st.load_steps -= 1;
            Ok(LoadStep::Working {
                done: 10 - st.load_steps,
                total: 10,
            })
        }

        fn load_cancel(&mut self) {
            self.state.borrow_mut().load_cancels += 1;
        }

        fn verify_step(&mut self, id: usize) -> Result<VerifyStep, ModelHostError> {
            let left = self.state.borrow().verify_steps;
            if left == 0 {
                return self.verify(id).map(VerifyStep::Done);
            }
            self.state.borrow_mut().verify_steps -= 1;
            Ok(VerifyStep::Working {
                done: 10 - left,
                total: 10,
            })
        }

        fn verify_cancel(&mut self) {
            self.state.borrow_mut().verify_cancels += 1;
        }

        fn verify(&mut self, id: usize) -> Result<IntegrityState, ModelHostError> {
            let mut st = self.state.borrow_mut();
            if let Some(err) = &st.verify_error {
                return Err(err.clone());
            }
            let state = if st.verify_mismatch {
                IntegrityState::Mismatch {
                    expected: String::from("aaaa"),
                    actual: String::from("bbbb"),
                }
            } else {
                IntegrityState::Verified {
                    sha256: String::from("abc123"),
                }
            };
            if let Some(entry) = st.entries.iter_mut().find(|e| e.id == id) {
                entry.integrity = state.clone();
            }
            Ok(state)
        }

        #[allow(unsafe_code)]
        fn select(
            &mut self,
            id: usize,
            config: &SelectConfig,
        ) -> Result<SelectedModel, ModelHostError> {
            let mut st = self.state.borrow_mut();
            st.select_calls += 1;
            st.last_config = Some(*config);
            let dropped = st.owner_drops.get();
            st.drops_seen_at_select.push(dropped);
            if let Some(err) = &st.select_error {
                return Err(err.clone());
            }
            if st.refused == Some(id) {
                return Err(ModelHostError::new(ModelErrorKind::OutOfBudget, "too big"));
            }
            let entry = st
                .entries
                .iter()
                .find(|e| e.id == id)
                .cloned()
                .ok_or_else(|| ModelHostError::new(ModelErrorKind::Other, "no such model"))?;
            let owner = DropCounter(st.owner_drops.clone());
            // SAFETY: the fake engine borrows nothing from the owner; the
            // owner exists only to observe when the slot is dropped.
            let slot = unsafe {
                ModelSlot::with_owner(
                    Box::new(FakeEngine::new(&["disk ", "reply"])),
                    None,
                    Box::new(owner),
                )
            };
            Ok(SelectedModel::new(
                entry.model_id,
                entry.name,
                entry.quant,
                String::from("abc123"),
                entry.source,
                entry.integrity.into(),
                slot,
            ))
        }

        fn profile_snapshot(&mut self) -> ProfileSnapshot {
            self.state.borrow().profile.unwrap_or_default()
        }
    }

    #[test]
    fn a_model_comes_in_a_step_a_tick_and_can_be_cancelled() {
        let state = Rc::new(RefCell::new(FakeHostState::default()));
        let mut app = make_app(FakeEngine::new(&["old"]));
        app.cfg.model_host = Some(Box::new(FakeModelHost::new(state.clone())));
        app.refresh_models();
        let first = app.models_listing().unwrap().entries[0].model_id.clone();
        let second = app.models_listing().unwrap().entries[1].model_id.clone();
        app.model_selected = 0;
        app.confirm_model_select();
        assert_eq!(app.selected_model_id(), first);
        let selects = state.borrow().select_calls;

        state.borrow_mut().load_steps = 3;
        app.model_selected = 1;
        app.confirm_model_select();
        assert!(app.is_loading() && app.is_working() && !app.is_model_ready());
        assert!(app.model_notice.as_deref().unwrap().contains("loading"));
        // Nothing is sent, verified or listed meanwhile.
        app.chat.prompt = "hi".chars().collect();
        app.submit_prompt();
        assert!(!app.is_generating());
        app.verify_selected_model();
        app.refresh_models();
        app.tick(1);
        app.tick(2);
        assert_eq!(state.borrow().select_calls, selects);
        app.tick(3);
        assert!(!app.is_loading() && app.is_model_ready());
        assert_eq!(app.selected_model_id(), second);

        // Cancelled: the model before comes back, itself in steps.
        state.borrow_mut().load_steps = 3;
        app.model_selected = 0;
        app.confirm_model_select();
        state.borrow_mut().load_steps = 2;
        app.on_action(UiAction::Cancel);
        assert_eq!(state.borrow().load_cancels, 1);
        assert!(app.is_loading());
        app.tick(4);
        app.tick(5);
        assert!(!app.is_loading() && app.is_model_ready());
        assert_eq!(app.selected_model_id(), second);
        assert!(app.model_error().unwrap().contains("cancelled"));

        // Cancelled twice, or a restart: nothing is loaded in its place.
        state.borrow_mut().load_steps = 3;
        app.model_selected = 0;
        app.confirm_model_select();
        app.prepare_end();
        assert!(!app.is_loading() && !app.is_model_ready());
    }

    #[test]
    fn a_long_verification_goes_a_step_a_tick_and_can_be_cancelled() {
        let state = Rc::new(RefCell::new(FakeHostState::default()));
        let mut app = make_app(FakeEngine::new(&["old"]));
        app.cfg.model_host = Some(Box::new(FakeModelHost::new(state.clone())));
        app.refresh_models();
        app.model_selected = 0;

        state.borrow_mut().verify_steps = 3;
        app.verify_selected_model();
        assert!(app.model_notice.as_deref().unwrap().ends_with("70%"));
        app.tick(1);
        assert!(app.model_notice.as_deref().unwrap().ends_with("80%"));
        app.tick(2);
        app.tick(3);
        assert!(app.verifying.is_none());
        assert!(app.model_debug_status().contains("integrity=verified"));

        // The button a second time: given up, and no further step.
        state.borrow_mut().verify_steps = 3;
        app.verify_selected_model();
        app.verify_selected_model();
        assert!(app.verifying.is_none());
        assert_eq!(state.borrow().verify_cancels, 1);
        app.tick(4);
        assert_eq!(state.borrow().verify_steps, 2);
        assert!(app.model_notice.as_deref().unwrap().ends_with("cancelled"));

        // A selection ends one under way too.
        app.verify_selected_model();
        app.confirm_model_select();
        assert!(app.verifying.is_none());
        assert_eq!(state.borrow().verify_cancels, 2);
    }

    #[test]
    fn a_model_that_will_not_load_gives_the_one_before_back() {
        let state = Rc::new(RefCell::new(FakeHostState::default()));
        let mut app = make_app(FakeEngine::new(&["old"]));
        app.cfg.model_host = Some(Box::new(FakeModelHost::new(state.clone())));
        app.refresh_models();
        let other = app.models_listing().unwrap().entries[0].model_id.clone();
        app.model_selected = 0;
        app.confirm_model_select();
        assert_eq!(app.selected_model_id(), other);

        state.borrow_mut().refused = Some(1);
        app.model_selected = 1;
        app.confirm_model_select();
        assert!(app.is_model_ready());
        assert_eq!(app.selected_model_id(), other);
        let said = app.model_error().unwrap();
        assert!(said.contains("too big"), "{said}");
        assert!(said.ends_with("is loaded again."), "{said}");
        assert_eq!(app.model_selected, 0);
    }

    #[test]
    fn the_web_page_may_load_a_model_that_came_after_the_list() {
        let state = Rc::new(RefCell::new(FakeHostState::default()));
        let mut app = make_app(FakeEngine::new(&["old"]));
        app.cfg.model_host = Some(Box::new(FakeModelHost::new(state.clone())));
        app.refresh_models();
        let mut late = fake_entries()[0].clone();
        late.id = 77;
        late.model_id = String::from("files:late.gguf");
        state.borrow_mut().entries.push(late);
        assert_eq!(app.web_may_load("files:late.gguf"), Ok(()));
        app.web_model("files:late.gguf");
        assert_eq!(app.selected_model_id(), "files:late.gguf");
        assert!(app.web_may_load("files:none.gguf").is_err());
    }

    #[test]
    fn models_screen_lists_inspects_verifies_and_confirms_select() {
        let state = Rc::new(RefCell::new(FakeHostState::default()));
        let mut app = make_app(FakeEngine::new(&["old"]));
        app.cfg.model_host = Some(Box::new(FakeModelHost::new(state.clone())));
        let mut fb = MemFb::new(1024, 768);
        let mut rig = SerialRig::new();
        let mut now = 1_000_000_000u64;
        app.tick(now);
        app.navigate(Screen::System);
        app.render(&mut fb);

        rig.tap(&mut app, HitAction::SystemTab(SystemView::Models), now);
        app.tick(now);
        app.render(&mut fb);
        assert_eq!(app.system_view, SystemView::Models);
        let listing = app.models_listing().expect("models listing loaded");
        assert_eq!(listing.entries.len(), 2);
        assert!(listing.disk_available);
        assert_eq!(app.selected_model_id(), "model-a.gguf");
        // The default selection is the current-model match when there is one;
        // here there is none, so row 0. Select row 1 (disk model).
        assert!(app
            .hits
            .iter()
            .any(|h| matches!(h.action, HitAction::ModelRow(0))));
        assert!(app
            .hits
            .iter()
            .any(|h| matches!(h.action, HitAction::ModelRow(1))));
        assert!(app
            .model_debug_status()
            .contains("list entries=2 disk=present fs=fat32"));

        rig.tap(&mut app, HitAction::ModelRow(1), now);
        app.render(&mut fb);
        rig.tap(&mut app, HitAction::ModelInspect, now);
        app.render(&mut fb);
        let detail = app.model_detail().expect("inspect opened detail");
        assert_eq!(detail.name, "smollm2.gguf");
        assert_eq!(detail.arch.as_deref(), Some("llama"));
        assert_eq!(detail.quant, "Q4_0");
        assert_eq!(detail.context_len, Some(8192));
        assert_eq!(detail.shard_count, 1);
        assert!(detail.estimate.is_some());
        assert!(app.model_debug_status().contains("inspect id=1"));
        assert!(app.model_debug_status().contains("fs=fat32"));
        // Render detail text and confirm the screen still exposes hits.
        assert!(app.hits.iter().any(|h| h.action == HitAction::ModelBack));

        rig.tap(&mut app, HitAction::ModelVerify, now);
        app.render(&mut fb);
        let entry = &app.models_listing().unwrap().entries[1];
        assert_eq!(entry.integrity.label(), "verified");
        assert_eq!(app.model_error(), None);
        assert!(app.model_debug_status().contains("verify id=1"));
        assert!(app.model_debug_status().contains("integrity=verified"));

        // Back to the list; Select needs two taps within the confirm window.
        rig.tap(&mut app, HitAction::ModelBack, now);
        app.render(&mut fb);
        assert!(app.model_detail().is_none());
        rig.tap(&mut app, HitAction::ModelSelect, now);
        assert!(app.confirm.is_armed());
        assert_eq!(state.borrow().select_calls, 0);
        assert_eq!(app.selected_model_id(), "model-a.gguf");
        now += 200_000_000;
        rig.tap(&mut app, HitAction::ModelSelect, now);
        app.render(&mut fb);
        assert!(!app.confirm.is_armed());
        assert_eq!(state.borrow().select_calls, 1);
        let cfg = state.borrow().last_config.expect("select config passed");
        assert_eq!(cfg.context_len, app.settings().context_len);
        assert_eq!(app.selected_model_id(), "models/smollm2.gguf");
        assert_eq!(app.model_name(), "smollm2.gguf");
        assert_eq!(app.cfg.model_quant.as_deref(), Some("Q4_0"));
        assert_eq!(app.model_error(), None);
        assert!(app
            .model_debug_status()
            .contains("selected id=models/smollm2.gguf"));
        // New engine is active: a new chat turn works and uses its tokens.
        app.navigate(Screen::Chat);
        app.render(&mut fb);
        now += 100_000_000;
        type_line(&mut app, "hi");
        app.tick(now);
        app.render(&mut fb);
        assert!(!app.chat.lines.is_empty());
    }

    #[test]
    fn models_screen_shows_clear_error_states_and_keeps_old_model_on_failure() {
        fn enter_models(app: &mut App, fb: &mut MemFb, rig: &mut SerialRig, now: u64) {
            app.tick(now);
            app.navigate(Screen::System);
            app.render(fb);
            rig.tap(app, HitAction::SystemTab(SystemView::Models), now);
            app.tick(now);
            app.render(fb);
        }

        // No disk: explicit no storage error.
        let state = Rc::new(RefCell::new(FakeHostState::default()));
        state.borrow_mut().list_error = Some(ModelHostError::new(
            ModelErrorKind::NoDisk,
            "no virtio-blk disk attached",
        ));
        let mut app = make_app(FakeEngine::new(&["old"]));
        app.cfg.model_host = Some(Box::new(FakeModelHost::new(state)));
        let mut fb = MemFb::new(1024, 768);
        let mut rig = SerialRig::new();
        let mut now = 1_000_000_000u64;
        enter_models(&mut app, &mut fb, &mut rig, now);
        assert!(app
            .model_error()
            .is_some_and(|e| e.starts_with("no storage:")));
        assert!(app.model_debug_status().contains("error=no_storage"));
        assert!(app.models_listing().is_none());

        // No disk but embedded fallback: honest note, list still visible.
        let state = Rc::new(RefCell::new(FakeHostState {
            disk_available: false,
            note: Some(String::from("no storage: embedded fallback only")),
            entries: fake_entries().into_iter().take(1).collect(),
            ..FakeHostState::default()
        }));
        let mut app = make_app(FakeEngine::new(&["old"]));
        app.cfg.model_host = Some(Box::new(FakeModelHost::new(state)));
        enter_models(&mut app, &mut fb, &mut rig, now);
        assert_eq!(app.models_listing().unwrap().entries.len(), 1);
        assert!(app.model_debug_status().contains("disk=no_storage"));
        assert_eq!(app.model_error(), None);
        assert!(app
            .model_debug_status()
            .contains("note=no_storage:_embedded_fallback_only"));

        // Corrupt inspect.
        let state = Rc::new(RefCell::new(FakeHostState::default()));
        state.borrow_mut().inspect_error = Some(ModelHostError::new(
            ModelErrorKind::Corrupt,
            "bad GGUF magic",
        ));
        let mut app = make_app(FakeEngine::new(&["old"]));
        app.cfg.model_host = Some(Box::new(FakeModelHost::new(state)));
        enter_models(&mut app, &mut fb, &mut rig, now);
        rig.tap(&mut app, HitAction::ModelInspect, now);
        app.render(&mut fb);
        assert!(app
            .model_error()
            .is_some_and(|e| e.starts_with("corrupt model:")));
        assert!(app.model_debug_status().contains("error=corrupt"));

        // Checksum mismatch on select keeps old model; out-of-budget too.
        for (err, want_msg, want_kind) in [
            (
                ModelHostError::new(
                    ModelErrorKind::ChecksumMismatch,
                    "sha256 mismatch: expected aa, got bb",
                ),
                "checksum mismatch:",
                "error=checksum_mismatch",
            ),
            (
                ModelHostError::new(
                    ModelErrorKind::OutOfBudget,
                    "model needs 900 bytes but only 100 available",
                ),
                "over memory budget:",
                "error=out_of_budget",
            ),
            (
                ModelHostError::new(
                    ModelErrorKind::UnknownFilesystem,
                    "unknown filesystem (neither FAT32 nor exFAT)",
                ),
                "unknown filesystem:",
                "error=unknown_filesystem",
            ),
            (
                ModelHostError::new(ModelErrorKind::Device, "block device timed out"),
                "device error:",
                "error=device",
            ),
        ] {
            let state = Rc::new(RefCell::new(FakeHostState::default()));
            state.borrow_mut().select_error = Some(err);
            let mut app = make_app(FakeEngine::new(&["old"]));
            app.cfg.model_host = Some(Box::new(FakeModelHost::new(state)));
            enter_models(&mut app, &mut fb, &mut rig, now);
            rig.tap(&mut app, HitAction::ModelRow(1), now);
            app.render(&mut fb);
            rig.tap(&mut app, HitAction::ModelSelect, now);
            now += 100_000_000;
            rig.tap(&mut app, HitAction::ModelSelect, now);
            app.render(&mut fb);
            assert!(
                app.model_error().is_some_and(|e| e.contains(want_msg)),
                "error {:?} should contain {want_msg}",
                app.model_error()
            );
            assert!(app.model_debug_status().contains(want_kind));
            assert_eq!(app.selected_model_id(), "model-a.gguf");
            assert_eq!(app.model_name(), "model-a.gguf");
            // The previous model was released before the failed load; no
            // generation is active and the error is shown clearly.
            assert!(!app.is_generating());
            now += 100_000_000;
        }

        // Verify reports a sidecar mismatch as a clear error.
        let state = Rc::new(RefCell::new(FakeHostState::default()));
        state.borrow_mut().verify_mismatch = true;
        let mut app = make_app(FakeEngine::new(&["old"]));
        app.cfg.model_host = Some(Box::new(FakeModelHost::new(state)));
        enter_models(&mut app, &mut fb, &mut rig, now);
        rig.tap(&mut app, HitAction::ModelVerify, now);
        app.render(&mut fb);
        assert!(app
            .model_error()
            .is_some_and(|e| e.starts_with("checksum mismatch:")));
    }

    // ----- Phase 17 Agent E: Storage screen host tests --------------------

    use crate::storage::StoreHost;
    use persist::testing::MemStore;
    use storage_api::FileStore;

    struct MemHost {
        store: Rc<RefCell<MemStore>>,
    }

    impl StoreHost for MemHost {
        fn with_store(&mut self, f: &mut dyn FnMut(&mut dyn FileStore)) -> bool {
            let mut store = self.store.borrow_mut();
            f(&mut *store);
            true
        }
    }

    struct NoStoreHost;
    impl StoreHost for NoStoreHost {
        fn with_store(&mut self, _f: &mut dyn FnMut(&mut dyn FileStore)) -> bool {
            false
        }
    }

    fn seeded_store() -> Rc<RefCell<MemStore>> {
        let mut store = MemStore::default();
        for dir in [
            "bmllm",
            "bmllm/conv",
            "bmllm/bench",
            "bmllm/logs",
            "bmllm/quarantine",
        ] {
            store.create_dir_all(dir).unwrap();
        }
        store
            .write_atomic("bmllm/settings.bin", &[1u8; 120])
            .unwrap();
        store.write_atomic("bmllm/prefs.bin", &[2u8; 60]).unwrap();
        store.write_atomic("bmllm/model.bin", &[3u8; 30]).unwrap();
        store
            .write_atomic("bmllm/conv/c00000001.bin", &[4u8; 500])
            .unwrap();
        store
            .write_atomic("bmllm/bench/b00000001.bin", &[5u8; 200])
            .unwrap();
        store
            .write_atomic("bmllm/bench/b00000002.bin", &[6u8; 300])
            .unwrap();
        store
            .write_atomic("bmllm/logs/l00000001.bin", &[7u8; 100])
            .unwrap();
        store
            .write_atomic("bmllm/quarantine/old", &[8u8; 40])
            .unwrap();
        Rc::new(RefCell::new(store))
    }

    #[test]
    fn storage_screen_reports_usage_and_confirmed_clears_keep_conversations() {
        let store = seeded_store();
        let mut app = make_app(FakeEngine::new(&["ok"]));
        app.cfg.store_host = Some(Box::new(MemHost {
            store: store.clone(),
        }));
        let mut fb = MemFb::new(1024, 768);
        let mut rig = SerialRig::new();
        let mut now = 2_000_000_000u64;
        app.tick(now);
        app.navigate(Screen::System);
        app.render(&mut fb);
        rig.tap(&mut app, HitAction::SystemTab(SystemView::Storage), now);
        app.tick(now);
        app.render(&mut fb);
        assert_eq!(app.system_view, SystemView::Storage);
        let snap = app.storage_snapshot().expect("storage snapshot");
        assert!(snap.present);
        assert!(!snap.read_only);
        assert_eq!(snap.settings_bytes, 120);
        assert_eq!(snap.prefs_bytes, 60);
        assert_eq!(snap.model_bytes, 30);
        assert_eq!(snap.conversations.files, 1);
        assert_eq!(snap.conversations.bytes, 500);
        assert_eq!(snap.benchmarks.files, 2);
        assert_eq!(snap.benchmarks.bytes, 500);
        assert_eq!(snap.logs.files, 1);
        assert_eq!(snap.logs.bytes, 100);
        assert_eq!(snap.quarantine.files, 1);
        assert_eq!(snap.quarantine.bytes, 40);
        assert_eq!(snap.quotas, persist::Quotas::default());
        assert_eq!(app.storage_error(), None);
        assert!(app
            .storage_debug_status()
            .contains("refresh disk=present read_only=false conv=1 bench=2 logs=1"));
        assert!(app
            .hits
            .iter()
            .any(|h| h.action == HitAction::StorageClearHistory));
        assert!(app
            .hits
            .iter()
            .any(|h| h.action == HitAction::StorageClearLogs));
        assert!(app
            .hits
            .iter()
            .any(|h| h.action == HitAction::StorageRefresh));

        // Clear history needs confirmation; one tap leaves the store intact.
        rig.tap(&mut app, HitAction::StorageClearHistory, now);
        assert!(app.confirm.is_armed());
        assert_eq!(
            store.borrow_mut().size("bmllm/bench/b00000001.bin"),
            Ok(200)
        );
        now += 150_000_000;
        rig.tap(&mut app, HitAction::StorageClearHistory, now);
        app.render(&mut fb);
        assert!(!app.confirm.is_armed());
        let snap = app.storage_snapshot().unwrap();
        assert_eq!(snap.benchmarks.files, 0);
        assert_eq!(snap.benchmarks.bytes, 0);
        // Logs and conversations are untouched by clearing history.
        assert_eq!(snap.logs.files, 1);
        assert_eq!(snap.conversations.files, 1);
        assert!(store.borrow_mut().list("bmllm/bench").unwrap().is_empty());
        assert!(app
            .storage_notice()
            .is_some_and(|n| n.contains("cleared history") && n.contains("2 files")));
        assert!(app
            .storage_debug_status()
            .contains("clear_history removed=2"));

        // Clear logs also requires confirmation and leaves conversations.
        now += 150_000_000;
        rig.tap(&mut app, HitAction::StorageClearLogs, now);
        assert!(app.confirm.is_armed());
        assert_eq!(store.borrow_mut().size("bmllm/logs/l00000001.bin"), Ok(100));
        now += 150_000_000;
        rig.tap(&mut app, HitAction::StorageClearLogs, now);
        app.render(&mut fb);
        let snap = app.storage_snapshot().unwrap();
        assert_eq!(snap.logs.files, 0);
        assert_eq!(snap.conversations.files, 1);
        assert_eq!(snap.conversations.bytes, 500);
        assert_eq!(snap.benchmarks.files, 0);
        assert!(store.borrow_mut().size("bmllm/conv/c00000001.bin").is_ok());
        assert!(app
            .storage_notice()
            .is_some_and(|n| n.contains("cleared logs") && n.contains("1 files")));
        assert!(app.storage_debug_status().contains("clear_logs removed=1"));

        // Read-only + capacity facts are surfaced honestly.
        let ro = Rc::new(RefCell::new({
            let mut s = MemStore::default();
            s.set_capacity(Some(1000));
            s.create_dir_all("bmllm").unwrap();
            s.write_atomic("bmllm/settings.bin", &[9u8; 10]).unwrap();
            s.set_read_only(true);
            s
        }));
        let mut app2 = make_app(FakeEngine::new(&[]));
        app2.cfg.store_host = Some(Box::new(MemHost { store: ro }));
        app2.tick(now);
        app2.navigate(Screen::System);
        app2.render(&mut fb);
        rig.tap(&mut app2, HitAction::SystemTab(SystemView::Storage), now);
        app2.tick(now);
        app2.render(&mut fb);
        let snap = app2.storage_snapshot().unwrap();
        assert!(snap.read_only);
        assert_eq!(snap.total_bytes, Some(1000));
        assert_eq!(snap.free_bytes, Some(990));
        assert!(app2.storage_debug_status().contains("read_only=true"));
    }

    #[test]
    fn storage_screen_reports_no_storage_on_platforms_without_a_disk() {
        let mut app = make_app(FakeEngine::new(&[]));
        app.cfg.store_host = Some(Box::new(NoStoreHost));
        let mut fb = MemFb::new(1080, 2400);
        let mut rig = SerialRig::new();
        let now = 3_000_000_000u64;
        app.tick(now);
        app.navigate(Screen::System);
        app.render(&mut fb);
        rig.tap(&mut app, HitAction::SystemTab(SystemView::Storage), now);
        app.tick(now);
        app.render(&mut fb);
        assert_eq!(app.system_view, SystemView::Storage);
        assert!(app.storage_snapshot().is_none());
        assert_eq!(app.storage_error(), None);
        assert!(app.storage_debug_status().contains("disk=no_storage"));
        // The screen renders and still exposes the action hits.
        assert!(app
            .hits
            .iter()
            .any(|h| h.action == HitAction::StorageRefresh));
        assert!(app
            .hits
            .iter()
            .any(|h| h.action == HitAction::StorageClearHistory));
        // Clear actions report no storage rather than pretending to succeed.
        rig.tap(&mut app, HitAction::StorageClearHistory, now);
        rig.tap(&mut app, HitAction::StorageClearHistory, now + 100_000_000);
        app.render(&mut fb);
        assert!(app
            .storage_error()
            .is_some_and(|e| e.starts_with("no storage:")));
        assert!(app
            .storage_debug_status()
            .contains("clear_history error=no_storage"));
        assert!(app.storage_notice().is_none());

        // No host attached at all also reports no storage (not a panic).
        let mut app2 = make_app(FakeEngine::new(&[]));
        app2.tick(now);
        app2.navigate(Screen::System);
        app2.render(&mut fb);
        rig.tap(&mut app2, HitAction::SystemTab(SystemView::Storage), now);
        app2.tick(now);
        app2.render(&mut fb);
        assert!(app2.storage_snapshot().is_none());
        assert!(app2.storage_debug_status().contains("disk=no_storage"));
    }

    // ----- Phase 17 Agent E: persistence / simulated reboot host tests ----

    #[test]
    fn persistence_restores_settings_theme_model_and_conversation_after_reboot() {
        let store = Rc::new(RefCell::new(MemStore::default()));
        let model_state = Rc::new(RefCell::new(FakeHostState::default()));
        let mut app = make_app(FakeEngine::new(&["saved ", "reply"]));
        app.cfg.store_host = Some(Box::new(MemHost {
            store: store.clone(),
        }));
        app.cfg.model_host = Some(Box::new(FakeModelHost::new(model_state)));
        let mut fb = MemFb::new(1024, 768);
        let mut rig = SerialRig::new();
        let mut now = 4_000_000_000u64;
        app.tick(now);

        // Change settings and theme through the same adjustment paths users use.
        assert!(app.adjust_setting(Setting::Temperature, 1));
        app.set_theme(ThemeId::Cyberpunk);
        assert!(app.adjust_setting(Setting::Font, 1)); // Auto -> Small
        assert!((app.settings().temperature - 0.05).abs() < 1e-6);
        assert_eq!(app.settings().theme, ThemeId::Cyberpunk);
        assert_eq!(app.settings().font, FontChoice::Small);
        assert_eq!(app.persist_error(), None);
        assert!(store.borrow_mut().size("bmllm/settings.bin").is_ok());
        assert!(store.borrow_mut().size("bmllm/prefs.bin").is_ok());

        // Select the disk model through the Models screen (two-tap confirm).
        app.navigate(Screen::System);
        app.render(&mut fb);
        rig.tap(&mut app, HitAction::SystemTab(SystemView::Models), now);
        app.tick(now);
        app.render(&mut fb);
        rig.tap(&mut app, HitAction::ModelRow(1), now);
        app.render(&mut fb);
        rig.tap(&mut app, HitAction::ModelSelect, now);
        now += 100_000_000;
        app.tick(now);
        rig.tap(&mut app, HitAction::ModelSelect, now);
        app.render(&mut fb);
        assert_eq!(app.selected_model_id(), "models/smollm2.gguf");
        assert_eq!(app.persist_error(), None);
        assert!(store.borrow_mut().size("bmllm/model.bin").is_ok());

        // Chat one turn and let it complete; the conversation is saved.
        app.navigate(Screen::Chat);
        app.render(&mut fb);
        now += 100_000_000;
        app.tick(now);
        type_line(&mut app, "hello persistence");
        let mut guard = 0;
        while app.is_generating() && guard < 10 {
            now += 100_000_000;
            app.tick(now);
            app.render(&mut fb);
            guard += 1;
        }
        assert!(!app.is_generating());
        assert_eq!(app.current_conversation_id(), Some(1));
        assert_eq!(app.current_conversation_turns(), 2);
        assert_eq!(app.persist_error(), None);
        assert!(store.borrow_mut().size("bmllm/conv/c00000001.bin").is_ok());
        drop(app);

        // Simulated reboot: a fresh App over the same in-memory FileStore.
        let reboot_store = store.clone();
        let mut reboot = make_app_with(FakeEngine::new(&["fresh"]), move |cfg| {
            cfg.model_name = String::from("smollm2.gguf");
            cfg.model_id = String::from("models/smollm2.gguf");
            cfg.store_host = Some(Box::new(MemHost {
                store: reboot_store,
            }));
            cfg.model_host = Some(Box::new(FakeModelHost::new(Rc::new(RefCell::new(
                FakeHostState::default(),
            )))));
        });
        reboot.tick(now);
        assert!(reboot.restored_from_storage());
        assert!((reboot.settings().temperature - 0.05).abs() < 1e-6);
        assert_eq!(reboot.settings().theme, ThemeId::Cyberpunk);
        assert_eq!(reboot.settings().font, FontChoice::Small);
        assert_eq!(reboot.selected_model_id(), "models/smollm2.gguf");
        let restored_model = reboot
            .restored_model_selection()
            .expect("model selection restored");
        assert_eq!(restored_model.model_id, "models/smollm2.gguf");
        assert_eq!(restored_model.quant, "Q4_0");
        assert_eq!(restored_model.source, persist::ModelSource::Filesystem);
        assert_eq!(restored_model.sha256_hex, "abc123");
        assert_eq!(reboot.current_conversation_id(), Some(1));
        assert_eq!(reboot.current_conversation_turns(), 2);
        assert_eq!(reboot.restored_conversation_count(), 1);
        let lines: Vec<(ChatRole, String)> = reboot
            .chat
            .lines
            .iter()
            .map(|line| (line.role, line.text.clone()))
            .collect();
        assert_eq!(
            lines,
            vec![
                (ChatRole::User, String::from("> hello persistence")),
                (ChatRole::Assistant, String::from("disk reply")),
            ]
        );
        let status = reboot.debug_restore_status();
        assert!(status.contains("storage=present"), "{status}");
        assert!(status.contains("model=models/smollm2.gguf"), "{status}");
        assert!(status.contains("model_restored=true"), "{status}");
        assert!(status.contains("conversation_id=1"), "{status}");
        assert!(status.contains("turns=2"), "{status}");
        assert!(status.contains("theme=Cyberpunk"), "{status}");
        // The restored conversation is rendered into the chat grid.
        let mut fb2 = MemFb::new(1024, 768);
        reboot.render(&mut fb2);
        assert!(reboot.chat.grid.row_text(0).contains("hello persistence"));
        assert_eq!(reboot.chat.grid.row_text(1), "", "between messages");
        assert!(reboot.chat.grid.row_text(2).contains("disk reply"));
        assert_eq!(reboot.persist_error(), None);

        // The same model after a boot with another `bmllm.kv=`: the facts
        // shown are the loaded model's, not the saved ones. Without loaded
        // facts the saved ones are shown.
        for (loaded, shown) in [(Some("Q4_0 KV F16"), "Q4_0 KV F16"), (None, "Q4_0")] {
            let again_store = store.clone();
            let mut again = make_app_with(FakeEngine::new(&[]), move |cfg| {
                cfg.model_name = String::from("smollm2.gguf");
                cfg.model_id = String::from("models/smollm2.gguf");
                cfg.model_quant = loaded.map(String::from);
                cfg.store_host = Some(Box::new(MemHost { store: again_store }));
            });
            again.tick(now);
            assert_eq!(again.model_quant_display(), shown);
        }

        // An explicit boot model (e.g. bmllm.model=) overrides the persisted
        // selection; the persisted record is still reported as not active.
        let override_store = store.clone();
        let mut override_app = make_app_with(FakeEngine::new(&[]), move |cfg| {
            cfg.model_name = String::from("stories15M.gguf");
            cfg.model_id = String::from("stories15M.gguf");
            cfg.store_host = Some(Box::new(MemHost {
                store: override_store,
            }));
        });
        override_app.tick(now);
        assert_eq!(override_app.selected_model_id(), "stories15M.gguf");
        let status = override_app.debug_restore_status();
        assert!(status.contains("model_restored=false"), "{status}");
        assert!(override_app.restored_model_selection().is_some());
        assert!(override_app
            .log
            .iter()
            .any(|line| line.contains("not active") && line.contains("models/smollm2.gguf")));
    }

    struct OrderEngine(Rc<RefCell<Vec<&'static str>>>);
    impl crate::engine::Engine for OrderEngine {
        fn start(&mut self, _prompt: &str, _now_ns: u64) -> Result<(), crate::engine::EngineError> {
            Err(crate::engine::EngineError::LoadFailed("none"))
        }
        fn step(&mut self, _now_ns: u64) -> crate::engine::EngineStep {
            crate::engine::EngineStep::Idle
        }
        fn cancel(&mut self) {}
        fn reset(&mut self) {}
        fn stats(&self) -> crate::engine::EngineStats {
            crate::engine::EngineStats::default()
        }
    }
    impl Drop for OrderEngine {
        fn drop(&mut self) {
            self.0.borrow_mut().push("engine");
        }
    }
    struct OrderBench(Rc<RefCell<Vec<&'static str>>>);
    impl crate::engine::BenchRunner for OrderBench {
        fn start(&mut self, _request: &crate::engine::BenchRequest) -> Result<(), String> {
            Err(String::from("none"))
        }
        fn step(&mut self, _now_ns: u64) -> crate::engine::BenchStatus {
            crate::engine::BenchStatus::Idle
        }
        fn cancel(&mut self) {}
    }
    impl Drop for OrderBench {
        fn drop(&mut self) {
            self.0.borrow_mut().push("bench");
        }
    }
    struct OrderOwner(Rc<RefCell<Vec<&'static str>>>);
    impl Drop for OrderOwner {
        fn drop(&mut self) {
            self.0.borrow_mut().push("owner");
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn app_config_drops_engine_then_bench_then_model_owner() {
        let order = Rc::new(RefCell::new(Vec::new()));
        let mut cfg = AppConfig::new(
            platform(),
            Box::new(crate::engine::NullEngine),
            Box::new(crate::engine::NullBenchRunner),
        );
        // SAFETY: the fake engine and bench hold no references into the
        // owner; the owner only records drop order.
        let slot = unsafe {
            ModelSlot::with_owner(
                Box::new(OrderEngine(order.clone())),
                Some(Box::new(OrderBench(order.clone()))),
                Box::new(OrderOwner(order.clone())),
            )
        };
        cfg.state = ModelState::Ready(slot);
        drop(cfg);
        assert_eq!(&*order.borrow(), &["engine", "bench", "owner"]);
    }

    #[test]
    fn profiler_metrics_view_formats_measured_snapshot() {
        let mut app = make_app(FakeEngine::new(&[]));
        app.tick(1_000_000_000);
        app.profile = crate::model_host::tests_support::sample_profile();
        let lines = crate::screens::system::profile_lines(&app).join("\n");
        assert!(lines.contains("METRICS (PROFILER on)"), "{lines}");
        assert!(lines.contains("TTFT: 12ms"), "{lines}");
        assert!(lines.contains("prefill: 100.00t/s"), "{lines}");
        assert!(lines.contains("decode: 20.00t/s"), "{lines}");
        assert!(lines.contains("model load: 2.00ms"), "{lines}");
        assert!(lines.contains("storage throughput: 1.00MiB/s"), "{lines}");
        assert!(lines.contains("peak heap: 8.0MiB"), "{lines}");
        assert!(lines.contains("alloc failures: 2"), "{lines}");
        assert!(lines.contains("usage: 5/64 tokens (7.8%)"), "{lines}");
    }

    #[test]
    fn app_new_with_failed_state_does_not_call_engine() {
        let mut app = make_app_with(FakeEngine::new(&[]), |cfg| {
            cfg.fail_model_load("boot load failed");
        });
        app.tick(1_000_000_000);
        assert!(!app.is_model_ready());
        assert!(
            matches!(app.model_state(), ModelState::Failed { reason } if reason == "boot load failed")
        );
        assert_eq!(
            app.model_display_name(),
            "no model (failed: boot load failed)"
        );
        let counts = app.counts.borrow();
        assert_eq!(counts.start, 0);
        assert_eq!(counts.step, 0);
        assert_eq!(counts.apply, 0);
        assert_eq!(counts.reset, 0);
        assert_eq!(counts.cancel, 0);
        assert_eq!(counts.set_sampler, 0);
    }

    #[test]
    fn failed_model_state_refuses_chat_and_bench_and_recovers_with_embedded() {
        let state = Rc::new(RefCell::new(FakeHostState::default()));
        let mut app = make_app(FakeEngine::new(&["old"]));
        app.cfg.model_host = Some(Box::new(FakeModelHost::new(state.clone())));
        let mut fb = MemFb::new(1024, 768);
        let mut rig = SerialRig::new();
        let mut now = 5_000_000_000u64;
        app.tick(now);
        app.navigate(Screen::System);
        app.render(&mut fb);
        rig.tap(&mut app, HitAction::SystemTab(SystemView::Models), now);
        app.tick(now);
        app.render(&mut fb);

        state.borrow_mut().select_error =
            Some(ModelHostError::new(ModelErrorKind::Corrupt, "bad checksum"));
        rig.tap(&mut app, HitAction::ModelRow(1), now);
        app.render(&mut fb);
        rig.tap(&mut app, HitAction::ModelSelect, now);
        now += 100_000_000;
        rig.tap(&mut app, HitAction::ModelSelect, now);
        app.render(&mut fb);

        let display = app.model_display_name();
        assert!(
            matches!(app.model_state(), ModelState::Failed { reason } if reason.contains("corrupt"))
        );
        assert!(!app.is_model_ready());
        assert!(display.starts_with("no model (failed:"), "{display}");
        assert!(display.contains("corrupt"), "{display}");
        assert!(app.model_failed_reason().is_some());

        // Chat is refused with a clear message while Failed.
        app.navigate(Screen::Chat);
        app.render(&mut fb);
        now += 100_000_000;
        app.tick(now);
        type_line(&mut app, "hello");
        let last = app.chat.lines.last().expect("refusal line");
        assert!(last.text.contains("cannot send:"), "{}", last.text);
        assert!(last.text.contains("no model (failed:"), "{}", last.text);

        // Benchmark actions are disabled while Failed.
        app.navigate(Screen::Benchmark);
        app.render(&mut fb);
        app.on_action(UiAction::Submit);
        assert!(!matches!(app.bench_status, BenchStatus::Running { .. }));
        assert!(matches!(app.bench_status, BenchStatus::Failed(_)));
        {
            let c = app.counts.borrow();
            assert_eq!(c.start, 0);
            assert_eq!(c.step, 0);
            assert_eq!(c.apply, 0);
            assert_eq!(c.reset, 0);
            assert_eq!(c.cancel, 0);
            assert_eq!(c.set_sampler, 0);
        }

        // Recovery action loads the embedded catalogue entry.
        state.borrow_mut().select_error = None;
        app.navigate(Screen::System);
        app.render(&mut fb);
        assert!(app.can_load_embedded_model());
        assert!(app
            .hits
            .iter()
            .any(|h| h.action == HitAction::ModelLoadEmbedded));
        assert!(tap_hit(&mut app, HitAction::ModelLoadEmbedded));
        app.render(&mut fb);
        assert_eq!(app.model_error(), None);
        assert!(app.is_model_ready());
        assert_eq!(app.model_name(), "stories15M.gguf");
        assert_eq!(app.selected_model_id(), "stories15M.gguf");
        assert_eq!(app.model_display_name(), "stories15M.gguf");
    }

    #[test]
    #[allow(unsafe_code)]
    fn runtime_model_switch_releases_previous_model_before_next_load() {
        let state = Rc::new(RefCell::new(FakeHostState::default()));
        let mut app = make_app(FakeEngine::new(&["old"]));
        app.cfg.model_host = Some(Box::new(FakeModelHost::new(state.clone())));
        let mut fb = MemFb::new(1024, 768);
        let mut rig = SerialRig::new();
        let mut now = 5_000_000_000u64;
        app.tick(now);
        app.navigate(Screen::System);
        app.render(&mut fb);
        rig.tap(&mut app, HitAction::SystemTab(SystemView::Models), now);
        app.tick(now);
        app.render(&mut fb);

        // Switch models 10 times in one boot. Each select must observe the
        // previous owner already dropped (no growth, failed loads clean too).
        let switches = 10usize;
        for i in 0..switches {
            let row = i % 2;
            rig.tap(&mut app, HitAction::ModelRow(row), now);
            app.render(&mut fb);
            rig.tap(&mut app, HitAction::ModelSelect, now);
            assert!(app.confirm.is_armed());
            now += 100_000_000;
            rig.tap(&mut app, HitAction::ModelSelect, now);
            app.render(&mut fb);
            assert_eq!(app.model_error(), None, "switch {i} failed");
            now += 100_000_000;
        }
        let st = state.borrow();
        assert_eq!(st.select_calls, switches);
        assert_eq!(app.model_switches_this_boot(), switches);
        for (i, seen) in st.drops_seen_at_select.iter().enumerate() {
            assert_eq!(*seen, i, "select {i} should see {i} owners dropped");
        }
        // The current selection is still alive; dropping the App frees it.
        assert_eq!(st.owner_drops.get(), switches - 1);
        drop(st);

        // Failed loads follow the same rule: the previous owner is released
        // before the host select runs, and the state ends Failed.
        state.borrow_mut().select_error = Some(ModelHostError::new(ModelErrorKind::Other, "boom"));
        let row = switches % 2;
        rig.tap(&mut app, HitAction::ModelRow(row), now);
        app.render(&mut fb);
        rig.tap(&mut app, HitAction::ModelSelect, now);
        assert!(app.confirm.is_armed());
        now += 100_000_000;
        rig.tap(&mut app, HitAction::ModelSelect, now);
        app.render(&mut fb);
        assert!(app.model_error().is_some());
        assert!(matches!(app.model_state(), ModelState::Failed { .. }));
        {
            let st = state.borrow();
            assert_eq!(st.select_calls, switches + 1);
            assert_eq!(st.drops_seen_at_select.len(), switches + 1);
            assert_eq!(
                st.drops_seen_at_select[switches], switches,
                "failed select must see the previous owner dropped"
            );
            assert_eq!(st.owner_drops.get(), switches);
        }
        let drops = state.borrow().owner_drops.clone();
        drop(app);
        assert_eq!(drops.get(), switches);
    }

    // ------------------------------------------------------- saved chats

    fn history_app(tokens: &[&str]) -> (Harness, MemFb) {
        let mut app = make_app_with(FakeEngine::new(tokens), |cfg| {
            cfg.store_host = Some(Box::new(storage::RamHost::new()));
        });
        let mut fb = MemFb::new(1080, 2400);
        app.tick(1_000_000_000);
        app.navigate(Screen::Chat);
        app.render(&mut fb);
        (app, fb)
    }

    #[test]
    fn a_warning_from_the_host_is_a_line_of_the_chat() {
        let (mut app, mut fb) = history_app(&["ok"]);
        app.warn("model file changed: models/a.gguf");
        app.render(&mut fb);
        assert_eq!(
            app.debug_chat_lines().last(),
            Some("model file changed: models/a.gguf")
        );
        assert!(app
            .chat
            .lines
            .last()
            .is_some_and(|l| l.role == ChatRole::Warning));
    }

    fn say(app: &mut App, text: &str) {
        type_line(app, text);
        for _ in 0..20 {
            let now = app.now_ns + 1_000_000_000;
            app.tick(now);
        }
        assert!(!app.is_generating());
    }

    fn shown_lines(app: &App) -> Vec<String> {
        app.debug_chat_lines().map(String::from).collect()
    }

    /// One field of the page's JSON, as text.
    fn field<'j>(json: &'j str, name: &str) -> &'j str {
        let at = json.find(&format!("\"{name}\":")).expect(name) + name.len() + 3;
        let rest = json[at..].trim_start_matches('"');
        &rest[..rest.find(['"', ',', '}']).unwrap()]
    }

    #[test]
    fn a_question_dropped_while_it_waits_leaves_nothing_behind() {
        use crate::engine::{Media, Picture};
        let picture = |n: u8| {
            Media::Picture(Picture {
                width: 1,
                height: 1,
                rgb: vec![n; 3],
            })
        };
        let (mut app, _fb) = history_app(&["a", "b", "c"]);
        for ch in "typed".chars() {
            app.on_action(UiAction::Insert(ch));
        }
        // A picture taken on the phone waits for the phone's question.
        app.media = Some(picture(1));
        app.thermal_cooldown_until_ns = Some(app.now_ns + 60_000_000_000);
        assert_eq!(app.web_send("from the page", None), Ok(()));
        assert!(app.thermal_prompt_queued() && app.media.is_none());
        assert!(app.web_cooling() && !app.web_unsaid());
        // What came with a question goes when it is dropped.
        app.media = Some(picture(2));
        app.on_action(UiAction::Cancel);
        assert!(!app.thermal_prompt_queued());
        assert_eq!(app.chat.prompt.iter().collect::<String>(), "typed");
        assert!(matches!(&app.media, Some(Media::Picture(p)) if p.rgb == [1, 1, 1]));
        // Sent after the pause: the composer is as it was, the picture too.
        assert_eq!(app.web_send("once more", None), Ok(()));
        let later = app.now_ns + 61_000_000_000;
        app.tick(later);
        assert!(!app.thermal_prompt_queued());
        assert_eq!(app.chat.prompt.iter().collect::<String>(), "typed");
        assert!(app.media.is_some());
        assert!(app.chat.lines.iter().any(|l| l.text == "> once more"));
    }

    #[test]
    fn a_page_gets_the_chat_and_then_only_what_is_new() {
        let (mut app, _fb) = history_app(&["one \"quoted\"\n", "\u{1}two\\"]);
        let number = |json: &str, name| field(json, name).parse::<u64>().unwrap();
        let empty = app.web_version();
        for ch in "typed on the phone".chars() {
            app.on_action(UiAction::Insert(ch));
        }
        assert_eq!(app.web_send("  from the page ", None), Ok(()));
        assert!(app.is_generating());
        assert_ne!(app.web_version(), empty);
        assert_eq!(
            app.web_send("again", None),
            Err("The model is answering. Stop it first.")
        );
        assert!(app.web_new().is_err() && app.web_open(1).is_err());
        let first = app.web_chat(1, 0, 0);
        assert_eq!(
            (field(&first, "from"), field(&first, "busy")),
            ("0", "true")
        );
        assert!(first.contains(r#"{"role":"user","struck":false,"text":"from the page"}"#));
        for _ in 0..20 {
            let now = app.now_ns + 1_000_000_000;
            app.tick(now);
        }
        // What was typed on the phone is still there.
        assert_eq!(
            app.chat.prompt.iter().collect::<String>(),
            "typed on the phone"
        );
        let (have, keep) = (number(&first, "have") as usize, number(&first, "keep"));
        let next = app.web_chat(2, have, keep);
        assert_eq!(
            (number(&next, "from") as usize, field(&next, "busy")),
            (have, "false")
        );
        assert!(!next.contains("from the page"));
        assert!(next.contains(r#"one \"quoted\"\n\u0001two\\"#), "{next}");
        // Another chat, or a wrong number of lines: all of it again.
        for (have, keep) in [(have, keep ^ 1), (have + 1, keep), (usize::MAX, keep)] {
            assert_eq!(number(&app.web_chat(2, have, keep), "from"), 0);
        }
        assert_eq!(app.web_new(), Ok(()));
        assert_eq!(number(&app.web_chat(3, have, keep), "from"), 0);
        // The saved chat is listed, and opens.
        let chats = app.web_chats();
        assert!(
            chats.contains(r#""open":false,"title":"from the page""#),
            "{chats}"
        );
        let id = number(&chats, "id") as u32;
        assert_eq!(app.web_open(id + 7), Err("That chat could not be read."));
        assert_eq!(app.web_open(id), Ok(()));
        assert!(app.web_chat(4, 0, 0).contains("from the page"));
        // A name of its own, in the list and in the export.
        assert_eq!(app.web_rename(id, "  Zoë's 猫 "), Ok(()));
        assert!(app.web_chats().contains(r#""title":"Zoë's 猫""#));
        let (title, text) = app.web_export(id).unwrap();
        assert_eq!(title, "Zoë's 猫");
        assert!(
            text.starts_with("Zoë's 猫\n") && text.contains("from the page"),
            "{text}"
        );
        for bad in ["two\nlines", &"x".repeat(121)] {
            assert_eq!(
                app.web_rename(id, bad),
                Err("A name is one line of at most 120 bytes.")
            );
        }
        assert_eq!(app.web_rename(id + 7, "a"), Err("There is no such chat."));
        assert_eq!(app.web_export(id + 7), Err("There is no such chat."));
        assert_eq!(app.web_rename(id, ""), Ok(()));
        assert_eq!(app.web_export(id).unwrap().0, "from the page");
        assert_eq!(
            app.web_send("/clear", None),
            Err("Commands work on the phone only.")
        );
    }

    #[test]
    fn a_saved_chat_opens_at_once_and_reaches_the_model_with_the_next_message() {
        let (mut app, mut fb) = history_app(&["one ", "two"]);
        say(&mut app, "first question");
        say(&mut app, "more on it");
        let first = shown_lines(&app);
        assert!(tap_hit(&mut app, HitAction::ChatNew));
        say(&mut app, "second question");
        // Newest first, both kept.
        app.render(&mut fb);
        assert!(tap_hit(&mut app, HitAction::Navigate(Screen::History)));
        app.render(&mut fb);
        let titles: Vec<&str> = app.chats().iter().map(|c| c.title.as_str()).collect();
        assert_eq!(titles, ["second question", "first question"]);
        assert_eq!(app.chats()[1].messages, 4);

        let starts = app.counts.borrow().start;
        assert!(tap_hit(&mut app, HitAction::HistoryOpen(1)));
        assert_eq!(app.screen, Screen::Chat);
        let shown = shown_lines(&app);
        assert!(first
            .iter()
            .filter(|l| !l.starts_with('['))
            .eq(shown.iter()));
        let held = |app: &App| app.cfg.engine().unwrap().chat_tokens().unwrap().generated;
        assert!(held(&app).is_empty(), "opening does not involve the model");
        assert_eq!(app.counts.borrow().start, starts);
        assert_eq!(app.read_only_reason(), None);

        say(&mut app, "third");
        assert_eq!(held(&app), [2, 2, 2], "two old turns and the new one");
        app.navigate(Screen::History);
        assert_eq!(app.chats()[0].id, 1, "changed last");
        assert_eq!(app.chats()[0].messages, 6);
    }

    #[test]
    fn a_chat_is_parked_when_left_but_not_when_cleared_or_deleted() {
        let (mut app, mut fb) = history_app(&["one"]);
        let counts = |app: &Harness| {
            let counts = app.counts.borrow();
            (counts.park, counts.forget)
        };
        app.new_conversation();
        assert_eq!(counts(&app), (0, 0), "nothing to keep");
        say(&mut app, "first");
        app.new_conversation();
        assert_eq!(counts(&app), (1, 0));
        // Only looked at: the model has not read it.
        app.open_chat(1);
        app.new_conversation();
        assert_eq!(counts(&app), (1, 0));
        say(&mut app, "second");
        app.clear_conversation();
        assert_eq!(counts(&app), (1, 0));
        say(&mut app, "third");
        app.navigate(Screen::History);
        let id = app.current_conversation_id().unwrap();
        for _ in 0..2 {
            app.render(&mut fb);
            assert!(tap_hit(&mut app, HitAction::HistoryDelete(id)));
        }
        assert_eq!(counts(&app), (1, 1));
    }

    #[test]
    fn deleting_a_chat_takes_two_taps_and_the_open_one_ends() {
        let (mut app, mut fb) = history_app(&["one"]);
        say(&mut app, "keep");
        app.new_conversation();
        say(&mut app, "drop");
        app.navigate(Screen::History);
        app.render(&mut fb);
        assert!(tap_hit(&mut app, HitAction::HistoryDelete(2)));
        assert_eq!(app.chats().len(), 2);
        // Another row's button starts its own confirmation.
        app.render(&mut fb);
        assert!(tap_hit(&mut app, HitAction::HistoryDelete(1)));
        assert_eq!(app.chats().len(), 2);
        app.render(&mut fb);
        assert!(tap_hit(&mut app, HitAction::HistoryDelete(2)));
        app.render(&mut fb);
        assert!(tap_hit(&mut app, HitAction::HistoryDelete(2)));
        assert_eq!(app.chats().len(), 1);
        assert_eq!(app.chats()[0].title, "keep");
        assert_eq!(app.current_conversation_id(), None);
        assert_eq!(app.debug_chat_lines().count(), 0);
        // During a reply too: it is stopped and does not come back.
        app.navigate(Screen::Chat);
        type_line(&mut app, "again");
        let id = app.current_conversation_id().unwrap();
        app.navigate(Screen::History);
        for _ in 0..2 {
            app.render(&mut fb);
            assert!(tap_hit(&mut app, HitAction::HistoryDelete(id)));
        }
        assert!(!app.is_generating());
        assert_eq!(app.chats().len(), 1);
    }

    #[test]
    fn a_chat_that_cannot_go_on_is_read_only_and_says_why() {
        let (mut app, mut fb) = history_app(&["one"]);
        say(&mut app, "question");
        let mut foreign = app.export_chats().unwrap().remove(0);
        foreign.model_id = String::from("other.gguf");
        let mut long = foreign.clone();
        long.model_id = app.selected_model_id.clone();
        long.set_token_history(vec![1; 512], Vec::new());
        let mut old = foreign.clone();
        old.model_id = app.selected_model_id.clone();
        old.title = String::from("old");
        old.tokens_saved = false;
        for (record, why) in [
            (foreign, "this chat is from other.gguf"),
            (long, "too long for the context length"),
            (old, "saved by an older version"),
        ] {
            let id = app.import_chat(record).unwrap();
            app.open_chat(id);
            app.render(&mut fb);
            let line = format!("Read only: {why}");
            assert_eq!(app.wait_line(), Some((line.as_str(), None)));
            let starts = app.counts.borrow().start;
            type_line(&mut app, "hi");
            assert!(!app.is_generating());
            assert_eq!(app.counts.borrow().start, starts);
            assert_eq!(prompt(&app), "hi", "not lost");
            let said = shown_lines(&app).pop().unwrap();
            assert!(said.contains(why), "{said}");
            app.new_conversation();
            app.render(&mut fb);
            assert_eq!(app.wait_line(), None);
        }
        say(&mut app, "works again");
    }

    #[test]
    fn a_message_stopped_before_its_answer_is_not_saved() {
        let (mut app, _fb) = history_app(&["one"]);
        type_line(&mut app, "never read");
        app.on_action(UiAction::Cancel);
        assert_eq!(app.export_chats().unwrap(), []);
        assert_eq!(app.current_conversation_id(), None);
        say(&mut app, "kept");
        type_line(&mut app, "never read");
        app.on_action(UiAction::Cancel);
        let chats = app.export_chats().unwrap();
        assert_eq!(chats.len(), 1);
        assert_eq!(chats[0].messages.len(), 2);
        assert_eq!(chats[0].token_history(), [1]);
    }

    #[test]
    fn imported_chats_keep_their_order_and_replace_nothing() {
        let (mut app, _fb) = history_app(&["one"]);
        for text in ["a", "b", "c"] {
            app.new_conversation();
            say(&mut app, text);
        }
        let saved = app.export_chats().unwrap();
        // Another start: the clock is back at zero.
        let (mut app, _fb) = history_app(&["one"]);
        say(&mut app, "here first");
        for record in saved {
            app.import_chat(record).unwrap();
        }
        let titles =
            |app: &App| -> Vec<String> { app.chats().iter().map(|c| c.title.clone()).collect() };
        assert_eq!(titles(&app), ["c", "b", "a", "here first"]);
        say(&mut app, "more");
        app.refresh_history();
        assert_eq!(titles(&app), ["here first", "c", "b", "a"]);
        // The limit takes the oldest, not the open one.
        let record = app.export_chats().unwrap().remove(0);
        let same = app.import_chat(record.clone()).unwrap();
        assert_eq!((same, app.chats().len()), (record.id, 4), "once is enough");
        for i in 0..60 {
            let mut record = record.clone();
            record.title = format!("copy {i}");
            app.import_chat(record).unwrap();
        }
        assert_eq!(app.chats().len(), 50);
        assert!(titles(&app).contains(&String::from("here first")));
    }

    #[test]
    fn chats_go_to_a_computer_and_back_through_the_serial_line() {
        use crate::transfer::{Transfer, IN_BYTES};
        fn run(app: &mut App, link: &mut Transfer, lines: &[String]) -> Vec<String> {
            let mut rig = SerialRig::new();
            let mut out = Vec::new();
            for line in lines {
                let now = app.now_ns;
                rig.send(app, line, now);
                while let Some(command) = rig.serial.take_transfer() {
                    link.handle(command, app, &mut |l| out.push(String::from(l)));
                }
            }
            for _ in 0..100 {
                link.pump(&mut |l| out.push(String::from(l)));
            }
            assert_eq!(rig.serial.rejected(), 0);
            out
        }
        let (mut app, _fb) = history_app(&["un ", "deux \u{4E16}"]);
        for text in ["first", "second"] {
            app.new_conversation();
            say(&mut app, text);
        }
        let saved = app.export_chats().unwrap();
        let mut link = Transfer::default();
        let out = run(&mut app, &mut link, &[String::from("chats save")]);
        assert_eq!(out.first().unwrap(), "CHATS BEGIN 2");
        assert_eq!(out.last().unwrap(), "CHATS END");
        // Put the lines together as the script does.
        let mut files = vec![String::new(); 2];
        for line in &out {
            let words: Vec<&str> = line.split(' ').collect();
            if let ["DATA", index, offset, hex] = words[..] {
                let file = &mut files[index.parse::<usize>().unwrap()];
                assert_eq!(file.len(), 2 * offset.parse::<usize>().unwrap());
                file.push_str(hex);
            }
        }
        let load = |file: &str| -> Vec<String> {
            let mut lines = vec![format!("chat begin {}", file.len() / 2)];
            for (i, hex) in file.as_bytes().chunks(2 * IN_BYTES).enumerate() {
                let hex = core::str::from_utf8(hex).unwrap();
                lines.push(format!("chat data {} {hex}", i * IN_BYTES));
            }
            lines.push(String::from("chat end"));
            lines
        };
        // A device that was restarted.
        let (mut app, _fb) = history_app(&["un ", "deux \u{4E16}"]);
        for (i, file) in files.iter().enumerate() {
            let out = run(&mut app, &mut link, &load(file));
            assert_eq!(out, ["CHAT READY".into(), format!("CHAT LOADED {}", i + 1)]);
        }
        let mut loaded = app.export_chats().unwrap();
        for (chat, saved) in loaded.iter_mut().zip(&saved) {
            chat.updated = saved.updated;
        }
        assert_eq!(loaded, saved);

        // A lost line, a damaged one, a cut one, and nonsense: refused, and
        // nothing is added.
        let good = load(&files[0]);
        let mut lost = good.clone();
        lost.remove(1);
        let mut damaged = good.clone();
        let at = damaged[1].len() - 1;
        let digit = if damaged[1].ends_with('0') { "1" } else { "0" };
        damaged[1].replace_range(at.., digit);
        let mut cut = good.clone();
        cut.remove(good.len() - 2);
        let huge = vec![String::from("chat begin 999999999")];
        for lines in [lost, damaged, cut, huge, vec![String::from("chat end")]] {
            let out = run(&mut app, &mut link, &lines);
            assert!(out.iter().any(|l| l.starts_with("CHAT ERROR")), "{out:?}");
            assert!(!out.iter().any(|l| l.starts_with("CHAT LOADED")));
        }
        assert_eq!(app.export_chats().unwrap().len(), 2);

        // Not during a reply.
        type_line(&mut app, "busy");
        let out = run(&mut app, &mut link, &[String::from("chats save")]);
        assert!(out.len() == 1 && out[0].starts_with("CHAT ERROR busy"));
    }

    #[test]
    fn a_console_line_cut_by_a_pulled_cable_is_forgotten() {
        let (mut app, _fb) = history_app(&["x"]);
        let mut rig = SerialRig::new();
        let now = app.now_ns;
        rig.send(&mut app, "reboot\u{18}key hi", now);
        assert_eq!((rig.serial.accepted(), rig.serial.rejected()), (1, 0));
        assert!(app.take_system_request().is_none());
        assert_eq!(app.chat.prompt, ['h', 'i']);
    }

    #[test]
    fn a_double_tap_on_send_does_not_stop_the_reply() {
        let (mut app, mut fb, mut router) = keyboard_app_with(&["a", "b", "c", "d"]);
        for ch in "hi".chars() {
            app.on_action(UiAction::Insert(ch));
        }
        app.render(&mut fb);
        let at = hit_center(&app, HitAction::ChatSend);
        let start = app.now_ns / 1_000_000 + 1000;
        let mut touch = |app: &mut Harness, ms: u64| {
            app.now_ns = ms * 1_000_000;
            finger(&mut router, app, 0, platform_api::TouchPhase::Down, at, ms);
            finger(
                &mut router,
                app,
                0,
                platform_api::TouchPhase::Up,
                at,
                ms + 60,
            );
        };
        touch(&mut app, start);
        assert!(app.is_generating());
        app.render(&mut fb);
        assert_eq!(hit_center(&app, HitAction::ChatStop), at, "one button");
        touch(&mut app, start + 200);
        assert!(app.is_generating());
        touch(&mut app, start + 900);
        assert!(!app.is_generating());
    }

    #[test]
    fn latest_returns_to_the_newest_line_and_is_there_only_when_scrolled() {
        let (mut app, mut fb, ..) = scrollable_app();
        assert!(!tap_hit(&mut app, HitAction::ChatLatest));
        app.on_action(UiAction::ScrollUp);
        app.render(&mut fb);
        assert!(tap_hit(&mut app, HitAction::ChatLatest));
        assert_eq!(scrolled(&app), 0);
        app.render(&mut fb);
        assert!(!tap_hit(&mut app, HitAction::ChatLatest));
    }

    #[test]
    fn a_long_prompt_grows_the_box_to_four_lines_and_no_further() {
        let (mut app, mut fb, ..) = keyboard_app();
        let height = |app: &App| app.last_layout.unwrap().plan.composer.h;
        app.render(&mut fb);
        let one = height(&app);
        for _ in 0..1000 {
            app.on_action(UiAction::Insert('x'));
        }
        app.render(&mut fb);
        let layout = app.last_layout.unwrap();
        assert!(height(&app) > one);
        assert!(height(&app) < layout.font_h * 5);
        app.chat.prompt.clear();
        app.chat.cursor = 0;
        app.render(&mut fb);
        assert_eq!(height(&app), one);
    }

    #[test]
    fn messages_have_their_own_background_also_after_a_resize() {
        let (mut app, mut fb) = history_app(&["a reply"]);
        say(&mut app, "question");
        let theme = app.theme();
        let want = [theme.user_band(), theme.background, theme.reply_band()];
        for size in [(1080, 2400), (2400, 1080), (1080, 2400)] {
            fb = MemFb::new(size.0, size.1);
            app.render(&mut fb);
            let bands: Vec<u32> = (0..3).map(|row| app.chat.grid.row_band(row)).collect();
            assert_eq!(bands, want);
        }
        // Drawn as it streams is drawn as a whole.
        let streamed: Vec<_> = (0..6).map(|r| app.chat.grid.row_text(r)).collect();
        app.rebuild_chat_grid();
        let rebuilt: Vec<_> = (0..6).map(|r| app.chat.grid.row_text(r)).collect();
        assert_eq!(streamed, rebuilt);
        app.render(&mut fb);
    }

    mod api;
    mod camera;
    mod files;
    mod settings_page;
    mod wifi;

    // ----- power: screen blank, profiles, the end --------------------------

    const MIN: u64 = 60_000_000_000;

    fn touch(app: &mut App, router: &mut InputRouter, at: (u32, u32), now: u64) {
        for phase in [TouchPhase::Down, TouchPhase::Up] {
            let item = InputItem::Event(platform_api::InputEvent::Touch {
                slot: 0,
                phase,
                x: at.0,
                y: at.1,
                t_ns: now,
            });
            router.dispatch(app, InputOrigin::Touchscreen, item, now);
        }
    }

    fn picture_lit(fb: &MemFb) -> bool {
        fb.buf.chunks_exact(4).any(|p| p[..3] != [0, 0, 0])
    }

    #[test]
    fn the_screen_blanks_and_the_waking_touch_presses_no_button() {
        let (mut app, mut fb, at) = config_context_plus();
        let mut router = InputRouter::default();
        app.settings.screen_minutes = 1;
        let before = app.settings.context_len;
        app.tick(2 * MIN);
        app.render(&mut fb);
        assert_eq!(app.screen_level(), ScreenLevel::Dim);
        assert!(picture_lit(&fb));
        app.tick(4 * MIN);
        app.render(&mut fb);
        assert_eq!(app.screen_level(), ScreenLevel::Blank);
        assert!(!picture_lit(&fb));
        // Left alone: nothing is drawn or presented again.
        app.tick(5 * MIN);
        app.render(&mut fb);
        assert_eq!(app.last_present_count(), 0);

        touch(&mut app, &mut router, at, 5 * MIN);
        app.render(&mut fb);
        assert_eq!(app.screen_level(), ScreenLevel::Normal);
        assert!(picture_lit(&fb));
        assert_eq!(app.settings.context_len, before);
        // The next one is an ordinary touch.
        touch(&mut app, &mut router, at, 5 * MIN + 1_000_000_000);
        assert!(app.settings.context_len > before);
    }

    #[test]
    fn a_warning_keeps_the_screen_lit_until_it_is_touched() {
        let (mut app, mut fb, _) = config_context_plus();
        app.settings.screen_minutes = 1;
        app.note_reply_end("stopped: too warm");
        app.tick(9 * MIN);
        assert_eq!(app.screen_level(), ScreenLevel::Normal);
        app.wake_screen(9 * MIN);
        app.tick(11 * MIN);
        app.render(&mut fb);
        assert_eq!(app.screen_level(), ScreenLevel::Blank);
        app.set_thermal_warning(Some(String::from("too warm")));
        app.tick(12 * MIN);
        app.render(&mut fb);
        assert_eq!(app.screen_level(), ScreenLevel::Normal);
        assert!(picture_lit(&fb));
    }

    #[test]
    fn a_profile_sets_what_it_says_and_is_named() {
        let mut app = make_app(FakeEngine::new(&["ok"]));
        let pacing = app.settings.pacing_interval_s;
        // The settings of a fresh start are the benchmark ones.
        assert_eq!(app.power_profile(), Some(Profile::Benchmark));
        app.adjust_setting(Setting::PowerProfile, 2);
        assert_eq!(app.power_profile(), Some(Profile::Recovery));
        app.adjust_setting(Setting::PowerProfile, 1);
        assert_eq!(app.power_profile(), Some(Profile::BatterySaver));
        assert_eq!(app.settings.screen_minutes, 1);
        assert_eq!(app.settings.telemetry_refresh_ms, 2000);
        assert_eq!(app.settings.pacing_interval_s, pacing);
        app.adjust_setting(Setting::ScreenBlank, 1);
        assert_eq!(app.settings.screen_minutes, 5);
        assert_eq!(app.power_profile(), None);
    }

    /// The phone has eight cores and a pool of four.
    #[test]
    fn every_profile_is_taken_with_fewer_workers_than_cores() {
        let mut engine = FakeEngine::new(&["ok"]);
        engine.pool = Some(2);
        let mut app = make_app(engine);
        for (profile, workers) in [
            (Profile::BatterySaver, 1),
            (Profile::Balanced, 2),
            (Profile::Performance, 2),
            (Profile::Benchmark, 2),
            (Profile::Recovery, 1),
        ] {
            while app.power_profile() != Some(profile) {
                assert!(app.adjust_setting(Setting::PowerProfile, 1));
            }
            assert_eq!(app.settings.workers, workers, "{profile:?}");
            let config = app.cfg.engine().unwrap().config().unwrap();
            assert_eq!(config.workers, workers, "{profile:?}");
        }
        for _ in 0..4 {
            app.adjust_setting(Setting::Workers, 1);
        }
        assert_eq!(app.settings.workers, 2);
        assert!(!app.reconfig_status.as_ref().is_some_and(|s| s.error));
    }

    #[test]
    fn getting_ready_to_restart_stops_the_reply_and_starts_nothing() {
        let mut app = make_app(FakeEngine::new(&["a", "b", "c", "d"]));
        app.tick(1_000_000_000);
        app.chat.prompt = "hello".chars().collect();
        app.submit_prompt();
        assert!(app.is_generating());
        app.prepare_end();
        assert!(!app.is_generating());
        app.chat.prompt = "again".chars().collect();
        app.submit_prompt();
        assert!(!app.is_generating());
        // Power off that came back leaves the program usable.
        app.end_failed("power off returned");
        app.submit_prompt();
        assert!(app.is_generating());
    }

    #[test]
    fn power_off_is_offered_only_when_asked_for_and_takes_two_taps() {
        let mut app = make_app(FakeEngine::new(&["ok"]));
        let mut fb = MemFb::new(1080, 2400);
        app.cfg.allow_reboot = true;
        app.navigate(Screen::Config);
        app.tick(1_000_000_000);
        app.render(&mut fb);
        assert!(!app.hits.iter().any(|h| h.action == HitAction::PowerOff));
        app.cfg.allow_poweroff = true;
        app.dirty_full = true;
        app.render(&mut fb);
        let rect = |app: &App, action| {
            let hit = app.hits.iter().find(|h| h.action == action).unwrap();
            hit.rect
        };
        let off = rect(&app, HitAction::PowerOff);
        let reboot = rect(&app, HitAction::Reboot);
        assert!(off.y != reboot.y);
        let at = (off.x + off.w / 2, off.y + off.h / 2);
        tap(&mut app, at);
        assert_eq!(app.take_system_request(), None);
        app.tick(2_000_000_000);
        app.render(&mut fb);
        tap(&mut app, at);
        assert_eq!(
            app.take_system_request(),
            Some(crate::input::SystemRequest::PowerOff)
        );
    }
}
