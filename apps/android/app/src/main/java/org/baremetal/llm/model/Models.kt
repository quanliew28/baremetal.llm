package org.baremetal.llm.model

import org.baremetal.llm.data.ContextPanel
import org.baremetal.llm.data.SessionsUiState
import org.baremetal.llm.data.BackendCapabilities
import org.baremetal.llm.data.DEFAULT_BACKEND

data class ModelFile(val name: String, val sizeBytes: Long)

data class ModelInfo(
    val name: String,
    val path: String,
    val quantization: String,
    val vocabSize: Int,
    val bos: Int?,
    val eos: Int?,
    val addBos: Boolean,
    val weightBytes: Long,
    val fileBytes: Long,
    val loadNs: Long,
    val sha256: String?,
    val licenseName: String?,
    val licenseLink: String?,
    val dim: Int,
    val hiddenDim: Int,
    val nLayers: Int,
    val nHeads: Int,
    val nKvHeads: Int,
    val maxSeqLen: Int,
    val chatTemplate: String = "raw",
    /** Qwen3.5 model: supports thinking (reasoning) mode. */
    val qwen35: Boolean = false,
)

data class ChatMessage(
    val role: String,
    val text: String,
    /** User prompt rolled back after a cancel during prefill (never in KV). */
    val unsent: Boolean = false,
    /** Optional neutral status label, e.g. cancelled partial reply kept. */
    val label: String? = null,
    /** Qwen3.5 thinking-mode reasoning shown above the answer, if any. */
    val reasoning: String? = null,
)

data class ChatUiState(
    val models: List<ModelFile> = emptyList(),
    val selectedModel: String? = null,
    val modelInfo: ModelInfo? = null,
    val loadingModel: Boolean = false,
    val messages: List<ChatMessage> = emptyList(),
    val streamingText: String = "",
    /** Reasoning streamed so far in the current thinking-mode turn. */
    val streamingReasoning: String = "",
    val generating: Boolean = false,
    val error: String? = null,
    val cancelled: Boolean = false,
    val cancelOutcome: String? = null,
    val cancelAssistantTokens: Int = 0,
    val contextExhausted: Boolean = false,
    /** The engine dropped the whole conversation from model memory (Qwen3.5 cannot rewind a discarded turn). */
    val historyReset: Boolean = false,
    val prefillTokS: Double = 0.0,
    val decodeTokS: Double = 0.0,
    val ttftMs: Double = 0.0,
    val itlP50Ms: Double? = null,
    val itlP95Ms: Double? = null,
    val contextUsed: Int = 0,
    val contextLimit: Int = 512,
    val generated: Int = 0,
    val kvCacheBytes: Long = 0,
    val scratchBytes: Long = 0,
    val weightBytes: Long = 0,
    val activeBackend: String = "",
    val activeProvenance: ExecutionProvenance = ExecutionProvenance(),
    val activeWorkers: Int = 0,
    val activeContextLen: Int = 0,
    val sessionReady: Boolean = false,
    val sessionRebuildNeeded: Boolean = false,
)

data class CpuCore(
    val id: Int,
    val online: Boolean,
    val curKhz: Long?,
    val policy: String?,
)

data class TelemetryInference(
    val prefillTokS: Double? = null,
    val decodeTokS: Double? = null,
    val e2eTokS: Double? = null,
    val ttftMs: Double? = null,
    val itlP50Ms: Double? = null,
    val itlP95Ms: Double? = null,
    val renderMsPerToken: Double? = null,
    val idleMs: Double? = null,
    val generatedTokens: Int = 0,
    val contextUsed: Int = 0,
    val contextLimit: Int = 0,
    val activeWorkers: Int = 0,
)

data class TelemetryMemory(
    val weightsBytes: Long? = null,
    val kvCacheBytes: Long? = null,
    val scratchBytes: Long? = null,
    val enginePeakBytes: Long? = null,
    val engineCurrentBytes: Long? = null,
    val framebufferBytes: Long? = null,
    val kernelRuntimeBytes: Long? = null,
    val firmwareReservedBytes: Long? = null,
    val heapFreeBytes: Long? = null,
    val heapTotalBytes: Long? = null,
)

data class ExecutionProvenance(
    /** True only when the native/saved `execution_provenance` object existed. */
    val present: Boolean = false,
    val requestedBackend: String? = null,
    val effectiveBackend: String? = null,
    val acceleratorDeviceClass: String? = null,
    val acceleratorOps: Long? = null,
    val cpuOps: Long? = null,
    val fallbackOps: Long? = null,
    val lastFallbackReason: String? = null,
)

data class TelemetrySnapshot(
    val sessionActive: Boolean = false,
    val backend: String = "",
    val workers: Int = 0,
    val position: Int = 0,
    val contextLen: Int = 0,
    val inference: TelemetryInference = TelemetryInference(),
    val memory: TelemetryMemory = TelemetryMemory(),
    val cpus: List<CpuCore> = emptyList(),
    val provenance: ExecutionProvenance = ExecutionProvenance(),
)

data class SystemUiState(
    val metrics: TelemetrySnapshot? = null,
    val decodeHistory: List<Double> = emptyList(),
    val thermalStatus: Int? = null,
    val batteryTempMc: Int? = null,
    val processRssBytes: Long? = null,
    val lastUpdatedMs: Long? = null,
    val error: String? = null,
)

data class HistoryEntry(
    val fileName: String,
    val timestampMs: Long,
    val recordJson: String,
    val summary: String,
    val evidence: String,
    val device: String,
    val backend: String,
    val quantization: String,
    val runsCount: Int,
    val meanPrefillTokS: Double,
    val meanDecodeTokS: Double,
    val meanTtftMs: Double,
    val thermalStatusStart: Int,
    val thermalStatusEnd: Int,
    val batteryTempStartMc: Int?,
    val batteryTempEndMc: Int?,
    val isEmulator: Boolean,
    val provenance: ExecutionProvenance = ExecutionProvenance(),
)

data class BenchmarkUiState(
    val running: Boolean = false,
    val status: String? = null,
    val error: String? = null,
    val lastResultJson: String? = null,
    val lastSummary: String? = null,
    val lastEntry: HistoryEntry? = null,
    val history: List<HistoryEntry> = emptyList(),
    val exportMessage: String? = null,
)

data class ModelLicenseNotice(
    val fileName: String,
    val sha256: String?,
    val license: String,
    val source: String?,
    val notice: String,
    val embedded: Boolean,
)

data class SavedProfile(val name: String, val model: String, val version: Int, val choice: String)

data class ContextUiState(
    /** The stored choice; empty: none. */
    val stored: String = "",
    /** The choice being looked at, not yet applied; null: the stored one. */
    val draft: String? = null,
    val experimental: Boolean = false,
    val consent: Boolean = false,
    val panel: ContextPanel? = null,
    val profiles: List<SavedProfile> = emptyList(),
    val busy: Boolean = false,
    val message: String? = null,
    val error: String? = null,
    val sessions: SessionsUiState = SessionsUiState(),
)

data class AppUiState(
    val context: ContextUiState = ContextUiState(),
    val chat: ChatUiState = ChatUiState(),
    val bench: BenchmarkUiState = BenchmarkUiState(),
    val system: SystemUiState = SystemUiState(),
    val modelLicenseNotice: ModelLicenseNotice? = null,
    val settingsError: String? = null,
    val settingsNotice: String? = null,
    val backendCapabilities: BackendCapabilities = BackendCapabilities(),
)

data class AppSettings(
    val temperature: Float = 0.0f,
    val topK: Int = 0,
    val topP: Float = 1.0f,
    val seed: Long = 0L,
    val contextLen: Int = 512,
    val workers: Int = 4,
    val backend: String = DEFAULT_BACKEND,
    val maxNewTokens: Int = 128,
    val promptTokens: Int = 32,
    val outputTokens: Int = 64,
    val warmupRuns: Int = 1,
    val measuredRuns: Int = 3,
    val stopAtEos: Boolean = true,
    val themeMode: String = "dark",
    /** Qwen3.5 thinking mode; applies from the next turn, ignored by other models. */
    val thinking: Boolean = false,
    /** Qwen3.5 history policy: replay earlier turns as the chat template
     * renders them (answer only, no reasoning) instead of keeping them as
     * generated. Costs a re-prefill of the history each turn. */
    val templateHistory: Boolean = false,
)
