package org.baremetal.llm

import android.app.Application
import android.content.Context
import android.net.Uri
import android.system.Os
import android.system.OsConstants
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import org.json.JSONObject
import org.baremetal.llm.data.parseContextPanel
import org.baremetal.llm.data.SessionsBackend
import org.baremetal.llm.data.SessionsController
import org.baremetal.llm.engine.ContextOptions
import org.baremetal.llm.model.ContextUiState
import org.baremetal.llm.model.SavedProfile
import org.baremetal.llm.data.BackendCapabilities
import org.baremetal.llm.data.ExportVerification
import org.baremetal.llm.data.ModelLicenses
import org.baremetal.llm.data.buildCsv
import org.baremetal.llm.data.loadBackendCapabilities
import org.baremetal.llm.data.reconcileSavedBackend
import org.baremetal.llm.data.parseExecutionProvenance
import org.baremetal.llm.data.parseHistoryEntry
import org.baremetal.llm.data.parseTelemetry
import org.baremetal.llm.data.validateSettings
import org.baremetal.llm.engine.BenchRunner
import org.baremetal.llm.engine.GenerationCancelledException
import org.baremetal.llm.engine.JniNativeEngine
import org.baremetal.llm.engine.LoadOutcome
import org.baremetal.llm.engine.NativeBenchRequest
import org.baremetal.llm.engine.NativeBridge
import org.baremetal.llm.engine.NativeEngine
import org.baremetal.llm.engine.SessionConfig
import org.baremetal.llm.engine.SessionManager
import org.baremetal.llm.engine.SessionParams
import org.baremetal.llm.model.AppSettings
import org.baremetal.llm.model.AppUiState
import org.baremetal.llm.model.BenchmarkUiState
import org.baremetal.llm.model.ChatMessage
import org.baremetal.llm.model.ChatUiState
import org.baremetal.llm.model.HistoryEntry
import org.baremetal.llm.model.ModelFile
import org.baremetal.llm.model.ModelInfo
import java.io.File

/** Version of the saved profiles. */
private const val PROFILE_VERSION = 1

class AppViewModel(app: Application) : AndroidViewModel(app) {
    private val prefs = app.getSharedPreferences("bmllm_settings", Context.MODE_PRIVATE)
    private val modelsDir = File(app.filesDir, "models").apply { mkdirs() }
    private val resultsDir = File(app.filesDir, "results").apply { mkdirs() }

    private val backendCapabilities: BackendCapabilities = loadBackendCapabilities {
        NativeBridge.nativeBackendCapabilities()
    }
    private val _state = MutableStateFlow(AppUiState(backendCapabilities = backendCapabilities))
    val state: StateFlow<AppUiState> = _state.asStateFlow()

    private val _settings = MutableStateFlow(loadSettings())
    val settings: StateFlow<AppSettings> = _settings.asStateFlow()

    private val nativeSessions = SessionManager(JniNativeEngine, contextOptions = ::contextOptions)
    private var generateJob: Job? = null
    private var generateRequestId: Long = 0L
    private var benchmarkJob: Job? = null
    private var loadJob: Job? = null
    private var loadRequestId: Long = 0L
    private var telemetryJob: Job? = null
    private var pendingExport: Pair<String, String>? = null
    private var pendingLicenseNoticeFor: String? = null

    init {
        applyBackendCapabilities()
        _state.update { it.copy(context = loadContextState()) }
        refreshModels()
        refreshHistory()
    }

    // ------------------------------------------------------------------ context

    private fun loadContextState(): ContextUiState = ContextUiState(
        stored = prefs.getString("context_choice", "") ?: "",
        experimental = prefs.getBoolean("context_experimental", false),
        consent = prefs.getBoolean("context_consent", false),
        profiles = loadProfiles(prefs.getString("context_profiles", null)),
    )

    private fun loadProfiles(json: String?): List<SavedProfile> = runCatching {
        val array = org.json.JSONArray(json ?: "[]")
        (0 until array.length()).map {
            val o = array.getJSONObject(it)
            SavedProfile(o.getString("name"), o.getString("model"), o.getInt("version"), o.getString("choice"))
        }
    }.getOrDefault(emptyList())

    private fun storeProfiles(profiles: List<SavedProfile>) {
        val array = org.json.JSONArray()
        profiles.forEach {
            array.put(
                JSONObject().put("name", it.name).put("model", it.model)
                    .put("version", it.version).put("choice", it.choice),
            )
        }
        prefs.edit().putString("context_profiles", array.toString()).apply()
        _state.update { it.copy(context = it.context.copy(profiles = profiles)) }
    }

    private fun contextOptions(choice: String): ContextOptions {
        val app = getApplication<Application>()
        val state = _state.value.context
        return ContextOptions(
            choice = choice,
            filesDir = app.filesDir.absolutePath,
            experimental = state.experimental,
            consent = state.consent,
            freeStorage = app.filesDir.usableSpace,
        )
    }

    private fun contextOptions(): ContextOptions = contextOptions(_state.value.context.stored)

    /** Reads the panel again for the draft, or for what is stored. */
    fun refreshContext() {
        onSessions { refresh() }
        viewModelScope.launch(Dispatchers.IO) {
            val context = _state.value.context
            try {
                val json = nativeSessions.contextPanel(
                    contextOptions(context.draft ?: context.stored),
                    _settings.value.contextLen,
                ) ?: return@launch
                val panel = parseContextPanel(json)
                _state.update { it.copy(context = it.context.copy(panel = panel)) }
            } catch (t: Throwable) {
                contextFailed("Cannot read the context state", t)
            }
        }
    }

    private fun contextFailed(what: String, t: Throwable) {
        _state.update {
            it.copy(
                context = it.context.copy(
                    busy = false,
                    message = null,
                    error = "$what: ${t.message ?: t.javaClass.simpleName}",
                ),
            )
        }
    }

    /** Looks at another choice without applying it. */
    fun draftContext(choice: String?) {
        _state.update { it.copy(context = it.context.copy(draft = choice, message = null, error = null)) }
        refreshContext()
    }

    fun setContextExperimental(on: Boolean) {
        prefs.edit().putBoolean("context_experimental", on).apply()
        _state.update { it.copy(context = it.context.copy(experimental = on)) }
        refreshContext()
    }

    fun setContextConsent(on: Boolean) {
        prefs.edit().putBoolean("context_consent", on).apply()
        _state.update { it.copy(context = it.context.copy(consent = on)) }
        viewModelScope.launch(Dispatchers.IO) {
            val before = _state.value.context.stored
            val after = sessions.consentChanged(on, before)
            publishSessions()
            if (after != before) {
                prefs.edit().putString("context_choice", after).apply()
                _state.update { it.copy(context = it.context.copy(stored = after, draft = null)) }
            }
            // A session opened without consent keeps its pages where a save
            // cannot hold them: open it again.
            if (on && after.isNotEmpty()) applyContextChoice(after) else refreshContext()
        }
    }

    fun saveContextProfile(name: String) {
        val context = _state.value.context
        val panel = context.panel ?: return
        if (name.isBlank()) return
        val saved = SavedProfile(name.trim(), panel.model, PROFILE_VERSION, panel.choice)
        storeProfiles(context.profiles.filter { it.name != saved.name } + saved)
    }

    fun deleteContextProfile(name: String) {
        storeProfiles(_state.value.context.profiles.filter { it.name != name })
    }

    /**
     * Applies the draft: the session is switched and the history replayed. The
     * choice is stored only when that worked. Empty goes back to none.
     */
    fun applyContextChoice(choice: String) {
        val st = _state.value
        if (st.chat.generating || st.bench.running || st.context.busy || st.chat.loadingModel) {
            _state.update { it.copy(context = it.context.copy(error = "Stop the current run first")) }
            return
        }
        _state.update { it.copy(context = it.context.copy(busy = true, message = null, error = null)) }
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val result = nativeSessions.applyContext(contextOptions(choice), _settings.value.contextLen)
                prefs.edit().putString("context_choice", choice).apply()
                val message = if (result == null) {
                    "Stored. It applies when a session is opened."
                } else {
                    val o = JSONObject(result)
                    _state.update {
                        it.copy(chat = it.chat.copy(contextLimit = o.optInt("context_len")))
                    }
                    "Switched. ${o.optInt("replayed")} tokens replayed."
                }
                _state.update {
                    it.copy(context = it.context.copy(busy = false, stored = choice, draft = null, message = message))
                }
                refreshContext()
            } catch (t: Throwable) {
                contextFailed("Not switched, the session is as before", t)
            }
        }
    }

    /** Forgets the conversation: messages, history, records and page files. */
    fun forgetConversation() {
        if (_state.value.chat.generating) return
        viewModelScope.launch(Dispatchers.IO) {
            try {
                nativeSessions.forgetContext()
                _state.update { st ->
                    st.copy(
                        chat = st.chat.copy(
                            messages = emptyList(),
                            streamingText = "",
                            contextUsed = 0,
                            generated = 0,
                            contextExhausted = false,
                            historyReset = false,
                        ),
                        context = st.context.copy(message = "Conversation forgotten.", error = null),
                    )
                }
                refreshContext()
            } catch (t: Throwable) {
                contextFailed("Forget failed", t)
            }
        }
    }

    // ------------------------------------------------------------------ saved sessions

    private val sessions = SessionsController(
        object : SessionsBackend {
            override fun save(chat: String, onlyIfDue: Boolean): String? =
                nativeSessions.saveSession(chat, contextOptions(), onlyIfDue)

            override fun restore(id: String): String? =
                nativeSessions.restoreSession(id, contextOptions())

            override fun list(): String = nativeSessions.listSessions(contextOptions().filesDir)

            override fun delete(id: String) =
                nativeSessions.deleteSession(contextOptions().filesDir, id)
        },
        generating = { _state.value.chat.generating },
    )

    /** Runs [f] off the main thread and shows what it left behind. */
    private fun onSessions(f: SessionsController.() -> Unit) {
        viewModelScope.launch(Dispatchers.IO) {
            sessions.f()
            publishSessions()
        }
    }

    private fun publishSessions() {
        _state.update { it.copy(context = it.context.copy(sessions = sessions.state.value)) }
    }

    fun saveSessionNow() = onSessions { save(_state.value.chat.messages) }

    fun deleteSavedSession(id: String) = onSessions { delete(id) }

    fun deleteAllSavedSessions() = onSessions { deleteAll() }

    fun keepSavedSessions() = onSessions { dismissOffer() }

    fun restoreSavedSession(id: String) {
        onSessions {
            val restored = restore(id) ?: return@onSessions
            prefs.edit().putString("context_choice", restored.choice).apply()
            // The session goes on with the settings it was saved with.
            updateSettings {
                it.copy(thinking = restored.thinking, templateHistory = restored.templateHistory)
            }
            _state.update {
                it.copy(
                    chat = it.chat.copy(
                        messages = restored.messages,
                        streamingText = "",
                        streamingReasoning = "",
                        error = null,
                        cancelled = false,
                        cancelOutcome = null,
                        contextExhausted = false,
                        historyReset = false,
                        contextUsed = restored.tokens,
                        contextLimit = restored.contextLen,
                        generated = 0,
                    ),
                    context = it.context.copy(stored = restored.choice, draft = null),
                )
            }
            refreshContext()
        }
    }

    // ------------------------------------------------------------------ settings

    private fun loadSettings(): AppSettings {
        val defaults = AppSettings()
        return AppSettings(
            temperature = prefs.getFloat("temperature", defaults.temperature),
            topK = prefs.getInt("top_k", defaults.topK),
            topP = prefs.getFloat("top_p", defaults.topP),
            seed = prefs.getLong("seed", defaults.seed),
            contextLen = prefs.getInt("context_len", defaults.contextLen),
            workers = prefs.getInt("workers", defaults.workers),
            backend = prefs.getString("backend", defaults.backend) ?: defaults.backend,
            maxNewTokens = prefs.getInt("max_new_tokens", defaults.maxNewTokens),
            promptTokens = prefs.getInt("prompt_tokens", defaults.promptTokens),
            outputTokens = prefs.getInt("output_tokens", defaults.outputTokens),
            warmupRuns = prefs.getInt("warmup_runs", defaults.warmupRuns),
            measuredRuns = prefs.getInt("measured_runs", defaults.measuredRuns),
            stopAtEos = prefs.getBoolean("stop_at_eos", defaults.stopAtEos),
            themeMode = prefs.getString("theme_mode", defaults.themeMode) ?: defaults.themeMode,
            thinking = prefs.getBoolean("thinking", defaults.thinking),
            templateHistory = prefs.getBoolean("template_history", defaults.templateHistory),
        )
    }

    private fun applyBackendCapabilities() {
        val current = _settings.value
        val selection = reconcileSavedBackend(current.backend, _state.value.backendCapabilities.backends)
        val message = selection.message ?: return
        val next = current.copy(backend = selection.backend)
        _settings.value = next
        persistSettings(next)
        _state.update { it.copy(settingsNotice = message) }
    }

    private fun persistSettings(next: AppSettings) {
        prefs.edit()
            .putFloat("temperature", next.temperature)
            .putInt("top_k", next.topK)
            .putFloat("top_p", next.topP)
            .putLong("seed", next.seed)
            .putInt("context_len", next.contextLen)
            .putInt("workers", next.workers)
            .putString("backend", next.backend)
            .putInt("max_new_tokens", next.maxNewTokens)
            .putInt("prompt_tokens", next.promptTokens)
            .putInt("output_tokens", next.outputTokens)
            .putInt("warmup_runs", next.warmupRuns)
            .putInt("measured_runs", next.measuredRuns)
            .putBoolean("stop_at_eos", next.stopAtEos)
            .putString("theme_mode", next.themeMode)
            .putBoolean("thinking", next.thinking)
            .putBoolean("template_history", next.templateHistory)
            .apply()
    }

    /**
     * Applies a user setting change transactionally: invalid combinations are
     * rejected without changing runtime state or persisted values.
     */
    fun updateSettings(transform: (AppSettings) -> AppSettings): Boolean {
        val next = transform(_settings.value)
        val maxSeq = _state.value.chat.modelInfo?.maxSeqLen
        val validationError = validateSettings(next, maxSeq, _state.value.backendCapabilities.backends)
        if (validationError != null) {
            _state.update { it.copy(settingsError = validationError, settingsNotice = null) }
            return false
        }
        _settings.value = next
        persistSettings(next)
        _state.update { st ->
            val info = st.chat.modelInfo
            val limit = if (info != null) {
                next.contextLen.coerceIn(1, info.maxSeqLen)
            } else {
                next.contextLen
            }
            st.copy(
                settingsError = null,
                settingsNotice = null,
                chat = st.chat.copy(contextLimit = limit),
            )
        }
        refreshSessionStatus()
        return true
    }

    fun dismissSettingsMessage() {
        _state.update { it.copy(settingsError = null, settingsNotice = null) }
    }

    private fun clampSettingsToModel(info: ModelInfo): AppSettings {
        val current = _settings.value
        val ctx = current.contextLen.coerceIn(1, info.maxSeqLen)
        val maxNew = current.maxNewTokens.coerceIn(1, info.maxSeqLen.coerceAtMost(2048))
        if (ctx == current.contextLen && maxNew == current.maxNewTokens) return current
        val next = current.copy(contextLen = ctx, maxNewTokens = maxNew)
        _settings.value = next
        persistSettings(next)
        _state.update {
            it.copy(
                settingsNotice = "Adjusted context length / max tokens to model max_seq_len (${info.maxSeqLen}).",
            )
        }
        return next
    }

    private fun refreshSessionStatus() {
        val st = _state.value
        val snap = nativeSessions.snapshot()
        val cfg = snap.sessionConfig
        val ready = snap.sessionReady && cfg != null
        val info = st.chat.modelInfo
        val desiredCtx = if (info != null) {
            _settings.value.contextLen.coerceIn(1, info.maxSeqLen)
        } else {
            _settings.value.contextLen
        }
        val desired = SessionConfig(
            snap.loadedModelName ?: st.chat.selectedModel ?: "",
            desiredCtx,
            _settings.value.workers.coerceAtLeast(1),
            _settings.value.backend,
        )
        val rebuild = ready && cfg != desired
        _state.update { s ->
            s.copy(
                chat = s.chat.copy(
                    activeBackend = if (ready) snap.runtimeBackend else "",
                    activeWorkers = if (ready) cfg?.workers ?: 0 else 0,
                    activeContextLen = if (ready) cfg?.contextLen ?: 0 else 0,
                    sessionReady = ready,
                    sessionRebuildNeeded = rebuild,
                ),
            )
        }
    }

    // ------------------------------------------------------------------ models

    fun modelsDirPath(): String = modelsDir.absolutePath

    private fun listModels(): List<ModelFile> {
        val files = modelsDir.listFiles { f -> f.isFile && f.name.endsWith(".gguf", ignoreCase = true) }
            ?: return emptyList()
        return files.sortedBy { it.name }.map { ModelFile(it.name, it.length()) }
    }

    private fun refreshModels() {
        val models = listModels()
        val current = _state.value.chat.selectedModel
        // On a fresh start prefer the model that was last loaded successfully.
        val lastUsed = prefs.getString(PREF_LAST_MODEL, null)
        val selected = when {
            current != null && models.any { it.name == current } -> current
            lastUsed != null && models.any { it.name == lastUsed } -> lastUsed
            else -> models.firstOrNull()?.name
        }
        _state.update { st -> st.copy(chat = st.chat.copy(models = models, selectedModel = selected)) }
        val loaded = nativeSessions.snapshot().loadedModelName
        if (selected != null && selected != loaded && !_state.value.chat.generating &&
            !_state.value.bench.running
        ) {
            loadModel(selected)
        }
    }

    fun selectModel(name: String) {
        val st = _state.value
        if (st.chat.generating || st.bench.running) return
        if (st.chat.models.none { it.name == name }) return
        _state.update { it.copy(chat = it.chat.copy(selectedModel = name, error = null)) }
        if (nativeSessions.snapshot().loadedModelName != name) loadModel(name)
    }

    private fun parseModelInfo(json: String): ModelInfo {
        val o = JSONObject(json)
        val cfg = o.optJSONObject("config") ?: JSONObject()
        return ModelInfo(
            name = o.optString("name", "model.gguf"),
            path = o.optString("path", ""),
            quantization = o.optString("quantization", "unknown"),
            vocabSize = o.optInt("vocab_size", 0),
            bos = if (o.isNull("bos")) null else o.optInt("bos"),
            eos = if (o.isNull("eos")) null else o.optInt("eos"),
            addBos = o.optBoolean("add_bos", false),
            weightBytes = o.optLong("weight_bytes", 0L),
            fileBytes = o.optLong("file_bytes", 0L),
            loadNs = o.optLong("load_ns", 0L),
            sha256 = if (o.isNull("sha256")) null else o.optString("sha256"),
            licenseName = if (o.isNull("license_name")) null else o.optString("license_name"),
            licenseLink = if (o.isNull("license_link")) null else o.optString("license_link"),
            dim = cfg.optInt("dim", 0),
            hiddenDim = cfg.optInt("hidden_dim", 0),
            nLayers = cfg.optInt("n_layers", 0),
            nHeads = cfg.optInt("n_heads", 0),
            nKvHeads = cfg.optInt("n_kv_heads", 0),
            maxSeqLen = cfg.optInt("max_seq_len", 512).coerceAtLeast(1),
            chatTemplate = o.optString("chat_template", "raw"),
            qwen35 = o.optBoolean("qwen35", false),
        )
    }

    private fun loadModel(name: String) {
        if (!modelsDir.resolve(name).exists()) {
            _state.update { it.copy(chat = it.chat.copy(error = "Model file not found: $name")) }
            return
        }
        loadJob?.cancel()
        val token = ++loadRequestId
        _state.update {
            it.copy(
                chat = it.chat.copy(
                    loadingModel = true,
                    error = null,
                    cancelled = false,
                    cancelOutcome = null,
                    cancelAssistantTokens = 0,
                    contextExhausted = false,
                    historyReset = false,
                ),
            )
        }
        loadJob = viewModelScope.launch(Dispatchers.IO) {
            val coroutineJob = coroutineContext[Job]
            try {
                val path = modelsDir.resolve(name).absolutePath
                val requestedBackend = _settings.value.backend
                val outcome = nativeSessions.loadModel(
                    path = path,
                    modelName = name,
                    requestedBackend = requestedBackend,
                    paramsForInfo = { infoJson ->
                        val info = parseModelInfo(infoJson)
                        val effective = clampSettingsToModel(info)
                        val ctx = effective.contextLen.coerceIn(1, info.maxSeqLen)
                        val workers = effective.workers.coerceAtLeast(1)
                        SessionParams(ctx, workers, effective.backend)
                    },
                    isCancelled = { token != loadRequestId || coroutineJob?.isActive != true },
                )
                if (token != loadRequestId) return@launch
                when (outcome) {
                    is LoadOutcome.Cancelled -> {
                        _state.update { it.copy(chat = it.chat.copy(loadingModel = false)) }
                    }
                    is LoadOutcome.Loaded -> {
                        prefs.edit().putString(PREF_LAST_MODEL, name).apply()
                        val sessionInfo = outcome.info
                        val info = parseModelInfo(sessionInfo.modelInfoJson)
                        val stats = JSONObject(sessionInfo.statsJson)
                        val runtimeBackend = sessionInfo.runtimeBackend
                        val runtimeProvenance = parseExecutionProvenance(stats)
                        val ctx = sessionInfo.config.contextLen
                        val workers = sessionInfo.config.workers
                        _state.update { st ->
                            st.copy(
                                chat = st.chat.copy(
                                    loadingModel = false,
                                    modelInfo = info,
                                    error = null,
                                    contextUsed = 0,
                                    contextLimit = ctx,
                                    prefillTokS = 0.0,
                                    decodeTokS = 0.0,
                                    ttftMs = 0.0,
                                    itlP50Ms = null,
                                    itlP95Ms = null,
                                    generated = 0,
                                    weightBytes = info.weightBytes,
                                    kvCacheBytes = stats.optLong("kv_cache_bytes", 0L),
                                    scratchBytes = stats.optLong("scratch_bytes", 0L),
                                    activeBackend = runtimeBackend,
                                    activeProvenance = runtimeProvenance,
                                    activeWorkers = workers,
                                    activeContextLen = ctx,
                                    sessionReady = true,
                                    sessionRebuildNeeded = false,
                                ),
                            )
                        }
                        if (pendingLicenseNoticeFor == name) {
                            pendingLicenseNoticeFor = null
                            val notice = ModelLicenses.resolve(getApplication(), info)
                            _state.update { it.copy(modelLicenseNotice = notice) }
                        }
                    }
                }
            } catch (t: Throwable) {
                if (token != loadRequestId) return@launch
                _state.update {
                    it.copy(
                        chat = it.chat.copy(
                            loadingModel = false,
                            selectedModel = nativeSessions.snapshot().loadedModelName ?: it.chat.selectedModel,
                            error = "Model load failed: ${t.message ?: t.javaClass.simpleName}",
                        ),
                    )
                }
                refreshSessionStatus()
            }
        }
    }

    fun importModel(uri: Uri, displayName: String?) {
        if (_state.value.chat.generating || _state.value.bench.running) {
            _state.update {
                it.copy(chat = it.chat.copy(error = "Stop the current run before importing a model"))
            }
            return
        }
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val resolver = getApplication<Application>().contentResolver
                var base = (displayName ?: "model.gguf").substringAfterLast('/')
                base = base.replace(Regex("[^A-Za-z0-9._-]"), "_")
                if (!base.endsWith(".gguf", ignoreCase = true)) base += ".gguf"
                if (base.isEmpty() || base == ".gguf") base = "model.gguf"
                var target = File(modelsDir, base)
                val stem = base.removeSuffix(".gguf")
                var i = 1
                while (target.exists()) {
                    target = File(modelsDir, "${stem}_$i.gguf")
                    i += 1
                }
                val tmp = File(modelsDir, ".import-${System.nanoTime()}.tmp")
                try {
                    val input = resolver.openInputStream(uri)
                        ?: throw IllegalStateException("cannot open selected file")
                    input.use { inp ->
                        tmp.outputStream().use { out -> inp.copyTo(out) }
                    }
                    if (tmp.length() == 0L) throw IllegalStateException("selected file is empty")
                    if (!tmp.renameTo(target)) throw IllegalStateException("cannot store model")
                } finally {
                    if (tmp.exists()) tmp.delete()
                }
                _state.update { st ->
                    val models = listModels()
                    st.copy(
                        chat = st.chat.copy(
                            models = models,
                            selectedModel = target.name,
                            error = null,
                        ),
                    )
                }
                pendingLicenseNoticeFor = target.name
                withContext(Dispatchers.Main) {
                    loadModel(target.name)
                }
            } catch (t: Throwable) {
                _state.update {
                    it.copy(
                        chat = it.chat.copy(
                            error = "Import failed: ${t.message ?: t.javaClass.simpleName}",
                        ),
                    )
                }
            }
        }
    }

    private fun optDoubleOrNull(o: JSONObject, key: String): Double? {
        if (!o.has(key) || o.isNull(key)) return null
        val v = o.optDouble(key, Double.NaN)
        return if (v.isFinite()) v else null
    }

    private fun optStringOrNull(o: JSONObject, key: String): String? {
        if (!o.has(key) || o.isNull(key)) return null
        val v = o.optString(key, "")
        return v.ifEmpty { null }
    }

    fun dismissChatError() {
        _state.update { it.copy(chat = it.chat.copy(error = null)) }
    }

    fun dismissModelLicense() {
        _state.update { it.copy(modelLicenseNotice = null) }
    }

    // ------------------------------------------------------------------ chat generation

    fun sendPrompt(text: String) {
        if (text.isBlank()) return
        val current = _state.value
        if (current.chat.generating) return
        if (current.chat.loadingModel) {
            _state.update { it.copy(chat = it.chat.copy(error = "Model is still loading")) }
            return
        }
        if (current.chat.selectedModel == null) {
            _state.update {
                it.copy(chat = it.chat.copy(error = "Import a GGUF model first (Chat → Import model)"))
            }
            return
        }
        _state.update { st ->
            st.copy(
                chat = st.chat.copy(
                    messages = st.chat.messages + ChatMessage("user", text),
                    streamingText = "",
                    streamingReasoning = "",
                    generating = true,
                    error = null,
                    cancelled = false,
                    cancelOutcome = null,
                    cancelAssistantTokens = 0,
                    contextExhausted = false,
                    historyReset = false,
                    generated = 0,
                    itlP50Ms = null,
                    itlP95Ms = null,
                ),
            )
        }
        val token = ++generateRequestId
        nativeSessions.armGeneration()
        val job = viewModelScope.launch(Dispatchers.Default) {
            var accumulated = ""
            var reasoning = ""
            try {
                coroutineContext.ensureActive()
                val selectedName = nativeSessions.snapshot().loadedModelName
                    ?: _state.value.chat.selectedModel
                    ?: throw IllegalStateException("No model selected. Import a GGUF model first.")
                val path = modelsDir.resolve(selectedName).absolutePath
                val initialSettings = _settings.value
                val snap = nativeSessions.snapshot()
                val infoJson = if (snap.modelLoaded && snap.modelInfoJson != null) {
                    snap.modelInfoJson!!
                } else {
                    val opened = nativeSessions.ensureModel(path, selectedName, initialSettings.backend)
                    val openedInfo = parseModelInfo(opened)
                    _state.update { it.copy(chat = it.chat.copy(modelInfo = openedInfo)) }
                    opened
                }
                val info = parseModelInfo(infoJson)
                coroutineContext.ensureActive()
                val settings = _settings.value
                // Applied per turn (like the TUI): a change takes effect
                // from the next turn and survives session rebuilds.
                val thinking = settings.thinking && info.qwen35
                val templateHistory = settings.templateHistory && info.qwen35
                val ctx = settings.contextLen.coerceIn(1, info.maxSeqLen)
                val workers = settings.workers.coerceAtLeast(1)
                val maxTokens = settings.maxNewTokens.coerceIn(1, info.maxSeqLen)
                var generatedSoFar = 0
                fun publishProgress(
                    ttftNs: Long,
                    prefillTokens: Int,
                    prefillNs: Long,
                    decodeTokens: Int,
                    decodeNs: Long,
                    position: Int,
                ) {
                    val prefillTokS =
                        if (prefillNs > 0) prefillTokens * 1e9 / prefillNs else 0.0
                    val decodeTokS =
                        if (decodeNs > 0) decodeTokens * 1e9 / decodeNs else 0.0
                    _state.update { st ->
                        val sample = decodeTokS.takeIf { it.isFinite() && it > 0.0 }
                        val history = if (sample != null) {
                            (st.system.decodeHistory + sample).takeLast(120)
                        } else {
                            st.system.decodeHistory
                        }
                        st.copy(
                            chat = st.chat.copy(
                                streamingText = accumulated,
                                streamingReasoning = reasoning,
                                prefillTokS = prefillTokS,
                                decodeTokS = decodeTokS,
                                ttftMs = ttftNs / 1e6,
                                contextUsed = position,
                                generated = generatedSoFar,
                            ),
                            system = st.system.copy(decodeHistory = history),
                        )
                    }
                }
                val outcome = nativeSessions.generate(
                    path = path,
                    modelName = selectedName,
                    params = SessionParams(ctx, workers, settings.backend),
                    thinking = thinking,
                    templateHistory = templateHistory,
                    prompt = text,
                    maxTokens = maxTokens,
                    temperature = settings.temperature,
                    topK = settings.topK,
                    topP = settings.topP,
                    seed = settings.seed,
                    stopAtEos = settings.stopAtEos,
                    callback = object : NativeEngine.TokenCallback {
                        override fun onToken(
                            tokenId: Int,
                            piece: String,
                            ttftNs: Long,
                            prefillTokens: Int,
                            prefillNs: Long,
                            decodeTokens: Int,
                            decodeNs: Long,
                            position: Int,
                        ) {
                            generatedSoFar += 1
                            accumulated += piece
                            publishProgress(ttftNs, prefillTokens, prefillNs, decodeTokens, decodeNs, position)
                        }

                        override fun onTokenPart(
                            tokenId: Int,
                            piece: String,
                            kind: Int,
                            ttftNs: Long,
                            prefillTokens: Int,
                            prefillNs: Long,
                            decodeTokens: Int,
                            decodeNs: Long,
                            position: Int,
                        ) {
                            generatedSoFar += 1
                            if (kind == NativeBridge.PART_REASONING) reasoning += piece
                            publishProgress(ttftNs, prefillTokens, prefillNs, decodeTokens, decodeNs, position)
                        }
                    },
                    onSessionChanged = { sessionInfo -> applySessionChanged(sessionInfo) },
                )
                val statsJson = outcome.statsJson
                val stats = JSONObject(statsJson)
                val runtimeProvenance = parseExecutionProvenance(stats)
                _state.update { st ->
                    val chat = st.chat
                    val cancelled = stats.optBoolean("cancelled", false)
                    val outcome = optStringOrNull(stats, "cancel_outcome")
                    val cancelTokens = stats.optInt("cancel_assistant_tokens", 0)
                    var messages = chat.messages
                    when {
                        outcome == "rolled_back" -> {
                            // Conversation::cancel rolled the whole turn back
                            // to the previous boundary: grey out the prompt
                            // that was never committed to the KV cache.
                            messages = messages.mapIndexed { index, message ->
                                if (index == messages.lastIndex && message.role == "user") {
                                    message.copy(unsent = true)
                                } else {
                                    message
                                }
                            }
                        }
                        accumulated.isNotEmpty() || reasoning.isNotEmpty() -> {
                            val label = if (outcome == "committed_partial") {
                                "CANCELLED — KEPT $cancelTokens TOKENS"
                            } else {
                                null
                            }
                            messages = messages + ChatMessage(
                                role = "assistant",
                                text = accumulated,
                                label = label,
                                reasoning = reasoning.ifEmpty { null },
                            )
                        }
                    }
                    st.copy(
                        chat = chat.copy(
                            messages = messages,
                            streamingText = "",
                            streamingReasoning = "",
                            generating = false,
                            cancelled = cancelled,
                            cancelOutcome = outcome,
                            cancelAssistantTokens = cancelTokens,
                            contextExhausted = stats.optBoolean("context_exhausted", false),
                            historyReset = stats.optBoolean("history_reset", false),
                            prefillTokS = stats.optDouble("prefill_tok_s", 0.0),
                            decodeTokS = stats.optDouble("decode_tok_s", 0.0),
                            ttftMs = stats.optLong("ttft_ns", 0L) / 1e6,
                            itlP50Ms = optDoubleOrNull(stats, "itl_p50_ms"),
                            itlP95Ms = optDoubleOrNull(stats, "itl_p95_ms"),
                            contextUsed = stats.optInt("position", chat.contextUsed),
                            contextLimit = stats.optInt("context_len", chat.contextLimit),
                            generated = stats.optInt("generated", 0),
                            kvCacheBytes = stats.optLong("kv_cache_bytes", chat.kvCacheBytes),
                            scratchBytes = stats.optLong("scratch_bytes", chat.scratchBytes),
                            weightBytes = stats.optLong("weight_bytes", chat.weightBytes),
                            activeProvenance = runtimeProvenance,
                        ),
                    )
                }
                // Between turns, and only if the choice asks for it.
                if (_state.value.context.consent) {
                    withContext(Dispatchers.IO) {
                        sessions.checkpoint(_state.value.chat.messages)
                        publishSessions()
                    }
                }
            } catch (_: GenerationCancelledException) {
                _state.update { st ->
                    st.copy(
                        chat = st.chat.copy(
                            streamingText = "",
                            streamingReasoning = "",
                            generating = false,
                            cancelled = true,
                            cancelOutcome = null,
                            cancelAssistantTokens = 0,
                        ),
                    )
                }
            } catch (t: Throwable) {
                _state.update { st ->
                    val chat = st.chat
                    val messages = if (accumulated.isNotEmpty() || reasoning.isNotEmpty()) {
                        chat.messages + ChatMessage(
                            "assistant",
                            accumulated,
                            reasoning = reasoning.ifEmpty { null },
                        )
                    } else {
                        chat.messages
                    }
                    st.copy(
                        chat = chat.copy(
                            messages = messages,
                            streamingText = "",
                            streamingReasoning = "",
                            generating = false,
                            error = "Generation failed: ${t.message ?: t.javaClass.simpleName}",
                        ),
                    )
                }
                refreshSessionStatus()
            } finally {
                if (token == generateRequestId) generateJob = null
            }
        }
        generateJob = job
    }

    private fun applySessionChanged(sessionInfo: org.baremetal.llm.engine.SessionInfo) {
        val stats = JSONObject(sessionInfo.statsJson)
        val runtimeProvenance = parseExecutionProvenance(stats)
        val ctx = sessionInfo.config.contextLen
        val workers = sessionInfo.config.workers
        _state.update { st ->
            st.copy(
                chat = st.chat.copy(
                    contextUsed = 0,
                    contextLimit = ctx,
                    activeBackend = sessionInfo.runtimeBackend,
                    activeProvenance = runtimeProvenance,
                    activeWorkers = workers,
                    activeContextLen = ctx,
                    sessionReady = true,
                    sessionRebuildNeeded = false,
                    prefillTokS = 0.0,
                    decodeTokS = 0.0,
                    ttftMs = 0.0,
                    itlP50Ms = null,
                    itlP95Ms = null,
                    generated = 0,
                    cancelled = false,
                    cancelOutcome = null,
                    cancelAssistantTokens = 0,
                    contextExhausted = false,
                    historyReset = false,
                    kvCacheBytes = stats.optLong("kv_cache_bytes", st.chat.kvCacheBytes),
                    scratchBytes = stats.optLong("scratch_bytes", st.chat.scratchBytes),
                    weightBytes = stats.optLong("weight_bytes", st.chat.weightBytes),
                ),
            )
        }
    }

    fun stopGeneration() {
        runCatching { nativeSessions.cancel() }
    }

    /** New conversation: clears messages and resets the KV cache. */
    fun resetChat() {
        if (_state.value.chat.generating) return
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val statsJson = nativeSessions.reset()
                if (statsJson != null) {
                    val stats = JSONObject(statsJson)
                    val runtimeProvenance = parseExecutionProvenance(stats)
                    _state.update { st ->
                        st.copy(
                            chat = st.chat.copy(
                                messages = emptyList(),
                                streamingText = "",
                                error = null,
                                cancelled = false,
                                cancelOutcome = null,
                                cancelAssistantTokens = 0,
                                contextExhausted = false,
                                historyReset = false,
                                prefillTokS = 0.0,
                                decodeTokS = 0.0,
                                ttftMs = 0.0,
                                itlP50Ms = null,
                                itlP95Ms = null,
                                contextUsed = 0,
                                generated = 0,
                                kvCacheBytes = stats.optLong("kv_cache_bytes", 0L),
                                scratchBytes = stats.optLong("scratch_bytes", 0L),
                                activeProvenance = runtimeProvenance,
                            ),
                        )
                    }
                } else {
                    _state.update {
                        it.copy(
                            chat = it.chat.copy(
                                messages = emptyList(),
                                streamingText = "",
                                error = null,
                                cancelled = false,
                                cancelOutcome = null,
                                cancelAssistantTokens = 0,
                                contextExhausted = false,
                                historyReset = false,
                                prefillTokS = 0.0,
                                decodeTokS = 0.0,
                                ttftMs = 0.0,
                                itlP50Ms = null,
                                itlP95Ms = null,
                                contextUsed = 0,
                                generated = 0,
                            ),
                        )
                    }
                }
            } catch (t: Throwable) {
                _state.update {
                    it.copy(
                        chat = it.chat.copy(
                            error = "Reset failed: ${t.message ?: t.javaClass.simpleName}",
                        ),
                    )
                }
            }
        }
    }

    /**
     * Explicit session rebuild with the current settings. The replacement is
     * allocated before the old session is released; on failure the previous
     * working session is retained and an error is reported.
     */
    fun rebuildSessionNow() {
        val st = _state.value
        if (st.chat.generating || st.bench.running) {
            _state.update { it.copy(chat = it.chat.copy(error = "Stop the current run before rebuilding the session")) }
            return
        }
        if (st.chat.loadingModel) {
            _state.update { it.copy(chat = it.chat.copy(error = "Model is still loading")) }
            return
        }
        viewModelScope.launch(Dispatchers.IO) {
            try {
                coroutineContext.ensureActive()
                val selected = nativeSessions.snapshot().loadedModelName
                    ?: _state.value.chat.selectedModel
                    ?: throw IllegalStateException("No model selected. Import a GGUF model first.")
                val path = modelsDir.resolve(selected).absolutePath
                val s = _settings.value
                val snap = nativeSessions.snapshot()
                val infoJson = if (snap.modelLoaded && snap.modelInfoJson != null) {
                    snap.modelInfoJson!!
                } else {
                    val opened = nativeSessions.ensureModel(path, selected, s.backend)
                    val openedInfo = parseModelInfo(opened)
                    _state.update { it.copy(chat = it.chat.copy(modelInfo = openedInfo)) }
                    opened
                }
                val info = parseModelInfo(infoJson)
                val ctx = s.contextLen.coerceIn(1, info.maxSeqLen)
                val workers = s.workers.coerceAtLeast(1)
                val sessionInfo = nativeSessions.rebuildSession(path, selected, ctx, workers, s.backend)
                val stats = JSONObject(sessionInfo.statsJson)
                val runtimeBackend = sessionInfo.runtimeBackend
                val runtimeProvenance = parseExecutionProvenance(stats)
                _state.update { state ->
                    state.copy(
                        chat = state.chat.copy(
                            error = null,
                            contextUsed = 0,
                            contextLimit = ctx,
                            activeBackend = runtimeBackend,
                            activeProvenance = runtimeProvenance,
                            activeWorkers = workers,
                            activeContextLen = ctx,
                            sessionReady = true,
                            sessionRebuildNeeded = false,
                            prefillTokS = 0.0,
                            decodeTokS = 0.0,
                            ttftMs = 0.0,
                            itlP50Ms = null,
                            itlP95Ms = null,
                            generated = 0,
                            cancelled = false,
                            cancelOutcome = null,
                            cancelAssistantTokens = 0,
                            contextExhausted = false,
                            historyReset = false,
                            kvCacheBytes = stats.optLong("kv_cache_bytes", state.chat.kvCacheBytes),
                            scratchBytes = stats.optLong("scratch_bytes", state.chat.scratchBytes),
                            weightBytes = stats.optLong("weight_bytes", state.chat.weightBytes),
                        ),
                    )
                }
            } catch (t: Throwable) {
                _state.update {
                    it.copy(
                        chat = it.chat.copy(
                            error = "Session rebuild failed (previous session retained): " +
                                (t.message ?: t.javaClass.simpleName),
                        ),
                    )
                }
                refreshSessionStatus()
            }
        }
    }

    // ------------------------------------------------------------------ system telemetry

    private fun readProcessRss(): Long? = try {
        val statm = File("/proc/self/statm").readText().trim().split(Regex("\\s+"))
        val residentPages = statm.getOrNull(1)?.toLongOrNull() ?: return null
        val pageSize = Os.sysconf(OsConstants._SC_PAGESIZE)
        if (residentPages <= 0L || pageSize <= 0L) null else residentPages * pageSize
    } catch (_: Throwable) {
        null
    }

    /**
     * One telemetry poll for the System screen: native shared-telemetry
     * snapshot (engine metrics + CountingAlloc + sysfs CPU frequency),
     * platform thermal status/battery temp and process RSS (kept separate
     * from engine metrics, labelled not comparable in the UI).
     */
    fun refreshTelemetry() {
        if (telemetryJob?.isActive == true) return
        telemetryJob = viewModelScope.launch(Dispatchers.IO) {
            try {
                val json = nativeSessions.metrics()
                val snapshot = parseTelemetry(json)
                val app = getApplication<Application>()
                val thermal = BenchRunner.thermalStatus(app).let { if (it >= 0) it else null }
                val battery = BenchRunner.batteryTempMillicelsius(app).let { if (it >= 0) it else null }
                val rss = readProcessRss()
                _state.update { st ->
                    st.copy(
                        system = st.system.copy(
                            metrics = snapshot,
                            thermalStatus = thermal,
                            batteryTempMc = battery,
                            processRssBytes = rss,
                            lastUpdatedMs = System.currentTimeMillis(),
                            error = null,
                        ),
                    )
                }
            } catch (t: Throwable) {
                _state.update {
                    it.copy(
                        system = it.system.copy(
                            error = "Telemetry error: ${t.message ?: t.javaClass.simpleName}",
                        ),
                    )
                }
            } finally {
                telemetryJob = null
            }
        }
    }

    // ------------------------------------------------------------------ benchmark

    fun runBenchmark() {
        val st = _state.value
        if (st.bench.running || st.chat.generating) return
        if (st.chat.loadingModel) {
            _state.update { it.copy(bench = it.bench.copy(error = "Model is still loading")) }
            return
        }
        val selected = st.chat.selectedModel
        if (selected == null) {
            _state.update {
                it.copy(bench = it.bench.copy(error = "Import a GGUF model before running a benchmark"))
            }
            return
        }
        val settings = _settings.value
        _state.update {
            it.copy(
                bench = it.bench.copy(
                    running = true,
                    status = "Running headless benchmark (no UI updates during run)…",
                    error = null,
                    exportMessage = null,
                ),
            )
        }
        benchmarkJob = viewModelScope.launch(Dispatchers.Default) {
            try {
                coroutineContext.ensureActive()
                val name = nativeSessions.snapshot().loadedModelName ?: selected
                val path = modelsDir.resolve(name).absolutePath
                val snap = nativeSessions.snapshot()
                val infoJson = if (snap.modelLoaded && snap.modelInfoJson != null) {
                    snap.modelInfoJson!!
                } else {
                    val opened = nativeSessions.ensureModel(path, name, settings.backend)
                    val openedInfo = parseModelInfo(opened)
                    _state.update { it.copy(chat = it.chat.copy(modelInfo = openedInfo)) }
                    opened
                }
                val info = parseModelInfo(infoJson)
                val ctx = settings.contextLen.coerceIn(1, info.maxSeqLen)
                val app = getApplication<Application>()
                val thermalStart = BenchRunner.thermalStatus(app)
                val emulator = BenchRunner.isEmulator()
                val json = nativeSessions.withModelForBenchmark(path, name, settings.backend) { mh ->
                    BenchRunner.run(
                        app,
                        mh,
                        NativeBenchRequest(
                            contextLen = ctx,
                            workers = settings.workers.coerceAtLeast(1),
                            backend = settings.backend,
                            promptTokens = settings.promptTokens.coerceAtLeast(1),
                            outputTokens = settings.outputTokens.coerceAtLeast(1),
                            warmupRuns = settings.warmupRuns.coerceAtLeast(0),
                            measuredRuns = settings.measuredRuns.coerceAtLeast(1),
                            temperature = settings.temperature,
                            topK = settings.topK,
                            topP = settings.topP,
                            seed = settings.seed,
                            stopAtEos = settings.stopAtEos,
                        ),
                    )
                }
                val thermalEnd = BenchRunner.thermalStatus(app)
                val record = JSONObject(json)
                val recordProvenance = parseExecutionProvenance(record)
                if (!record.isNull("failure")) {
                    val failure = record.optString("failure", "benchmark failed")
                    if (failure == "cancelled") {
                        _state.update {
                            it.copy(
                                bench = it.bench.copy(
                                    running = false,
                                    status = "Benchmark cancelled.",
                                    error = null,
                                ),
                            )
                        }
                        return@launch
                    }
                    throw IllegalStateException(failure)
                }
                val now = System.currentTimeMillis()
                val fileName = "benchmark-$now"
                val metaJson = JSONObject()
                    .put("timestamp_ms", now)
                    .put("thermal_status_start", thermalStart)
                    .put("thermal_status_end", thermalEnd)
                    .put("is_emulator", emulator)
                    .toString()
                withContext(Dispatchers.IO) {
                    val recordFile = resultsDir.resolve("$fileName.json")
                    val metaFile = resultsDir.resolve("$fileName.meta.json")
                    recordFile.writeText(json)
                    metaFile.writeText(metaJson)
                    if (!recordFile.exists() || recordFile.length() == 0L) {
                        throw IllegalStateException("cannot persist result file ${recordFile.absolutePath}")
                    }
                }
                val entry = parseHistoryEntry(fileName, now, json, metaJson).copy(provenance = recordProvenance)
                _state.update { state ->
                    state.copy(
                        bench = state.bench.copy(
                            running = false,
                            status = null,
                            error = null,
                            lastResultJson = json,
                            lastSummary = entry.summary,
                            lastEntry = entry,
                            history = listOf(entry) +
                                state.bench.history.filter { it.fileName != fileName },
                        ),
                    )
                }
            } catch (t: Throwable) {
                val detail = t.message?.let { "${t.javaClass.simpleName}: $it" } ?: t.javaClass.simpleName
                _state.update {
                    it.copy(
                        bench = it.bench.copy(
                            running = false,
                            status = null,
                            error = "Benchmark failed: $detail",
                        ),
                    )
                }
            } finally {
                benchmarkJob = null
                refreshSessionStatus()
            }
        }
    }

    fun cancelBenchmark() {
        viewModelScope.launch(Dispatchers.IO) {
            runCatching { NativeBridge.nativeCancelBenchmark() }
        }
    }

    private fun refreshHistory() {
        viewModelScope.launch(Dispatchers.IO) {
            val entries = mutableListOf<HistoryEntry>()
            val files = resultsDir.listFiles { f ->
                f.isFile && f.name.startsWith("benchmark-") && f.name.endsWith(".json") &&
                    !f.name.endsWith(".meta.json")
            } ?: emptyArray()
            files.sortedByDescending { it.name }.take(50).forEach { file ->
                try {
                    val base = file.name.removeSuffix(".json")
                    val metaFile = resultsDir.resolve("$base.meta.json")
                    val meta = if (metaFile.exists()) metaFile.readText() else null
                    val ts = base.removePrefix("benchmark-").toLongOrNull()
                        ?: file.lastModified()
                    entries += parseHistoryEntry(base, ts, file.readText(), meta)
                } catch (_: Throwable) {
                    // Ignore unreadable/partial result files.
                }
            }
            _state.update { it.copy(bench = it.bench.copy(history = entries)) }
        }
    }

    fun prepareExport(entry: HistoryEntry, csv: Boolean): String {
        val name = if (csv) "${entry.fileName}.csv" else "${entry.fileName}.json"
        val content = if (csv) buildCsv(entry) else entry.recordJson
        pendingExport = Pair(name, content)
        return name
    }

    fun completeExport(uri: Uri) {
        val pending = pendingExport ?: return
        pendingExport = null
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val resolver = getApplication<Application>().contentResolver
                val bytes = pending.second.toByteArray(Charsets.UTF_8)
                resolver.openOutputStream(uri)?.use { out ->
                    out.write(bytes)
                    out.flush()
                } ?: throw IllegalStateException("cannot open output document")
                val readBack = ExportVerification.readBack(resolver, uri)
                if (!ExportVerification.matches(bytes, readBack)) {
                    throw IllegalStateException(
                        "written file did not verify (read back ${readBack?.size ?: 0} of ${bytes.size} bytes)",
                    )
                }
                _state.update {
                    it.copy(
                        bench = it.bench.copy(
                            exportMessage = "Exported and verified ${pending.first} (${bytes.size} bytes)",
                        ),
                    )
                }
            } catch (t: Throwable) {
                _state.update {
                    it.copy(
                        bench = it.bench.copy(
                            exportMessage = "Export failed: ${t.message ?: t.javaClass.simpleName}",
                        ),
                    )
                }
            }
        }
    }

    fun dismissBenchError() {
        _state.update { it.copy(bench = it.bench.copy(error = null)) }
    }

    fun dismissSystemError() {
        _state.update { it.copy(system = it.system.copy(error = null)) }
    }

    // ------------------------------------------------------------------ lifecycle

    override fun onCleared() {
        val gen = generateJob
        val bench = benchmarkJob
        val load = loadJob
        val telemetry = telemetryJob
        generateRequestId++
        loadRequestId++
        gen?.cancel()
        bench?.cancel()
        load?.cancel()
        telemetry?.cancel()
        Thread({
            runBlocking {
                runCatching { NativeBridge.nativeCancelBenchmark() }
                runCatching { nativeSessions.destroy() }
                listOfNotNull(gen, bench, load).forEach { job -> runCatching { job.join() } }
            }
        }, "bmllm-native-cleanup").start()
        super.onCleared()
    }

    /** Low-memory callback: native handles are released only by [onCleared], never here. */
    fun onLowMemory() {
        nativeSessions.onLowMemory()
    }
}

/** SharedPreferences key: file name of the model last loaded successfully. */
private const val PREF_LAST_MODEL = "last_model"
