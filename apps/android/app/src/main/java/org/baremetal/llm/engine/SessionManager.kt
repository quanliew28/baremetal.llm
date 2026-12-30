package org.baremetal.llm.engine

import org.json.JSONObject
import java.util.concurrent.locks.Condition
import java.util.concurrent.locks.ReentrantLock
import java.util.concurrent.locks.ReentrantReadWriteLock

/**
 * Minimal native surface needed by [SessionManager]. The Android app uses
 * [JniNativeEngine]; JVM tests substitute a fake that tracks every handle.
 */
interface NativeEngine {
    interface TokenCallback {
        fun onToken(
            tokenId: Int,
            piece: String,
            ttftNs: Long,
            prefillTokens: Int,
            prefillNs: Long,
            decodeTokens: Int,
            decodeNs: Long,
            position: Int,
        )

        fun onTokenPart(
            tokenId: Int,
            piece: String,
            kind: Int,
            ttftNs: Long,
            prefillTokens: Int,
            prefillNs: Long,
            decodeTokens: Int,
            decodeNs: Long,
            position: Int,
        )
    }

    fun openModelWithBackend(path: String, backend: String): Long
    fun freeModel(handle: Long)
    fun modelInfo(handle: Long): String
    fun createSession(model: Long, contextLen: Int, workers: Int, backend: String): Long
    fun freeSession(handle: Long)
    fun stats(session: Long): String
    fun generate(
        session: Long,
        prompt: String,
        maxTokens: Int,
        temperature: Float,
        topK: Int,
        topP: Float,
        seed: Long,
        stopAtEos: Boolean,
        callback: TokenCallback,
    ): String

    fun cancel(handle: Long)
    fun setThinking(session: Long, enabled: Boolean)
    fun setTemplateHistory(session: Long, enabled: Boolean)
    fun reset(session: Long)
    fun metrics(session: Long): String

    fun openContextSession(
        model: Long,
        contextLen: Int,
        workers: Int,
        backend: String,
        options: ContextOptions,
    ): Long = throw UnsupportedOperationException("context choices are not supported")

    fun applyContext(session: Long, contextLen: Int, options: ContextOptions): String =
        throw UnsupportedOperationException("context choices are not supported")

    fun forgetContext(session: Long) = reset(session)

    fun saveSession(session: Long, chat: String, options: ContextOptions, onlyIfDue: Boolean): String =
        throw UnsupportedOperationException("saved sessions are not supported")

    fun restoreSession(session: Long, id: String, options: ContextOptions): String =
        throw UnsupportedOperationException("saved sessions are not supported")

    fun listSessions(filesDir: String): String = "[]"

    fun deleteSession(filesDir: String, id: String): Unit =
        throw UnsupportedOperationException("saved sessions are not supported")

    fun contextPanel(
        model: Long,
        session: Long,
        contextLen: Int,
        backend: String,
        options: ContextOptions,
    ): String = throw UnsupportedOperationException("context choices are not supported")
}

/** What the app knows of a context choice; no choice leaves sessions as they were. */
data class ContextOptions(
    val choice: String = "",
    val filesDir: String = "",
    val experimental: Boolean = false,
    val consent: Boolean = false,
    val freeStorage: Long = 0L,
)

private const val DESTROY_RECANCEL_NS = 50_000_000L

/** Interval at which a Stop is delivered again until the turn has ended. */
private const val STOP_RESEND_MS = 50L

/** Name of the daemon thread that repeats a Stop until its turn ends. */
const val STOP_RESEND_THREAD_NAME = "bmllm-stop-resend"

/** Delegates [NativeEngine] to the process-wide JNI declarations. */
object JniNativeEngine : NativeEngine {
    override fun openModelWithBackend(path: String, backend: String): Long =
        NativeBridge.nativeOpenModelWithBackend(path, backend)

    override fun freeModel(handle: Long) = NativeBridge.nativeFreeModel(handle)

    override fun modelInfo(handle: Long): String = NativeBridge.nativeModelInfo(handle)

    override fun createSession(model: Long, contextLen: Int, workers: Int, backend: String): Long =
        NativeBridge.nativeCreateSession(model, contextLen, workers, backend)

    override fun freeSession(handle: Long) = NativeBridge.nativeFreeSession(handle)

    override fun stats(session: Long): String = NativeBridge.nativeStats(session)

    override fun generate(
        session: Long,
        prompt: String,
        maxTokens: Int,
        temperature: Float,
        topK: Int,
        topP: Float,
        seed: Long,
        stopAtEos: Boolean,
        callback: NativeEngine.TokenCallback,
    ): String = NativeBridge.nativeGenerate(
        session,
        prompt,
        maxTokens,
        temperature,
        topK,
        topP,
        seed,
        stopAtEos,
        object : NativeBridge.TokenCallback {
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
                callback.onToken(
                    tokenId,
                    piece,
                    ttftNs,
                    prefillTokens,
                    prefillNs,
                    decodeTokens,
                    decodeNs,
                    position,
                )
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
                callback.onTokenPart(
                    tokenId,
                    piece,
                    kind,
                    ttftNs,
                    prefillTokens,
                    prefillNs,
                    decodeTokens,
                    decodeNs,
                    position,
                )
            }
        },
    )

    override fun cancel(handle: Long) = NativeBridge.nativeCancel(handle)

    override fun setThinking(session: Long, enabled: Boolean) =
        NativeBridge.nativeSetThinking(session, enabled)

    override fun setTemplateHistory(session: Long, enabled: Boolean) =
        NativeBridge.nativeSetTemplateHistory(session, enabled)

    override fun reset(session: Long) = NativeBridge.nativeReset(session)

    override fun metrics(session: Long): String = NativeBridge.nativeMetrics(session)

    override fun openContextSession(
        model: Long,
        contextLen: Int,
        workers: Int,
        backend: String,
        options: ContextOptions,
    ): Long = NativeBridge.nativeOpenContextSession(
        model,
        contextLen,
        workers,
        backend,
        options.choice,
        options.filesDir,
        options.experimental,
        options.consent,
        options.freeStorage,
    )

    override fun applyContext(session: Long, contextLen: Int, options: ContextOptions): String =
        NativeBridge.nativeApplyContext(
            session,
            contextLen,
            options.choice,
            options.filesDir,
            options.experimental,
            options.consent,
            options.freeStorage,
        )

    override fun forgetContext(session: Long) = NativeBridge.nativeForgetContext(session)

    override fun saveSession(
        session: Long,
        chat: String,
        options: ContextOptions,
        onlyIfDue: Boolean,
    ): String = NativeBridge.nativeSaveSession(
        session,
        chat,
        options.filesDir,
        options.consent,
        onlyIfDue,
    )

    override fun restoreSession(session: Long, id: String, options: ContextOptions): String =
        NativeBridge.nativeRestoreSession(
            session,
            id,
            options.filesDir,
            options.experimental,
            options.consent,
            options.freeStorage,
        )

    override fun listSessions(filesDir: String): String = NativeBridge.nativeListSessions(filesDir)

    override fun deleteSession(filesDir: String, id: String) =
        NativeBridge.nativeDeleteSession(filesDir, id)

    override fun contextPanel(
        model: Long,
        session: Long,
        contextLen: Int,
        backend: String,
        options: ContextOptions,
    ): String = NativeBridge.nativeContextPanel(
        model,
        session,
        contextLen,
        backend,
        options.choice,
        options.filesDir,
        options.experimental,
        options.consent,
        options.freeStorage,
    )
}

data class SessionParams(
    val contextLen: Int,
    val workers: Int,
    val backend: String,
)

data class SessionConfig(
    val modelName: String,
    val contextLen: Int,
    val workers: Int,
    val backend: String,
)

data class SessionInfo(
    val modelInfoJson: String,
    val statsJson: String,
    val config: SessionConfig,
    val runtimeBackend: String,
)

sealed class LoadOutcome {
    data class Loaded(val info: SessionInfo) : LoadOutcome()
    object Cancelled : LoadOutcome()
}

data class GenerationOutcome(
    val statsJson: String,
    val info: SessionInfo,
    val sessionChanged: Boolean,
)

class GenerationCancelledException : RuntimeException("generation cancelled before it started")

data class ManagerSnapshot(
    val modelLoaded: Boolean = false,
    val sessionReady: Boolean = false,
    val loadedModelName: String? = null,
    val modelBackend: String? = null,
    val modelInfoJson: String? = null,
    val sessionConfig: SessionConfig? = null,
    val runtimeBackend: String = "",
    val destroyed: Boolean = false,
)

/**
 * Owns every native model/session handle and serializes their use and release.
 *
 * Handle fields are read and freed under one read/write lock: model/session
 * calls take the shared side, while replacement and teardown take the
 * exclusive side. A generation runs its whole native call under the shared
 * side; cancel also uses the shared side, so it can interrupt an in-flight
 * generation without waiting for teardown. Teardown first marks the manager
 * destroyed and cancels the active generation, then waits for that generation
 * to return before taking the exclusive side to free each handle exactly once.
 */
class SessionManager @JvmOverloads constructor(
    private val native: NativeEngine,
    /** Test-only delay hook for the Stop resender; defaults to a real sleep. */
    private val stopResendDelay: (Long) -> Unit = { Thread.sleep(it) },
    /** Test-only seam invoked after cancel() captures its turn, before delivery. */
    private val afterCancelCapture: (() -> Unit)? = null,
    /** The stored context choice, read when a session is opened. */
    private val contextOptions: () -> ContextOptions = { ContextOptions() },
) {
    private val stateLock = ReentrantLock()
    private val generationCondition: Condition = stateLock.newCondition()
    private val handleLock = ReentrantReadWriteLock()

    private var modelHandle = 0L
    private var sessionHandle = 0L
    private var loadedModelName: String? = null
    private var modelBackend: String? = null
    private var modelInfoJson: String? = null
    private var sessionConfig: SessionConfig? = null
    private var runtimeBackend: String = ""

    @Volatile
    private var generatingActive = false

    @Volatile
    private var cancelRequested = false

    @Volatile
    private var generationArmed = false

    /** Incremented for every turn, so a resender never outlives its turn. */
    @Volatile
    private var turnId = 0L

    /** Turn that already has a Stop resender; guarded by [resendLock]. */
    private var resendTurn = 0L
    private val resendLock = Any()

    @Volatile
    private var destroyed = false

    @Volatile
    private var snapshot = ManagerSnapshot()

    fun snapshot(): ManagerSnapshot = snapshot

    fun isGenerating(): Boolean = generatingActive

    /**
     * Marks a turn as queued by the UI so a Stop pressed before the worker
     * thread enters [generate] is remembered and consumed by that turn.
     */
    fun armGeneration() {
        stateLock.lock()
        try {
            if (!generatingActive) {
                cancelRequested = false
                generationArmed = true
            }
        } finally {
            stateLock.unlock()
        }
    }

    private fun publishSnapshot() {
        snapshot = ManagerSnapshot(
            modelLoaded = modelHandle != 0L,
            sessionReady = sessionHandle != 0L,
            loadedModelName = loadedModelName,
            modelBackend = modelBackend,
            modelInfoJson = modelInfoJson,
            sessionConfig = sessionConfig,
            runtimeBackend = runtimeBackend,
            destroyed = destroyed,
        )
    }

    private fun backendFromStats(statsJson: String, requested: String): String {
        val backend = JSONObject(statsJson).optString("backend", requested)
        return backend.ifEmpty { requested }
    }

    private fun openModelChecked(path: String, backend: String): Long {
        val handle = native.openModelWithBackend(path, backend)
        if (handle == 0L) {
            throw IllegalStateException("nativeOpenModelWithBackend returned a null handle")
        }
        return handle
    }

    private fun createSessionChecked(model: Long, params: SessionParams): Long {
        val options = contextOptions()
        val handle = if (options.choice.isEmpty()) {
            native.createSession(model, params.contextLen, params.workers, params.backend)
        } else {
            native.openContextSession(model, params.contextLen, params.workers, params.backend, options)
        }
        if (handle == 0L) {
            throw IllegalStateException("nativeCreateSession returned a null handle")
        }
        return handle
    }

    // All helpers below require stateLock and handleLock.writeLock (unless noted).

    private fun freeSessionFieldsLocked() {
        val handle = sessionHandle
        sessionHandle = 0L
        sessionConfig = null
        runtimeBackend = ""
        if (handle != 0L) {
            runCatching { native.freeSession(handle) }
        }
    }

    private fun freeModelFieldsLocked() {
        freeSessionFieldsLocked()
        val handle = modelHandle
        modelHandle = 0L
        loadedModelName = null
        modelBackend = null
        modelInfoJson = null
        if (handle != 0L) {
            runCatching { native.freeModel(handle) }
        }
    }

    private fun freeLocalHandles(model: Long, session: Long) {
        if (session != 0L) runCatching { native.freeSession(session) }
        if (model != 0L) runCatching { native.freeModel(model) }
    }

    private fun ensureSessionLocked(
        path: String,
        modelName: String,
        params: SessionParams,
    ): Pair<SessionInfo, Boolean> {
        var newModel = 0L
        var newSession = 0L
        try {
            val modelReplaced = modelHandle == 0L ||
                loadedModelName != modelName ||
                modelBackend != params.backend
            val infoForModel: String
            val targetModel: Long
            if (modelReplaced) {
                newModel = openModelChecked(path, params.backend)
                infoForModel = native.modelInfo(newModel)
                targetModel = newModel
            } else {
                targetModel = modelHandle
                val cached = modelInfoJson
                infoForModel = cached ?: native.modelInfo(targetModel)
            }
            val desired = SessionConfig(modelName, params.contextLen, params.workers, params.backend)
            if (!modelReplaced && sessionHandle != 0L && sessionConfig == desired) {
                return Pair(
                    SessionInfo(
                        modelInfoJson = infoForModel,
                        statsJson = "",
                        config = desired,
                        runtimeBackend = runtimeBackend,
                    ),
                    false,
                )
            }
            newSession = createSessionChecked(targetModel, params)
            val stats = native.stats(newSession)
            val runtime = backendFromStats(stats, params.backend)
            // Commit only after the replacement model/session exist.
            freeSessionFieldsLocked()
            if (modelReplaced) {
                freeModelFieldsLocked()
                modelHandle = newModel
                loadedModelName = modelName
                modelBackend = params.backend
                modelInfoJson = infoForModel
                newModel = 0L
            } else {
                modelInfoJson = infoForModel
            }
            sessionHandle = newSession
            sessionConfig = desired
            runtimeBackend = runtime
            newSession = 0L
            publishSnapshot()
            return Pair(SessionInfo(infoForModel, stats, desired, runtime), true)
        } catch (t: Throwable) {
            freeLocalHandles(newModel, newSession)
            throw t
        }
    }

    /**
     * Opens a model if none is loaded (or replaces one loaded for another
     * backend) and returns its model-info JSON. Existing sessions tied to a
     * replaced model are released only after the replacement exists.
     */
    fun ensureModel(path: String, modelName: String, backend: String): String {
        stateLock.lock()
        try {
            if (destroyed) throw IllegalStateException("session manager destroyed")
            if (generatingActive) throw IllegalStateException("cannot load a model while generating")
            handleLock.writeLock().lock()
            var newModel = 0L
            try {
                if (modelHandle != 0L &&
                    loadedModelName == modelName &&
                    modelBackend == backend &&
                    modelInfoJson != null
                ) {
                    return modelInfoJson!!
                }
                newModel = openModelChecked(path, backend)
                val info = native.modelInfo(newModel)
                freeSessionFieldsLocked()
                freeModelFieldsLocked()
                modelHandle = newModel
                loadedModelName = modelName
                modelBackend = backend
                modelInfoJson = info
                newModel = 0L
                publishSnapshot()
                return info
            } catch (t: Throwable) {
                if (newModel != 0L) {
                    runCatching { native.freeModel(newModel) }
                    newModel = 0L
                }
                throw t
            } finally {
                handleLock.writeLock().unlock()
            }
        } finally {
            stateLock.unlock()
        }
    }

    fun loadModel(
        path: String,
        modelName: String,
        requestedBackend: String,
        paramsForInfo: (modelInfoJson: String) -> SessionParams,
        isCancelled: () -> Boolean = { false },
    ): LoadOutcome {
        stateLock.lock()
        try {
            if (destroyed || isCancelled()) return LoadOutcome.Cancelled
            if (generatingActive) throw IllegalStateException("cannot load a model while generating")
            handleLock.writeLock().lock()
            var newModel = 0L
            var newSession = 0L
            try {
                if (destroyed || isCancelled()) return LoadOutcome.Cancelled
                var openedBackend = requestedBackend
                newModel = openModelChecked(path, openedBackend)
                if (isCancelled() || destroyed) {
                    freeLocalHandles(newModel, 0L)
                    newModel = 0L
                    return LoadOutcome.Cancelled
                }
                var infoJson = native.modelInfo(newModel)
                val params = paramsForInfo(infoJson)
                if (params.backend != openedBackend) {
                    // The weight layout depends on the backend; reopen for the
                    // effective backend chosen while clamping settings.
                    runCatching { native.freeModel(newModel) }
                    newModel = 0L
                    openedBackend = params.backend
                    newModel = openModelChecked(path, openedBackend)
                    if (isCancelled() || destroyed) {
                        freeLocalHandles(newModel, 0L)
                        newModel = 0L
                        return LoadOutcome.Cancelled
                    }
                    infoJson = native.modelInfo(newModel)
                }
                if (isCancelled() || destroyed) {
                    freeLocalHandles(newModel, 0L)
                    newModel = 0L
                    return LoadOutcome.Cancelled
                }
                newSession = createSessionChecked(
                    newModel,
                    SessionParams(params.contextLen, params.workers, openedBackend),
                )
                if (isCancelled() || destroyed) {
                    freeLocalHandles(newModel, newSession)
                    newModel = 0L
                    newSession = 0L
                    return LoadOutcome.Cancelled
                }
                val stats = native.stats(newSession)
                val runtime = backendFromStats(stats, openedBackend)
                if (isCancelled() || destroyed) {
                    freeLocalHandles(newModel, newSession)
                    newModel = 0L
                    newSession = 0L
                    return LoadOutcome.Cancelled
                }
                val config = SessionConfig(modelName, params.contextLen, params.workers, openedBackend)
                freeSessionFieldsLocked()
                freeModelFieldsLocked()
                modelHandle = newModel
                loadedModelName = modelName
                modelBackend = openedBackend
                modelInfoJson = infoJson
                sessionHandle = newSession
                sessionConfig = config
                runtimeBackend = runtime
                newModel = 0L
                newSession = 0L
                publishSnapshot()
                return LoadOutcome.Loaded(SessionInfo(infoJson, stats, config, runtime))
            } catch (t: Throwable) {
                freeLocalHandles(newModel, newSession)
                newModel = 0L
                newSession = 0L
                throw t
            } finally {
                handleLock.writeLock().unlock()
            }
        } finally {
            stateLock.unlock()
        }
    }

    fun rebuildSession(
        path: String,
        modelName: String,
        contextLen: Int,
        workers: Int,
        backend: String,
    ): SessionInfo {
        stateLock.lock()
        try {
            if (destroyed) throw IllegalStateException("session manager destroyed")
            if (generatingActive) throw IllegalStateException("cannot rebuild a session while generating")
            handleLock.writeLock().lock()
            var newModel = 0L
            var newSession = 0L
            try {
                val modelReplaced = modelHandle == 0L ||
                    loadedModelName != modelName ||
                    modelBackend != backend
                val infoForModel: String
                val targetModel: Long
                if (modelReplaced) {
                    newModel = openModelChecked(path, backend)
                    infoForModel = native.modelInfo(newModel)
                    targetModel = newModel
                } else {
                    targetModel = modelHandle
                    infoForModel = modelInfoJson ?: native.modelInfo(targetModel)
                }
                val params = SessionParams(contextLen, workers, backend)
                newSession = createSessionChecked(targetModel, params)
                val stats = native.stats(newSession)
                val runtime = backendFromStats(stats, backend)
                val config = SessionConfig(modelName, contextLen, workers, backend)
                freeSessionFieldsLocked()
                if (modelReplaced) {
                    freeModelFieldsLocked()
                    modelHandle = newModel
                    loadedModelName = modelName
                    modelBackend = backend
                    modelInfoJson = infoForModel
                    newModel = 0L
                } else {
                    modelInfoJson = infoForModel
                }
                sessionHandle = newSession
                sessionConfig = config
                runtimeBackend = runtime
                newSession = 0L
                publishSnapshot()
                return SessionInfo(infoForModel, stats, config, runtime)
            } catch (t: Throwable) {
                freeLocalHandles(newModel, newSession)
                throw t
            } finally {
                handleLock.writeLock().unlock()
            }
        } finally {
            stateLock.unlock()
        }
    }

    fun generate(
        path: String,
        modelName: String,
        params: SessionParams,
        thinking: Boolean,
        templateHistory: Boolean,
        prompt: String,
        maxTokens: Int,
        temperature: Float,
        topK: Int,
        topP: Float,
        seed: Long,
        stopAtEos: Boolean,
        callback: NativeEngine.TokenCallback,
        onSessionChanged: ((SessionInfo) -> Unit)? = null,
    ): GenerationOutcome {
        var ensuredInfo: SessionInfo
        var sessionChanged: Boolean
        var turn: Long

        stateLock.lock()
        try {
            if (destroyed) throw IllegalStateException("session manager destroyed")
            if (generatingActive) throw IllegalStateException("a generation is already running")
            generationArmed = false
            turnId++
            turn = turnId
            generatingActive = true
        } finally {
            stateLock.unlock()
        }

        var sessionEnsured = false
        try {
            handleLock.writeLock().lock()
            try {
                // May free the previous session/model, so telemetry and
                // benchmark readers must be excluded.
                val ensured = ensureSessionLocked(path, modelName, params)
                ensuredInfo = ensured.first
                sessionChanged = ensured.second
                sessionEnsured = true
                val sh = sessionHandle
                // Preserve lock order (stateLock then handleLock) while
                // applying per-turn switches before starting the native call.
                if (sh != 0L) {
                    native.setThinking(sh, thinking)
                    native.setTemplateHistory(sh, templateHistory)
                }
            } finally {
                handleLock.writeLock().unlock()
            }
        } catch (t: Throwable) {
            if (sessionEnsured) {
                stateLock.lock()
                try {
                    handleLock.writeLock().lock()
                    try {
                        freeSessionFieldsLocked()
                        publishSnapshot()
                    } finally {
                        handleLock.writeLock().unlock()
                    }
                } finally {
                    stateLock.unlock()
                }
            }
            finishTurn(turn)
            throw t
        }

        try {
            if (sessionChanged) onSessionChanged?.invoke(ensuredInfo)
            if (destroyed) throw IllegalStateException("session manager destroyed")
            if (cancelRequested) throw GenerationCancelledException()
            val statsJson: String
            var nativeCallStarted = false
            try {
                handleLock.readLock().lock()
                try {
                    val sh = sessionHandle
                    if (sh == 0L) throw IllegalStateException("no active session")
                    if (destroyed) throw IllegalStateException("session manager destroyed")
                    if (cancelRequested) throw GenerationCancelledException()
                    nativeCallStarted = true
                    // The native call clears its cancel flag when it starts; a
                    // Stop that landed just before is delivered again here.
                    val resendCancel = {
                        if (cancelRequested) runCatching { native.cancel(sh) }
                    }
                    statsJson = native.generate(
                        sh,
                        prompt,
                        maxTokens,
                        temperature,
                        topK,
                        topP,
                        seed,
                        stopAtEos,
                        object : NativeEngine.TokenCallback {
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
                                resendCancel()
                                callback.onToken(
                                    tokenId, piece, ttftNs, prefillTokens, prefillNs,
                                    decodeTokens, decodeNs, position,
                                )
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
                                resendCancel()
                                callback.onTokenPart(
                                    tokenId, piece, kind, ttftNs, prefillTokens, prefillNs,
                                    decodeTokens, decodeNs, position,
                                )
                            }
                        },
                    )
                } finally {
                    handleLock.readLock().unlock()
                }
            } catch (t: Throwable) {
                if (nativeCallStarted) {
                    // A native panic poisons the session: free it once so the
                    // next turn rebuilds it instead of staying stuck. After an
                    // ordinary error (bad parameter, prompt too long) it still
                    // answers and keeps the conversation.
                    stateLock.lock()
                    try {
                        handleLock.writeLock().lock()
                        try {
                            val sh = sessionHandle
                            if (sh != 0L && runCatching { native.stats(sh) }.isFailure) {
                                freeSessionFieldsLocked()
                                publishSnapshot()
                            }
                        } finally {
                            handleLock.writeLock().unlock()
                        }
                    } finally {
                        stateLock.unlock()
                    }
                }
                throw t
            }
            return GenerationOutcome(statsJson, ensuredInfo, sessionChanged)
        } finally {
            finishTurn(turn)
        }
    }

    /** Clears the active-turn flags only when [turn] is still the active turn. */
    private fun finishTurn(turn: Long) {
        stateLock.lock()
        try {
            if (turnId == turn) {
                generatingActive = false
                generationArmed = false
                cancelRequested = false
                generationCondition.signalAll()
            }
        } finally {
            stateLock.unlock()
        }
    }

    /**
     * Stops the current or armed turn. Never blocks, so the UI thread may call
     * it: the active turn and its id are captured under [stateLock], and a
     * cancel is delivered only if that same turn is still active when the
     * shared handle lock is taken, so a stale Stop can never cancel the next
     * turn. The fast path avoids waiting on [stateLock] while other slow
     * lifecycle operations hold it with no generation active.
     */
    fun cancel() {
        // No unlocked fast path: generate() clears generationArmed before it
        // sets generatingActive, so an unlocked read could see neither and
        // drop the Stop (review Lh-4). stateLock is only ever held briefly.
        var turn = 0L
        var activeTurn = false
        stateLock.lock()
        try {
            val active = generatingActive
            if (!active && !generationArmed) return
            cancelRequested = true
            turn = turnId
            activeTurn = active
        } finally {
            stateLock.unlock()
        }
        afterCancelCapture?.invoke()
        if (!activeTurn) return
        cancelTurnIfActive(turn, tryOnly = true)
        if (isTurnActiveForCancel(turn)) resendCancelUntilTurnEnds(turn)
    }

    private fun isTurnActiveForCancel(turn: Long): Boolean {
        stateLock.lock()
        try {
            return generatingActive && cancelRequested && turnId == turn
        } finally {
            stateLock.unlock()
        }
    }

    /**
     * Delivers one native cancel only if [turn] is still active. The check and
     * handle capture hold [stateLock] before the shared [handleLock], matching
     * the existing lock order; the handle read lock stays held across the
     * native call so a later turn cannot start on a replacement session until
     * this cancel finishes.
     */
    private fun cancelTurnIfActive(turn: Long, tryOnly: Boolean): Boolean {
        var sh = 0L
        stateLock.lock()
        try {
            if (!generatingActive || !cancelRequested || turnId != turn) return false
            if (tryOnly) {
                if (!handleLock.readLock().tryLock()) return false
            } else {
                handleLock.readLock().lock()
            }
            sh = sessionHandle
            if (sh == 0L) {
                handleLock.readLock().unlock()
                return false
            }
        } finally {
            stateLock.unlock()
        }
        try {
            runCatching { native.cancel(sh) }
        } finally {
            handleLock.readLock().unlock()
        }
        return true
    }

    /**
     * The native call clears its cancel flag when it starts, so a Stop that
     * lands just before would be lost until the first token, that is for the
     * whole prompt. One daemon thread per turn repeats it until the turn ends.
     *
     * The first repeat waits one interval: [cancel] already delivered the
     * stop directly, and resending immediately only races the generation
     * thread into issuing a second native cancel for the same turn. The turn
     * check and the handle capture happen under [stateLock] plus the shared
     * handle lock, so a repeat can never be delivered to a later turn's
     * session.
     */
    private fun resendCancelUntilTurnEnds(turn: Long) {
        synchronized(resendLock) {
            if (resendTurn == turn) return
            resendTurn = turn
        }
        Thread({
            while (true) {
                try {
                    stopResendDelay(STOP_RESEND_MS)
                } catch (_: InterruptedException) {
                    return@Thread
                }
                if (!resendCancelIfTurnActive(turn)) return@Thread
            }
        }, STOP_RESEND_THREAD_NAME).apply { isDaemon = true }.start()
    }

    private fun resendCancelIfTurnActive(turn: Long): Boolean =
        cancelTurnIfActive(turn, tryOnly = false)

    fun reset(): String? {
        stateLock.lock()
        try {
            if (destroyed) throw IllegalStateException("session manager destroyed")
            if (generatingActive) throw IllegalStateException("cannot reset while generating")
            handleLock.writeLock().lock()
            try {
                val sh = sessionHandle
                if (sh == 0L) return null
                native.reset(sh)
                val stats = native.stats(sh)
                runtimeBackend = backendFromStats(stats, runtimeBackend)
                publishSnapshot()
                return stats
            } finally {
                handleLock.writeLock().unlock()
            }
        } finally {
            stateLock.unlock()
        }
    }

    fun metrics(): String {
        handleLock.readLock().lock()
        try {
            val sh = sessionHandle
            return if (sh != 0L) native.metrics(sh) else native.metrics(0L)
        } finally {
            handleLock.readLock().unlock()
        }
    }

    /**
     * Runs [block] with the model handle for [backend] while holding the
     * handle shared lock, so teardown cannot free the model while the
     * benchmark call is running. The model is reopened for a different
     * backend (its weight layout depends on that choice).
     */
    fun withModelForBenchmark(path: String, modelName: String, backend: String, block: (Long) -> String): String {
        var handle: Long
        stateLock.lock()
        var readHeld = false
        try {
            if (destroyed) throw IllegalStateException("session manager destroyed")
            if (generatingActive) throw IllegalStateException("cannot run a benchmark while generating")
            handleLock.writeLock().lock()
            var newModel = 0L
            try {
                if (modelHandle == 0L || loadedModelName != modelName || modelBackend != backend) {
                    newModel = openModelChecked(path, backend)
                    val info = native.modelInfo(newModel)
                    freeSessionFieldsLocked()
                    freeModelFieldsLocked()
                    modelHandle = newModel
                    loadedModelName = modelName
                    modelBackend = backend
                    modelInfoJson = info
                    newModel = 0L
                    publishSnapshot()
                }
                handle = modelHandle
                if (handle == 0L) throw IllegalStateException("no model loaded")
                // Downgrade to the shared lock while still holding the write
                // lock so teardown cannot slip in between check and use.
                handleLock.readLock().lock()
                readHeld = true
            } catch (t: Throwable) {
                if (newModel != 0L) {
                    runCatching { native.freeModel(newModel) }
                }
                throw t
            } finally {
                handleLock.writeLock().unlock()
            }
        } catch (t: Throwable) {
            if (readHeld) handleLock.readLock().unlock()
            stateLock.unlock()
            throw t
        }
        stateLock.unlock()
        try {
            return block(handle)
        } finally {
            handleLock.readLock().unlock()
        }
    }

    /**
     * The panel for [options]; its choice may differ from what runs. Null
     * without a model, or while a reply is being written.
     */
    fun contextPanel(options: ContextOptions, contextLen: Int): String? {
        stateLock.lock()
        try {
            if (destroyed || generatingActive) return null
            handleLock.readLock().lock()
            try {
                if (modelHandle == 0L) return null
                return native.contextPanel(
                    modelHandle,
                    sessionHandle,
                    sessionConfig?.contextLen ?: contextLen,
                    modelBackend ?: "",
                    options,
                )
            } finally {
                handleLock.readLock().unlock()
            }
        } finally {
            stateLock.unlock()
        }
    }

    /**
     * Switches the session to [options] and replays the history. Returns the
     * native summary, or null when there is no session yet. A failure leaves
     * the session as it was.
     */
    fun applyContext(options: ContextOptions, contextLen: Int): String? {
        stateLock.lock()
        try {
            if (destroyed) throw IllegalStateException("session manager destroyed")
            if (generatingActive) throw IllegalStateException("cannot switch while generating")
            handleLock.writeLock().lock()
            try {
                val sh = sessionHandle
                if (sh == 0L) return null
                val result = native.applyContext(sh, sessionConfig?.contextLen ?: contextLen, options)
                runtimeBackend = backendFromStats(native.stats(sh), runtimeBackend)
                publishSnapshot()
                return result
            } finally {
                handleLock.writeLock().unlock()
            }
        } finally {
            stateLock.unlock()
        }
    }

    /** Forgets the conversation: history, records and page files. */
    fun forgetContext(): String? {
        stateLock.lock()
        try {
            if (destroyed) throw IllegalStateException("session manager destroyed")
            if (generatingActive) throw IllegalStateException("cannot forget while generating")
            handleLock.writeLock().lock()
            try {
                val sh = sessionHandle
                if (sh == 0L) return null
                native.forgetContext(sh)
                return native.stats(sh)
            } finally {
                handleLock.writeLock().unlock()
            }
        } finally {
            stateLock.unlock()
        }
    }

    /** Runs [f] on the session between turns; null when there is none. */
    private fun <T> idleSession(f: (Long) -> T): T? {
        stateLock.lock()
        try {
            if (destroyed) throw IllegalStateException("session manager destroyed")
            if (generatingActive) throw IllegalStateException("cannot do that while generating")
            handleLock.writeLock().lock()
            try {
                val sh = sessionHandle
                return if (sh == 0L) null else f(sh)
            } finally {
                handleLock.writeLock().unlock()
            }
        } finally {
            stateLock.unlock()
        }
    }

    fun saveSession(chat: String, options: ContextOptions, onlyIfDue: Boolean): String? =
        idleSession { native.saveSession(it, chat, options, onlyIfDue) }

    fun restoreSession(id: String, options: ContextOptions): String? = idleSession {
        val result = native.restoreSession(it, id, options)
        runtimeBackend = backendFromStats(native.stats(it), runtimeBackend)
        publishSnapshot()
        result
    }

    /** Stored sessions need no handle: they can be seen and deleted without a model. */
    fun listSessions(filesDir: String): String = native.listSessions(filesDir)

    fun deleteSession(filesDir: String, id: String) = native.deleteSession(filesDir, id)

    /** Low-memory callbacks never touch handles; the OS reclaims a killed process. */
    fun onLowMemory() = Unit

    fun destroy() {
        destroyed = true
        snapshot = snapshot.copy(destroyed = true)
        cancel()
        stateLock.lock()
        try {
            while (generatingActive) {
                // Repeat: a cancel sent just before the native call started
                // was cleared by it, and prefill makes no callbacks.
                cancel()
                generationCondition.awaitNanos(DESTROY_RECANCEL_NS)
            }
            handleLock.writeLock().lock()
            try {
                freeSessionFieldsLocked()
                freeModelFieldsLocked()
                publishSnapshot()
            } finally {
                handleLock.writeLock().unlock()
            }
        } finally {
            stateLock.unlock()
        }
    }
}
