package org.baremetal.llm.engine

/** JNI surface implemented by `platform/android` (`libbmllm_android.so`). */
object NativeBridge {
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

        /**
         * Qwen3.5 thinking mode only: a reasoning chunk (kind 1) or the
         * end-of-reasoning marker (kind 2, empty piece). Answer text always
         * arrives through [onToken].
         */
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

    const val PART_REASONING = 1
    const val PART_END_OF_REASONING = 2

    interface ThermalProvider {
        /** Battery temperature in millicelsius, or a negative value when unavailable. */
        fun batteryTempMillicelsius(): Int
    }

    init {
        System.loadLibrary("bmllm_android")
    }

    @JvmStatic
    external fun nativeOpenModel(path: String): Long

    /**
     * Opens a model for an explicit backend. The accelerator backend keeps
     * Q8_0 weights in the plain GGUF layout it consumes.
     */
    @JvmStatic
    external fun nativeOpenModelWithBackend(path: String, backend: String): Long

    @JvmStatic
    external fun nativeFreeModel(handle: Long)

    @JvmStatic
    external fun nativeModelInfo(handle: Long): String

    /**
     * Session-independent capabilities JSON for the loaded native library:
     * `{"backends":[...],"accelerator_device_class":...}`. The backend names
     * are the ones session creation accepts; `"ounpu"` appears only when an
     * accelerator factory is registered. Older libraries without this export
     * throw [UnsatisfiedLinkError]; callers keep the legacy backend list then.
     */
    @JvmStatic
    external fun nativeBackendCapabilities(): String

    @JvmStatic
    external fun nativeTokenize(handle: Long, text: String, addBos: Boolean): IntArray

    @JvmStatic
    external fun nativeCreateSession(
        model: Long,
        contextLen: Int,
        workers: Int,
        backend: String,
    ): Long

    @JvmStatic
    external fun nativeFreeSession(handle: Long)

    @JvmStatic
    external fun nativeGenerate(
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

    @JvmStatic
    external fun nativeCancel(handle: Long)

    /** Qwen3.5 thinking mode from the next turn on; ignored by other models. */
    @JvmStatic
    external fun nativeSetThinking(handle: Long, enabled: Boolean)

    @JvmStatic
    external fun nativeGetThinking(handle: Long): Boolean

    /**
     * Qwen3.5 history policy from the next turn on: true replays earlier
     * turns as the chat template renders them (answer only); false keeps
     * them as generated. Ignored by other models.
     */
    @JvmStatic
    external fun nativeSetTemplateHistory(handle: Long, enabled: Boolean)

    @JvmStatic
    external fun nativeGetTemplateHistory(handle: Long): Boolean

    @JvmStatic
    external fun nativeReset(handle: Long)

    @JvmStatic
    external fun nativeStats(handle: Long): String

    /**
     * Shared telemetry snapshot JSON (crates/telemetry InferenceMetrics and
     * MemoryBreakdown fields plus read-only per-core sysfs frequency). Pass 0
     * when no session exists.
     */
    @JvmStatic
    external fun nativeMetrics(handle: Long): String

    @JvmStatic
    external fun nativeRunBenchmark(
        model: Long,
        contextLen: Int,
        workers: Int,
        backend: String,
        promptTokens: Int,
        outputTokens: Int,
        warmupRuns: Int,
        measuredRuns: Int,
        temperature: Float,
        topK: Int,
        topP: Float,
        seed: Long,
        stopAtEos: Boolean,
        thermal: ThermalProvider,
        deviceLabel: String,
        hardwareVariant: String,
        firmware: String,
        isEmulator: Boolean,
        systemAvailableBytes: Long,
    ): String

    @JvmStatic
    external fun nativeCancelBenchmark()

    /** The Context Manager panel as JSON; [session] 0 when there is none. */
    @JvmStatic
    external fun nativeContextPanel(
        model: Long,
        session: Long,
        contextLen: Int,
        backend: String,
        choice: String,
        filesDir: String,
        experimental: Boolean,
        consent: Boolean,
        freeStorage: Long,
    ): String

    /** With an empty [choice] this is [nativeCreateSession]. */
    @JvmStatic
    external fun nativeOpenContextSession(
        model: Long,
        contextLen: Int,
        workers: Int,
        backend: String,
        choice: String,
        filesDir: String,
        experimental: Boolean,
        consent: Boolean,
        freeStorage: Long,
    ): Long

    /** Switches and replays the history; on failure the session is unchanged. */
    @JvmStatic
    external fun nativeApplyContext(
        session: Long,
        contextLen: Int,
        choice: String,
        filesDir: String,
        experimental: Boolean,
        consent: Boolean,
        freeStorage: Long,
    ): String

    @JvmStatic
    external fun nativeForgetContext(session: Long)

    /** With [onlyIfDue], an automatic checkpoint that is due, else "". */
    @JvmStatic
    external fun nativeSaveSession(
        session: Long,
        chat: String,
        filesDir: String,
        consent: Boolean,
        onlyIfDue: Boolean,
    ): String

    /** Replaces the session by a saved one; on failure it is unchanged. */
    @JvmStatic
    external fun nativeRestoreSession(
        session: Long,
        id: String,
        filesDir: String,
        experimental: Boolean,
        consent: Boolean,
        freeStorage: Long,
    ): String

    @JvmStatic
    external fun nativeListSessions(filesDir: String): String

    /** An empty [id] deletes all. */
    @JvmStatic
    external fun nativeDeleteSession(filesDir: String, id: String)
}
