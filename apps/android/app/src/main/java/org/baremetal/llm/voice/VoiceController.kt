package org.baremetal.llm.voice

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.speech.tts.Voice
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.util.Locale

/** A TTS voice for the device language, as shown in Settings. */
data class VoiceOption(
    val name: String,
    val label: String,
    val offline: Boolean,
    val installed: Boolean,
)

/**
 * Voice chat on top of the platform services: speech-to-text through the
 * system [SpeechRecognizer] (on most phones Google's, which may send audio to
 * Google) and text-to-speech through [TextToSpeech]. Both use the device
 * locale. Replies are spoken sentence by sentence while they stream.
 *
 * In offline mode speech is recognized on the phone with Vosk
 * ([OfflineSpeech]) and only offline TTS voices are used.
 *
 * Must be created and used on the main thread.
 */
class VoiceController(context: Context) {
    private val appContext = context.applicationContext
    private val prefs = appContext.getSharedPreferences("bmllm_voice", Context.MODE_PRIVATE)
    private val main = Handler(Looper.getMainLooper())
    private val locale: Locale = Locale.getDefault()

    var listening by mutableStateOf(false)
        private set
    var partial by mutableStateOf("")
        private set
    var speaking by mutableStateOf(false)
        private set
    var ttsReady by mutableStateOf(false)
        private set
    var error by mutableStateOf<String?>(null)

    /** Voices of the active TTS engine for the device language. */
    var voices by mutableStateOf<List<VoiceOption>>(emptyList())
        private set

    /** Chosen voice name, or null for the engine's default voice. */
    var selectedVoice by mutableStateOf(prefs.getString(PREF_VOICE, null))
        private set

    private var speakRepliesState by mutableStateOf(prefs.getBoolean(PREF_SPEAK, true))
    var speakReplies: Boolean
        get() = speakRepliesState
        set(value) {
            speakRepliesState = value
            prefs.edit().putBoolean(PREF_SPEAK, value).apply()
            if (!value) stopSpeaking()
        }

    /** On-device recognizer used in offline mode. */
    val offline = OfflineSpeech(appContext, main)

    private var offlineModeState by mutableStateOf(prefs.getBoolean(PREF_OFFLINE, false))
    /** Offline mode: Vosk for speech input and offline TTS voices only. */
    var offlineMode: Boolean
        get() = offlineModeState
        set(value) {
            if (value == offlineModeState) return
            cancelListening()
            offlineModeState = value
            prefs.edit().putBoolean(PREF_OFFLINE, value).apply()
            tts?.let { applyVoice(it) }
            if (value) offline.load()
        }

    /** Read replies with an English voice (when one is usable). */
    var replyEnglish: Boolean = false
        set(value) {
            if (field == value) return
            field = value
            tts?.let { applyVoice(it) }
        }

    private var released = false
    private var recognizer: SpeechRecognizer? = null
    private var tts: TextToSpeech? = null
    private var pendingUtterances = 0
    private var utteranceSeq = 0
    private var afterSpeech: (() -> Unit)? = null
    private var spokenUpTo = 0

    init {
        initTts(GOOGLE_TTS)
        if (offlineMode) offline.load()
    }

    // ------------------------------------------------------------- speech-to-text

    /** Why the mic cannot be used at all here, or null. */
    fun listenUnavailableReason(): String? = when {
        offlineMode -> null
        !SpeechRecognizer.isRecognitionAvailable(appContext) ->
            "No speech recognition service on this device; turn on Offline voice in Settings."
        else -> null
    }

    fun importOfflineModel(uri: Uri) = offline.importZip(uri)

    /** Listens once; [onFinal] gets the recognized text (not called on silence). */
    fun startListening(onFinal: (String) -> Unit) {
        if (released) return
        stopSpeaking()
        if (offlineMode) {
            startOfflineListening(onFinal)
            return
        }
        val r = recognizer ?: SpeechRecognizer.createSpeechRecognizer(appContext).also { recognizer = it }
        r.setRecognitionListener(object : RecognitionListener {
            override fun onReadyForSpeech(params: Bundle?) {
                listening = true
            }
            override fun onBeginningOfSpeech() {}
            override fun onRmsChanged(rmsdB: Float) {}
            override fun onBufferReceived(buffer: ByteArray?) {}
            override fun onEndOfSpeech() {}
            override fun onEvent(eventType: Int, params: Bundle?) {}

            override fun onPartialResults(partialResults: Bundle?) {
                partial = firstResult(partialResults)
            }

            override fun onResults(results: Bundle?) {
                listening = false
                partial = ""
                val text = firstResult(results).trim()
                if (text.isNotEmpty() && !released) onFinal(text)
            }

            override fun onError(code: Int) {
                listening = false
                partial = ""
                // Silence ends a hands-free exchange quietly.
                if (code != SpeechRecognizer.ERROR_NO_MATCH && code != SpeechRecognizer.ERROR_SPEECH_TIMEOUT) {
                    error = "Speech recognition failed: ${describeRecognizerError(code)}"
                }
            }
        })
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, locale.toLanguageTag())
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
            putExtra(RecognizerIntent.EXTRA_CALLING_PACKAGE, appContext.packageName)
        }
        error = null
        partial = ""
        listening = true
        r.startListening(intent)
    }

    private fun startOfflineListening(onFinal: (String) -> Unit) {
        error = null
        partial = ""
        val started = offline.start(
            onPartial = { partial = it },
            onDone = { text ->
                listening = false
                partial = ""
                if (text.isNotEmpty() && !released) onFinal(text)
            },
            onError = { message ->
                listening = false
                partial = ""
                error = "Offline speech recognition failed: $message"
            },
        )
        if (started) {
            listening = true
        } else {
            error = offline.unavailableReason()
            offline.load()
        }
    }

    /** Stops recording; the recognizer still delivers what it heard. */
    fun stopListening() {
        if (offlineMode) offline.stop() else recognizer?.stopListening()
    }

    fun cancelListening() {
        recognizer?.cancel()
        offline.cancel()
        listening = false
        partial = ""
    }

    // ------------------------------------------------------------- text-to-speech

    /** Call when a new reply starts streaming. */
    fun beginReply() {
        spokenUpTo = 0
    }

    /**
     * Speaks the complete sentences of [text] not spoken yet, or everything
     * left when [final] is true.
     */
    fun onReplyText(text: String, final: Boolean) {
        if (!speakReplies || !ttsReady) return
        if (text.length < spokenUpTo) spokenUpTo = 0
        val end = if (final) text.length else lastSentenceEnd(text, spokenUpTo)
        if (end > spokenUpTo) {
            speak(text.substring(spokenUpTo, end))
            spokenUpTo = end
        }
    }

    /** Runs [action] once everything queued has been spoken (now if idle). */
    fun whenSpeechDone(action: () -> Unit) {
        if (pendingUtterances == 0) action() else afterSpeech = action
    }

    fun stopSpeaking() {
        tts?.stop()
        pendingUtterances = 0
        speaking = false
        afterSpeech = null
    }

    fun release() {
        released = true
        afterSpeech = null
        recognizer?.destroy()
        recognizer = null
        offline.close()
        tts?.shutdown()
        tts = null
        ttsReady = false
    }

    /** Uses [name] for speech (null = engine default) and remembers it. */
    fun selectVoice(name: String?) {
        selectedVoice = name
        prefs.edit().apply { if (name == null) remove(PREF_VOICE) else putString(PREF_VOICE, name) }.apply()
        tts?.let { applyVoice(it) }
    }

    /** Speaks a short sample with the current voice, cutting off any speech. */
    fun preview() {
        val engine = tts ?: return
        stopSpeaking()
        pendingUtterances += 1
        speaking = true
        val sample = if (locale.language == "vi") {
            "Xin chào, đây là giọng đọc tiếng Việt của trợ lý."
        } else {
            "Hello, this is how replies will sound."
        }
        engine.speak(sample, TextToSpeech.QUEUE_FLUSH, null, "bmllm-preview-${utteranceSeq++}")
    }

    private fun loadVoices(engine: TextToSpeech) {
        val all: Set<Voice> = runCatching { engine.voices }.getOrNull().orEmpty()
        val mine = all.filter { it.locale.language == locale.language }
        voices = mine
            .map { v ->
                val installed = TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED !in v.features.orEmpty()
                VoiceOption(
                    name = v.name,
                    label = voiceLabel(v),
                    offline = !v.isNetworkConnectionRequired,
                    installed = installed,
                )
            }
            .sortedWith(compareBy({ !it.offline }, { it.label }))
        if (selectedVoice != null && voices.none { it.name == selectedVoice }) {
            selectVoice(null)
        } else {
            applyVoice(engine)
        }
    }

    private fun applyVoice(engine: TextToSpeech) {
        val all: Set<Voice> = runCatching { engine.voices }.getOrNull().orEmpty()
        if (replyEnglish) {
            val english = all.filter {
                it.locale.language == "en" && (!offlineMode || !it.isNetworkConnectionRequired) &&
                    TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED !in it.features.orEmpty()
            }.sortedWith(compareBy({ it.locale.country != "US" }, { it.isNetworkConnectionRequired }, { it.name }))
            english.firstOrNull()?.let {
                engine.voice = it
                return
            }
        }
        var wanted = selectedVoice?.let { name -> all.firstOrNull { it.name == name } }
        if (offlineMode && (wanted == null || wanted.isNetworkConnectionRequired)) {
            // Same voice id run locally if there is one, else any installed offline voice.
            val id = wanted?.name?.takeIf { "-x-" in it }?.substringAfter("-x-")?.substringBefore('-')
            val local = all.filter {
                it.locale.language == locale.language && !it.isNetworkConnectionRequired &&
                    TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED !in it.features.orEmpty()
            }.sortedBy { it.name }
            wanted = local.firstOrNull { id != null && it.name.contains("-x-$id-") }
                ?: local.firstOrNull { "-x-" in it.name }
                ?: local.firstOrNull()
        }
        if (wanted != null) {
            engine.voice = wanted
        } else {
            engine.setLanguage(locale)
        }
    }

    private fun speak(raw: String) {
        val engine = tts ?: return
        val text = cleanForSpeech(raw)
        if (text.isBlank()) return
        pendingUtterances += 1
        speaking = true
        engine.speak(text, TextToSpeech.QUEUE_ADD, null, "bmllm-${utteranceSeq++}")
    }

    private fun onUtteranceFinished() {
        if (pendingUtterances > 0) pendingUtterances -= 1
        if (pendingUtterances == 0) {
            speaking = false
            val action = afterSpeech
            afterSpeech = null
            if (action != null && !released) action()
        }
    }

    private fun initTts(engine: String?) {
        var created: TextToSpeech? = null
        created = TextToSpeech(appContext, { status ->
            val t = created ?: return@TextToSpeech
            if (released) {
                t.shutdown()
                return@TextToSpeech
            }
            val ok = status == TextToSpeech.SUCCESS &&
                t.setLanguage(locale) >= TextToSpeech.LANG_AVAILABLE
            when {
                ok -> {
                    t.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                        override fun onStart(utteranceId: String?) {}
                        override fun onDone(utteranceId: String?) {
                            main.post { onUtteranceFinished() }
                        }
                        @Deprecated("Deprecated in Java")
                        override fun onError(utteranceId: String?) {
                            main.post { onUtteranceFinished() }
                        }
                    })
                    tts = t
                    ttsReady = true
                    loadVoices(t)
                }
                engine != null -> {
                    // Google TTS missing or without this language: try the default engine.
                    t.shutdown()
                    initTts(null)
                }
                else -> {
                    t.shutdown()
                    error = "No text-to-speech voice for ${locale.displayName} is installed."
                }
            }
        }, engine)
    }

    companion object {
        private const val PREF_SPEAK = "speak_replies"
        private const val GOOGLE_TTS = "com.google.android.tts"
        private const val PREF_VOICE = "voice_name"
        private const val PREF_OFFLINE = "offline_mode"

        /** "vi-vn-x-gft-local" -> "Voice gft"; "vi-VN-language" -> "Engine default (vi-VN)". */
        private fun voiceLabel(v: Voice): String = when {
            "-x-" in v.name -> "Voice " + v.name.substringAfter("-x-").substringBefore('-')
            v.name.endsWith("-language") -> "Engine default (${v.name.removeSuffix("-language")})"
            else -> v.name
        }

        private fun firstResult(bundle: Bundle?): String =
            bundle?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull().orEmpty()

        /** End of the last complete sentence after [from], or [from] if none. */
        internal fun lastSentenceEnd(text: String, from: Int): Int {
            for (i in text.length - 1 downTo from) {
                val c = text[i]
                if (c == '\n') return i + 1
                if (c in ".!?;:" && i + 1 < text.length && text[i + 1].isWhitespace()) return i + 1
            }
            return from
        }

        /** Drops Markdown markers that TTS would otherwise read out. */
        internal fun cleanForSpeech(text: String): String =
            text.replace(Regex("[*#`_>|]+"), " ")
                .replace(Regex("[ \\t]+"), " ")
                .trim()

        private fun describeRecognizerError(code: Int): String = when (code) {
            SpeechRecognizer.ERROR_NETWORK, SpeechRecognizer.ERROR_NETWORK_TIMEOUT -> "no network connection"
            SpeechRecognizer.ERROR_AUDIO -> "microphone error"
            SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "microphone permission missing"
            SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> "recognizer busy, try again"
            SpeechRecognizer.ERROR_SERVER -> "server error"
            SpeechRecognizer.ERROR_CLIENT -> "client error"
            else -> "error $code"
        }
    }
}
