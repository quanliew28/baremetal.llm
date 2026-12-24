package org.baremetal.llm.voice

import android.content.Context
import android.net.Uri
import android.os.Handler
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import org.json.JSONObject
import org.vosk.LibVosk
import org.vosk.LogLevel
import org.vosk.Model
import org.vosk.Recognizer
import org.vosk.android.RecognitionListener
import org.vosk.android.SpeechService
import java.io.BufferedInputStream
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.Executors
import java.util.zip.ZipInputStream

/**
 * On-device speech recognition with Vosk. The model is an unpacked Vosk model
 * directory, imported from its .zip into app storage or pushed by adb into the
 * app's external files dir; no audio leaves the phone.
 *
 * Called on the main thread; loading and importing run on a worker thread.
 */
class OfflineSpeech(private val context: Context, private val main: Handler) {
    enum class Status { NOT_INSTALLED, LOADING, READY, IMPORTING, FAILED }

    var status by mutableStateOf(Status.NOT_INSTALLED)
        private set
    var modelName by mutableStateOf<String?>(null)
        private set
    var detail by mutableStateOf<String?>(null)
        private set

    private val worker = Executors.newSingleThreadExecutor()
    private val importedRoot = File(context.filesDir, "vosk")
    private var model: Model? = null
    private var service: SpeechService? = null
    private var recognizer: Recognizer? = null
    private var session = 0
    private var closed = false

    fun installed(): Boolean = findModelDir() != null

    /** Loads the model in the background if it is installed and not loaded yet. */
    fun load() {
        if (closed || model != null || status == Status.LOADING || status == Status.IMPORTING) return
        val dir = findModelDir()
        if (dir == null) {
            status = Status.NOT_INSTALLED
            return
        }
        status = Status.LOADING
        detail = null
        worker.execute {
            try {
                LibVosk.setLogLevel(LogLevel.WARNINGS)
                val loaded = Model(dir.absolutePath)
                main.post {
                    if (closed) {
                        loaded.close()
                    } else {
                        model = loaded
                        modelName = dir.name
                        status = Status.READY
                    }
                }
            } catch (t: Throwable) {
                main.post {
                    status = Status.FAILED
                    detail = t.message ?: t.javaClass.simpleName
                }
            }
        }
    }

    /** Why listening cannot start now, or null when the model is ready. */
    fun unavailableReason(): String? = when (status) {
        Status.READY -> null
        Status.LOADING -> "The offline speech model is still loading; try again in a moment."
        Status.IMPORTING -> "The offline speech model is still being imported."
        Status.FAILED -> "The offline speech model failed to load: ${detail ?: "unknown error"}"
        Status.NOT_INSTALLED -> "No offline speech model: import a Vosk model .zip in Settings → Voice."
    }

    /**
     * Listens for one utterance. [onDone] gets the text when the speaker
     * pauses (empty after silence); returns false if the model is not ready.
     */
    fun start(onPartial: (String) -> Unit, onDone: (String) -> Unit, onError: (String) -> Unit): Boolean {
        val m = model ?: return false
        cancel()
        val id = ++session
        fun finish(text: String?, err: String?) {
            if (id != session) return
            session++
            teardown()
            if (err != null) onError(err) else onDone(text.orEmpty().trim())
        }
        return try {
            val rec = Recognizer(m, SAMPLE_RATE)
            val svc = SpeechService(rec, SAMPLE_RATE)
            recognizer = rec
            service = svc
            svc.startListening(object : RecognitionListener {
                override fun onPartialResult(hypothesis: String?) {
                    if (id == session) onPartial(field(hypothesis, "partial"))
                }
                override fun onResult(hypothesis: String?) {
                    val text = field(hypothesis, "text")
                    if (text.isNotBlank()) finish(text, null)
                }
                override fun onFinalResult(hypothesis: String?) {
                    finish(field(hypothesis, "text"), null)
                }
                override fun onError(exception: Exception?) {
                    finish(null, exception?.message ?: "recognizer error")
                }
                override fun onTimeout() {
                    finish("", null)
                }
            }, LISTEN_TIMEOUT_MS)
            true
        } catch (t: Throwable) {
            session++
            teardown()
            onError(t.message ?: t.javaClass.simpleName)
            true
        }
    }

    /** Stops recording; what was heard is still delivered. */
    fun stop() {
        service?.stop()
    }

    fun cancel() {
        session++
        teardown()
    }

    /** Unpacks a Vosk model .zip into app storage and loads it. */
    fun importZip(uri: Uri) {
        if (closed || status == Status.IMPORTING) return
        cancel()
        status = Status.IMPORTING
        detail = null
        val old = model
        model = null
        modelName = null
        worker.execute {
            try {
                old?.close()
                val tmp = File(context.filesDir, "vosk.tmp")
                tmp.deleteRecursively()
                tmp.mkdirs()
                unzip(uri, tmp)
                if (findModelDirIn(tmp) == null) {
                    tmp.deleteRecursively()
                    throw IllegalArgumentException("the .zip holds no Vosk model (am/final.mdl, conf/model.conf)")
                }
                importedRoot.deleteRecursively()
                if (!tmp.renameTo(importedRoot)) throw IllegalStateException("could not move the model into place")
                main.post {
                    status = Status.NOT_INSTALLED
                    load()
                }
            } catch (t: Throwable) {
                main.post {
                    status = Status.FAILED
                    detail = "import failed: ${t.message ?: t.javaClass.simpleName}"
                }
            }
        }
    }

    fun close() {
        closed = true
        cancel()
        val m = model
        model = null
        worker.execute { m?.close() }
        worker.shutdown()
    }

    private fun teardown() {
        val svc = service
        service = null
        svc?.cancel()
        svc?.shutdown()
        recognizer?.close()
        recognizer = null
    }

    private fun unzip(uri: Uri, dest: File) {
        val base = dest.canonicalFile
        val input = context.contentResolver.openInputStream(uri) ?: throw IllegalArgumentException("cannot open the file")
        ZipInputStream(BufferedInputStream(input)).use { zip ->
            var entry = zip.nextEntry
            while (entry != null) {
                val out = File(base, entry.name).canonicalFile
                require(out.path.startsWith(base.path + File.separator)) { "unsafe path in .zip: ${entry.name}" }
                if (entry.isDirectory) {
                    out.mkdirs()
                } else {
                    out.parentFile?.mkdirs()
                    FileOutputStream(out).use { zip.copyTo(it) }
                }
                entry = zip.nextEntry
            }
        }
    }

    /** Imported model first, then one pushed to Android/data/<pkg>/files/vosk. */
    private fun findModelDir(): File? =
        findModelDirIn(importedRoot) ?: context.getExternalFilesDir("vosk")?.let { findModelDirIn(it) }

    companion object {
        private const val SAMPLE_RATE = 16000f
        private const val LISTEN_TIMEOUT_MS = 15_000

        private fun isModelDir(dir: File): Boolean =
            File(dir, "am/final.mdl").isFile && File(dir, "conf/model.conf").isFile

        private fun findModelDirIn(root: File): File? {
            if (!root.isDirectory) return null
            if (isModelDir(root)) return root
            return root.listFiles()?.sortedBy { it.name }?.firstOrNull { it.isDirectory && isModelDir(it) }
        }

        private fun field(json: String?, key: String): String =
            json?.let { runCatching { JSONObject(it).optString(key) }.getOrNull() }.orEmpty()
    }
}
