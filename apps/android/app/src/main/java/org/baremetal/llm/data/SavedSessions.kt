package org.baremetal.llm.data

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import org.baremetal.llm.model.ChatMessage
import org.json.JSONObject

data class SavedSession(
    val id: String,
    val savedMs: Long,
    val bytes: Long,
    val tokens: Long,
    val model: String,
)

/** What a restore gives back for the app to show and set. */
data class RestoredSession(
    val messages: List<ChatMessage>,
    val choice: String,
    val thinking: Boolean,
    val templateHistory: Boolean,
    val tokens: Int,
    val contextLen: Int,
)

/** The objects of a JSON array. */
private fun objects(array: String): List<JSONObject> {
    val a = JSONObject("{\"a\":$array}").optJSONArray("a") ?: return emptyList()
    return (0 until a.length()).map { a.optJSONObject(it)!! }
}

fun parseSavedSessions(json: String): List<SavedSession> = objects(json).map { o ->
    SavedSession(
        id = o.optString("id"),
        savedMs = o.optLong("saved_ms"),
        bytes = o.optLong("bytes"),
        tokens = o.optLong("tokens"),
        model = o.optString("model"),
    )
}

private fun quoted(text: String): String = buildString {
    append('"')
    for (c in text) {
        when {
            c == '"' || c == '\\' -> append('\\').append(c)
            c < ' ' -> append(String.format("\\u%04x", c.code))
            else -> append(c)
        }
    }
    append('"')
}

/** The messages on screen, kept beside the engine's state. */
fun encodeChat(messages: List<ChatMessage>): String = messages.joinToString(",", "[", "]") { m ->
    buildString {
        append("{\"role\":").append(quoted(m.role))
        append(",\"text\":").append(quoted(m.text))
        append(",\"unsent\":").append(m.unsent)
        m.label?.let { append(",\"label\":").append(quoted(it)) }
        m.reasoning?.let { append(",\"reasoning\":").append(quoted(it)) }
        append('}')
    }
}

fun decodeChat(json: String): List<ChatMessage> = objects(json).map { o ->
    ChatMessage(
        role = o.optString("role"),
        text = o.optString("text"),
        unsent = o.optBoolean("unsent"),
        label = if (o.has("label")) o.optString("label") else null,
        reasoning = if (o.has("reasoning")) o.optString("reasoning") else null,
    )
}

fun parseRestored(json: String): RestoredSession {
    val o = JSONObject(json)
    return RestoredSession(
        messages = decodeChat(o.optString("chat", "[]")),
        choice = o.optString("choice"),
        thinking = o.optBoolean("thinking"),
        templateHistory = o.optBoolean("template_history"),
        tokens = o.optInt("tokens"),
        contextLen = o.optInt("context_len"),
    )
}

/** The native calls behind saved sessions. */
interface SessionsBackend {
    /** Null without a session; empty when only a due checkpoint was asked. */
    fun save(chat: String, onlyIfDue: Boolean): String?

    /** Null without a session. */
    fun restore(id: String): String?
    fun list(): String
    fun delete(id: String)
}

data class SessionsUiState(
    val list: List<SavedSession> = emptyList(),
    val message: String? = null,
    val error: String? = null,
    /** Saving was just turned off and something is stored. */
    val offerDelete: Boolean = false,
)

/**
 * The saved sessions part of the view model. The calls block, so they belong
 * off the main thread. None of them runs while a reply is written.
 */
class SessionsController(
    private val backend: SessionsBackend,
    private val generating: () -> Boolean,
) {
    private val _state = MutableStateFlow(SessionsUiState())
    val state: StateFlow<SessionsUiState> = _state.asStateFlow()

    private fun <T> attempt(what: String, f: () -> T): T? {
        _state.update { it.copy(message = null, error = null) }
        return try {
            f()
        } catch (t: Throwable) {
            _state.update { it.copy(error = "$what: ${t.message ?: t.javaClass.simpleName}") }
            null
        }
    }

    private fun busy(): Boolean {
        if (!generating()) return false
        _state.update { it.copy(error = "Stop the current reply first") }
        return true
    }

    private fun say(message: String) = _state.update { it.copy(message = message) }

    fun refresh() {
        try {
            val list = parseSavedSessions(backend.list())
            _state.update { it.copy(list = list) }
        } catch (t: Throwable) {
            _state.update { it.copy(error = "Cannot list saved sessions: ${t.message}") }
        }
    }

    fun save(messages: List<ChatMessage>) {
        if (busy()) return
        attempt("Not saved") {
            val result = backend.save(encodeChat(messages), false)
                ?: throw IllegalStateException("Load a model first")
            if (result.isNotEmpty()) say("Saved.")
        }
        refresh()
    }

    /** Between turns; the native side decides whether one is due. */
    fun checkpoint(messages: List<ChatMessage>) {
        if (generating()) return
        val saved = attempt("Automatic save failed") {
            backend.save(encodeChat(messages), true)
        }
        if (!saved.isNullOrEmpty()) refresh()
    }

    fun restore(id: String): RestoredSession? {
        if (busy()) return null
        val restored = attempt("Not restored, the session is as before") {
            val result = backend.restore(id) ?: throw IllegalStateException("Load a model first")
            parseRestored(result)
        }
        if (restored != null) say("Restored.")
        return restored
    }

    fun delete(id: String) {
        if (busy()) return
        attempt("Not deleted") { backend.delete(id) }
        refresh()
    }

    fun deleteAll() {
        dismissOffer()
        delete("")
    }

    /**
     * Follows the consent switch. Returns the choice to store: without consent
     * a choice must not ask for saving, or no session would open with it.
     */
    fun consentChanged(on: Boolean, choice: String): String {
        refresh()
        _state.update { it.copy(offerDelete = !on && it.list.isNotEmpty(), message = null, error = null) }
        val asks = ContextChoice.parse(choice)["persistence"].let { it != null && it != "off" }
        if (on || !asks) return choice
        return ContextChoice.with(choice, "full", "persistence", "off")
    }

    fun dismissOffer() = _state.update { it.copy(offerDelete = false) }
}
