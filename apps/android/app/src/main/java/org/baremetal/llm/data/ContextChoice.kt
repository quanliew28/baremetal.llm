package org.baremetal.llm.data

/**
 * A context choice as the native side reads it: lines of `id=value`. Empty
 * means none, and sessions are then opened as they always were.
 */
object ContextChoice {
    /** Settings that belong to a technology and are dropped with it. */
    private val AXES = setOf("kv-key", "kv-value", "context-storage", "retrieval", "factual")

    fun parse(choice: String): LinkedHashMap<String, String> {
        val out = LinkedHashMap<String, String>()
        for (line in choice.lineSequence()) {
            val at = line.indexOf('=')
            if (at > 0) out[line.substring(0, at).trim()] = line.substring(at + 1).trim()
        }
        return out
    }

    private fun write(map: Map<String, String>): String =
        map.entries.joinToString("\n") { "${it.key}=${it.value}" }

    /** Another technology: the numbers the user set stay. */
    fun withPreset(choice: String, preset: String): String {
        val kept = parse(choice).filterKeys { it != "preset" && it !in AXES }
        return write(linkedMapOf("preset" to preset) + kept)
    }

    /** One setting changed; `preset` names what runs where the choice has none. */
    fun with(choice: String, preset: String, id: String, value: String): String {
        val map = parse(choice)
        if ("preset" !in map) map["preset"] = preset
        map[id] = value
        return write(map)
    }

    fun preset(choice: String): String? = parse(choice)["preset"]
}
