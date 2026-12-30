package org.baremetal.llm.data

import org.json.JSONArray
import org.json.JSONObject

data class ContextRefusal(val axis: String, val reason: String, val remedy: String) {
    override fun toString(): String = "$axis: $reason. To fix: $remedy."
}

data class ContextCard(
    val preset: String,
    val explanation: String,
    val tradeOff: String,
    val experimental: Boolean,
    val selected: Boolean,
    val active: Boolean,
    val residentBytes: Long?,
    val neededBytes: Long?,
    val refusal: ContextRefusal?,
)

data class ContextSetting(
    val id: String,
    val label: String,
    val value: String,
    /** Null for a number. */
    val choices: List<String>?,
)

data class ContextProfile(val name: String, val choice: String, val refusal: ContextRefusal?)

/** The panel of the native side, see `panel_json.rs`. */
data class ContextPanel(
    val model: String,
    val technology: String,
    val nativeContext: Long,
    val requestedTokens: Long,
    val logicalTokens: Long,
    val attentionSlots: Long,
    val residentBytes: Long,
    val storageBytes: Long,
    val decodeTokS: Double?,
    val choice: String,
    val cards: List<ContextCard>,
    val settings: List<ContextSetting>,
    val refusals: List<ContextRefusal>,
    val profiles: List<ContextProfile>,
    /** Estimated bytes by kind, in the order shown; empty when unknown. */
    val estimate: List<Pair<String, Long>>,
    val freeAfter: Long?,
    /** Live counters by name; empty with the full cache. */
    val metrics: List<Pair<String, Long>>,
    val records: Long,
    val replayable: Boolean,
    val historyTokens: Long,
    val autoReason: String?,
    val switchNote: String?,
    val switchLossy: Boolean,
    val sessionsAvailable: Boolean,
    val sessionsReason: String,
)

private val ESTIMATE_KINDS = listOf(
    "kv" to "KV cache and pages",
    "index" to "Retrieval index",
    "scratch" to "Scratch buffers",
    "prefetch" to "Prefetch buffers",
    "orbital" to "Factual memory",
    "overhead" to "Runtime overhead",
)

private val METRIC_NAMES = listOf(
    "exact_tokens" to "Tokens kept exactly",
    "retrieved_tokens" to "Tokens read from pages",
    "dropped_tokens" to "Tokens forgotten",
    "pages_held" to "Pages held",
    "page_hits" to "Page hits",
    "page_misses" to "Page misses",
    "page_errors" to "Page errors",
    "prefetch_hits" to "Prefetch hits",
    "selections" to "Page selections",
    "storage_read" to "Bytes read from storage",
    "storage_written" to "Bytes written to storage",
)

private fun JSONObject.textOrNull(key: String): String? =
    if (isNull(key)) null else optString(key)

private fun JSONObject.longOrNull(key: String): Long? =
    if (isNull(key)) null else optLong(key)

private fun refusal(o: JSONObject?): ContextRefusal? =
    o?.let { ContextRefusal(it.optString("axis"), it.optString("reason"), it.optString("remedy")) }

private fun <T> JSONArray?.map(f: (JSONObject) -> T): List<T> =
    if (this == null) emptyList() else (0 until length()).map { f(optJSONObject(it)!!) }

fun parseContextPanel(json: String): ContextPanel {
    val o = JSONObject(json)
    val view = o.optJSONObject("overview")!!
    val estimate = o.optJSONObject("estimate")
    val metrics = o.optJSONObject("metrics")
    val switch = o.optJSONObject("switch")
    val sessions = o.optJSONObject("sessions")!!
    return ContextPanel(
        model = view.optString("model"),
        technology = view.optString("technology"),
        nativeContext = view.optLong("native_context"),
        requestedTokens = view.optLong("requested_tokens"),
        logicalTokens = view.optLong("logical_tokens"),
        attentionSlots = view.optLong("attention_slots"),
        residentBytes = view.optLong("resident_bytes"),
        storageBytes = view.optLong("storage_bytes"),
        decodeTokS = if (view.isNull("decode_tok_s")) null else view.optDouble("decode_tok_s"),
        choice = o.optString("choice"),
        cards = o.optJSONArray("cards").map { c ->
            ContextCard(
                preset = c.optString("preset"),
                explanation = c.optString("explanation"),
                tradeOff = c.optString("trade_off"),
                experimental = c.optBoolean("experimental"),
                selected = c.optBoolean("selected"),
                active = c.optBoolean("active"),
                residentBytes = c.longOrNull("resident_bytes"),
                neededBytes = c.longOrNull("needed_bytes"),
                refusal = refusal(c.optJSONObject("refusal")),
            )
        },
        settings = o.optJSONArray("settings").map { s ->
            val choices = s.optJSONArray("choices")
            ContextSetting(
                id = s.optString("id"),
                label = s.optString("label"),
                value = s.optString("value"),
                choices = choices?.let { a -> (0 until a.length()).map { a.optString(it) } },
            )
        },
        refusals = o.optJSONArray("refusals").map { refusal(it)!! },
        profiles = o.optJSONArray("profiles").map { p ->
            ContextProfile(p.optString("name"), p.optString("choice"), refusal(p.optJSONObject("refusal")))
        },
        estimate = estimate?.let { e -> ESTIMATE_KINDS.map { (k, name) -> name to e.optLong(k) } }
            ?: emptyList(),
        freeAfter = estimate?.longOrNull("free_after"),
        metrics = metrics?.let { m -> METRIC_NAMES.map { (k, name) -> name to m.optLong(k) } }
            ?: emptyList(),
        records = o.optLong("records"),
        replayable = o.optBoolean("replayable"),
        historyTokens = o.optLong("history_tokens"),
        autoReason = o.textOrNull("auto_reason"),
        switchNote = switch?.optString("note"),
        switchLossy = switch?.optBoolean("lossy") ?: false,
        sessionsAvailable = sessions.optBoolean("available"),
        sessionsReason = sessions.optString("reason"),
    )
}
