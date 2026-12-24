package org.baremetal.llm.data

/** Language the model is asked to reply in. Vietnamese is the default. */
enum class ReplyLanguage(val code: String, val label: String, private val instruction: String) {
    VIETNAMESE("vi", "Tiếng Việt", "Hãy trả lời bằng tiếng Việt."),
    ENGLISH("en", "English", "Answer in English."),
    ;

    /**
     * Instruction to put before [text], or null when none is needed. Measured
     * on Qwen3.5 0.8B: a leading Vietnamese instruction makes it answer in
     * Vietnamese even to English questions, while adding "Answer in English."
     * to an English question made its answers worse, so English questions
     * are sent unchanged.
     */
    fun instructionFor(text: String): String? =
        if (this == ENGLISH && looksEnglish(text)) null else instruction

    companion object {
        fun fromCode(code: String?): ReplyLanguage? = entries.firstOrNull { it.code == code }
    }
}

// Common English words that are not also Vietnamese syllables typed without
// accents ("an", "do", "to", "me", "the", "can", "it", ... are left out).
private val commonEnglishWords = setOf(
    "is", "are", "was", "were", "does", "did", "could", "would", "should", "will",
    "what", "how", "why", "who", "where", "when", "which", "you", "my", "your", "we",
    "this", "that", "of", "for", "with", "about", "and", "please", "tell", "explain",
    "write", "give", "make", "hello", "thanks", "thank",
)

/**
 * True when [text] reads as English: no letters outside ASCII and at least a
 * quarter of its words are common English words that are not also unaccented
 * Vietnamese syllables.
 */
fun looksEnglish(text: String): Boolean {
    if (text.any { it.isLetter() && it.code > 127 }) return false
    val words = Regex("[A-Za-z']+").findAll(text.lowercase()).map { it.value }.toList()
    if (words.size < 2) return false
    val hits = words.count { it in commonEnglishWords }
    return hits >= 1 && hits * 4 >= words.size
}
