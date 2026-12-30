package org.baremetal.llm.engine

import org.junit.Assert.assertEquals
import org.junit.Test

private class Engine : NativeEngine {
    val opened = mutableListOf<String>()
    var next = 1L

    override fun openModelWithBackend(path: String, backend: String): Long = next++
    override fun freeModel(handle: Long) = Unit
    override fun modelInfo(handle: Long): String = "{}"
    override fun createSession(model: Long, contextLen: Int, workers: Int, backend: String): Long {
        opened += "plain"
        return next++
    }
    override fun openContextSession(
        model: Long,
        contextLen: Int,
        workers: Int,
        backend: String,
        options: ContextOptions,
    ): Long {
        opened += options.choice
        return next++
    }
    override fun freeSession(handle: Long) = Unit
    override fun stats(session: Long): String = "{}"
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
    ): String = "{}"
    override fun cancel(handle: Long) = Unit
    override fun setThinking(session: Long, enabled: Boolean) = Unit
    override fun setTemplateHistory(session: Long, enabled: Boolean) = Unit
    override fun reset(session: Long) = Unit
    override fun metrics(session: Long): String = "{}"
}

class ContextSessionTest {
    @Test
    fun withoutAStoredChoiceTheSessionIsOpenedAsBefore() {
        val engine = Engine()
        var choice = ""
        val manager = SessionManager(engine, contextOptions = { ContextOptions(choice) })
        manager.rebuildSession("p", "m", 64, 1, "scalar")
        choice = "preset=horizon"
        manager.rebuildSession("p", "m", 128, 1, "scalar")
        assertEquals(listOf("plain", "preset=horizon"), engine.opened)
    }

    @Test
    fun applyingWithoutASessionChangesNothing() {
        val manager = SessionManager(Engine())
        assertEquals(null, manager.applyContext(ContextOptions("preset=full"), 64))
        assertEquals(null, manager.contextPanel(ContextOptions(), 64))
    }
}
