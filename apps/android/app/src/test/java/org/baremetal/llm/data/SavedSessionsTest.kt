package org.baremetal.llm.data

import org.baremetal.llm.model.ChatMessage
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

private class Backend : SessionsBackend {
    val calls = mutableListOf<String>()
    var stored = mutableListOf("aa", "bb")
    var failure: String? = null
    var session = true
    var due = false

    override fun save(chat: String, onlyIfDue: Boolean): String? {
        calls += "save $onlyIfDue"
        failure?.let { throw RuntimeException(it) }
        if (!session) return null
        return if (onlyIfDue && !due) "" else "{}"
    }

    override fun restore(id: String): String? {
        calls += "restore $id"
        failure?.let { throw RuntimeException(it) }
        val chat = "[{\\\"role\\\":\\\"user\\\",\\\"text\\\":\\\"hi\\\",\\\"unsent\\\":false}]"
        return """{"chat":"$chat","choice":"preset=sliding","thinking":true,"template_history":false,
            "tokens":12,"context_len":2048}"""
    }

    override fun list(): String = stored.joinToString(",", "[", "]") {
        """{"id":"$it","saved_ms":5,"bytes":10,"tokens":3,"model":"m"}"""
    }

    override fun delete(id: String) {
        calls += "delete $id"
        if (id.isEmpty()) stored.clear() else stored.remove(id)
    }
}

class SavedSessionsTest {
    private val backend = Backend()
    private var generating = false
    private val controller = SessionsController(backend) { generating }
    private val messages = listOf(ChatMessage("user", "hi"))

    @Test
    fun savingListsWithSizeAndDateAndShowsNamedErrors() {
        controller.save(messages)
        assertEquals("Saved.", controller.state.value.message)
        val first = controller.state.value.list.first()
        assertEquals(10L, first.bytes)
        assertEquals(5L, first.savedMs)

        backend.failure = "FullCache: choose a context mode"
        controller.save(messages)
        assertTrue(controller.state.value.error!!.contains("FullCache"))

        backend.failure = null
        backend.session = false
        controller.save(messages)
        assertTrue(controller.state.value.error!!.contains("Load a model"))
    }

    @Test
    fun nothingRunsDuringATurn() {
        generating = true
        controller.save(messages)
        controller.checkpoint(messages)
        assertNull(controller.restore("aa"))
        controller.delete("aa")
        assertEquals(emptyList<String>(), backend.calls)
    }

    @Test
    fun aCheckpointThatIsNotDueSaysNothing() {
        controller.checkpoint(messages)
        assertEquals(listOf("save true"), backend.calls)
        assertNull(controller.state.value.message)
        assertTrue(controller.state.value.list.isEmpty())
        backend.due = true
        controller.checkpoint(messages)
        assertEquals(2, controller.state.value.list.size)
    }

    @Test
    fun restoringGivesTheMessagesAndSettingsBack() {
        val restored = controller.restore("aa")!!
        assertEquals(messages, restored.messages)
        assertEquals("preset=sliding", restored.choice)
        assertTrue(restored.thinking)
        assertEquals(12, restored.tokens)

        backend.failure = "OtherModel: saved with another model file"
        assertNull(controller.restore("aa"))
        assertTrue(controller.state.value.error!!.startsWith("Not restored"))
    }

    @Test
    fun deletingOneLeavesTheOthers() {
        controller.delete("aa")
        assertEquals(listOf("bb"), controller.state.value.list.map { it.id })
        controller.deleteAll()
        assertTrue(controller.state.value.list.isEmpty())
    }

    @Test
    fun turningConsentOffOffersToDeleteAndStopsAskingToSave() {
        val choice = "preset=sliding\npersistence=automatic"
        assertEquals("preset=sliding\npersistence=off", controller.consentChanged(false, choice))
        assertTrue(controller.state.value.offerDelete)
        controller.dismissOffer()
        assertEquals(2, backend.stored.size)
        assertEquals(choice, controller.consentChanged(true, choice))
        assertEquals("", controller.consentChanged(false, ""))
    }

    @Test
    fun theChatRoundTrips() {
        val all = listOf(
            ChatMessage("user", "a \"quoted\"\nline", unsent = true),
            ChatMessage("assistant", "b", label = "kept", reasoning = "why"),
        )
        assertEquals(all, decodeChat(encodeChat(all)))
    }
}
