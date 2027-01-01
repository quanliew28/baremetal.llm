package org.baremetal.llm.data

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ContextPanelTest {
    @Test
    fun aChoiceKeepsNumbersAcrossTechnologies() {
        var choice = ContextChoice.with("", "full", "window", "2048")
        choice = ContextChoice.with(choice, "full", "kv-key", "int8")
        choice = ContextChoice.withPreset(choice, "horizon")
        assertEquals("preset=horizon\nwindow=2048", choice)
        assertEquals("horizon", ContextChoice.preset(choice))
        assertNull(ContextChoice.preset(""))
    }

    @Test
    fun thePanelIsReadAsWritten() {
        val json = """{"version":1,"choice":"preset=full","overview":{"model":"m","technology":"full",
            "native_context":8192,"requested_tokens":512,"logical_tokens":40,"attention_slots":39,
            "resident_bytes":1000,"storage_bytes":0,"decode_tok_s":null},
            "cards":[{"preset":"hybrid","explanation":"e","trade_off":"t","experimental":true,
            "selected":false,"active":false,"resident_bytes":null,"needed_bytes":5,
            "refusal":{"axis":"experimental","reason":"r","remedy":"x"}}],
            "settings":[{"id":"window","label":"W","value":"1024","choices":null},
            {"id":"kv-key","label":"K","value":"native","choices":["native","int8"]}],
            "refusals":[],"estimate":null,"metrics":null,"profiles":[],"auto_reason":null,"switch":null,
            "sessions":{"available":false,"reason":"no"},"records":2,"replayable":true,"history_tokens":40}"""
        val panel = parseContextPanel(json)
        assertEquals(8192, panel.nativeContext)
        assertEquals(512, panel.requestedTokens)
        assertEquals(40, panel.logicalTokens)
        assertEquals(39, panel.attentionSlots)
        assertNull(panel.decodeTokS)
        assertNull(panel.switchNote)
        assertEquals("x", panel.cards.single().refusal?.remedy)
        assertEquals(5L, panel.cards.single().neededBytes)
        assertNull(panel.settings[0].choices)
        assertEquals(listOf("native", "int8"), panel.settings[1].choices)
        assertEquals("no", panel.sessionsReason)
    }
}
