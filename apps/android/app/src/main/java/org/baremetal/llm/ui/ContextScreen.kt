package org.baremetal.llm.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import org.baremetal.llm.AppViewModel
import org.baremetal.llm.data.ContextCard
import org.baremetal.llm.data.ContextChoice
import org.baremetal.llm.data.ContextPanel
import org.baremetal.llm.data.ContextSetting
import org.baremetal.llm.model.AppUiState
import org.baremetal.llm.model.ContextUiState
import java.text.DateFormat
import java.util.Date
import java.util.Locale

private enum class Confirm { APPLY, RESET, FORGET }

@Composable
fun ContextScreen(vm: AppViewModel, state: AppUiState, modifier: Modifier = Modifier) {
    val context = state.context
    var confirm by remember { mutableStateOf<Confirm?>(null) }
    LaunchedEffect(state.chat.modelInfo, state.chat.generating) { vm.refreshContext() }
    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 12.dp, vertical = 8.dp),
    ) {
        context.error?.let { ErrorBanner(it) { vm.draftContext(context.draft) } }
        context.message?.let { InfoBanner(it) }
        val panel = context.panel
        if (panel == null) {
            SectionCard("Context") {
                Text("Load a model to see what fits it.", style = MaterialTheme.typography.bodyMedium)
            }
        } else {
            Overview(panel)
            Technologies(vm, context, panel)
            Advanced(vm, context, panel)
            Apply(context, panel) { confirm = it }
            Memory(panel)
            Statistics(panel)
            Profiles(vm, context, panel)
        }
        Sessions(vm, context, panel, state.chat.generating)
        Switches(vm, context)
        SectionCard("Conversation") {
            OutlinedButton(onClick = { confirm = Confirm.FORGET }, enabled = !state.chat.generating) {
                Text("Forget conversation")
            }
            if (context.stored.isNotEmpty()) {
                TextButton(onClick = { confirm = Confirm.RESET }) { Text("Use no context choice") }
            }
        }
    }
    confirm?.let { which ->
        val panel = context.panel
        val (title, text) = when (which) {
            Confirm.APPLY -> "Switch context?" to buildString {
                append("The history of ${panel?.historyTokens ?: 0} tokens is replayed into the new memory. ")
                append("If that fails, the session you have now is kept.")
                panel?.switchNote?.let { append("\n\n$it") }
                if (panel?.switchLossy == true) append("\n\nThis switch loses history or precision.")
            }
            Confirm.RESET -> "Use no context choice?" to
                "The history is replayed into the full cache, as before. If that fails, nothing changes."
            Confirm.FORGET -> "Forget conversation?" to
                "Messages, history, stored facts, page files and this conversation's saved sessions are deleted. " +
                    "This cannot be undone."
        }
        AlertDialog(
            onDismissRequest = { confirm = null },
            title = { Text(title) },
            text = { Text(text) },
            confirmButton = {
                TextButton(onClick = {
                    confirm = null
                    when (which) {
                        Confirm.APPLY -> context.draft?.let(vm::applyContextChoice)
                        Confirm.RESET -> vm.applyContextChoice("")
                        Confirm.FORGET -> vm.forgetConversation()
                    }
                }) { Text("Continue") }
            },
            dismissButton = { TextButton(onClick = { confirm = null }) { Text("Cancel") } },
        )
    }
}

private fun tokens(n: Long): String = String.format(Locale.US, "%,d", n)

@Composable
private fun Overview(panel: ContextPanel) {
    SectionCard("Overview") {
        MetricRow("Model", panel.model)
        MetricRow("Context technology", panel.technology)
        MetricRow("Native context limit", tokens(panel.nativeContext), hint = "what the model was trained for")
        MetricRow("Requested context length", tokens(panel.requestedTokens))
        MetricRow("Logical history", tokens(panel.logicalTokens), hint = "tokens the session has taken in")
        MetricRow("Attention slots", tokens(panel.attentionSlots), hint = "tokens one step reads")
        MetricRow("Resident context memory", fmtBytes(panel.residentBytes))
        MetricRow("Persistent storage", fmtBytes(panel.storageBytes))
        MetricRow("Decode speed", panel.decodeTokS?.let { "${fmtSpeed(it)} tok/s" } ?: "N/A")
        panel.autoReason?.let { MetricRow("Auto chose it because", it) }
    }
}

@Composable
private fun Technologies(vm: AppViewModel, context: ContextUiState, panel: ContextPanel) {
    val base = context.draft ?: context.stored
    SectionCard("Context technology") {
        panel.cards.forEach { card ->
            Technology(card) { vm.draftContext(ContextChoice.withPreset(base, card.preset)) }
        }
    }
}

@Composable
private fun Technology(card: ContextCard, onSelect: () -> Unit) {
    val palette = LocalBmllmPalette.current
    Column(Modifier.fillMaxWidth().padding(vertical = 6.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            FilterChip(
                selected = card.selected,
                onClick = onSelect,
                enabled = card.refusal == null || card.selected,
                label = { Text(card.preset) },
                modifier = Modifier.semantics { contentDescription = "Select ${card.preset}" },
            )
            Spacer(Modifier.weight(1f))
            val tags = listOfNotNull(
                "running".takeIf { card.active },
                "experimental".takeIf { card.experimental },
            )
            Text(tags.joinToString(", "), style = MaterialTheme.typography.labelSmall, color = palette.metadata)
        }
        Text(card.explanation, style = MaterialTheme.typography.bodySmall)
        Text(card.tradeOff, style = MaterialTheme.typography.bodySmall, color = palette.metadata)
        val memory = card.residentBytes?.let { "Estimated memory ${fmtBytes(it)}" }
            ?: card.neededBytes?.let { "Needs at least ${fmtBytes(it)}, over the budget" }
        memory?.let { Text(it, style = MaterialTheme.typography.labelSmall, color = palette.metadata) }
        // A card that cannot be switched on says why; a refused one can still
        // be opened to change its settings once it is selected.
        card.refusal?.let {
            Text("Unavailable. $it", style = MaterialTheme.typography.labelSmall, color = LocalBmllmPalette.current.amber)
        }
    }
}

@OptIn(ExperimentalLayoutApi::class)
@Composable
private fun Advanced(vm: AppViewModel, context: ContextUiState, panel: ContextPanel) {
    val base = context.draft ?: context.stored
    val preset = panel.cards.firstOrNull { it.selected }?.preset ?: "full"
    val set = { id: String, value: String ->
        vm.draftContext(ContextChoice.with(base, preset, id, value))
    }
    SectionCard("Advanced settings") {
        panel.settings.forEach { setting ->
            if (setting.choices == null) {
                NumberSetting(setting) { set(setting.id, it) }
            } else {
                Text(setting.label, style = MaterialTheme.typography.bodyMedium)
                FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    setting.choices.forEach { choice ->
                        FilterChip(
                            selected = choice == setting.value,
                            onClick = { set(setting.id, choice) },
                            label = { Text(choice) },
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun NumberSetting(setting: ContextSetting, onSet: (String) -> Unit) {
    var text by remember(setting.id, setting.value) { mutableStateOf(setting.value) }
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        OutlinedTextField(
            value = text,
            onValueChange = { text = it.filter(Char::isDigit) },
            label = { Text(setting.label) },
            singleLine = true,
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
            modifier = Modifier.weight(1f),
        )
        TextButton(onClick = { onSet(text) }, enabled = text.isNotEmpty() && text != setting.value) {
            Text("Set")
        }
    }
}

@Composable
private fun Apply(context: ContextUiState, panel: ContextPanel, ask: (Confirm) -> Unit) {
    if (context.draft == null) return
    val palette = LocalBmllmPalette.current
    SectionCard("Apply") {
        panel.refusals.forEach {
            Text(it.toString(), style = MaterialTheme.typography.bodySmall, color = LocalBmllmPalette.current.amber)
        }
        if (!panel.replayable) {
            Text("This history cannot be replayed. Forget the conversation to switch.", color = LocalBmllmPalette.current.amber)
        }
        Button(
            onClick = { ask(Confirm.APPLY) },
            enabled = !context.busy && panel.refusals.isEmpty() && panel.replayable,
        ) { Text(if (context.busy) "Switching…" else "Apply") }
    }
}

@Composable
private fun Memory(panel: ContextPanel) {
    if (panel.estimate.isEmpty()) return
    val total = panel.estimate.sumOf { it.second }.coerceAtLeast(1L)
    SectionCard("Memory allocation (estimate)") {
        panel.estimate.filter { it.second > 0 }.forEach { (name, bytes) ->
            MetricRow(name, fmtBytes(bytes))
            LinearProgressIndicator(
                progress = { bytes.toFloat() / total },
                modifier = Modifier
                    .fillMaxWidth()
                    .height(4.dp),
            )
        }
        panel.freeAfter?.let { MetricRow("Free memory left", fmtBytes(it)) }
    }
}

@Composable
private fun Statistics(panel: ContextPanel) {
    SectionCard("Live statistics") {
        if (panel.metrics.isEmpty()) {
            Text("The full cache has no tiers to count.", style = MaterialTheme.typography.bodySmall)
        } else {
            panel.metrics.forEach { (name, value) -> MetricRow(name, tokens(value)) }
        }
        MetricRow("Facts remembered", tokens(panel.records))
    }
}

@Composable
private fun Sessions(vm: AppViewModel, context: ContextUiState, panel: ContextPanel?, generating: Boolean) {
    val palette = LocalBmllmPalette.current
    val sessions = context.sessions
    var deleting by remember { mutableStateOf<String?>(null) }
    SectionCard("Sessions") {
        Toggle("Keep sessions on this phone", context.consent, vm::setContextConsent)
        Text(
            "Nothing is encrypted: anyone who can read the app's files can read the conversation from them.",
            style = MaterialTheme.typography.labelSmall,
            color = palette.amber,
        )
        if (panel != null && !panel.sessionsAvailable) {
            Text(panel.sessionsReason, style = MaterialTheme.typography.bodySmall)
        }
        sessions.error?.let { Text(it, style = MaterialTheme.typography.bodySmall, color = palette.amber) }
        sessions.message?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
        Button(
            onClick = vm::saveSessionNow,
            enabled = context.consent && !generating && panel?.sessionsAvailable == true,
        ) { Text("Save now") }
        sessions.list.forEach { saved ->
            Column(Modifier.fillMaxWidth().padding(vertical = 4.dp)) {
                Text(date(saved.savedMs), style = MaterialTheme.typography.bodyMedium)
                Text(
                    "${fmtBytes(saved.bytes)}, ${tokens(saved.tokens)} tokens, ${saved.model}",
                    style = MaterialTheme.typography.labelSmall,
                    color = palette.metadata,
                )
                Row {
                    TextButton(
                        onClick = { vm.restoreSavedSession(saved.id) },
                        enabled = context.consent && !generating,
                    ) { Text("Restore") }
                    TextButton(onClick = { deleting = saved.id }, enabled = !generating) { Text("Delete") }
                }
            }
        }
        if (sessions.list.isNotEmpty()) {
            TextButton(onClick = { deleting = "" }, enabled = !generating) { Text("Delete all") }
        }
        Text(
            "Automatic saves happen between replies, when \"Saving the session\" is set to automatic.",
            style = MaterialTheme.typography.labelSmall,
            color = palette.metadata,
        )
    }
    deleting?.let { id ->
        Ask(
            title = if (id.isEmpty()) "Delete all saved sessions?" else "Delete this saved session?",
            text = "This cannot be undone.",
            confirm = "Delete",
            onConfirm = {
                if (id.isEmpty()) vm.deleteAllSavedSessions() else vm.deleteSavedSession(id)
                deleting = null
            },
            onDismiss = { deleting = null },
        )
    }
    if (sessions.offerDelete) {
        Ask(
            title = "Saving is off",
            text = "Saved sessions are still on this phone. Delete them?",
            confirm = "Delete all",
            onConfirm = vm::deleteAllSavedSessions,
            onDismiss = vm::keepSavedSessions,
        )
    }
}

@Composable
private fun Ask(title: String, text: String, confirm: String, onConfirm: () -> Unit, onDismiss: () -> Unit) {
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(title) },
        text = { Text(text) },
        confirmButton = { TextButton(onClick = onConfirm) { Text(confirm) } },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Keep") } },
    )
}

private fun date(ms: Long): String =
    DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT).format(Date(ms))

@Composable
private fun Profiles(vm: AppViewModel, context: ContextUiState, panel: ContextPanel) {
    val palette = LocalBmllmPalette.current
    var name by remember { mutableStateOf("") }
    SectionCard("Profiles") {
        panel.profiles.forEach { profile ->
            TextButton(onClick = { vm.draftContext(profile.choice) }) { Text(profile.name) }
            profile.refusal?.let {
                Text(it.toString(), style = MaterialTheme.typography.labelSmall, color = palette.metadata)
            }
        }
        context.profiles.forEach { saved ->
            Row(verticalAlignment = Alignment.CenterVertically) {
                TextButton(onClick = { vm.draftContext(saved.choice) }, modifier = Modifier.weight(1f)) {
                    val other = if (saved.model == panel.model) "" else " (saved with ${saved.model})"
                    Text(saved.name + other)
                }
                TextButton(onClick = { vm.deleteContextProfile(saved.name) }) { Text("Delete") }
            }
        }
        OutlinedTextField(
            value = name,
            onValueChange = { name = it.take(32) },
            label = { Text("Save what is shown as") },
            singleLine = true,
            modifier = Modifier.fillMaxWidth(),
        )
        TextButton(onClick = { vm.saveContextProfile(name); name = "" }, enabled = name.isNotBlank()) {
            Text("Save profile")
        }
    }
}

@Composable
private fun Switches(vm: AppViewModel, context: ContextUiState) {
    SectionCard("Permissions") {
        Toggle("Allow experimental modes", context.experimental, vm::setContextExperimental)
    }
}

@Composable
private fun Toggle(label: String, on: Boolean, set: (Boolean) -> Unit) {
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Text(label, style = MaterialTheme.typography.bodyMedium, modifier = Modifier.weight(1f))
        Switch(checked = on, onCheckedChange = set, modifier = Modifier.semantics { contentDescription = label })
    }
}
