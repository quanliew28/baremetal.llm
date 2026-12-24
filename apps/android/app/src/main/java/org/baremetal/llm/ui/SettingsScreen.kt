package org.baremetal.llm.ui

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Switch
import androidx.compose.foundation.selection.selectable
import androidx.compose.ui.semantics.Role
import org.baremetal.llm.voice.OfflineSpeech
import org.baremetal.llm.voice.VoiceController
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import org.baremetal.llm.AppViewModel
import org.baremetal.llm.BuildConfig
import org.baremetal.llm.data.ModelLicenses
import org.baremetal.llm.model.AppSettings
import org.baremetal.llm.model.AppUiState
import java.util.Locale

@Composable
private fun LicenseAssetDialog(asset: String, onDismiss: () -> Unit) {
    val context = LocalContext.current
    val text = remember(asset) { ModelLicenses.readAsset(context, asset) }
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text(asset, style = MaterialTheme.typography.titleMedium) },
        text = {
            Box(
                modifier = Modifier
                    .heightIn(max = 420.dp)
                    .verticalScroll(rememberScrollState()),
            ) {
                SelectionContainer { Text(text, style = MaterialTheme.typography.bodySmall) }
            }
        },
        confirmButton = {
            TextButton(
                onClick = onDismiss,
                modifier = Modifier.semantics { contentDescription = "Close licence dialog" },
            ) { Text("Close") }
        },
    )
}

@Composable
private fun ThemeSelector(vm: AppViewModel, settings: AppSettings) {
    val palette = LocalBmllmPalette.current
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
    ) {
        listOf("system" to "System", "dark" to "Dark", "light" to "Light").forEach { (mode, label) ->
            FilterChip(
                selected = settings.themeMode == mode,
                onClick = { vm.updateSettings { it.copy(themeMode = mode) } },
                label = { Text(label, style = MaterialTheme.typography.labelMedium) },
                modifier = Modifier.semantics {
                    contentDescription = "$label theme" + if (settings.themeMode == mode) ", selected" else ""
                },
                colors = FilterChipDefaults.filterChipColors(
                    selectedContainerColor = palette.primary.copy(alpha = 0.14f),
                    selectedLabelColor = palette.primary,
                    labelColor = palette.metadata,
                ),
            )
        }
    }
}

@Composable
fun SettingsScreen(
    vm: AppViewModel,
    state: AppUiState,
    settings: AppSettings,
    voice: VoiceController,
    modifier: Modifier,
) {
    val palette = LocalBmllmPalette.current
    val busy = state.chat.generating || state.bench.running
    val modelMaxSeq = state.chat.modelInfo?.maxSeqLen
    var licenseAsset by remember { mutableStateOf<String?>(null) }
    Column(
        modifier = modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 12.dp, vertical = 8.dp),
        verticalArrangement = Arrangement.spacedBy(2.dp),
    ) {
        Text("Settings", style = MaterialTheme.typography.headlineSmall)
        Text(
            "Every setting changes runtime behaviour. Session settings need a rebuild; invalid values are rejected.",
            style = MaterialTheme.typography.bodySmall,
            color = palette.metadata,
            modifier = Modifier.padding(bottom = 4.dp),
        )
        state.settingsError?.let { ErrorBanner(it, onDismiss = vm::dismissSettingsMessage) }
        state.settingsNotice?.let { WarningBanner(it) }

        SectionCard("Appearance") {
            ThemeSelector(vm, settings)
            Text(
                "Dark: near-black background with muted phosphor-green accent. Light: off-white with dark green accent. " +
                    "Amber marks warnings, red is reserved for genuine errors. Theme changes affect presentation only.",
                style = MaterialTheme.typography.labelSmall,
                color = palette.metadata,
                modifier = Modifier.padding(top = 4.dp),
            )
        }

        SectionCard("Voice") {
            VoiceSettings(voice)
        }

        SectionCard("Sampling & generation") {
            StepperRow(
                "Temperature (0 = greedy)",
                String.format(Locale.US, "%.2f", settings.temperature),
                { vm.updateSettings { it.copy(temperature = (it.temperature - 0.05f).coerceAtLeast(0f)) } },
                { vm.updateSettings { it.copy(temperature = (it.temperature + 0.05f).coerceAtMost(2f)) } },
                hint = "Applies to next generation; no session rebuild",
            )
            StepperRow(
                "Top-k (0 = disabled)",
                settings.topK.toString(),
                { vm.updateSettings { it.copy(topK = (it.topK - 1).coerceAtLeast(0)) } },
                { vm.updateSettings { it.copy(topK = (it.topK + 1).coerceAtMost(500)) } },
            )
            StepperRow(
                "Top-p (1.0 = disabled)",
                String.format(Locale.US, "%.2f", settings.topP),
                { vm.updateSettings { it.copy(topP = (it.topP - 0.05f).coerceAtLeast(0.05f)) } },
                { vm.updateSettings { it.copy(topP = (it.topP + 0.05f).coerceAtMost(1f)) } },
            )
            StepperRow(
                "Seed",
                settings.seed.toString(),
                { vm.updateSettings { it.copy(seed = (it.seed - 1).coerceAtLeast(0)) } },
                { vm.updateSettings { it.copy(seed = it.seed + 1) } },
            )
            StepperRow(
                "Max generated tokens",
                settings.maxNewTokens.toString(),
                { vm.updateSettings { it.copy(maxNewTokens = (it.maxNewTokens - 16).coerceAtLeast(1)) } },
                { vm.updateSettings { it.copy(maxNewTokens = (it.maxNewTokens + 16).coerceAtMost(2048)) } },
                hint = if (modelMaxSeq != null) "Model max_seq_len $modelMaxSeq" else null,
            )
            if (state.chat.modelInfo?.qwen35 == true) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("Thinking", style = MaterialTheme.typography.bodyMedium)
                        Text(
                            "Qwen3.5 reasons before answering; applies from the next message.",
                            style = MaterialTheme.typography.labelSmall,
                            color = palette.metadata,
                        )
                    }
                    Switch(
                        checked = settings.thinking,
                        onCheckedChange = { checked ->
                            vm.updateSettings { it.copy(thinking = checked) }
                        },
                        enabled = !state.chat.generating,
                        modifier = Modifier.semantics { contentDescription = "Thinking mode toggle" },
                    )
                }
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text("Template history", style = MaterialTheme.typography.bodyMedium)
                        Text(
                            "Earlier replies are kept as the chat template shows them (answer only, " +
                                "no reasoning). Each message re-reads the history, so replies start slower.",
                            style = MaterialTheme.typography.labelSmall,
                            color = palette.metadata,
                        )
                    }
                    Switch(
                        checked = settings.templateHistory,
                        onCheckedChange = { checked ->
                            vm.updateSettings { it.copy(templateHistory = checked) }
                        },
                        enabled = !state.chat.generating,
                        modifier = Modifier.semantics { contentDescription = "Template history toggle" },
                    )
                }
            }
        }

        SectionCard("Session (context / workers / backend)") {
            StepperRow(
                "Context length",
                settings.contextLen.toString(),
                { vm.updateSettings { it.copy(contextLen = (it.contextLen - 128).coerceAtLeast(64)) } },
                { vm.updateSettings { it.copy(contextLen = (it.contextLen + 128).coerceAtMost(8192)) } },
                hint = if (modelMaxSeq != null) "Model max_seq_len $modelMaxSeq" else "Clamped to model max_seq_len",
            )
            StepperRow(
                "Threads / workers",
                settings.workers.toString(),
                { vm.updateSettings { it.copy(workers = (it.workers - 1).coerceAtLeast(1)) } },
                { vm.updateSettings { it.copy(workers = (it.workers + 1).coerceAtMost(16)) } },
            )
            Row(
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                Text("Backend", modifier = Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium)
                state.backendCapabilities.backends.forEach { backend ->
                    FilterChip(
                        selected = settings.backend == backend,
                        onClick = { vm.updateSettings { it.copy(backend = backend) } },
                        label = { Text(backend, style = MaterialTheme.typography.labelMedium) },
                        modifier = Modifier.semantics {
                            contentDescription = "$backend backend" +
                                if (settings.backend == backend) ", selected" else ""
                        },
                        colors = FilterChipDefaults.filterChipColors(
                            selectedContainerColor = palette.primary.copy(alpha = 0.14f),
                            selectedLabelColor = palette.primary,
                            labelColor = palette.metadata,
                        ),
                    )
                }
            }
            if (state.chat.sessionRebuildNeeded) {
                WarningBanner(
                    "Session rebuild needed: active ${state.chat.activeBackend.ifEmpty { "N/A" }} · " +
                        "${state.chat.activeWorkers} workers · ctx ${state.chat.activeContextLen}. " +
                        "The next prompt will rebuild the KV cache (messages are kept) or rebuild now.",
                    actionLabel = "Rebuild now",
                    onAction = vm::rebuildSessionNow,
                )
            } else if (state.chat.sessionReady) {
                Text(
                    "Active session: ${state.chat.activeBackend} · ${state.chat.activeWorkers} workers · ctx ${state.chat.activeContextLen}.",
                    style = MaterialTheme.typography.labelSmall,
                    color = palette.primary,
                )
            }
            Text(
                "Context, workers and backend changes require rebuilding the KV cache. The replacement session is " +
                    "allocated before the old one is released; if allocation fails the previous session is retained.",
                style = MaterialTheme.typography.labelSmall,
                color = palette.metadata,
                modifier = Modifier.padding(top = 4.dp),
            )
        }

        SectionCard("Benchmark configuration") {
            StepperRow(
                "Prompt tokens",
                settings.promptTokens.toString(),
                { vm.updateSettings { it.copy(promptTokens = (it.promptTokens - 4).coerceAtLeast(1)) } },
                { vm.updateSettings { it.copy(promptTokens = (it.promptTokens + 4).coerceAtMost(2048)) } },
                enabled = !busy,
            )
            StepperRow(
                "Output tokens",
                settings.outputTokens.toString(),
                { vm.updateSettings { it.copy(outputTokens = (it.outputTokens - 8).coerceAtLeast(1)) } },
                { vm.updateSettings { it.copy(outputTokens = (it.outputTokens + 8).coerceAtMost(1024)) } },
                enabled = !busy,
            )
            StepperRow(
                "Warm-up runs",
                settings.warmupRuns.toString(),
                { vm.updateSettings { it.copy(warmupRuns = (it.warmupRuns - 1).coerceAtLeast(0)) } },
                { vm.updateSettings { it.copy(warmupRuns = (it.warmupRuns + 1).coerceAtMost(10)) } },
                enabled = !busy,
            )
            StepperRow(
                "Repetitions (measured runs)",
                settings.measuredRuns.toString(),
                { vm.updateSettings { it.copy(measuredRuns = (it.measuredRuns - 1).coerceAtLeast(1)) } },
                { vm.updateSettings { it.copy(measuredRuns = (it.measuredRuns + 1).coerceAtMost(50)) } },
                enabled = !busy,
            )
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    "Stop at EOS (off = fixed work)",
                    modifier = Modifier.weight(1f),
                    style = MaterialTheme.typography.bodyMedium,
                )
                Switch(
                    checked = settings.stopAtEos,
                    onCheckedChange = { checked ->
                        vm.updateSettings { it.copy(stopAtEos = checked) }
                    },
                    enabled = !busy,
                    modifier = Modifier.semantics { contentDescription = "Stop at EOS toggle" },
                )
            }
            Text(
                "Benchmark runs are always headless (ui_enabled = false) and use the shared BenchConfig schema v1.",
                style = MaterialTheme.typography.labelSmall,
                color = palette.metadata,
            )
        }

        SectionCard("Model directory") {
            SelectionContainer {
                Text(vm.modelsDirPath(), style = MaterialTheme.typography.bodySmall)
            }
            ImportModelButton(vm, enabled = !busy && !state.chat.loadingModel)
            state.chat.models.forEach { model ->
                Text(
                    "${model.name} · ${fmtBytes(model.sizeBytes)}" +
                        if (model.name == state.chat.selectedModel) " (selected)" else "",
                    style = MaterialTheme.typography.bodySmall,
                )
            }
            if (state.chat.models.isEmpty()) {
                Text(
                    "No models imported yet.",
                    style = MaterialTheme.typography.bodySmall,
                    color = palette.metadata,
                )
            }
            Text(
                "Model import uses the system file picker (Storage Access Framework) and copies the GGUF into app-private filesDir/models. " +
                    "No storage permission and no INTERNET permission are declared.",
                style = MaterialTheme.typography.labelSmall,
                color = palette.metadata,
            )
        }

        SectionCard("About & licences") {
            Text(
                "baremetal.llm ${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE}) · " +
                    "build ${BuildConfig.GIT_COMMIT_SHORT} (${BuildConfig.GIT_COMMIT_FULL})" +
                    (if (BuildConfig.GIT_DIRTY) " dirty" else " clean") + " · " +
                    "Apache-2.0 · applicationId ${BuildConfig.APPLICATION_ID} · shared Rust core via JNI " +
                    "(platform/android cdylib, crates/inference-core, crates/telemetry) · no INTERNET permission · " +
                    "target aarch64-linux-android baseline (no target-cpu=native).",
                style = MaterialTheme.typography.bodySmall,
            )
            Text(
                "Project LICENSE and NOTICE, third-party notices (Rust jni crate, AndroidX, Kotlin, " +
                    "coroutine libraries, Spleen font notice) and known model licences are bundled in " +
                    "app assets and readable here. Model weights are not distributed in this APK; " +
                    "importing a model shows its licence (GGUF metadata if present, otherwise a " +
                    "known-model match or an honest N/A).",
                style = MaterialTheme.typography.bodySmall,
                color = palette.metadata,
            )
            listOf(
                "LICENSE" to "Project LICENSE (Apache-2.0)",
                "NOTICE" to "Project NOTICE",
                "THIRD_PARTY_NOTICES.txt" to "Third-party notices",
                "SPLEEN-LICENSE.txt" to "Spleen font notice",
                "model-licenses.json" to "Model licences",
            ).forEach { (asset, label) ->
                OutlinedButton(
                    onClick = { licenseAsset = asset },
                    modifier = Modifier
                        .padding(vertical = 2.dp)
                        .semantics { contentDescription = "Open $label" },
                ) { Text(label) }
            }
        }
        Text("", modifier = Modifier.padding(bottom = 8.dp))
        licenseAsset?.let { asset ->
            LicenseAssetDialog(asset = asset, onDismiss = { licenseAsset = null })
        }
    }
}

@Composable
private fun VoiceSettings(voice: VoiceController) {
    val palette = LocalBmllmPalette.current
    Row(verticalAlignment = Alignment.CenterVertically) {
        Column(modifier = Modifier.weight(1f)) {
            Text("Read replies aloud", style = MaterialTheme.typography.bodyMedium)
            Text(
                "Same as Voice on/off in Chat.",
                style = MaterialTheme.typography.labelSmall,
                color = palette.metadata,
            )
        }
        Switch(
            checked = voice.speakReplies,
            onCheckedChange = { voice.speakReplies = it },
            modifier = Modifier.semantics { contentDescription = "Read replies aloud toggle" },
        )
    }
    OfflineVoiceSettings(voice)
    if (!voice.ttsReady) {
        Text(
            voice.error ?: "Text-to-speech is starting…",
            style = MaterialTheme.typography.labelSmall,
            color = palette.amber,
            modifier = Modifier.padding(top = 4.dp),
        )
        return
    }
    Text(
        "Voice for ${java.util.Locale.getDefault().displayLanguage}. Tap one to hear it. " +
            "Offline voices run on the phone; online ones send the text to the TTS provider." +
            if (voice.offlineMode) " Offline voice is on: online voices are not used." else "",
        style = MaterialTheme.typography.labelSmall,
        color = palette.metadata,
        modifier = Modifier.padding(top = 6.dp, bottom = 2.dp),
    )
    val options = listOf<org.baremetal.llm.voice.VoiceOption?>(null) + voice.voices
    options.forEach { option ->
        val selected = voice.selectedVoice == option?.name
        val usable = !(voice.offlineMode && option != null && !option.offline)
        val title = option?.label ?: "System default"
        val detail = when {
            option == null -> "The TTS engine picks the voice"
            !option.installed -> "${if (option.offline) "offline" else "online"} · not downloaded yet"
            option.offline -> "offline"
            else -> "online"
        }
        Row(
            verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier
                .fillMaxWidth()
                .selectable(
                    selected = selected,
                    enabled = usable,
                    role = Role.RadioButton,
                    onClick = {
                        voice.selectVoice(option?.name)
                        voice.preview()
                    },
                ),
        ) {
            RadioButton(selected = selected, onClick = null, enabled = usable)
            Column(modifier = Modifier.padding(start = 8.dp)) {
                Text(
                    title,
                    style = MaterialTheme.typography.bodyMedium,
                    color = if (usable) MaterialTheme.colorScheme.onSurface else palette.metadata,
                )
                Text(detail, style = MaterialTheme.typography.labelSmall, color = palette.metadata)
            }
        }
    }
    if (voice.voices.isEmpty()) {
        Text(
            "The TTS engine lists no separate voices for this language.",
            style = MaterialTheme.typography.labelSmall,
            color = palette.metadata,
        )
    }
    OutlinedButton(
        onClick = { if (voice.speaking) voice.stopSpeaking() else voice.preview() },
        modifier = Modifier.padding(top = 4.dp),
    ) { Text(if (voice.speaking) "Stop" else "Play sample") }
}

@Composable
private fun OfflineVoiceSettings(voice: VoiceController) {
    val palette = LocalBmllmPalette.current
    val offline = voice.offline
    val pickZip = androidx.activity.compose.rememberLauncherForActivityResult(
        androidx.activity.result.contract.ActivityResultContracts.OpenDocument(),
    ) { uri -> if (uri != null) voice.importOfflineModel(uri) }
    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(top = 6.dp)) {
        Column(modifier = Modifier.weight(1f)) {
            Text("Offline voice", style = MaterialTheme.typography.bodyMedium)
            Text(
                "Speech is recognized on the phone with Vosk and only offline voices read replies. " +
                    "Nothing is sent to Google; recognition is less accurate.",
                style = MaterialTheme.typography.labelSmall,
                color = palette.metadata,
            )
        }
        Switch(
            checked = voice.offlineMode,
            onCheckedChange = { voice.offlineMode = it },
            modifier = Modifier.semantics { contentDescription = "Offline voice toggle" },
        )
    }
    val (statusText, statusColor) = when (offline.status) {
        OfflineSpeech.Status.READY -> "Offline speech model: ${offline.modelName ?: "ready"}" to palette.primary
        OfflineSpeech.Status.LOADING -> "Offline speech model: loading…" to palette.metadata
        OfflineSpeech.Status.IMPORTING -> "Offline speech model: importing…" to palette.metadata
        OfflineSpeech.Status.FAILED -> "Offline speech model: ${offline.detail ?: "failed"}" to palette.amber
        OfflineSpeech.Status.NOT_INSTALLED ->
            (if (offline.installed()) "Offline speech model: installed, loads when Offline voice is on"
            else "Offline speech model: not installed") to
                (if (voice.offlineMode) palette.amber else palette.metadata)
    }
    Text(statusText, style = MaterialTheme.typography.labelSmall, color = statusColor)
    if (offline.status == OfflineSpeech.Status.NOT_INSTALLED && !offline.installed()) {
        Text(
            "Import a Vosk model .zip for your language, for example vosk-model-small-vn-0.4.zip " +
                "for Vietnamese (alphacephei.com/vosk/models).",
            style = MaterialTheme.typography.labelSmall,
            color = palette.metadata,
        )
    }
    OutlinedButton(
        onClick = { pickZip.launch(arrayOf("application/zip", "application/x-zip-compressed", "application/octet-stream")) },
        enabled = offline.status != OfflineSpeech.Status.IMPORTING && offline.status != OfflineSpeech.Status.LOADING,
        modifier = Modifier.padding(top = 4.dp),
    ) { Text(if (offline.installed()) "Replace offline speech model (.zip)" else "Import offline speech model (.zip)") }
}
