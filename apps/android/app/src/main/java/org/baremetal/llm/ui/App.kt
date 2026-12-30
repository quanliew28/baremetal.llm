package org.baremetal.llm.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import org.baremetal.llm.AppViewModel
import org.baremetal.llm.model.AppSettings
import org.baremetal.llm.model.AppUiState
import org.baremetal.llm.model.ModelLicenseNotice

private val destinations = listOf("Chat", "Context", "Benchmark", "System", "Settings")

@Composable
private fun ModelLicenseDialog(notice: ModelLicenseNotice, onDismiss: () -> Unit) {
    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("Model licence", style = MaterialTheme.typography.titleLarge) },
        text = {
            Column(
                modifier = Modifier
                    .heightIn(max = 420.dp)
                    .verticalScroll(rememberScrollState()),
            ) {
                Text("File: ${notice.fileName}", style = MaterialTheme.typography.bodySmall)
                Text(
                    "SHA-256: ${notice.sha256 ?: "N/A"}",
                    style = MaterialTheme.typography.bodySmall,
                )
                Text(
                    "Licence: ${notice.license}" +
                        if (notice.embedded) " (from GGUF metadata)" else " (not from GGUF metadata)",
                    style = MaterialTheme.typography.bodyMedium,
                )
                notice.source?.let {
                    Text("Source: $it", style = MaterialTheme.typography.bodySmall)
                }
                SelectionContainer {
                    Text(
                        notice.notice,
                        style = MaterialTheme.typography.bodySmall,
                        modifier = Modifier.padding(top = 8.dp),
                    )
                }
            }
        },
        confirmButton = {
            TextButton(
                onClick = onDismiss,
                modifier = Modifier.semantics { contentDescription = "Close model licence dialog" },
            ) { Text("Close") }
        },
    )
}

@Composable
private fun NavGlyph(label: String, color: Color, modifier: Modifier = Modifier) {
    Canvas(modifier = modifier) {
        val w = size.width
        val h = size.height
        val stroke = 1.6.dp.toPx()
        when (label) {
            "Chat" -> {
                val left = w * 0.14f
                val top = h * 0.20f
                val boxW = w * 0.72f
                val boxH = h * 0.52f
                drawRoundRect(
                    color = color,
                    topLeft = Offset(left, top),
                    size = Size(boxW, boxH),
                    cornerRadius = CornerRadius(4.dp.toPx(), 4.dp.toPx()),
                    style = Stroke(stroke),
                )
                drawLine(
                    color = color,
                    start = Offset(w * 0.34f, top + boxH),
                    end = Offset(w * 0.26f, h * 0.86f),
                    strokeWidth = stroke,
                    cap = StrokeCap.Round,
                )
                drawLine(
                    color = color,
                    start = Offset(w * 0.26f, h * 0.86f),
                    end = Offset(w * 0.50f, top + boxH),
                    strokeWidth = stroke,
                    cap = StrokeCap.Round,
                )
            }
            "Context" -> {
                listOf(0.22f, 0.44f, 0.66f).forEachIndexed { i, y ->
                    drawRoundRect(
                        color = color,
                        topLeft = Offset(w * (0.14f + 0.08f * i), h * y),
                        size = Size(w * (0.72f - 0.16f * i), h * 0.14f),
                        cornerRadius = CornerRadius(2.dp.toPx(), 2.dp.toPx()),
                        style = Stroke(stroke),
                    )
                }
            }
            "Benchmark" -> {
                val baseline = h * 0.82f
                drawLine(
                    color = color,
                    start = Offset(w * 0.12f, baseline),
                    end = Offset(w * 0.88f, baseline),
                    strokeWidth = stroke,
                    cap = StrokeCap.Round,
                )
                val bars = listOf(0.22f to 0.40f, 0.44f to 0.66f, 0.66f to 0.50f)
                bars.forEach { (x, topFraction) ->
                    drawLine(
                        color = color,
                        start = Offset(w * x, baseline),
                        end = Offset(w * x, h * topFraction),
                        strokeWidth = stroke * 2.2f,
                        cap = StrokeCap.Round,
                    )
                }
            }
            "System" -> {
                val points = listOf(
                    Offset(w * 0.06f, h * 0.52f),
                    Offset(w * 0.26f, h * 0.52f),
                    Offset(w * 0.38f, h * 0.24f),
                    Offset(w * 0.52f, h * 0.76f),
                    Offset(w * 0.64f, h * 0.42f),
                    Offset(w * 0.76f, h * 0.52f),
                    Offset(w * 0.94f, h * 0.52f),
                )
                points.zipWithNext { a, b ->
                    drawLine(color = color, start = a, end = b, strokeWidth = stroke, cap = StrokeCap.Round)
                }
            }
            "Settings" -> {
                val rows = listOf(0.28f to 0.36f, 0.52f to 0.66f, 0.76f to 0.44f)
                rows.forEach { (y, knob) ->
                    drawLine(
                        color = color,
                        start = Offset(w * 0.12f, h * y),
                        end = Offset(w * 0.88f, h * y),
                        strokeWidth = stroke,
                        cap = StrokeCap.Round,
                    )
                    drawCircle(color = color, radius = stroke * 2.1f, center = Offset(w * knob, h * y))
                }
            }
        }
    }
}

@Composable
fun BmllmApp(vm: AppViewModel, state: AppUiState, settings: AppSettings) {
    val palette = LocalBmllmPalette.current
    var tab by rememberSaveable { mutableIntStateOf(0) }
    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(palette.background)
            .windowInsetsPadding(WindowInsets.safeDrawing),
    ) {
        Scaffold(
            containerColor = palette.background,
            contentWindowInsets = WindowInsets(0, 0, 0, 0),
            bottomBar = {
                NavigationBar(
                    containerColor = palette.surface,
                    tonalElevation = 0.dp,
                    windowInsets = WindowInsets(0, 0, 0, 0),
                ) {
                    destinations.forEachIndexed { index, label ->
                        val selected = tab == index
                        NavigationBarItem(
                            selected = selected,
                            onClick = { tab = index },
                            modifier = Modifier.semantics {
                                contentDescription = "$label tab" + if (selected) ", selected" else ""
                            },
                            icon = {
                                NavGlyph(
                                    label = label,
                                    color = if (selected) palette.primary else palette.metadata,
                                    modifier = Modifier.size(22.dp),
                                )
                            },
                            label = { Text(label, style = MaterialTheme.typography.labelMedium) },
                            colors = NavigationBarItemDefaults.colors(
                                selectedIconColor = palette.primary,
                                selectedTextColor = palette.primary,
                                indicatorColor = palette.primary.copy(alpha = 0.12f),
                                unselectedIconColor = palette.metadata,
                                unselectedTextColor = palette.metadata,
                            ),
                        )
                    }
                }
            },
        ) { padding ->
            val modifier = Modifier.padding(padding)
            when (tab) {
                0 -> ChatScreen(vm, state, settings, modifier)
                1 -> ContextScreen(vm, state, modifier)
                2 -> BenchmarkScreen(vm, state, settings, modifier)
                3 -> SystemScreen(vm, state, settings, modifier)
                else -> SettingsScreen(vm, state, settings, modifier)
            }
        }
    }
    state.modelLicenseNotice?.let {
        ModelLicenseDialog(it, onDismiss = vm::dismissModelLicense)
    }
}
