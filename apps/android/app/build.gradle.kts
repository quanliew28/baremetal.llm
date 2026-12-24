import java.util.Properties
import org.gradle.api.GradleException
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
}

data class ReleaseSigning(
    val storeFile: File,
    val storePassword: String,
    val keyAlias: String,
    val keyPassword: String,
)

data class SigningResolution(
    val signing: ReleaseSigning?,
    val refusal: String?,
)

val repoRoot = rootProject.projectDir.resolve("../..").canonicalFile

fun parseVersionName(raw: String): Pair<String, Int> {
    val pattern = Regex("""^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:-(alpha|beta|rc)\.(0|[1-9][0-9]*))?$""")
    val match = pattern.matchEntire(raw)
        ?: throw GradleException("VERSION must be MAJOR.MINOR.PATCH or MAJOR.MINOR.PATCH-(alpha|beta|rc).N; got '$raw'.")
    val major = match.groupValues[1].toLong()
    val minor = match.groupValues[2].toLong()
    val patch = match.groupValues[3].toLong()
    val label = match.groupValues[4]
    val preNumber = match.groupValues[5].toLongOrNull() ?: 0L
    if (minor > 99 || patch > 99) {
        throw GradleException("VERSION MINOR and PATCH must be 0..99 for the versionCode scheme; got '$raw'.")
    }
    val preCode = when (label) {
        "" -> 999L
        "alpha" -> {
            if (preNumber !in 1..299) throw GradleException("VERSION alpha prerelease number must be 1..299; got '$raw'.")
            preNumber
        }
        "beta" -> {
            if (preNumber !in 1..299) throw GradleException("VERSION beta prerelease number must be 1..299; got '$raw'.")
            300L + preNumber
        }
        "rc" -> {
            if (preNumber !in 1..299) throw GradleException("VERSION rc prerelease number must be 1..299; got '$raw'.")
            600L + preNumber
        }
        else -> throw GradleException("Unsupported VERSION prerelease label '$label'.")
    }
    // Deterministic scheme: MAJOR*10_000_000 + MINOR*100_000 + PATCH*1_000 + preCode.
    val versionCode = major * 10_000_000L + minor * 100_000L + patch * 1_000L + preCode
    if (versionCode > Int.MAX_VALUE) {
        throw GradleException("VERSION '$raw' produces versionCode $versionCode above Android's 2147483647 limit.")
    }
    return raw to versionCode.toInt()
}

fun gitOutput(vararg args: String): String? = try {
    val process = ProcessBuilder(listOf("git", "-C", repoRoot.absolutePath) + args)
        .redirectErrorStream(true)
        .start()
    val output = process.inputStream.bufferedReader().readText().trim()
    if (process.waitFor() == 0) output else null
} catch (_: Exception) {
    null
}

fun buildConfigString(value: String): String =
    "\"${value.replace("\\", "\\\\").replace("\"", "\\\"")}\""

val versionFile = File(repoRoot, "VERSION")
if (!versionFile.isFile) {
    throw GradleException("VERSION file not found at repository root.")
}
val (resolvedVersionName, resolvedVersionCode) = parseVersionName(versionFile.readText().trim())
val gitCommitFull = gitOutput("rev-parse", "HEAD")?.takeIf { it.isNotBlank() } ?: "unknown"
val gitCommitShort = gitOutput("rev-parse", "--short", "HEAD")?.takeIf { it.isNotBlank() } ?: gitCommitFull.take(7)
val gitDirty = when (val status = gitOutput("status", "--porcelain")) {
    null -> false
    else -> status.isNotBlank()
}

val keystorePropertiesFile = rootProject.file("keystore.properties")
val keystoreProperties = Properties().also { props ->
    if (keystorePropertiesFile.isFile) {
        keystorePropertiesFile.inputStream().use { props.load(it) }
    }
}

fun envValue(name: String): String? = System.getenv(name)?.takeIf { it.isNotBlank() }
fun propertyValue(name: String): String? = keystoreProperties.getProperty(name)?.takeIf { it.isNotBlank() }

fun resolveStoreFile(path: String): File {
    val candidate = File(path)
    return if (candidate.isAbsolute) candidate else rootProject.file(path)
}

// ABIs to package. Default arm64-v8a; pass -Pbmllm.abis=armeabi-v7a (or a
// comma-separated list) for 32-bit Android userspaces. The matching
// jniLibs/<abi>/libbmllm_android.so must be built first.
val supportedAbis = setOf("arm64-v8a", "armeabi-v7a")
val packagedAbis = (providers.gradleProperty("bmllm.abis").orNull?.takeIf { it.isNotBlank() } ?: "arm64-v8a")
    .split(',').map { it.trim() }.filter { it.isNotEmpty() }.distinct()
packagedAbis.firstOrNull { it !in supportedAbis }?.let {
    throw GradleException("Invalid ABI '$it' in bmllm.abis (expected ${supportedAbis.joinToString()}).")
}

val signingMode = providers.gradleProperty("bmllm.signing.mode").orNull?.takeIf { it.isNotBlank() } ?: "production"
if (signingMode != "dev" && signingMode != "production") {
    throw GradleException("Invalid bmllm.signing.mode '$signingMode' (expected dev or production).")
}

fun resolveDevSigning(): ReleaseSigning? {
    if (!keystorePropertiesFile.isFile) return null
    if (propertyValue("bmllm.release.mode") != "dev") return null
    if (propertyValue("bmllm.release.production") != "false") return null
    val storeFile = propertyValue("bmllm.release.storeFile") ?: return null
    val storePassword = propertyValue("bmllm.release.storePassword") ?: return null
    val keyAlias = propertyValue("bmllm.release.keyAlias") ?: return null
    val keyPassword = propertyValue("bmllm.release.keyPassword") ?: return null
    return ReleaseSigning(resolveStoreFile(storeFile), storePassword, keyAlias, keyPassword)
}

fun missingEnvNames(): List<String> = buildList {
    if (envValue("BMLLM_RELEASE_STORE_FILE") == null) add("BMLLM_RELEASE_STORE_FILE")
    if (envValue("BMLLM_RELEASE_STORE_PASSWORD") == null) add("BMLLM_RELEASE_STORE_PASSWORD")
    if (envValue("BMLLM_RELEASE_KEY_ALIAS") == null) add("BMLLM_RELEASE_KEY_ALIAS")
}

fun resolveProductionSigning(): SigningResolution {
    val envPresent = listOf(
        "BMLLM_RELEASE_STORE_FILE",
        "BMLLM_RELEASE_STORE_PASSWORD",
        "BMLLM_RELEASE_KEY_ALIAS",
        "BMLLM_RELEASE_KEY_PASSWORD",
    ).any { envValue(it) != null }
    if (envPresent) {
        val missing = missingEnvNames()
        if (missing.isNotEmpty()) {
            return SigningResolution(
                null,
                "Refusing production release: incomplete production signing environment variables; missing ${missing.joinToString(", ")}.",
            )
        }
        val storeFile = resolveStoreFile(envValue("BMLLM_RELEASE_STORE_FILE")!!)
        if (!storeFile.isFile) {
            return SigningResolution(
                null,
                "Refusing production release: the keystore referenced by BMLLM_RELEASE_STORE_FILE does not exist.",
            )
        }
        val storePassword = envValue("BMLLM_RELEASE_STORE_PASSWORD")!!
        return SigningResolution(
            ReleaseSigning(
                storeFile,
                storePassword,
                envValue("BMLLM_RELEASE_KEY_ALIAS")!!,
                envValue("BMLLM_RELEASE_KEY_PASSWORD") ?: storePassword,
            ),
            null,
        )
    }
    if (propertyValue("bmllm.release.production") == "true") {
        val missing = buildList {
            if (propertyValue("bmllm.release.storeFile") == null) add("bmllm.release.storeFile")
            if (propertyValue("bmllm.release.storePassword") == null) add("bmllm.release.storePassword")
            if (propertyValue("bmllm.release.keyAlias") == null) add("bmllm.release.keyAlias")
        }
        if (missing.isNotEmpty()) {
            return SigningResolution(
                null,
                "Refusing production release: apps/android/keystore.properties sets bmllm.release.production=true but is missing ${missing.joinToString(", ")}.",
            )
        }
        val storeFile = resolveStoreFile(propertyValue("bmllm.release.storeFile")!!)
        if (!storeFile.isFile) {
            return SigningResolution(
                null,
                "Refusing production release: the keystore referenced by bmllm.release.storeFile does not exist.",
            )
        }
        val storePassword = propertyValue("bmllm.release.storePassword")!!
        return SigningResolution(
            ReleaseSigning(
                storeFile,
                storePassword,
                propertyValue("bmllm.release.keyAlias")!!,
                propertyValue("bmllm.release.keyPassword") ?: storePassword,
            ),
            null,
        )
    }
    return SigningResolution(
        null,
        "Refusing production release: no production signing credentials. Set BMLLM_RELEASE_STORE_FILE, BMLLM_RELEASE_STORE_PASSWORD and BMLLM_RELEASE_KEY_ALIAS (optionally BMLLM_RELEASE_KEY_PASSWORD), or provide apps/android/keystore.properties with bmllm.release.production=true; use build-release.sh --dev for a local developer-signed build.",
    )
}

val signingResolution: SigningResolution = if (signingMode == "dev") {
    val devSigning = resolveDevSigning()
    if (devSigning != null && devSigning.storeFile.isFile) {
        SigningResolution(devSigning, null)
    } else {
        SigningResolution(
            null,
            "Refusing dev release: apps/android/keystore.properties is missing, incomplete, or not a local developer signing file, or its keystore does not exist; run build-release.sh --dev to generate the local developer key.",
        )
    }
} else {
    resolveProductionSigning()
}
val activeSigning = signingResolution.signing
val signingRefusal = signingResolution.refusal

android {
    namespace = "org.baremetal.llm"
    compileSdk = 36

    defaultConfig {
        applicationId = "org.baremetal.llm"
        minSdk = 26
        targetSdk = 36
        versionCode = resolvedVersionCode
        versionName = resolvedVersionName
        buildConfigField("String", "GIT_COMMIT_SHORT", buildConfigString(gitCommitShort))
        buildConfigField("String", "GIT_COMMIT_FULL", buildConfigString(gitCommitFull))
        buildConfigField("boolean", "GIT_DIRTY", gitDirty.toString())
        testInstrumentationRunner = "org.baremetal.llm.bench.BenchInstrumentation"
        ndk {
            abiFilters += packagedAbis
        }
    }

    testBuildType = "release"

    signingConfigs {
        if (signingMode == "dev" && activeSigning != null) {
            create("devRelease") {
                storeFile = activeSigning.storeFile
                storePassword = activeSigning.storePassword
                keyAlias = activeSigning.keyAlias
                keyPassword = activeSigning.keyPassword
            }
        } else if (signingMode == "production" && activeSigning != null) {
            create("release") {
                storeFile = activeSigning.storeFile
                storePassword = activeSigning.storePassword
                keyAlias = activeSigning.keyAlias
                keyPassword = activeSigning.keyPassword
            }
        }
    }

    buildTypes {
        // The default `debug` build type uses the Android debug key as Gradle does by default.
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            isDebuggable = false
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
            testProguardFiles("proguard-test-rules.pro")
            if (activeSigning != null) {
                signingConfig = signingConfigs.getByName(if (signingMode == "dev") "devRelease" else "release")
            }
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlin {
        compilerOptions {
            jvmTarget.set(JvmTarget.JVM_17)
        }
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    packaging {
        jniLibs {
            useLegacyPackaging = false
        }
    }
}

dependencies {
    implementation(platform("androidx.compose:compose-bom:2025.10.01"))
    implementation("androidx.activity:activity-compose:1.11.0")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.foundation:foundation")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.9.4")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.4")
    implementation("androidx.core:core-ktx:1.15.0")
    // On-device speech recognition for the offline voice mode (Apache-2.0).
    implementation("com.alphacephei:vosk-android:0.3.75")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.2")
    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("junit:junit:4.13.2")
}

if (signingRefusal != null) {
    gradle.taskGraph.whenReady {
        val releaseTasks = allTasks.filter { task ->
            val name = task.name
            name == "assembleRelease" ||
                name == "assembleReleaseAndroidTest" ||
                name == "bundleRelease" ||
                name == "packageRelease" ||
                name == "packageReleaseAndroidTest" ||
                name.startsWith("signRelease") ||
                name.startsWith("installRelease") ||
                name.startsWith("connectedRelease") ||
                name.startsWith("validateSigningRelease") ||
                name == "assemble" ||
                name == "build"
        }
        if (releaseTasks.isNotEmpty()) {
            throw GradleException(signingRefusal)
        }
    }
}

val forbiddenSigningPaths = listOf(
    Regex("(^|/)keystore\\.properties$"),
    Regex("\\.jks$"),
    Regex("\\.keystore$"),
    Regex("\\.p12$"),
)

val verifyNoTrackedSigningFiles = tasks.register("verifyNoTrackedSigningFiles") {
    group = "verification"
    description = "Fails if a signing properties file or key store is tracked by git."
    doLast {
        val probe = ProcessBuilder("git", "-C", repoRoot.absolutePath, "rev-parse", "--is-inside-work-tree")
            .redirectErrorStream(true)
            .start()
        val probeOutput = probe.inputStream.bufferedReader().readText().trim()
        if (probe.waitFor() != 0 || probeOutput != "true") {
            logger.lifecycle("Not a git work tree; skipping tracked signing file check.")
            return@doLast
        }
        val proc = ProcessBuilder("git", "-C", repoRoot.absolutePath, "ls-files", "-z")
            .redirectErrorStream(true)
            .start()
        val output = proc.inputStream.bufferedReader().readText()
        val exitCode = proc.waitFor()
        if (exitCode != 0) {
            throw GradleException("git ls-files failed with exit code $exitCode.")
        }
        val offending = output.split('\u0000').filter { path ->
            path.isNotEmpty() && forbiddenSigningPaths.any { it.containsMatchIn(path) }
        }
        if (offending.isNotEmpty()) {
            throw GradleException("Refusing build: signing material is tracked by git: ${offending.joinToString(", ")}")
        }
    }
}

// THIRD_PARTY_NOTICES.txt is generated (git-ignored) so the in-app notices
// screen always matches the dependency tree, in every build, not only
// build-release.sh builds.
val noticesAsset = file("src/main/assets/THIRD_PARTY_NOTICES.txt")
val generateThirdPartyNotices = tasks.register<Exec>("generateThirdPartyNotices") {
    description = "Runs tools/release/notices.sh into the app assets."
    workingDir = repoRoot
    // Windows cannot exec a .sh directly: set BMLLM_BASH to Git Bash's bash.exe.
    val noticesScript = File(repoRoot, "tools/release/notices.sh").absolutePath
    val bashExe = System.getenv("BMLLM_BASH")
    if (bashExe.isNullOrBlank()) {
        commandLine(noticesScript, noticesAsset.absolutePath)
    } else {
        commandLine(bashExe, noticesScript, noticesAsset.absolutePath)
    }
    outputs.file(noticesAsset)
    inputs.files(
        File(repoRoot, "NOTICE"),
        File(repoRoot, "LICENSE"),
        File(repoRoot, "Cargo.lock"),
        File(repoRoot, "platform/android/Cargo.lock"),
        File(repoRoot, "tools/release/notices.sh"),
    )
    inputs.dir(File(repoRoot, "docs/licenses"))
}

tasks.matching { it.name == "preBuild" }.configureEach {
    dependsOn(verifyNoTrackedSigningFiles)
    dependsOn(generateThirdPartyNotices)
}
