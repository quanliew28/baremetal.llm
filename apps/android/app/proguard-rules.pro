# JNI entry points are resolved by name from Kotlin (external fun) and are not
# referenced from Java/Kotlin code that R8 can see, so keep the bridge class
# and its native method names.
-keep class org.baremetal.llm.engine.** { *; }
# Pure validation/verification helpers and settings model are called by the
# release-mode instrumentation tests through their original class names.
-keep class org.baremetal.llm.data.ExportVerification { *; }
-keep class org.baremetal.llm.data.SettingsValidationKt { *; }
-keep class org.baremetal.llm.model.AppSettings { *; }
-keepclasseswithmembernames class * {
    native <methods>;
}

# Vosk (offline speech) calls libvosk through JNA, which looks classes and
# methods up by name at run time.
-keep class com.sun.jna.** { *; }
-keep class org.vosk.** { *; }
-dontwarn java.awt.**
