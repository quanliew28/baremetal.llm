//! JNI bridge for the baremetal.llm Android app.
//!
//! Exposes the shared Rust inference core (`crates/inference-core`) to
//! Kotlin through opaque handles. Every exported function catches panics at
//! the boundary and turns both panics and `Result::Err` into Java
//! `RuntimeException`s. Handles are generation-checked ids into native
//! handle tables (`handles.rs`): Kotlin frees each with the matching
//! `nativeFree*` call; invalid, stale and wrong-kind handles are rejected and
//! a repeated free is a no-op.

mod bench;
mod context;
mod engine;
mod handles;
pub mod npu;
mod saved;

pub use context::HostOptions;
pub use engine::{
    apply_context, backend_capabilities_json, checkpoint_context, context_panel,
    create_context_session, create_session_with_placement_policy, delete_saved, forget_context,
    generate_greedy, list_saved, open_model, register_accelerator_factory, restore_context,
    save_context, AcceleratorFactory, ModelHandle, SessionHandle,
};
/// For the tests in `tests/`; the app goes through the JNI calls.
#[doc(hidden)]
pub use engine::{reset, set_template_history, set_thinking};
pub use inference_core::{PlacementMode, PlacementPolicy};

use std::any::Any;
use std::sync::Arc;

use benchmark::alloc_counter::CountingAlloc;
use jni::objects::{JClass, JObject, JString, JValue};
use jni::sys::{jboolean, jfloat, jint, jlong, jstring, JNI_FALSE, JNI_TRUE};
use jni::JNIEnv;

use crate::engine::{
    cancel, create_session, generate, get_template_history, get_thinking, model_info_json,
    open_model_for_backend, session_metrics_json, stats, tokenize, GenerateParams,
};
use inference_core::chat::ThinkPart;

#[global_allocator]
pub(crate) static ALLOCATOR: CountingAlloc<std::alloc::System> =
    CountingAlloc::new(std::alloc::System);

fn panic_message(payload: &(dyn Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    }
}

fn throw_runtime(env: &mut JNIEnv, msg: &str) {
    if env.exception_check().unwrap_or(false) {
        return;
    }
    let _ = env.throw_new("java/lang/RuntimeException", msg);
}

macro_rules! jni_body {
    ($env:ident, $default:expr, $body:block) => {{
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<_, String> {
                $body
            }));
        match result {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => {
                throw_runtime(&mut $env, &e);
                $default
            }
            Err(payload) => {
                let msg = panic_message(payload.as_ref());
                throw_runtime(&mut $env, &format!("native panic: {msg}"));
                $default
            }
        }
    }};
}

/// Keeps the JNI entry points reachable when this crate is linked as an `rlib`
/// dependency of an integration `cdylib` (for example the OUNPU-enabled JNI
/// variant). Returns the number of entry points referenced. Additive: default
/// `cdylib` builds ignore this function.
#[doc(hidden)]
pub fn force_link_jni_symbols() -> usize {
    let symbols: [usize; 27] = [
        Java_org_baremetal_llm_engine_NativeBridge_nativeOpenModel as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeBackendCapabilities as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeOpenModelWithBackend as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeFreeModel as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeModelInfo as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeTokenize as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeCreateSession as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeFreeSession as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeGenerate as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeCancel as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeReset as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeSetThinking as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeGetThinking as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeSetTemplateHistory as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeGetTemplateHistory as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeStats as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeMetrics as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeRunBenchmark as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeCancelBenchmark as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeContextPanel as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeOpenContextSession as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeApplyContext as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeForgetContext as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeSaveSession as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeRestoreSession as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeListSessions as *const () as usize,
        Java_org_baremetal_llm_engine_NativeBridge_nativeDeleteSession as *const () as usize,
    ];
    // `black_box` keeps the references real; a plain `len()` folds to a constant.
    std::hint::black_box(&symbols).len()
}

fn read_jstring(env: &mut JNIEnv, s: &JString) -> Result<String, String> {
    let java_str = env
        .get_string(s)
        .map_err(|e| format!("invalid Java string: {e}"))?;
    Ok(java_str.into())
}

static MODELS: handles::HandleTable<ModelHandle> = handles::HandleTable::new(handles::Kind::Model);
static SESSIONS: handles::HandleTable<SessionHandle> =
    handles::HandleTable::new(handles::Kind::Session);

fn with_model<T>(
    handle: jlong,
    f: impl FnOnce(&Arc<ModelHandle>) -> Result<T, String>,
) -> Result<T, String> {
    // The clone keeps the model alive for this call even if Kotlin frees the
    // handle concurrently.
    let model = MODELS.get(handle)?;
    f(&model)
}

fn with_session<T>(
    handle: jlong,
    f: impl FnOnce(&SessionHandle) -> Result<T, String>,
) -> Result<T, String> {
    // A concurrent `nativeFreeSession` only removes the table entry; the
    // session is dropped when this clone (and any other in-flight call)
    // returns.
    let session = SESSIONS.get(handle)?;
    f(&session)
}

fn new_java_string(env: &JNIEnv, s: &str) -> Result<jstring, String> {
    let jstr = env
        .new_string(s)
        .map_err(|e| format!("cannot allocate Java string: {e}"))?;
    Ok(jstr.into_raw())
}

#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeOpenModel(
    mut env: JNIEnv,
    _class: JClass,
    path: JString,
) -> jlong {
    jni_body!(env, 0, {
        let path = read_jstring(&mut env, &path)?;
        let model = open_model(&path)?;
        MODELS.insert(Arc::new(model))
    })
}

#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeOpenModelWithBackend(
    mut env: JNIEnv,
    _class: JClass,
    path: JString,
    backend: JString,
) -> jlong {
    jni_body!(env, 0, {
        let path = read_jstring(&mut env, &path)?;
        let backend = read_jstring(&mut env, &backend)?;
        let model = open_model_for_backend(&path, &backend)?;
        MODELS.insert(Arc::new(model))
    })
}

#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeBackendCapabilities(
    mut env: JNIEnv,
    _class: JClass,
) -> jstring {
    jni_body!(env, std::ptr::null_mut(), {
        let json = backend_capabilities_json();
        new_java_string(&env, &json)
    })
}

#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeFreeModel(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    jni_body!(env, (), {
        // Idempotent; sessions keep their own `Arc` to the model.
        drop(MODELS.remove(handle));
        Ok(())
    })
}

#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeModelInfo(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
) -> jstring {
    jni_body!(env, std::ptr::null_mut(), {
        let info = with_model(handle, |model| Ok(model_info_json(model)))?;
        new_java_string(&env, &info)
    })
}

#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeTokenize(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    text: JString,
    add_bos: jboolean,
) -> jni::sys::jintArray {
    jni_body!(env, std::ptr::null_mut(), {
        let text = read_jstring(&mut env, &text)?;
        let ids = with_model(handle, |model| tokenize(model, &text, add_bos != JNI_FALSE))?;
        let array = env
            .new_int_array(ids.len() as i32)
            .map_err(|e| format!("cannot allocate token array: {e}"))?;
        let signed: Vec<i32> = ids
            .iter()
            .map(|&id| i32::try_from(id).map_err(|_| "token id exceeds i32".to_string()))
            .collect::<Result<_, _>>()?;
        env.set_int_array_region(&array, 0, &signed)
            .map_err(|e| format!("cannot write token array: {e}"))?;
        Ok(array.into_raw())
    })
}

#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeCreateSession(
    mut env: JNIEnv,
    _class: JClass,
    model_handle: jlong,
    context_len: jint,
    workers: jint,
    backend: JString,
) -> jlong {
    jni_body!(env, 0, {
        let backend = read_jstring(&mut env, &backend)?;
        if context_len < 0 {
            return Err("context length must be >= 0".to_string());
        }
        let context_len = context_len as usize;
        let workers = if workers < 0 { 1 } else { workers as usize };
        let model = with_model(model_handle, |m| Ok(Arc::clone(m)))?;
        let session = create_session(model, context_len, workers, &backend)?;
        SESSIONS.insert(Arc::from(session))
    })
}

#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeFreeSession(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    jni_body!(env, (), {
        // Idempotent; an in-flight generate keeps the session alive until it
        // returns, so a free racing a generation cannot free it under it.
        drop(SESSIONS.remove(handle));
        Ok(())
    })
}

#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeGenerate(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    prompt: JString,
    max_tokens: jint,
    temperature: jfloat,
    top_k: jint,
    top_p: jfloat,
    seed: jlong,
    stop_at_eos: jboolean,
    callback: JObject,
) -> jstring {
    jni_body!(env, std::ptr::null_mut(), {
        if max_tokens < 0 {
            return Err("max tokens must be >= 0".to_string());
        }
        if top_k < 0 {
            return Err("top_k must be >= 0".to_string());
        }
        let prompt = read_jstring(&mut env, &prompt)?;
        let params = GenerateParams {
            prompt,
            max_tokens: max_tokens as usize,
            temperature,
            top_k: top_k as usize,
            top_p,
            seed: seed as u64,
            stop_at_eos: stop_at_eos != JNI_FALSE,
        };
        let result = with_session(handle, |session| {
            generate(session, params, &mut |token, piece, part, progress| {
                // A new local-reference frame per token: the jstring and any
                // temporary refs from the callback are released before the
                // next token, so long generations cannot exhaust Android's
                // bounded (typically 512-entry) JNI local-reference table.
                env.with_local_frame(4, |env| -> Result<(), jni::errors::Error> {
                    let jpiece = env.new_string(piece)?;
                    // Answer text keeps the original `onToken` signature, so
                    // non-thinking turns (every non-Qwen model, and Qwen with
                    // thinking off) work with callbacks that predate thinking
                    // mode. Only reasoning chunks and the end-of-reasoning
                    // marker use `onTokenPart` (kind 1 = reasoning, 2 = end).
                    if part != ThinkPart::Answer {
                        let kind = match part {
                            ThinkPart::Reasoning => 1i32,
                            _ => 2i32,
                        };
                        env.call_method(
                            &callback,
                            "onTokenPart",
                            "(ILjava/lang/String;IJIJIJI)V",
                            &[
                                JValue::Int(token as i32),
                                JValue::Object(jpiece.as_ref()),
                                JValue::Int(kind),
                                JValue::Long(progress.ttft_ns as i64),
                                JValue::Int(progress.prefill_tokens as i32),
                                JValue::Long(progress.prefill_ns as i64),
                                JValue::Int(progress.decode_tokens as i32),
                                JValue::Long(progress.decode_ns as i64),
                                JValue::Int(progress.position as i32),
                            ],
                        )?;
                    } else {
                        env.call_method(
                            &callback,
                            "onToken",
                            "(ILjava/lang/String;JIJIJI)V",
                            &[
                                JValue::Int(token as i32),
                                JValue::Object(jpiece.as_ref()),
                                JValue::Long(progress.ttft_ns as i64),
                                JValue::Int(progress.prefill_tokens as i32),
                                JValue::Long(progress.prefill_ns as i64),
                                JValue::Int(progress.decode_tokens as i32),
                                JValue::Long(progress.decode_ns as i64),
                                JValue::Int(progress.position as i32),
                            ],
                        )?;
                    }
                    Ok(())
                })
                .map_err(|e| format!("token callback failed: {e}"))
            })
        })?;
        new_java_string(&env, &result)
    })
}

#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeCancel(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    jni_body!(env, (), {
        with_session(handle, |session| {
            cancel(session);
            Ok(())
        })
    })
}

#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeReset(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
) {
    jni_body!(env, (), { with_session(handle, reset) })
}

#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeSetThinking(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    enabled: jboolean,
) {
    jni_body!(env, (), {
        with_session(handle, |session| {
            set_thinking(session, enabled != JNI_FALSE)
        })
    })
}

#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeGetThinking(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
) -> jboolean {
    jni_body!(env, JNI_FALSE, {
        let enabled = with_session(handle, get_thinking)?;
        Ok(if enabled { JNI_TRUE } else { JNI_FALSE })
    })
}

#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeSetTemplateHistory(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
    enabled: jboolean,
) {
    jni_body!(env, (), {
        with_session(handle, |session| {
            set_template_history(session, enabled != JNI_FALSE)
        })
    })
}

#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeGetTemplateHistory(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
) -> jboolean {
    jni_body!(env, JNI_FALSE, {
        let enabled = with_session(handle, get_template_history)?;
        Ok(if enabled { JNI_TRUE } else { JNI_FALSE })
    })
}

#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeStats(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
) -> jstring {
    jni_body!(env, std::ptr::null_mut(), {
        let json = with_session(handle, stats)?;
        new_java_string(&env, &json)
    })
}

#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeMetrics(
    mut env: JNIEnv,
    _class: JClass,
    handle: jlong,
) -> jstring {
    jni_body!(env, std::ptr::null_mut(), {
        let json = if handle == 0 {
            session_metrics_json(None)
        } else {
            with_session(handle, |session| Ok(session_metrics_json(Some(session))))?
        };
        new_java_string(&env, &json)
    })
}

#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeRunBenchmark(
    mut env: JNIEnv,
    _class: JClass,
    model_handle: jlong,
    context_len: jint,
    workers: jint,
    backend: JString,
    prompt_tokens: jint,
    output_tokens: jint,
    warmup_runs: jint,
    measured_runs: jint,
    temperature: jfloat,
    top_k: jint,
    top_p: jfloat,
    seed: jlong,
    stop_at_eos: jboolean,
    thermal: JObject,
    device_label: JString,
    hardware_variant: JString,
    firmware: JString,
    is_emulator: jboolean,
    system_available_bytes: jlong,
) -> jstring {
    jni_body!(env, std::ptr::null_mut(), {
        for (name, v) in [
            ("context_len", context_len),
            ("workers", workers),
            ("prompt_tokens", prompt_tokens),
            ("output_tokens", output_tokens),
            ("warmup_runs", warmup_runs),
            ("measured_runs", measured_runs),
            ("top_k", top_k),
        ] {
            if v < 0 {
                return Err(format!("{name} must be >= 0"));
            }
        }
        let backend = read_jstring(&mut env, &backend)?;
        let device_label = read_jstring(&mut env, &device_label)?;
        let hardware_variant = read_jstring(&mut env, &hardware_variant)?;
        let firmware = read_jstring(&mut env, &firmware)?;
        let params = bench::BenchParams {
            context_len: context_len as usize,
            workers: workers.max(1) as usize,
            backend,
            prompt_tokens: prompt_tokens as usize,
            output_tokens: output_tokens as usize,
            warmup_runs: warmup_runs as usize,
            measured_runs: measured_runs as usize,
            temperature,
            top_k: top_k as usize,
            top_p,
            seed: seed as u64,
            stop_at_eos: stop_at_eos != JNI_FALSE,
            device: device_label,
            hardware_variant,
            firmware,
            is_emulator: is_emulator != JNI_FALSE,
            system_available_bytes: if system_available_bytes > 0 {
                Some(system_available_bytes as u64)
            } else {
                None
            },
        };
        let json = with_model(model_handle, |model| {
            bench::run_benchmark(&mut env, model, &params, &thermal)
        })?;
        new_java_string(&env, &json)
    })
}

#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeCancelBenchmark(
    mut env: JNIEnv,
    _class: JClass,
) {
    jni_body!(env, (), {
        bench::cancel();
        Ok(())
    })
}

fn host_options(
    env: &mut JNIEnv,
    files_dir: &JString,
    experimental: jboolean,
    consent: jboolean,
    free_storage: jlong,
) -> Result<HostOptions, String> {
    Ok(HostOptions {
        files_dir: read_jstring(env, files_dir)?,
        experimental: experimental != JNI_FALSE,
        consent: consent != JNI_FALSE,
        free_storage: u64::try_from(free_storage).ok().filter(|&n| n > 0),
    })
}

/// The Context Manager panel as JSON; `session` 0 when there is none.
#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeContextPanel(
    mut env: JNIEnv,
    _class: JClass,
    model: jlong,
    session: jlong,
    context_len: jint,
    backend: JString,
    choice: JString,
    files_dir: JString,
    experimental: jboolean,
    consent: jboolean,
    free_storage: jlong,
) -> jstring {
    jni_body!(env, std::ptr::null_mut(), {
        let context_len =
            usize::try_from(context_len).map_err(|_| "context length must be >= 0")?;
        let backend = read_jstring(&mut env, &backend)?;
        let choice = read_jstring(&mut env, &choice)?;
        let host = host_options(&mut env, &files_dir, experimental, consent, free_storage)?;
        let model = with_model(model, |m| Ok(Arc::clone(m)))?;
        let session = (session != 0).then(|| SESSIONS.get(session)).transpose()?;
        let json = context_panel(
            &model,
            session.as_deref(),
            context_len,
            &backend,
            &choice,
            &host,
        )?;
        new_java_string(&env, &json)
    })
}

/// [`create_context_session`]: with an empty choice, `nativeCreateSession`.
#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeOpenContextSession(
    mut env: JNIEnv,
    _class: JClass,
    model: jlong,
    context_len: jint,
    workers: jint,
    backend: JString,
    choice: JString,
    files_dir: JString,
    experimental: jboolean,
    consent: jboolean,
    free_storage: jlong,
) -> jlong {
    jni_body!(env, 0, {
        let context_len =
            usize::try_from(context_len).map_err(|_| "context length must be >= 0")?;
        let workers = usize::try_from(workers).unwrap_or(1);
        let backend = read_jstring(&mut env, &backend)?;
        let choice = read_jstring(&mut env, &choice)?;
        let host = host_options(&mut env, &files_dir, experimental, consent, free_storage)?;
        let model = with_model(model, |m| Ok(Arc::clone(m)))?;
        let session =
            create_context_session(model, context_len, workers, &backend, &choice, &host)?;
        SESSIONS.insert(Arc::from(session))
    })
}

/// Switches a session and replays its history; on failure it is unchanged.
#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeApplyContext(
    mut env: JNIEnv,
    _class: JClass,
    session: jlong,
    context_len: jint,
    choice: JString,
    files_dir: JString,
    experimental: jboolean,
    consent: jboolean,
    free_storage: jlong,
) -> jstring {
    jni_body!(env, std::ptr::null_mut(), {
        let context_len =
            usize::try_from(context_len).map_err(|_| "context length must be >= 0")?;
        let choice = read_jstring(&mut env, &choice)?;
        let host = host_options(&mut env, &files_dir, experimental, consent, free_storage)?;
        let json = with_session(session, |s| apply_context(s, context_len, &choice, &host))?;
        new_java_string(&env, &json)
    })
}

/// Forgets the conversation: history, records and page files.
#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeForgetContext(
    mut env: JNIEnv,
    _class: JClass,
    session: jlong,
) {
    jni_body!(env, (), { with_session(session, forget_context) })
}

/// Saves the conversation; with `only_if_due`, only an automatic checkpoint
/// that is due, else an empty string.
#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeSaveSession<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    session: jlong,
    chat: JString<'local>,
    files_dir: JString<'local>,
    consent: jboolean,
    only_if_due: jboolean,
) -> jstring {
    jni_body!(env, std::ptr::null_mut(), {
        let chat = read_jstring(&mut env, &chat)?;
        let host = host_options(&mut env, &files_dir, JNI_FALSE, consent, 0)?;
        let json = with_session(session, |s| {
            if only_if_due == JNI_FALSE {
                save_context(s, &chat, &host)
            } else {
                checkpoint_context(s, &chat, &host)
            }
        })?;
        new_java_string(&env, &json)
    })
}

#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeRestoreSession<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    session: jlong,
    id: JString<'local>,
    files_dir: JString<'local>,
    experimental: jboolean,
    consent: jboolean,
    free_storage: jlong,
) -> jstring {
    jni_body!(env, std::ptr::null_mut(), {
        let id = read_jstring(&mut env, &id)?;
        let host = host_options(&mut env, &files_dir, experimental, consent, free_storage)?;
        let json = with_session(session, |s| restore_context(s, &id, &host))?;
        new_java_string(&env, &json)
    })
}

/// The saved sessions as a JSON array.
#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeListSessions<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    files_dir: JString<'local>,
) -> jstring {
    jni_body!(env, std::ptr::null_mut(), {
        let files_dir = read_jstring(&mut env, &files_dir)?;
        new_java_string(&env, &list_saved(&files_dir))
    })
}

/// Deletes the saved session `id`, or all of them when it is empty.
#[no_mangle]
pub extern "system" fn Java_org_baremetal_llm_engine_NativeBridge_nativeDeleteSession<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    files_dir: JString<'local>,
    id: JString<'local>,
) {
    jni_body!(env, (), {
        let files_dir = read_jstring(&mut env, &files_dir)?;
        let id = read_jstring(&mut env, &id)?;
        delete_saved(&files_dir, &id)
    })
}

#[cfg(test)]
mod jni_symbol_tests {
    use super::*;

    #[test]
    fn force_link_references_every_exported_jni_entry_point() {
        assert_eq!(force_link_jni_symbols(), 27);
    }
}

#[cfg(test)]
mod handle_safety_tests {
    /// Invariant 1 of `unsafe impl Send for SessionState` (engine.rs): the
    /// Android engine never hands a session a quarantine depot shared with
    /// another session.
    #[test]
    fn session_state_never_shares_a_quarantine_depot() {
        let engine = include_str!("engine.rs");
        let call = concat!("attach_accelerator_with_", "quarantine_depot(");
        assert!(!engine.contains(call), "engine.rs passes a shared depot");
        assert!(!include_str!("bench.rs").contains(call));
        assert!(!include_str!("npu/mod.rs").contains(call));
        assert!(!include_str!("npu/mock_backend.rs").contains(call));
        assert!(!include_str!("npu/ounpu_ffi.rs").contains(call));
    }

    #[test]
    fn session_and_model_handles_are_thread_safe() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<crate::SessionHandle>();
        assert_send_sync::<crate::ModelHandle>();
    }
}
