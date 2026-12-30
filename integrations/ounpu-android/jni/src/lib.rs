//! OpenUnifiedNPU-enabled JNI cdylib variant.
//!
//! Depends on `platform/android` as an `rlib`, registers the OUNPU adapter
//! factory through the additive OUNPU-agnostic hook, and keeps the existing
//! `Java_*` JNI entry points exported. The default `platform/android` build
//! never references this crate or OUNPU.

fn make_backend() -> Result<Box<dyn backend_api::AcceleratorBackend + Send>, String> {
    let adapter = ounpu_android_adapter::OunpuAndroidAdapter::new()
        .map_err(|err| format!("OUNPU adapter init failed: {err}"))?;
    Ok(Box::new(adapter))
}

/// Registers the OUNPU accelerator factory with `platform/android`.
pub fn install_factory() -> Result<(), String> {
    bmllm_android::register_accelerator_factory(Box::new(make_backend))
}

/// JNI load hook: registers the factory and keeps the JNI entry points linked.
#[no_mangle]
pub extern "system" fn JNI_OnLoad(
    _vm: *mut core::ffi::c_void,
    _reserved: *mut core::ffi::c_void,
) -> i32 {
    let _ = install_factory();
    let _ = bmllm_android::force_link_jni_symbols();
    // JNI_VERSION_1_6
    0x0001_0006
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn factory_registers_once() {
        install_factory().expect("first registration");
        assert!(install_factory().is_err(), "second registration must fail");
        let json = bmllm_android::backend_capabilities_json();
        assert!(
            json.contains("\"backends\":[\"aarch64\",\"scalar\",\"ounpu\"]"),
            "{json}"
        );
        assert!(json.contains("\"accelerator_device_class\":null"), "{json}");
        let lower = json.to_ascii_lowercase();
        assert!(!lower.contains("\"gpu\""), "{json}");
        assert!(!lower.contains("\"npu\""), "{json}");
        assert_eq!(bmllm_android::force_link_jni_symbols(), 27);
    }
}
