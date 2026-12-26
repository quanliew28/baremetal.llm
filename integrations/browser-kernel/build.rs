use std::path::Path;

fn main() {
    // Linker script/profile flags for the aarch64 bare-metal variant bin.
    // Host adapter tests keep the host linker; only the bare-metal target
    // gets the kernel linker script.
    let target = std::env::var("TARGET").unwrap_or_default();
    if target == "aarch64-unknown-none" {
        let manifest = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
        let ld = Path::new(&manifest)
            .join("../../kernel/linker.ld")
            .canonicalize()
            .expect("kernel/linker.ld");
        println!("cargo:rerun-if-changed={}", ld.display());
        println!("cargo:rustc-link-arg=-T{}", ld.display());
        println!("cargo:rustc-link-arg=--gc-sections");
    }
}
