//! Assemble the part of `ring` that it leaves out on a bare AArch64 target.
//! See `ring-asm/README.md`.

fn main() {
    println!("cargo:rerun-if-changed=ring-asm");
    let target = |name| std::env::var(name).unwrap_or_default();
    if target("CARGO_CFG_TARGET_OS") != "none" || target("CARGO_CFG_TARGET_ARCH") != "aarch64" {
        return;
    }
    let files = std::fs::read_dir("ring-asm")
        .expect("ring-asm is part of this crate")
        .filter_map(|entry| Some(entry.ok()?.path()))
        .filter(|path| path.extension().is_some_and(|x| x == "S"));
    let mut files: Vec<_> = files.collect();
    files.sort();
    cc::Build::new()
        .include("ring-asm/include")
        .files(files)
        .compile("net_tls_ring_asm");
}
