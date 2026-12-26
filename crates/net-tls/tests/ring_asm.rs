//! The copied assembly must be from the `ring` we pin.

#[test]
fn ring_asm_matches_the_pinned_ring() {
    let manifest = include_str!("../Cargo.toml");
    let header = include_str!("../ring-asm/include/ring_core_generated/prefix_symbols_asm.h");
    let version = manifest
        .split("\nring = { version = \"=")
        .nth(1)
        .and_then(|rest| rest.split('"').next())
        .expect("ring is pinned");
    let prefix = format!("ring_core_{}_", version.replace('.', "_"));
    assert!(
        header.contains(&prefix),
        "ring-asm is not from ring {version}"
    );
}
