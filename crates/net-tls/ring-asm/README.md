# `ring`'s AArch64 assembly

Unchanged files from the `ring` 0.17.14 crate (`pregenerated/*-linux64.S` and the
headers they include), with its licence files. `ring` assembles them only for
operating systems it lists, and `none` is not one, although its Rust code calls
them on every AArch64. `../build.rs` assembles them for the bare target.

To move to another `ring` version, copy the same files from that crate. The
symbol names carry the version, so old files do not link with a new `ring`.
