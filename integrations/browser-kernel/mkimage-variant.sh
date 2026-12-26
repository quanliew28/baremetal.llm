#!/usr/bin/env bash
# Build the QEMU kernel image with the browser. Extra arguments go to cargo,
# for example `--features browser-stats,embed-model`. BAREMETAL_WEB names a
# checkout of baremetal.web unless the link is there already.
set -euo pipefail
cd "$(dirname "$0")"

if [ -n "${BAREMETAL_WEB:-}" ]; then
    ln -sfn "$(cd "$BAREMETAL_WEB" && pwd)" baremetal.web
fi
if [ ! -f baremetal.web/crates/web-engine/Cargo.toml ]; then
    echo "mkimage-variant: set BAREMETAL_WEB to a checkout of baremetal.web" >&2
    exit 1
fi
cargo build --release --target aarch64-unknown-none --features browser "$@" >&2

host=$(rustc -vV | awk '/^host:/{print $2}')
objcopy="$(rustc --print sysroot)/lib/rustlib/$host/bin/llvm-objcopy"
[ -x "$objcopy" ] || objcopy=$(command -v llvm-objcopy || command -v aarch64-elf-objcopy)
elf=target/aarch64-unknown-none/release/bmllm-kernel-browser
"$objcopy" -O binary "$elf" "$elf.img"
printf '%s\n' "$PWD/$elf.img"
