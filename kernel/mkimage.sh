#!/usr/bin/env bash
# Build the kernel ELF for aarch64-unknown-none and convert it to a raw arm64
# Image (64-byte Linux Image header + flat binary) accepted by QEMU -kernel
# and ABL fastboot boot. Extra arguments are passed to cargo (e.g. --features).
#
# Every variant writes its own image (`bmllm-kernel-<variant>.img`) and a
# sibling `<image>.manifest.json` (platform, git commit/dirty, features,
# cmdline, DTB sha256, image sha256, build time). The lock covers both, so a
# QEMU build and an alioth build can never overwrite or hand each other a
# kernel; `tools/alioth-bootimg.sh` checks the manifest platform before it
# packages an Image.
set -euo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$script_dir/.." && pwd)
cd "$script_dir"

# Every variant shares one output path, so two builds at once can hand a caller
# the other variant's kernel (2026-12-20: a QEMU kernel was booted on a phone).
# Hold a lock for the whole build, and return a copy named after the variant.
variant=$(printf '%s' "$*" | tr -c 'A-Za-z0-9' '_')
lock="target/mkimage.lock"
mkdir -p target
waited=0
until mkdir "$lock" 2>/dev/null; do
    owner=$(cat "$lock/pid" 2>/dev/null || true)
    if [ -n "$owner" ] && ! kill -0 "$owner" 2>/dev/null; then
        echo "mkimage: lock left by dead process $owner; remove $script_dir/$lock" >&2
        exit 1
    fi
    waited=$((waited + 1))
    if [ "$waited" -gt 900 ]; then
        echo "mkimage: timed out waiting for $script_dir/$lock" >&2
        exit 1
    fi
    sleep 1
done
echo "$$" > "$lock/pid"
trap 'rm -f "$lock/pid"; rmdir "$lock" 2>/dev/null || true' EXIT

# Collect the cargo feature tokens so the manifest records the variant.
raw_features=""
want_features=0
for arg in "$@"; do
    if [ "$want_features" -eq 1 ]; then
        raw_features="$raw_features $arg"
        want_features=0
        continue
    fi
    case "$arg" in
        --features|-F) want_features=1 ;;
        --features=*|-F=*) raw_features="$raw_features ${arg#*=}" ;;
    esac
done

cargo build --release "$@"

sysroot=$(rustc --print sysroot)
host=$(rustc -vV | awk '/^host:/{print $2}')
objcopy="$sysroot/lib/rustlib/$host/bin/llvm-objcopy"
if [ ! -x "$objcopy" ]; then
    objcopy="$sysroot/lib/rustlib/$host/bin/rust-objcopy"
fi
if [ ! -x "$objcopy" ]; then
    objcopy=$(command -v llvm-objcopy || command -v aarch64-elf-objcopy || true)
fi
if [ -z "${objcopy:-}" ] || [ ! -x "$objcopy" ]; then
    echo "mkimage: llvm-objcopy/rust-objcopy not found (install rustup component llvm-tools)" >&2
    exit 1
fi

elf="target/aarch64-unknown-none/release/bmllm-kernel"
img="target/aarch64-unknown-none/release/bmllm-kernel${variant:+-$variant}.img"
tmp_img="$img.tmp.$$"
"$objcopy" -O binary "$elf" "$tmp_img"

git_commit=$(git -C "$root" rev-parse HEAD 2>/dev/null || echo unknown)
if [ -n "$(git -C "$root" status --porcelain --untracked-files=no 2>/dev/null || true)" ]; then
    git_dirty=true
else
    git_dirty=false
fi

python3 - "$tmp_img" "$img" "$raw_features" "$git_commit" "$git_dirty" <<'PY'
import datetime
import hashlib
import json
import os
import sys

tmp_img, img, raw_features, git_commit, git_dirty = sys.argv[1:6]
features = []
for chunk in raw_features.split():
    for token in chunk.split(","):
        token = token.strip()
        if token and token not in features:
            features.append(token)
platform = "qemu-virt"
for board in ("alioth", "ipad-mini4"):
    if any(board in f for f in features):
        platform = board
with open(tmp_img, "rb") as fh:
    data = fh.read()
os.replace(tmp_img, img)
manifest = {
    "schema": "bmllm-kernel-image-manifest-v1",
    "platform": platform,
    "git_commit": git_commit,
    "git_dirty": git_dirty == "true",
    "cargo_features": features,
    "cmdline": "",
    "dtb_sha256": None,
    "image_sha256": hashlib.sha256(data).hexdigest(),
    "image_size_bytes": len(data),
    "build_time_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
}
manifest_path = img + ".manifest.json"
tmp_manifest = manifest_path + ".tmp"
with open(tmp_manifest, "w", encoding="utf-8") as fh:
    json.dump(manifest, fh, indent=2, sort_keys=True)
    fh.write("\n")
os.replace(tmp_manifest, manifest_path)
PY

printf '%s\n' "$script_dir/$img"
