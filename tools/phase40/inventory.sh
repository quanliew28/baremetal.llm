#!/usr/bin/env bash
# Use adb's default single-device selection or ANDROID_SERIAL.
set -euo pipefail
cd "$(dirname "$0")/../.."
read_phone() { adb shell "$@" | tr -d '\r'; }
device=$(read_phone getprop ro.product.device)
platform=$(read_phone getprop ro.board.platform)
present=$(read_phone cat /sys/devices/system/cpu/present)
online=$(read_phone cat /sys/devices/system/cpu/online)
kib=$(read_phone cat /proc/meminfo | awk '$1=="MemTotal:" && $3=="kB" {print $2}')
cargo run --locked -q -p platform-api --example board_probe -- "$device" "$platform" "$present" "$online" "$kib"
