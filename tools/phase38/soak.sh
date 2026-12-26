#!/usr/bin/env bash
# Hosted repeatability and resident memory. No phone writes.
set -euo pipefail
cd "$(dirname "$0")/../.."
seconds=${SECONDS_EACH:-3600}
[[ $seconds =~ ^[1-9][0-9]{0,5}$ ]] || exit 2
model=${1:-models/stories15M-q4_0.gguf}
out=$(mktemp -d target/phase38-soak.XXXXXX)
echo "$out"
target/release/bmllm run --model "$model" --prompt "Once upon a time" -n 65 --temp 0 --context 128 --workers 2 --soak "$seconds" >"$out/run.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' INT TERM EXIT
echo 'unix_s,rss_kib' >"$out/memory.csv"
while kill -0 "$pid" 2>/dev/null; do
    if rss=$(ps -o rss= -p "$pid"); then
        echo "$(date +%s),${rss// /}" >>"$out/memory.csv"
    fi
    sleep 2
done
trap - INT TERM EXIT
wait "$pid" || { tail "$out/run.log"; exit 1; }
awk '/^soak: t=/ {sub("t=","",$2); t=$2+0; print} END {exit !(t>=limit)}' limit="$seconds" "$out/run.log"
