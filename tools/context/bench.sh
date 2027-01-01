#!/bin/sh
# The host runs behind docs/CONTEXT-BENCHMARKS.md.
# usage: tools/context/bench.sh oracle|fidelity|speed|recall|long|stability MODELS_DIR [BMLLM]
set -eu
what=$1
M=$2
B=${3:-target/release/bmllm}
ALL=full,sliding,quantized,paged,horizon,hybrid
MANAGED=sliding,horizon,hybrid
SMOL=$M/smollm2-135m-instruct-q8_0.gguf
out=docs/phase71
[ "$what" = stability ] && out=docs/phase76
mkdir -p "$out"

# lab NAME MODEL ARGS...
lab() {
    name=$1
    model=$2
    shift 2
    uptime
    "$B" context-lab --model "$model" --experimental-context \
        --json "$out/$name.json" --csv "$out/$name.csv" "$@"
}

case $what in
oracle)
    for form in cloze chat; do
        lab "oracle-smollm2-$form" "$SMOL" --modes full --workload all \
            --lengths 512 --seeds 3 --teacher 0 --form "$form"
    done
    lab oracle-qwen35-cloze "$M/qwen3.5-0.8b-q4_0.gguf" --modes full \
        --workload all --lengths 512 --seeds 3 --teacher 0
    lab oracle-tinyllama-cloze "$M/tinyllama-1.1b-q8_0.gguf" --modes full \
        --workload all --lengths 512 --seeds 3 --teacher 0
    ;;
fidelity) # NLL, logit differences and memory; speeds are not used
    for n in 512 2k 4k 8k; do
        lab "fidelity-$n" "$SMOL" --modes "$ALL,auto" --workload needle \
            --lengths "$n" --seeds 3 &
    done
    wait
    ;;
speed) # run alone, on an idle machine
    for n in 512 2k 4k 8k; do
        lab "speed-$n" "$SMOL" --modes "$ALL,auto" --workload needle \
            --lengths "$n" --seeds 3
    done
    ;;
recall) # speeds from these are not used
    for w in needles key-value distractors correction two-hop code conversation; do
        lab "recall-$w" "$SMOL" --modes "$ALL" --workload "$w" \
            --lengths 512,2k,4k,8k --seeds 3 --teacher 0 &
    done
    wait
    ;;
long)
    lab long-16k-32k "$SMOL" --modes "$MANAGED" --workload needles \
        --lengths 16k,32k --seeds 3 --teacher 0
    lab long-paged-16k "$SMOL" --modes paged --workload needles \
        --lengths 16k --seeds 1 --teacher 0
    mkdir -p target/context-pages
    lab long-32k-files "$SMOL" --modes horizon --workload needles \
        --lengths 32k --seeds 3 --teacher 0 --context-dir target/context-pages
    lab long-64k "$SMOL" --modes "$MANAGED" --workload needles \
        --lengths 64k --seeds 1 --teacher 0
    lab long-128k "$SMOL" --modes sliding,horizon --workload needles \
        --lengths 128k --seeds 1 --teacher 0
    ;;
stability) # memory stability, not comprehension
    lab stability-stories260k "$M/stories260K-f16.gguf" --stability \
        --modes "$MANAGED" --lengths 256k,1m --window 512
    ;;
*)
    echo "unknown: $what" >&2
    exit 2
    ;;
esac
