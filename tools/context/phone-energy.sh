#!/system/bin/sh
# Battery drain and heat of context modes, on a rooted POCO F3 over adb:
#   su -c 'sh phone-energy.sh energy DIR'
#   su -c 'sh phone-energy.sh heat DIR [MODE]'       # 15 minutes, quantized
#   su -c 'sh phone-energy.sh lab DIR MODEL TOKENS MODE...'
# DIR holds bmllm and smol-q8.gguf, or MODEL for the context lab, which asks
# for four facts in one document. Charging is paused through the charger's
# input_suspend switch and always resumed. Stops at 65 C on the board sensor
# next to the CPU, 45 C on the battery, or 30 % charge.
what=$1; cd "$2" || exit 1
B=/sys/class/power_supply/battery
CPU=
for z in /sys/class/thermal/thermal_zone*; do
  [ "$(cat $z/type)" = cpu_therm ] && CPU=$z/temp
done
[ -n "$CPU" ] || { echo "no cpu_therm"; exit 1; }
RUN=; SAMPLER=
finish() {
  [ -n "$SAMPLER" ] && kill $SAMPLER 2>/dev/null
  pkill -f "/bmllm " 2>/dev/null
  echo 0 > $B/input_suspend
  echo "charging resumed: input_suspend=$(cat $B/input_suspend)"
}
trap finish EXIT
trap 'exit 1' INT TERM HUP
echo 1 > $B/input_suspend
# time_s current_uA voltage_uV cpu_mC battery_dC percent, once a second
sample() {
  while :; do
    c=$(cat $CPU); b=$(cat $B/temp); p=$(cat $B/capacity)
    echo "$(date +%s) $(cat $B/current_now) $(cat $B/voltage_now) $c $b $p"
    if [ "$c" -gt 65000 ] || [ "$b" -gt 450 ] || [ "$p" -lt 30 ]; then
      echo "limit reached" >&2; touch limit; pkill -f "/bmllm "
    fi
    sleep 1
  done
}
rm -f limit; sample > "$what.samples" & SAMPLER=$!
gen() { # MODE TOKENS
  echo "start $(date +%s) $1"
  taskset f0 ./bmllm generate --model smol-q8.gguf --kv f16 --context 4096 \
    --context-mode "$1" --no-tuned -p "The history of the city begins" -n "$2" \
    --workers 4 2>&1 | grep -E '^(decode|prefill|context RAM)'
  echo "end $(date +%s) $1"
}
sleep 5
if [ "$what" = energy ]; then
  echo "start $(date +%s) idle"; sleep 40; echo "end $(date +%s) idle"
  for m in full quantized horizon horizon quantized full; do
    [ -e limit ] || gen $m 3800
    sleep 20
  done
  echo "start $(date +%s) idle"; sleep 30; echo "end $(date +%s) idle"
elif [ "$what" = lab ]; then
  model=$3 tokens=$4; shift 4
  for m in "$@"; do
    # Every mode starts from a battery of 37 C or less, or after ten minutes.
    n=0
    while [ "$(cat $B/temp)" -gt 370 ] && [ $n -lt 60 ]; do sleep 10; n=$((n + 1)); done
    [ -e limit ] && break
    echo "start $(date +%s) $m"
    taskset f0 ./bmllm context-lab --model "$model" --modes "$m" \
      --workload needles --lengths "$tokens" --seeds 1 --teacher 0 --workers 4 \
      --context-budget-mib 1024 --json "lab-$m.json" --csv "lab-$m.csv" 2>&1 |
      grep -E 'tok/s|refus|rror|did not'
    echo "end $(date +%s) $m"
  done
else
  t0=$(date +%s)
  while [ $(($(date +%s) - t0)) -lt 900 ] && [ ! -e limit ]; do gen "${3:-quantized}" 3800; done
fi
