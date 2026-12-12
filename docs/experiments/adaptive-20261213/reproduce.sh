#!/usr/bin/env bash
# From the repository root: bash docs/experiments/adaptive-20261213/reproduce.sh 4
# Starts from the published first-round predictor. Use an available GPU index.
set -euo pipefail
gpu=${1:?pass one idle GPU index}
py=runtime/.venv/bin/python
out=outputs/adaptive
old=go2-lab/weights/stair-delay.pt
t=$out/stair-timing.pt
mkdir -p "$out"
warp() {
  local name=$1
  shift
  "$py" scripts/study_gpu.py --gpu "$gpu" --log "$out/$name.log" "$py" "$@"
}
"$py" scripts/stair_timing_fit.py --out "$t"
warp pilot scripts/stair_delay_fit.py --evaluate --weights "$old" --timing "$t" --long-gain 1.1 --seed 19963 --repeats 10 --domains clean mixed20 mixed40 mixed60 jitter switch changes bursts rapid --modes -1 -2 --out "$out/timing-warp.json"
"$py" scripts/stair_delay_bench.py --weights "$old" --timing "$t" --long-gain 1.1 --seed 363979 --modes -1 -2 --domains clean stress60 jitter switch changes bursts rapid --repeats 5 --out "$out/timing-native.json"
w=$old
for run in 1 2 3; do
  warp "mix$run" scripts/stair_delay_fit.py --worlds 3072 --rounds 10 --initial 1250 --updates 1250 --adversarial --timing "$t" --weights "$w" --atlas "7395$run" --seed "8270$run" --long-gain 1 --out "$out/mix$run/train.json"
  w="$out/mix$run/round-09.pt"
done
warp strength scripts/stair_strength_fit.py --weights "$w" --timing "$t" --out "$out/strength.json"
compare() {
  local key=$1
  shift
  warp "hold-$key" scripts/stair_delay_fit.py --evaluate --weights "$w" --timing "$t" --strength "$out/strength.json" --compare "$old" --out "$out/hold-$key.json" "$@"
}
compare stairs --seed 790453 --repeats 7 --domains clean 20ms 40ms 60ms noise mixed20 mixed40 mixed60 jitter switch changes bursts rapid
compare mixed --seed 702135 --atlas 192541 --repeats 7 --domains clean mixed20 mixed40 mixed60 jitter switch changes bursts rapid
compare attack --seed 922157 --atlas 906531 --repeats 6 --domains push-92-L push-92-R push-122-L push-122-R push-152-L push-152-R push-182-L push-182-R
cpu() {
  local key=$1
  shift
  "$py" scripts/stair_delay_bench.py --weights "$old" --modes 0 -1 --out "$out/hold-$key-v1.json" "$@"
  "$py" scripts/stair_delay_bench.py --weights "$w" --timing "$t" --modes -2 --long-gain 1 --out "$out/hold-$key-v2.json" "$@"
  "$py" scripts/stair_delay_bench.py --weights "$w" --timing "$t" --strength "$out/strength.json" --modes -2 --out "$out/hold-$key-v3.json" "$@"
}
cpu stairs --seed 946801 --repeats 8
cpu mixed --seed 990175 --repeats 10 --mixed --domains clean stress20 stress40 stress60 switch changes rapid
"$py" scripts/stair_delay_report.py "$out" "$out/report"
