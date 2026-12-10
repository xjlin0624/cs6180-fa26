#!/usr/bin/env bash
# HW3 Problem 5: run the same benchmark sequence against whatever server is on :8000.
# Start a fresh server, wait for it, then:  ./p5_sequence.sh base   (or: ./p5_sequence.sh ngram)
# Optional second argument: extra JSON request fields for every request, e.g.
#   ./p5_sequence.sh base_norep '{"repetition_penalty": 1.0}'
#
# Same prompts, max_tokens, temperature and concurrency levels for every server, so the
# runs are comparable. GPU clocks/temperature are logged alongside to check for throttling.
#   results/p5/<prefix>_c1.csv ... summary.tsv   per-request data and medians
#   results/p5/<prefix>_gpu.csv                  nvidia-smi every 5 s during the run
#   results/p5/<prefix>_serve.log                server log (spec-decode acceptance stats)
set -euo pipefail
PREFIX=${1:?usage: $0 <prefix> [extra-json]   e.g. base or ngram}
EXTRA=${2:-'{}'}
SERVE_LOG=${SERVE_LOG:-/scratch/$USER/hw3/serve.log}
OUT=results/p5
cd "$(dirname "$0")"
mkdir -p "$OUT"

curl --noproxy '*' -sf http://localhost:8000/v1/models > /dev/null \
  || { echo "server not reachable on :8000"; exit 1; }

nvidia-smi --query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw,clocks_throttle_reasons.active \
  --format=csv -l 5 > "$OUT/${PREFIX}_gpu.csv" &
SMI=$!
trap 'kill $SMI 2>/dev/null || true' EXIT

./bench_otps.sh -c 1     -r 5 -e "$EXTRA" -o "$OUT" -l "${PREFIX}_c1"
./bench_otps.sh -c 1  -d -r 5 -e "$EXTRA" -o "$OUT" -l "${PREFIX}_c1_distinct"
./bench_otps.sh -c 4  -d -r 5 -e "$EXTRA" -o "$OUT" -l "${PREFIX}_c4_distinct"
./bench_otps.sh -c 16 -d -r 5 -e "$EXTRA" -o "$OUT" -l "${PREFIX}_c16_distinct"

[ -f "$SERVE_LOG" ] && cp "$SERVE_LOG" "$OUT/${PREFIX}_serve.log"
echo "== done: $PREFIX"
grep "^${PREFIX}_" "$OUT/summary.tsv" | cut -f1,7,8,9
awk -F', ' 'NR > 1 {split($2, a, " "); print a[1]}' "$OUT/${PREFIX}_gpu.csv" | sort -n \
  | awk 'NR == 1 {lo = $1} {hi = $1} END {print "SM clock range during run: " lo " to " hi " MHz"}'
