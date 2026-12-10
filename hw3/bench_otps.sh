#!/usr/bin/env bash
# HW3 Problems 3-5: measure output tokens/s (OTPS) against the local vLLM server with curl.
#
# Each round fires C identical-size requests at once (backgrounded curl) and waits for all
# of them. Per request:  OTPS = completion_tokens / time_total (curl -w).
# Per round (batch):     OTPS = sum(completion_tokens) / round wall clock.
# Warm-up rounds are sent first and discarded. Reports medians over the timed rounds.
#
# Usage (from hw3/, on the compute node):
#   ./bench_otps.sh                       # Problem 3: C=1, 1 warm-up + 7 timed, T=0.0
#   for C in 1 2 4 8 16; do ./bench_otps.sh -c $C -o results/p4; done
#   ./bench_otps.sh -c 4 -o results/p5 -l ngram_c4   # after restarting the server for P5
#
# Options:
#   -c N   concurrent requests per round (default 1)
#   -r N   timed rounds (default 7)
#   -w N   warm-up rounds, discarded (default 1)
#   -m N   max_tokens (default 512)
#   -t T   temperature (default 0.0)
#   -d     distinct prompts: request i in a round uses HumanEval/i instead of all sharing
#          the palindrome prompt (identical requests route identically through the MoE)
#   -o DIR output directory (default results/p3)
#   -l STR label for this run (default c<N>[_distinct])
#   -e JSON extra request fields merged into each body, e.g. '{"repetition_penalty": 1.0}'
set -euo pipefail

URL=${URL:-http://localhost:8000/v1/chat/completions}
MODEL=Qwen/Qwen1.5-MoE-A2.7B-Chat
CONC=1; ROUNDS=7; WARMUP=1; MAX_TOKENS=512; TEMP=0.0; DISTINCT=0; OUTDIR=results/p3; LABEL=
EXTRA='{}'

while getopts "c:r:w:m:t:do:l:e:" opt; do
  case $opt in
    c) CONC=$OPTARG ;; r) ROUNDS=$OPTARG ;; w) WARMUP=$OPTARG ;; m) MAX_TOKENS=$OPTARG ;;
    t) TEMP=$OPTARG ;; d) DISTINCT=1 ;; o) OUTDIR=$OPTARG ;; l) LABEL=$OPTARG ;;
    e) EXTRA=$OPTARG ;;
    *) sed -n '2,26p' "$0"; exit 1 ;;
  esac
done
[ -n "$LABEL" ] || { LABEL=c$CONC; [ $DISTINCT = 1 ] && LABEL=${LABEL}_distinct; }

HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUTDIR"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT

# Request bodies: built once with python so the JSON escaping is right.
python3 - "$TMP" "$CONC" "$DISTINCT" "$MODEL" "$TEMP" "$MAX_TOKENS" "$HERE" "$EXTRA" <<'EOF'
import json, sys
tmp, conc, distinct, model, temp, max_tokens, here, extra = sys.argv[1:]
system = {"role": "system", "content": "You are a precise coding assistant."}
if distinct == "1":
    sys.path.insert(0, here)
    from run_humaneval import build_messages, read_problems
    prompts = [p["prompt"] for p in read_problems().values()]
    msgs = [build_messages(prompts[i]) for i in range(int(conc))]
else:
    user = {"role": "user", "content": "Write a python function to check for palindromes."}
    msgs = [[system, user]] * int(conc)
for i, m in enumerate(msgs):
    with open(f"{tmp}/body{i}.json", "w") as f:
        body = {"model": model, "messages": m, "temperature": float(temp),
                "max_tokens": int(max_tokens)}
        body.update(json.loads(extra))
        json.dump(body, f)
EOF

if [[ $(date +%N) =~ ^[0-9]+$ ]]; then now() { date +%s.%N; }  # GNU date (cluster)
else now() { python3 -c 'import time; print(time.time())'; }; fi   # macOS fallback
median() { sort -g | awk '{a[NR]=$1} END {if (NR%2) print a[(NR+1)/2]; else print (a[NR/2]+a[NR/2+1])/2}'; }

CSV=$OUTDIR/$LABEL.csv
echo "round,request,completion_tokens,time_total_s,otps" > "$CSV"
: > "$TMP/batch"

for ((r = 1 - WARMUP; r <= ROUNDS; r++)); do
  t0=$(now)
  for ((i = 0; i < CONC; i++)); do
    curl --noproxy '*' -s -o "$TMP/resp$i.json" -w '%{time_total}' \
      -H "Content-Type: application/json" -d @"$TMP/body$i.json" "$URL" > "$TMP/time$i" &
  done
  wait
  t1=$(now)

  sum=0
  for ((i = 0; i < CONC; i++)); do
    [ -f "$TMP/resp$i.json" ] || { echo "no response from $URL; is vllm serve up on this node?"; exit 1; }
    tok=$(grep -oE '"completion_tokens": *[0-9]+' "$TMP/resp$i.json" | grep -oE '[0-9]+$' || true)
    [ -n "$tok" ] || { echo "request failed:"; cat "$TMP/resp$i.json"; exit 1; }
    t=$(cat "$TMP/time$i")
    sum=$((sum + tok))
    [ $r -ge 1 ] && echo "$r,$i,$tok,$t,$(awk -v a=$tok -v b=$t 'BEGIN{printf "%.2f", a/b}')" >> "$CSV"
  done
  wall=$(awk -v a=$t0 -v b=$t1 'BEGIN{printf "%.3f", b-a}')
  batch=$(awk -v a=$sum -v b=$wall 'BEGIN{printf "%.2f", a/b}')
  if [ $r -ge 1 ]; then
    echo "$batch" >> "$TMP/batch"
    echo "round $r: $sum tokens in ${wall}s -> batch OTPS $batch"
  else
    echo "warm-up (discarded): $sum tokens in ${wall}s -> batch OTPS $batch"
  fi
done

req_med=$(tail -n +2 "$CSV" | cut -d, -f5 | median)
tok_med=$(tail -n +2 "$CSV" | cut -d, -f3 | median)
batch_med=$(median < "$TMP/batch")
echo "== $LABEL: concurrency $CONC, $ROUNDS timed rounds, median tokens/request $tok_med"
echo "   median per-request OTPS $req_med   median batch OTPS $batch_med"

SUMMARY=$OUTDIR/summary.tsv
[ -f "$SUMMARY" ] || printf "label\tconcurrency\tdistinct\tmax_tokens\ttemperature\trounds\tmedian_tokens\tmedian_req_otps\tmedian_batch_otps\n" > "$SUMMARY"
printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$LABEL" "$CONC" "$DISTINCT" "$MAX_TOKENS" "$TEMP" \
  "$ROUNDS" "$tok_med" "$req_med" "$batch_med" >> "$SUMMARY"
