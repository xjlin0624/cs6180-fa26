# HW3: Serving Qwen1.5-MoE-A2.7B-Chat with vLLM on a V100

Server: `vllm serve Qwen/Qwen1.5-MoE-A2.7B-Chat --dtype float16 --gpu-memory-utilization 0.92 --max-model-len 4096 --max-num-seqs 16 --port 8000` (vLLM 0.11.0, one 32GB V100).

## Layout

```
run_humaneval.py     query the server via /v1/chat/completions, extract code, score with human-eval
human-eval/          openai/human-eval harness, vendored (exec call in human_eval/execution.py enabled)
results/p1/          Problem 1: all 164 problems, T=0.0
results/p2/          Problem 2: first 50 problems (subset50.jsonl), T in {0.0, 0.2, 0.5, 0.8}
results/p3/          Problem 3: single-request OTPS (bench_otps.sh)
results/p4/          Problem 4: OTPS vs concurrency, plain and distinct prompts
results/p5/          Problem 5: baseline vs n-gram speculative decoding (p5_sequence.sh), with serve and GPU logs
bench_otps.sh        curl OTPS benchmark (concurrency, warm-up, medians)
p5_sequence.sh       fixed P5 benchmark sequence against the running server
plot.py, plots/      P2 pass@k vs temperature and P4 OTPS vs concurrency plots
```

Each run writes three files:

- `<name>.jsonl` holds the samples (`task_id`, `completion`) that are fed to the harness.
- `<name>.jsonl_results.jsonl` holds the harness verdict for each sample.
- `<name>_raw.jsonl` holds the full model responses, token counts, and per-request time. A rerun resumes from this file.

## Method

- System prompt: "You are a precise coding assistant." The user message contains the HumanEval prompt in a ```` ```python ```` block and asks for the complete function in a single ```` ```python ```` block.
- `max_tokens` 1024. The server's default sampling params from the model's generation config (`top_p` 0.8, `top_k` 20, `repetition_penalty` 1.05) were left on.
- Extraction: the script takes the first fenced code block and discards everything else, falling back to the raw text if there is no fence. The completion is `"\n" + code`, a full redefinition of the function at column 0 after the prompt.

## Results

Problem 1: 164 problems, T=0.0, requests sent one at a time, 1385 s of generation.

| pass@1 |
|---|
| 0.396 (65/164) |

Problem 2: first 50 problems, n=5 samples per problem at T>0, 4 requests in flight. Standard errors use √(p(1−p)/50).

| T | n | pass@1 ± SE | pass@5 ± SE | mean distinct completions (of 5) | problems with all 5 identical |
|---|---|---|---|---|---|
| 0.0 | 1 | 0.540 ± 0.070 | n/a | n/a | n/a |
| 0.2 | 5 | 0.496 ± 0.071 | 0.600 ± 0.069 | 2.12 | 21 |
| 0.5 | 5 | 0.516 ± 0.071 | 0.640 ± 0.068 | 2.98 | 10 |
| 0.8 | 5 | 0.492 ± 0.071 | 0.740 ± 0.062 | 3.58 | 6 |

## Reproduce

Run these on the compute node with the server up, from this directory:

```bash
python3 run_humaneval.py --out results/p1/samples.jsonl
python3 run_humaneval.py --subset 50 --temperature 0.0 --n 1 --workers 4 --out results/p2/t0.0.jsonl
for T in 0.2 0.5 0.8; do
  python3 run_humaneval.py --subset 50 --temperature $T --n 5 --workers 4 --out results/p2/t$T.jsonl
done
```
