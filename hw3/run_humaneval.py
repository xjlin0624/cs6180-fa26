"""HW3 Problems 1-2: HumanEval pass@k against a local vLLM server via /v1/chat/completions.

Run on the compute node where the server is running, from the hw3 directory.

Problem 1 (all 164, greedy, one at a time):
    python3 run_humaneval.py --temperature 0.0 --out results/p1/samples.jsonl

Problem 2 (first 50 problems, n samples per problem):
    python3 run_humaneval.py --subset 50 --temperature 0.0 --n 1 --out results/p2/t0.0.jsonl
    python3 run_humaneval.py --subset 50 --temperature 0.8 --n 5 --workers 4 --out results/p2/t0.8.jsonl

Each run writes <out> (samples), <out>_results.jsonl (harness verdicts) and
<stem>_raw.jsonl (full responses; rerunning the same command resumes from it).

Extraction method: take the first fenced code block in the response (```python or ```),
discard everything else. The block is expected to be a full redefinition of the function,
so it is appended at column 0 after the prompt (the prompt already ends with a valid
docstring-only function). If the response has no fenced block, the raw text is used.
"""
import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "human-eval"))
from human_eval.data import read_problems, write_jsonl  # noqa: E402
from human_eval.evaluation import evaluate_functional_correctness  # noqa: E402

URL = "http://localhost:8000/v1/chat/completions"
MODEL = "Qwen/Qwen1.5-MoE-A2.7B-Chat"
SYSTEM = "You are a precise coding assistant."

# The cluster sets http_proxy with an empty no_proxy; bypass it for localhost.
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

FENCE_RE = re.compile(r"```[ \t]*(?:python|py|Python)?[ \t]*\n(.*?)```", re.DOTALL)


def build_messages(prompt):
    user = (
        "Complete the following Python function. Return the complete function "
        "definition, including the signature and any imports it needs, in a single "
        "```python code block.\n\n"
        f"```python\n{prompt}```"
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def query(messages, temperature, max_tokens, n):
    body = json.dumps({
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "n": n,
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with OPENER.open(req, timeout=600) as resp:
        return json.loads(resp.read())


def extract_code(text):
    m = FENCE_RE.search(text)
    return m.group(1) if m else text


def load_raw(path):
    """Previously finished tasks, so a crashed run can resume."""
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if "responses" not in r:  # older single-response format
                    r["responses"] = [r.pop("response")]
                done[r["task_id"]] = r
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--n", type=int, default=1, help="samples per problem")
    ap.add_argument("--subset", type=int, default=None,
                    help="use only the first N problems (Problem 2 uses 50)")
    ap.add_argument("--workers", type=int, default=1,
                    help="requests in flight at once (1 = one at a time)")
    ap.add_argument("--out", default="results/p1/samples.jsonl")
    ap.add_argument("--raw", default=None,
                    help="full responses, appended as we go (default: <stem>_raw.jsonl "
                         "next to --out)")
    args = ap.parse_args()

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    if args.raw is None:
        stem = args.out[:-len(".jsonl")] if args.out.endswith(".jsonl") else args.out
        args.raw = stem + "_raw.jsonl"

    problems = read_problems()
    problem_file = None
    if args.subset:
        problems = dict(list(problems.items())[:args.subset])
        problem_file = os.path.join(out_dir, f"subset{args.subset}.jsonl")
        write_jsonl(problem_file, list(problems.values()))

    done = load_raw(args.raw)
    todo = [(tid, p) for tid, p in problems.items() if tid not in done]
    for tid in done:
        if tid in problems and len(done[tid]["responses"]) != args.n:
            sys.exit(f"{args.raw} has {len(done[tid]['responses'])} samples for {tid}, "
                     f"expected --n {args.n}; use a different --out/--raw")

    lock = threading.Lock()
    counter = [len(problems) - len(todo)]

    def run_one(task_id, prob):
        t0 = time.time()
        resp = query(build_messages(prob["prompt"]), args.temperature, args.max_tokens, args.n)
        dt = time.time() - t0
        return {
            "task_id": task_id,
            "temperature": args.temperature,
            "responses": [c["message"]["content"] for c in resp["choices"]],
            "finish_reasons": [c.get("finish_reason") for c in resp["choices"]],
            "usage": resp.get("usage"),
            "seconds": dt,
        }

    t_start = time.time()
    with open(args.raw, "a") as raw_f, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(run_one, tid, p) for tid, p in todo]
        for fut in as_completed(futures):
            rec = fut.result()
            with lock:
                raw_f.write(json.dumps(rec) + "\n")
                raw_f.flush()
                done[rec["task_id"]] = rec
                counter[0] += 1
                toks = (rec["usage"] or {}).get("completion_tokens")
                print(f"[{counter[0]}/{len(problems)}] {rec['task_id']} "
                      f"{rec['seconds']:.1f}s {toks} tok", flush=True)

    print(f"generation wall clock: {time.time() - t_start:.1f}s")

    samples, distinct = [], Counter()
    for task_id in problems:
        codes = [extract_code(r) for r in done[task_id]["responses"]]
        distinct[len(set(codes))] += 1
        for code in codes:
            # Prompt + "\n" + full redefinition at column 0.
            samples.append({"task_id": task_id, "completion": "\n" + code})
    write_jsonl(args.out, samples)
    print(f"wrote {len(samples)} samples to {args.out}")

    if args.n > 1:
        mean = sum(k * v for k, v in distinct.items()) / len(problems)
        hist = ", ".join(f"{k} distinct: {v}" for k, v in sorted(distinct.items()))
        print(f"textually distinct completions per problem (of {args.n}): "
              f"mean {mean:.2f}  [{hist}]")

    ks = [k for k in (1, 5) if k <= args.n]
    eval_kwargs = {"problem_file": problem_file} if problem_file else {}
    result = evaluate_functional_correctness(args.out, k=ks, **eval_kwargs)
    p1 = float(result["pass@1"])
    se = (p1 * (1 - p1) / len(problems)) ** 0.5
    summary = ", ".join(f"{k} = {float(v):.4f}" for k, v in result.items())
    print(f"T={args.temperature} n={args.n} problems={len(problems)}: {summary}  "
          f"(pass@1 SE ~ {se:.3f})")


if __name__ == "__main__":
    main()
