"""HW3 Problem 1: HumanEval pass@1 against a local vLLM server via /v1/chat/completions.

Run on the compute node where the server is running, from the hw3 directory:
    python3 run_humaneval.py --temperature 0.0 --out samples.jsonl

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
import time
import urllib.request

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


def query(messages, temperature, max_tokens):
    body = json.dumps({
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    with OPENER.open(req, timeout=600) as resp:
        return json.loads(resp.read())


def extract_code(text):
    m = FENCE_RE.search(text)
    return m.group(1) if m else text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--out", default="samples.jsonl")
    ap.add_argument("--raw", default="responses_raw.jsonl",
                    help="full responses, appended as we go so a crash can resume")
    args = ap.parse_args()

    problems = read_problems()

    # Resume: skip tasks already present in the raw log.
    done = {}
    if os.path.exists(args.raw):
        with open(args.raw) as f:
            for line in f:
                r = json.loads(line)
                done[r["task_id"]] = r

    t_start = time.time()
    with open(args.raw, "a") as raw_f:
        for i, (task_id, prob) in enumerate(problems.items()):
            if task_id in done:
                continue
            t0 = time.time()
            resp = query(build_messages(prob["prompt"]), args.temperature, args.max_tokens)
            dt = time.time() - t0
            text = resp["choices"][0]["message"]["content"]
            rec = {
                "task_id": task_id,
                "response": text,
                "usage": resp.get("usage"),
                "finish_reason": resp["choices"][0].get("finish_reason"),
                "seconds": dt,
            }
            raw_f.write(json.dumps(rec) + "\n")
            raw_f.flush()
            done[task_id] = rec
            toks = (rec["usage"] or {}).get("completion_tokens")
            print(f"[{i + 1}/{len(problems)}] {task_id} {dt:.1f}s {toks} tok", flush=True)

    print(f"generation wall clock: {time.time() - t_start:.1f}s")

    samples = []
    for task_id in problems:
        code = extract_code(done[task_id]["response"])
        # Prompt + "\n" + full redefinition at column 0.
        samples.append({"task_id": task_id, "completion": "\n" + code})
    write_jsonl(args.out, samples)
    print(f"wrote {len(samples)} samples to {args.out}")

    result = evaluate_functional_correctness(args.out, k=[1])
    print(f"pass@1 = {result['pass@1']:.4f}  ({result})")


if __name__ == "__main__":
    main()
