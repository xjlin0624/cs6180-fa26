"""Plots for the HW3 write-up. Run from hw3/:  python3 plot.py

plots/p2_temperature.png   pass@1 and pass@5 vs temperature (first 50 problems), +-1 SE
plots/p4_concurrency.png   batch and per-request OTPS vs concurrency, plain vs distinct prompts
"""
import csv
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
PLOTS = os.path.join(HERE, "plots")


def pass_at_k(n, c, k):
    """Unbiased HumanEval estimator 1 - C(n-c, k) / C(n, k)."""
    if n - c < k:
        return 1.0
    prob = 1.0
    for i in range(n - c + 1, n + 1):
        prob *= 1.0 - k / i
    return 1.0 - prob


def p2_scores(temp):
    per_task = defaultdict(list)
    with open(os.path.join(RESULTS, "p2", f"t{temp}.jsonl_results.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            per_task[r["task_id"]].append(r["passed"])
    scores = {}
    for k in (1, 5):
        vals = [pass_at_k(len(v), sum(v), k) for v in per_task.values() if len(v) >= k]
        if len(vals) == len(per_task):
            scores[k] = sum(vals) / len(vals)
    return scores, len(per_task)


def plot_p2():
    temps = ["0.0", "0.2", "0.5", "0.8"]
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for k, marker in ((1, "o"), (5, "s")):
        xs, ys, es = [], [], []
        for t in temps:
            scores, n_problems = p2_scores(t)
            if k in scores:
                p = scores[k]
                xs.append(float(t)); ys.append(p); es.append((p * (1 - p) / n_problems) ** 0.5)
        ax.errorbar(xs, ys, yerr=es, marker=marker, capsize=4, label=f"pass@{k}")
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xlabel("temperature")
    ax.set_ylabel("score (first 50 HumanEval problems)")
    ax.set_xticks([float(t) for t in temps])
    ax.set_ylim(0.3, 0.9)
    ax.set_title("pass@k vs temperature (n=5 at T>0, error bars = ±1 SE)", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "p2_temperature.png"), dpi=200)


def plot_p4():
    rows = {"plain": {}, "distinct": {}}
    with open(os.path.join(RESULTS, "p4", "summary.tsv")) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            kind = "distinct" if r["distinct"] == "1" else "plain"
            rows[kind][int(r["concurrency"])] = (float(r["median_batch_otps"]),
                                                 float(r["median_req_otps"]))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for kind, marker in (("plain", "o"), ("distinct", "s")):
        cs = sorted(rows[kind])
        label = "identical prompts" if kind == "plain" else "distinct HumanEval prompts"
        ax1.plot(cs, [rows[kind][c][0] for c in cs], marker=marker, label=label)
        ax2.plot(cs, [rows[kind][c][1] for c in cs], marker=marker, label=label)
    cs = sorted(rows["plain"])
    base, best = rows["plain"][1][0], rows["plain"][cs[-1]][0]
    ax1.set_ylim(0, max(v[0] for d in rows.values() for v in d.values()) * 1.3)
    ax1.text(0.03, 0.04, f"linear scaling would reach {base * cs[-1]:.0f} tokens/s at C={cs[-1]}\n"
             f"(measured {best:.1f}, {best / base:.2f}x)", transform=ax1.transAxes,
             va="bottom", fontsize=8, color="0.3")
    ax1.set_title("batch OTPS (total tokens / round wall clock)", fontsize=10)
    ax1.set_ylabel("tokens/s")
    ax2.set_ylim(bottom=0)
    ax2.set_title("per-request OTPS (tokens / request time)", fontsize=10)
    for ax in (ax1, ax2):
        ax.set_xscale("log", base=2)
        ax.set_xticks(cs)
        ax.set_xticklabels([str(c) for c in cs])
        ax.set_xlabel("concurrent requests (C)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOTS, "p4_concurrency.png"), dpi=200)


if __name__ == "__main__":
    os.makedirs(PLOTS, exist_ok=True)
    plot_p2()
    plot_p4()
    print("wrote", ", ".join(sorted(os.listdir(PLOTS))))
