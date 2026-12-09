"""Plot and compare training runs of train_gpt_moe.py from their logs.

Usage:
    python plot_runs.py logs/dense logs/e4k1 [more runs ...] [--labels dense "E=4,k=1"] [--out plots]

Each run can be given as
  - the --log_dir you trained with (the most recent run in it is used), or
  - a run directory <log_dir>/<run_id>/ itself.
Plots are saved as PNGs in --out, and a summary table is printed.
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def resolve_run(path):
    """Return (tensorboard dir, .txt log) of a run."""
    path = path.rstrip("/")
    if os.path.exists(path + ".txt"):
        return path, path + ".txt"
    txts = sorted(glob.glob(os.path.join(path, "*.txt")), key=os.path.getmtime)
    if not txts:
        raise FileNotFoundError(f"no run logs found in {path}")
    return txts[-1][:-len(".txt")], txts[-1]


def parse_config(txt):
    """Read the 'moe config:' and 'hyperparameters:' lines the training script writes to its log."""
    cfg = {}
    with open(txt) as f:
        for line in f:
            if line.startswith("moe config: ") or line.startswith("hyperparameters: "):
                for kv in line.split(": ", 1)[1].strip().split(", "):
                    k, v = kv.split("=", 1)
                    cfg[k] = v
    return cfg


def load_scalars(logdir):
    acc = EventAccumulator(logdir, size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: pd.Series({e.step: e.value for e in acc.Scalars(tag)}) for tag in acc.Tags()["scalars"]}


def default_label(cfg):
    E, k = int(cfg["num_experts"]), int(cfg["top_k"])
    label = "dense" if E == 1 else f"E={E}, k={k}"
    if float(cfg.get("null_expert_bias", 0)) != 0:
        label += f", b={float(cfg['null_expert_bias']):g}"
    return label


def token_axis(ax):
    ax.set_xlabel("Tokens")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1e6:.3g}M"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--labels", nargs="+", default=None)
    parser.add_argument("--out", default="plots")
    parser.add_argument("--ema", type=float, default=0.02, help="smoothing for noisy per-step curves (smaller = smoother)")
    args = parser.parse_args()
    assert args.labels is None or len(args.labels) == len(args.runs), "need one label per run"
    os.makedirs(args.out, exist_ok=True)

    runs = []
    for i, path in enumerate(args.runs):
        logdir, txt = resolve_run(path)
        cfg = parse_config(txt)
        runs.append(dict(
            label=args.labels[i] if args.labels else default_label(cfg),
            cfg=cfg,
            scalars=load_scalars(logdir),
            tokens_per_step=int(cfg["batch_size"]) * int(cfg["sequence_length"]),
            num_experts=int(cfg["num_experts"]),
        ))
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for i, r in enumerate(runs):
        r["color"] = colors[i % len(colors)]
    moe_runs = [r for r in runs if r["num_experts"] > 1]

    def tokens(r, s):
        return s.index.to_numpy() * r["tokens_per_step"]

    def save(fig, name):
        fig.savefig(os.path.join(args.out, f"{name}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)

    # validation loss vs tokens
    fig, ax = plt.subplots()
    for r in runs:
        s = r["scalars"]["val/loss"].iloc[1:]  # skip the step-0 eval of the untrained model
        ax.plot(tokens(r, s), s, label=r["label"], color=r["color"])
    token_axis(ax)
    ax.set_ylabel("Validation Loss")
    ax.set_title("Validation Loss")
    ax.legend()
    save(fig, "val_loss")

    # the runs differ by a few hundredths, so also zoom into the second half of training
    max_tokens = max(tokens(r, r["scalars"]["val/loss"])[-1] for r in runs)
    fig, ax = plt.subplots()
    lo, hi = float("inf"), -float("inf")
    for r in runs:
        s = r["scalars"]["val/loss"]
        s = s[tokens(r, s) >= max_tokens / 2]
        if len(s) == 0:
            continue
        ax.plot(tokens(r, s), s, label=r["label"], color=r["color"], marker=".", markersize=3)
        lo, hi = min(lo, s.min()), max(hi, s.max())
    token_axis(ax)
    ax.set_ylim(lo - 0.01, hi + 0.01)
    ax.set_ylabel("Validation Loss")
    ax.set_title("Validation Loss (second half of training)")
    ax.legend()
    save(fig, "val_loss_zoom")

    # difference to the first run given on the command line
    ref = runs[0]
    ref_val = ref["scalars"]["val/loss"]
    fig, ax = plt.subplots()
    ax.axhline(0.0, color=ref["color"], linestyle="dashed", label=f"{ref['label']} (reference)")
    for r in runs[1:]:
        diff = (r["scalars"]["val/loss"] - ref_val).dropna().iloc[1:]
        ax.plot(tokens(r, diff), diff, label=r["label"], color=r["color"])
    token_axis(ax)
    ax.set_ylabel(f"Validation Loss - {ref['label']}")
    ax.set_title(f"Validation Loss Relative to {ref['label']} (lower is better)")
    ax.legend()
    save(fig, "val_loss_diff")

    # validation loss vs wall-clock training time (excludes evaluation time)
    fig, ax = plt.subplots()
    for r in runs:
        s = r["scalars"]["val/loss"].iloc[1:]
        t = r["scalars"]["train/time_ms"].reindex(s.index) / 3_600_000
        ax.plot(t, s, label=r["label"], color=r["color"])
    ax.set_xlabel("Training Time (hours)")
    ax.set_ylabel("Validation Loss")
    ax.set_title("Validation Loss vs Wall-Clock Time")
    ax.legend()
    save(fig, "val_loss_vs_time")

    # training loss (raw per-step loss is noisy, so overlay an EMA)
    fig, ax = plt.subplots()
    for r in runs:
        s = r["scalars"]["train/loss"]
        ax.plot(tokens(r, s), s, color=r["color"], alpha=0.15, linewidth=0.5)
        ema = s.ewm(alpha=args.ema).mean()
        ax.plot(tokens(r, ema), ema, label=f"{r['label']} (EMA)", color=r["color"])
    token_axis(ax)
    ax.set_ylabel("Training Loss")
    ax.set_title("Training Loss")
    ax.set_ylim(top=min(8.0, ax.get_ylim()[1]))
    ax.legend()
    save(fig, "train_loss")

    # smoothed training loss, second half of training only
    fig, ax = plt.subplots()
    lo, hi = float("inf"), -float("inf")
    for r in runs:
        ema = r["scalars"]["train/loss"].ewm(alpha=args.ema / 4).mean()
        ema = ema[tokens(r, ema) >= max_tokens / 2]
        if len(ema) == 0:
            continue
        ax.plot(tokens(r, ema), ema, label=f"{r['label']} (EMA)", color=r["color"])
        lo, hi = min(lo, ema.min()), max(hi, ema.max())
    token_axis(ax)
    ax.set_ylim(lo - 0.01, hi + 0.01)
    ax.set_ylabel("Training Loss")
    ax.set_title("Training Loss (second half of training, smoothed)")
    ax.legend()
    save(fig, "train_loss_zoom")

    if moe_runs:
        # router gradient norms from the cross-entropy and the load-balancing loss, per layer
        n_layers = len([t for t in moe_runs[0]["scalars"] if t.startswith("router/grad_norm_ce/")])
        fig, axes = plt.subplots(2, n_layers, figsize=(3.5 * n_layers, 6), sharex=True, squeeze=False)
        for row, kind in enumerate(["CE", "AUX"]):
            for li in range(n_layers):
                ax = axes[row][li]
                for r in moe_runs:
                    s = r["scalars"][f"router/grad_norm_{kind.lower()}/layer_{li}"]
                    ax.plot(tokens(r, s), s, label=r["label"], color=r["color"])
                token_axis(ax)
                ax.set_title(f"Layer {li}")
            axes[row][0].set_ylabel(f"Router Grad Norm ({'cross-entropy' if kind == 'CE' else 'load-balancing'})")
        axes[0][0].legend()
        fig.tight_layout()
        save(fig, "router_grad_norms")

        # expert utilization, normalized so that 1.0 = perfectly balanced (share of 1/E)
        fig, axes = plt.subplots(1, len(moe_runs), figsize=(5 * len(moe_runs), 4), sharey=True, squeeze=False)
        for ax, r in zip(axes[0], moe_runs):
            E = r["num_experts"]
            ax.axhline(1.0, color="gray", linestyle="dashed", alpha=0.6)
            for e in range(E):
                s = r["scalars"][f"train/expert_balance/{e}"].ewm(alpha=args.ema).mean() * E
                ax.plot(tokens(r, s), s, linewidth=1.0 if E <= 8 else 0.6)
            token_axis(ax)
            ax.set_title(r["label"])
        axes[0][0].set_ylabel("Expert Utilization x E (1 = balanced, EMA)")
        fig.suptitle("Share of token assignments per expert, averaged over layers")
        fig.tight_layout()
        save(fig, "expert_utilization")

        # router entropy, normalized by log(E) so that 1.0 = uniform routing
        fig, ax = plt.subplots()
        for r in moe_runs:
            s = r["scalars"]["val/router_entropy"]
            ax.plot(tokens(r, s), s, label=r["label"], color=r["color"])
        token_axis(ax)
        ax.set_ylabel("Router Entropy / log(E)")
        ax.set_title("Router Entropy (validation, mean over layers)")
        ax.legend()
        save(fig, "router_entropy")

    # summary table
    rows = []
    for r in runs:
        val = r["scalars"]["val/loss"]
        rows.append(dict(
            run=r["label"],
            E=r["num_experts"], k=int(r["cfg"]["top_k"]), expert_hidden=int(r["cfg"]["expert_hidden"]),
            b=float(r["cfg"]["null_expert_bias"]),
            total_params_M=int(r["cfg"]["total_params_non_embed"]) / 1e6,
            active_params_M=int(r["cfg"]["active_params_non_embed"]) / 1e6,
            steps=int(val.index[-1]),
            final_val_loss=val.iloc[-1],
            step_avg_ms=r["scalars"]["train/step_avg_ms"].iloc[-1],
        ))
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}" if abs(x) < 100 else f"{x:.1f}"))
    print(f"\nplots saved to {args.out}/")


if __name__ == "__main__":
    main()
