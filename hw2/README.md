# MoE Homework

Starter code for CS6180 Homework 2: training small Mixture-of-Experts (MoE) language models on a single V100 GPU.

The model is a 4-layer GPT (embedding dim 768, 6 heads) trained on FineWeb with the Muon optimizer. Each MLP layer can be replaced with an MoE layer: a learned router sends every token to its top-k of E experts, and each expert is an MLP. A dense model is the special case E=1, k=1.

## Files

| File | What it is |
|---|---|
| `train_gpt_moe.py` | Training script (model, data loader, optimizer, logging) |
| `run.sh` | SLURM batch script that runs `train_gpt_moe.py` on one GPU |
| `plot_runs.py` | Plots and compares finished runs from their logs |
| `setup.sh` | One-time setup: creates the virtual environment and downloads data |
| `data/cached_fineweb10B.py` | Downloads pre-tokenized FineWeb shards (100M tokens each) |

## Setup

From inside your own copy of this directory:

```bash
bash setup.sh                      # ~10-20 min: creates .moe_venv and downloads ~1GB of data
source .moe_venv/bin/activate
```

You need about 8GB of free disk space: the virtual environment takes ~6.6GB (mostly PyTorch's CUDA libraries) and the data ~1GB. You can run `setup.sh` from a login node (it starts a job on the `short` partition itself) or from an interactive compute node. If it fails with network errors (e.g. `Connection to pypi.org timed out` or `No matching distribution found for torch`), just run `bash setup.sh` again: it reuses what was already installed or downloaded.

## Training

Submit a run with `sbatch run.sh`, followed by any flags of `train_gpt_moe.py`:

```bash
# dense baseline
sbatch -J dense run.sh --num_experts 1 --top_k 1 --log_dir logs/dense

# MoE with 4 experts, top-1 routing, each expert the same size as the dense MLP
sbatch -J e4k1 run.sh --num_experts 4 --top_k 1 --expert_hidden 3072 --log_dir logs/e4k1

# same, with a null expert bias
sbatch -J e4k1_b1 run.sh --num_experts 4 --top_k 1 --null_expert_bias 1.0 --log_dir logs/e4k1_b1
```

Check on your jobs with `squeue -u $USER`, and follow a run's progress with `tail -f logs/slurm-<jobid>.out`. Each run also writes its own log to `<log_dir>/<run_id>.txt`, which contains the full code, the config, parameter counts and the loss at every step, and TensorBoard logs to `<log_dir>/<run_id>/`. Use a separate `--log_dir` for each configuration.

Main flags (run `python train_gpt_moe.py --help` for all of them):

| Flag | Default | Meaning |
|---|---|---|
| `--num_experts` | 4 | number of experts E (1 = dense) |
| `--top_k` | 1 | experts per token k |
| `--expert_hidden` | 3072 | hidden dim of each expert's MLP |
| `--null_expert_bias` | 0.0 | null expert bias b (see the blogpost) |
| `--aux_loss_coeff` | 0.01 | weight of the load-balancing loss |
| `--num_iterations` | 10000 | training steps (32 x 1024 = 32,768 tokens per step, ~328M tokens in total) |
| `--device_batch_size` | 32 | micro-batch size; the batch is always 32 sequences, reached by gradient accumulation |
| `--seed` | 0 | random seed for initialization |
| `--log_dir` | logs | where logs are written |

Practical notes:

- **Time:** a 10000-step run takes about 4-6 hours, depending on the config. `run.sh` requests 8 hours. Without `--time`, the `courses-gpu` default is 4 hours and your job would be killed before it finishes. You can run 2 jobs at the same time; more jobs wait in the queue.
- **Memory:** on a 32GB V100, the default `--device_batch_size 32` fits for k=1 and k=2, but **k=4 and k=8 (e.g. E=16, k=4 and E=32, k=8) need `--device_batch_size 16`**, because every token is copied to k experts:
  ```bash
  sbatch -J e16k4 run.sh --num_experts 16 --top_k 4 --expert_hidden <your answer> --device_batch_size 16 --log_dir logs/e16k4
  ```
  If any run fails with `CUDA out of memory` (it fails within the first minute), resubmit it with a smaller `--device_batch_size` (16, then 8). This changes the speed but not the training result.
- **Disk:** checkpoints are not saved by default (`--save_every -1`) because each one is ~1.6GB.

## Plotting

After your runs finish, pass the `--log_dir` of each run you want to compare. Reading the logs takes a few minutes and some memory, so do it on a compute node (e.g. `srun -p short --pty bash`), not on the login node:

```bash
python plot_runs.py logs/e4k1 logs/e4k1_b1 --out plots/compare_b
```

This saves PNGs to `plots/compare_b/`:

| File | What it shows |
|---|---|
| `val_loss.png`, `train_loss.png` | validation and training loss over the whole run |
| `val_loss_zoom.png`, `train_loss_zoom.png` | the same, zoomed into the second half of training, where the differences between runs are visible |
| `val_loss_diff.png` | validation loss of each run minus that of the **first** run you listed |
| `val_loss_vs_time.png` | validation loss vs wall-clock training time |
| `router_grad_norms.png` | gradient norms of the router weights from the cross-entropy and the load-balancing loss, per layer |
| `expert_utilization.png` | share of tokens routed to each expert, times E (1 = perfectly balanced) |
| `router_entropy.png` | entropy of the router's distribution over experts, divided by log(E) (1 = uniform) |

It also prints a summary table with parameter counts, final validation loss and time per step. Labels are generated from each run's config; override them with `--labels`. You can also browse all logged metrics interactively with `tensorboard --logdir logs`.

## Credits

This code is adapted from [modded-nanogpt-moe](https://github.com/cat-state/modded-nanogpt-moe), the code accompanying the Cerebras blog series on MoE ([Debugging Dead MoE Models: A Step-by-step Guide](https://www.cerebras.ai/blog/moe-guide-debug)). That code builds on Keller Jordan's [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) (MIT license, see `LICENSE`). Our changes: single-GPU training, configurable experts and expert size, and logging adapted to the cluster.
