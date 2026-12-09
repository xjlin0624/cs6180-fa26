#!/bin/bash
#SBATCH --partition=courses-gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm-%j.out
# Submit from inside moe_homework, passing training flags through, e.g.
#   sbatch -J e4k1 run.sh --num_experts 4 --top_k 1 --expert_hidden 3072 --log_dir logs/e4k1
# The default time limit of courses-gpu is 4 hours, hence --time above; runs take ~4-6 hours.
source .moe_venv/bin/activate
python -u train_gpt_moe.py "$@" # -u: unbuffered, so progress shows up in the slurm log right away
