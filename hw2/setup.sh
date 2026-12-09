#!/bin/bash
# Run once from inside your copy of moe_homework: bash setup.sh
# Creates the .moe_venv virtual environment and downloads the training data.
set -e
cd "$(dirname "$0")"
SETUP_STEPS='
    set -e
    python3 -m venv .moe_venv
    source .moe_venv/bin/activate
    # compute nodes sometimes lose the connection to pypi for a while: retry patiently
    pip install --retries 10 --timeout 60 --upgrade pip
    pip install --retries 10 --timeout 60 -r requirements.txt
    # validation shard + 4 training shards of 100M tokens each (~1GB);
    # a 10000-step run reads ~328M tokens
    python data/cached_fineweb10B.py 4
'
if [ -n "$SLURM_JOB_ID" ]; then
    # already inside a slurm job (e.g. an interactive `srun --pty bash`): run here
    bash -c "$SETUP_STEPS"
else
    # on a login node: run the setup on a compute node
    srun --partition=short --nodes=1 --cpus-per-task=1 --time=02:00:00 bash -c "$SETUP_STEPS"
fi
echo "Setup done. Activate the environment with: source .moe_venv/bin/activate"
