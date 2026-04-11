#!/bin/bash
#SBATCH --job-name=dbc_run
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=80G
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/dbc_run_%j.out
#SBATCH --error=logs/dbc_run_%j.err

set -e

cd "$(dirname "$0")/.."

mkdir -p logs results/dbc

echo "=== DBC (Draft by Committee) ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
date

echo "--- N-trajectory sweep ---"
python experiments/dbc/n_trajectory_sweep.py \
    --dlm_model Dream-org/Dream-v0-Instruct-7B \
    --ar_model Qwen/Qwen2.5-14B \
    --ranker entropy \
    --K 16 \
    --T 8 \
    --num_prompts 50 \
    --output results/dbc/n_sweep.json \
    --dtype bfloat16

echo "--- Full DBC run ---"
python experiments/dbc/run_dbc.py \
    --dlm_model Dream-org/Dream-v0-Instruct-7B \
    --ar_model Qwen/Qwen2.5-14B \
    --ranker entropy \
    --N 4 \
    --K 16 \
    --T 8 \
    --num_prompts 50 \
    --max_new_tokens 256 \
    --output results/dbc/dbc_results.json \
    --dtype bfloat16

echo "=== Done ==="
date
