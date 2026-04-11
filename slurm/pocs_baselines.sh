#!/bin/bash
#SBATCH --job-name=pocs_baselines
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=80G
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs/pocs_baselines_%j.out
#SBATCH --error=logs/pocs_baselines_%j.err

set -e

cd "$(dirname "$0")/.."

mkdir -p logs results/pocs

echo "=== POCS Baselines ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
date

python experiments/pocs/run_baselines.py \
    --drafter_model Dream-org/Dream-v0-Instruct-7B \
    --verifier_model Qwen/Qwen2.5-14B \
    --num_prompts 50 \
    --max_new_tokens 256 \
    --benchmark mt_bench \
    --output results/pocs/baselines.json \
    --dtype bfloat16

echo "=== Done ==="
date
