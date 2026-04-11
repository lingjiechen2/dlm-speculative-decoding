#!/bin/bash
#SBATCH --job-name=pocs_grid_search
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=80G
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=logs/pocs_grid_search_%j.out
#SBATCH --error=logs/pocs_grid_search_%j.err

set -e

# Change to repo root
cd "$(dirname "$0")/.."

# Create log directory
mkdir -p logs results/pocs

echo "=== POCS Grid Search ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPU: $CUDA_VISIBLE_DEVICES"
date

python experiments/pocs/grid_search.py \
    --drafter_model Dream-org/Dream-v0-Instruct-7B \
    --verifier_model Qwen/Qwen2.5-14B \
    --draft_lengths 8 16 32 \
    --denoising_steps 1 5 10 20 \
    --num_prompts 50 \
    --max_new_tokens 256 \
    --benchmark mt_bench \
    --output results/pocs/grid_search.json \
    --dtype bfloat16

echo "=== Done ==="
date
