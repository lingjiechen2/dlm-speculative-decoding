#!/bin/bash
#SBATCH --job-name=stb_run
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=80G
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/stb_run_%j.out
#SBATCH --error=logs/stb_run_%j.err

set -e

cd "$(dirname "$0")/.."

mkdir -p logs results/stb

echo "=== STB (Stochastic Trajectory Branching) ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
date

echo "--- Branching ablation ---"
python experiments/stb/branching_ablation.py \
    --drafter_path Dream-org/Dream-v0-Instruct-7B \
    --target_path Qwen/Qwen2.5-14B \
    --K 4 \
    --draft_length 16 \
    --total_steps 16 \
    --num_prompts 50 \
    --output results/stb/branching_ablation.json \
    --dtype bfloat16

echo "--- Full STB run ---"
python experiments/stb/run_stb.py \
    --drafter_path Dream-org/Dream-v0-Instruct-7B \
    --target_path Qwen/Qwen2.5-14B \
    --K 4 \
    --draft_length 16 \
    --total_steps 16 \
    --branching_point 0.5 \
    --num_prompts 50 \
    --output_dir results/stb \
    --dtype bfloat16

echo "=== Done ==="
date
