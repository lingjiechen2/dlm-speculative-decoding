#!/bin/bash
#SBATCH --job-name=sed_run
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=80G
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=logs/sed_run_%j.out
#SBATCH --error=logs/sed_run_%j.err

set -e

cd "$(dirname "$0")/.."

mkdir -p logs results/sed

echo "=== SED (Stepwise Entropy Deferral) ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
date

echo "--- Quality vs steps sweep ---"
python experiments/sed/quality_vs_steps.py \
    --drafter_model Dream-org/Dream-v0-Instruct-7B \
    --verifier_model Qwen/Qwen2.5-14B \
    --num_prompts 50 \
    --max_new_tokens 256 \
    --output results/sed/quality_vs_steps.json \
    --dtype bfloat16

echo "--- Full SED run ---"
python experiments/sed/run_sed.py \
    --target_model Qwen/Qwen2.5-14B \
    --drafter_model Dream-org/Dream-v0-Instruct-7B \
    --gpu_type a100 \
    --T_min 5 \
    --T_max 50 \
    --num_prompts 50 \
    --max_new_tokens 256 \
    --output results/sed/sed_results.json \
    --dtype bfloat16

echo "=== Done ==="
date
