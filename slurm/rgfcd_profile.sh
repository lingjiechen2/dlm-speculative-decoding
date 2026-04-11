#!/bin/bash
#SBATCH --job-name=rgfcd_profile
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=80G
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=logs/rgfcd_profile_%j.out
#SBATCH --error=logs/rgfcd_profile_%j.err

set -e

cd "$(dirname "$0")/.."

mkdir -p logs results/rgfcd

echo "=== RGFCD Profiling ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
date

echo "--- AR decode profiling ---"
python experiments/rgfcd/profile_ar_decode.py \
    --model Qwen/Qwen2.5-14B \
    --batch_sizes 1 2 4 8 \
    --ctx_lengths 256 1024 4096 \
    --output results/rgfcd/ar_profile.json \
    --dtype bfloat16

echo "--- DLM denoise profiling ---"
python experiments/rgfcd/profile_dlm_denoise.py \
    --model Dream-org/Dream-v0-Instruct-7B \
    --draft_lengths 8 16 32 \
    --denoise_steps 1 5 10 20 \
    --output results/rgfcd/dlm_profile.json \
    --dtype bfloat16

echo "--- Co-execution test ---"
python experiments/rgfcd/coexecution_test.py \
    --ar_model Qwen/Qwen2.5-14B \
    --dlm_model Dream-org/Dream-v0-Instruct-7B \
    --output results/rgfcd/coexecution.json \
    --dtype bfloat16

echo "=== Done ==="
date
