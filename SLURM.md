# Running Experiments on Slurm

This repo contains 5 experiments for DLM-based speculative decoding research.
All experiment scripts are under `experiments/` and Slurm job scripts are under `slurm/`.

## Prerequisites

On the Slurm cluster, ensure the following before submitting:

```bash
# 1. Clone the repo
git clone git@github.com:lingjiechen2/dlm-speculative-decoding.git
cd dlm-speculative-decoding

# 2. Clone the dllm dependency alongside it
git clone git@github.com:ZHZisZZ/dllm.git ../dllm

# 3. Install dependencies into your environment
pip install -e .
pip install -e ../dllm

# 4. Verify HuggingFace models are accessible
#    Required: Dream-org/Dream-v0-Instruct-7B, Qwen/Qwen2.5-7B (or 14B)
#    Set HF_HOME if using a shared model cache:
export HF_HOME=/path/to/shared/hf_cache
```

## Experiment Overview

| Experiment | Script | GPU Memory | Est. Time | Output |
|------------|--------|-----------|-----------|--------|
| **POCS** — (L,D) grid search | `experiments/pocs/grid_search.py` | ~40GB (Dream-7B + Qwen2.5-14B) | 3–6h | `results/pocs/grid_search.json` |
| **POCS** — baselines | `experiments/pocs/run_baselines.py` | ~40GB | 1–2h | `results/pocs/baselines.json` |
| **RGFCD** — AR profiling | `experiments/rgfcd/profile_ar_decode.py` | ~28GB (Qwen2.5-14B) | 30min | `results/rgfcd/ar_profile.json` |
| **RGFCD** — DLM profiling | `experiments/rgfcd/profile_dlm_denoise.py` | ~14GB (Dream-7B) | 30min | `results/rgfcd/dlm_profile.json` |
| **RGFCD** — co-execution | `experiments/rgfcd/coexecution_test.py` | ~40GB | 1h | `results/rgfcd/coexecution.json` |
| **SED** — quality vs steps | `experiments/sed/quality_vs_steps.py` | ~40GB | 2–4h | `results/sed/quality_vs_steps.json` |
| **SED** — full run | `experiments/sed/run_sed.py` | ~40GB | 2–4h | `results/sed/sed_results.json` |
| **STB** — branching ablation | `experiments/stb/branching_ablation.py` | ~40GB | 2–4h | `results/stb/branching_ablation.json` |
| **STB** — full run | `experiments/stb/run_stb.py` | ~40GB | 2–4h | `results/stb/stb_results.json` |
| **DBC** — N sweep | `experiments/dbc/n_trajectory_sweep.py` | ~40GB | 2–4h | `results/dbc/n_sweep.json` |
| **DBC** — full run | `experiments/dbc/run_dbc.py` | ~40GB | 2–4h | `results/dbc/dbc_results.json` |

## Recommended Model Config

Due to GPU memory constraints (80GB A100), use:
- **Drafter**: `Dream-org/Dream-v0-Instruct-7B` (~14GB BF16)
- **Verifier**: `Qwen/Qwen2.5-14B` (~28GB BF16)
- Total: ~42GB — fits on one A100-80GB with room for KV cache

For the verifier, `Qwen/Qwen2.5-7B` (~14GB) can be used for faster iteration.

## Submitting Jobs

All Slurm scripts are in `slurm/`. Submit in this recommended order:

```bash
# Step 1: POCS first — produces the (L,D) grid that informs all other experiments
sbatch slurm/pocs_grid_search.sh
sbatch slurm/pocs_baselines.sh

# Step 2: RGFCD profiling — independent, can run in parallel with POCS
sbatch slurm/rgfcd_profile.sh

# Step 3: SED — after POCS to know which (L,D) region to focus on
sbatch slurm/sed_run.sh

# Step 4: STB — tree branching experiment
sbatch slurm/stb_run.sh

# Step 5: DBC — draft by committee
sbatch slurm/dbc_run.sh
```

## Results Structure

All outputs are written to the `results/` directory:

```
results/
├── pocs/
│   ├── grid_search.json        # (L,D) throughput surface
│   ├── baselines.json          # vanilla AR + fixed-SD baselines
│   └── pareto_frontier.json    # Pareto analysis (auto-generated from grid_search.json)
├── rgfcd/
│   ├── ar_profile.json         # AR decode latency/compute profile
│   ├── dlm_profile.json        # DLM denoise latency/compute profile
│   └── coexecution.json        # Co-execution overlap measurements
├── sed/
│   ├── quality_vs_steps.json   # Acceptance rate vs denoising steps T
│   └── sed_results.json        # Full SED adaptive-T results
├── stb/
│   ├── branching_ablation.json # Branching point sweep
│   └── stb_results.json        # Full STB end-to-end results
└── dbc/
    ├── n_sweep.json            # N-trajectory sweep
    └── dbc_results.json        # Full DBC end-to-end results
```

## Uploading Results Back

After jobs complete, collect the results folder and upload:

```bash
# On Slurm cluster — tar the results
tar czf results.tar.gz results/

# Transfer back (adjust path as needed)
scp results.tar.gz user@your-server:/home/lingjie7/auto-research/dlm-speculative-decoding/

# On your server — extract
cd /home/lingjie7/auto-research/dlm-speculative-decoding
tar xzf results.tar.gz
```

Once results are uploaded, the next analysis step will be planned based on the collected data.
