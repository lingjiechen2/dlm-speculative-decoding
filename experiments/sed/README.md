# SED: Step-Elastic Denoising

Adaptive denoising steps for DLM-based speculative decoding. SED adjusts the
number of denoising steps T per round based on the available free compute budget,
which grows as context length increases (AR decode becomes more memory-bound).

## Key Insight

During AR target decode, the GPU is heavily memory-bandwidth-bound. The unused
compute capacity ("free FLOPs") can run additional DLM denoising steps at
near-zero wall-clock cost. This creates a positive feedback loop:

```
Longer context -> More free compute -> More denoising steps
    -> Better draft quality -> More tokens accepted -> Longer context
```

## Scripts

| Script | Purpose |
|--------|---------|
| `calibrate_performance_model.py` | Profile GPU to build T*(ctx_len, batch_size) lookup table |
| `quality_vs_steps.py` | Measure acceptance rate vs T at various context lengths |
| `run_sed.py` | Main experiment: SED vs fixed-T baselines |
| `trajectory_tracker.py` | Log and visualize per-round (ctx_len, T*, alpha, MAT) |

## Quick Start (Simulated)

```bash
# No GPU needed -- uses analytical models for development/CI

# 1. Build analytical lookup table
python experiments/sed/calibrate_performance_model.py \
    --analytical --gpu_type h100 \
    --output calibration/sed_lookup_analytical.json

# 2. Measure (simulated) quality vs steps
python experiments/sed/quality_vs_steps.py \
    --simulated --output results/sed/quality_vs_steps_sim.json

# 3. Run SED vs baselines
python experiments/sed/run_sed.py \
    --simulated \
    --prompt_lens 256 1024 4096 16384 \
    --max_new_tokens 512 \
    --output results/sed/run_sed_sim.json

# 4. Analyze trajectories
python experiments/sed/trajectory_tracker.py \
    --trajectory_file results/sed/trajectories/prompt_4096/SED.json \
    --baseline_files results/sed/trajectories/prompt_4096/Fixed-T10.json \
    --output_dir results/sed/trajectory_plots
```

## Full GPU Experiment

```bash
# 1. Calibrate performance model (~30 min)
python experiments/sed/calibrate_performance_model.py \
    --target_model Qwen/Qwen2.5-32B \
    --drafter_model Dream-org/Dream-v0-Base-7B \
    --gpu_type h100 \
    --output calibration/sed_lookup.json

# 2. Measure quality vs steps (~2 hours)
python experiments/sed/quality_vs_steps.py \
    --target_model Qwen/Qwen2.5-32B \
    --drafter_model Dream-org/Dream-v0-Base-7B \
    --num_prompts 200 \
    --output results/sed/quality_vs_steps.json

# 3. Run SED experiment (~1 hour)
python experiments/sed/run_sed.py \
    --target_model Qwen/Qwen2.5-32B \
    --drafter_model Dream-org/Dream-v0-Base-7B \
    --calibration calibration/sed_lookup.json \
    --gpu_type h100 \
    --target_params_b 32.0 --target_num_layers 64 --target_d_model 5120 \
    --prompt_lens 256 1024 4096 16384 32768 \
    --max_new_tokens 2048 \
    --output results/sed/run_sed.json
```

## Core Modules

- `src/adaptive/performance_model.py` - `FreeComputeEstimator`: pre-calibrated
  lookup table with piecewise-linear interpolation (<1us query).
- `src/adaptive/step_elastic.py` - `StepElasticController`: per-round T*
  selection with trajectory recording and feedback gain analysis.
