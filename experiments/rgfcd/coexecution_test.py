#!/usr/bin/env python3
"""Test co-execution of DLM + AR on same GPU, measure real overhead.

Loads both a DLM drafter and an AR target model on the same GPU, runs
DLM denoising concurrently with AR decode using separate CUDA streams,
and measures actual wall-clock overhead.

Compares: sequential time vs concurrent time to compute the actual
"free" fraction of DLM compute.

Usage:
    python coexecution_test.py \
        --ar_model Qwen/Qwen2.5-7B \
        --dlm_model Dream-org/Dream-v0-Base-7B \
        --batch_size 1 \
        --ctx_len 1024 \
        --draft_len 32 \
        --denoise_steps 10 \
        --num_ar_tokens 64 \
        --output results/coexecution_results.json
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# Model configs for FLOP estimation
AR_MODEL_PARAMS: dict[str, int] = {
    "Qwen/Qwen2.5-7B": 7_000_000_000,
    "Qwen/Qwen2.5-14B": 14_000_000_000,
    "Qwen/Qwen2.5-32B": 32_000_000_000,
}

DLM_MODEL_PARAMS: dict[str, int] = {
    "Dream-org/Dream-v0-Base-7B": 7_000_000_000,
    "open-dcoder-0.5B": 500_000_000,
}


@torch.no_grad()
def measure_ar_only(
    ar_model: torch.nn.Module,
    input_ids: torch.Tensor,
    num_tokens: int,
    warmup_tokens: int = 10,
) -> float:
    """Measure AR decode latency alone using CUDA events.

    Returns total time in ms for num_tokens decode steps.
    """
    # Prefill
    outputs = ar_model(input_ids, use_cache=True)
    past_kv = outputs.past_key_values
    token_ids = outputs.logits[:, -1:, :].argmax(dim=-1)

    # Warmup
    for _ in range(warmup_tokens):
        outputs = ar_model(token_ids, past_key_values=past_kv, use_cache=True)
        past_kv = outputs.past_key_values
        token_ids = outputs.logits[:, -1:, :].argmax(dim=-1)

    # Measure
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    torch.cuda.synchronize()
    start_event.record()
    for _ in range(num_tokens):
        outputs = ar_model(token_ids, past_key_values=past_kv, use_cache=True)
        past_kv = outputs.past_key_values
        token_ids = outputs.logits[:, -1:, :].argmax(dim=-1)
    end_event.record()
    torch.cuda.synchronize()

    return start_event.elapsed_time(end_event)


@torch.no_grad()
def measure_dlm_only(
    dlm_model: torch.nn.Module,
    dlm_input_ids: torch.Tensor,
    dlm_attention_mask: torch.Tensor,
    num_steps: int,
    warmup_steps: int = 3,
) -> float:
    """Measure DLM denoising latency alone using CUDA events.

    Returns total time in ms for num_steps forward passes.
    """
    # Warmup
    for _ in range(warmup_steps):
        _ = dlm_model(dlm_input_ids, attention_mask=dlm_attention_mask)
    torch.cuda.synchronize()

    # Measure
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()
    for _ in range(num_steps):
        _ = dlm_model(dlm_input_ids, attention_mask=dlm_attention_mask)
    end_event.record()
    torch.cuda.synchronize()

    return start_event.elapsed_time(end_event)


@torch.no_grad()
def measure_coexecution(
    ar_model: torch.nn.Module,
    dlm_model: torch.nn.Module,
    ar_input_ids: torch.Tensor,
    dlm_input_ids: torch.Tensor,
    dlm_attention_mask: torch.Tensor,
    num_ar_tokens: int,
    num_dlm_steps: int,
    warmup_tokens: int = 10,
    warmup_dlm_steps: int = 3,
) -> float:
    """Measure co-execution time with AR on stream 0 and DLM on stream 1.

    Both workloads run concurrently using separate CUDA streams.
    Returns total wall-clock time in ms.
    """
    device = ar_input_ids.device
    stream_ar = torch.cuda.Stream(device=device)
    stream_dlm = torch.cuda.Stream(device=device)

    # Warmup both models (on default stream)
    outputs = ar_model(ar_input_ids, use_cache=True)
    past_kv = outputs.past_key_values
    token_ids = outputs.logits[:, -1:, :].argmax(dim=-1)

    for _ in range(warmup_tokens):
        outputs = ar_model(token_ids, past_key_values=past_kv, use_cache=True)
        past_kv = outputs.past_key_values
        token_ids = outputs.logits[:, -1:, :].argmax(dim=-1)

    for _ in range(warmup_dlm_steps):
        _ = dlm_model(dlm_input_ids, attention_mask=dlm_attention_mask)

    torch.cuda.synchronize()

    # Co-execution measurement
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    start_event.record()

    # Launch AR decode on stream_ar
    with torch.cuda.stream(stream_ar):
        for _ in range(num_ar_tokens):
            outputs = ar_model(token_ids, past_key_values=past_kv, use_cache=True)
            past_kv = outputs.past_key_values
            token_ids = outputs.logits[:, -1:, :].argmax(dim=-1)

    # Launch DLM denoising on stream_dlm (concurrently)
    with torch.cuda.stream(stream_dlm):
        for _ in range(num_dlm_steps):
            _ = dlm_model(dlm_input_ids, attention_mask=dlm_attention_mask)

    end_event.record()
    torch.cuda.synchronize()

    return start_event.elapsed_time(end_event)


def run_coexecution_test(
    ar_model: torch.nn.Module,
    dlm_model: torch.nn.Module,
    ar_model_name: str,
    dlm_model_name: str,
    batch_size: int,
    ctx_len: int,
    draft_len: int,
    num_ar_tokens: int,
    num_dlm_steps: int,
    device: torch.device,
    num_repeats: int = 5,
) -> dict:
    """Run a complete co-execution test for one configuration.

    Measures AR-only, DLM-only, and concurrent execution times.
    """
    logger.info(
        "Testing: AR=%s DLM=%s bs=%d ctx=%d K=%d T=%d ar_tokens=%d",
        ar_model_name, dlm_model_name, batch_size, ctx_len,
        draft_len, num_dlm_steps, num_ar_tokens,
    )

    # Prepare inputs
    ar_input_ids = torch.randint(0, 152064, (batch_size, ctx_len), device=device)
    dlm_seq_len = ctx_len + draft_len
    dlm_input_ids = torch.randint(0, 152064, (batch_size, dlm_seq_len), device=device)
    # Mask draft positions
    dlm_input_ids[:, ctx_len:] = 151666  # mask token
    dlm_attention_mask = torch.ones(batch_size, dlm_seq_len, dtype=torch.long, device=device)

    # Repeated measurements
    ar_times: list[float] = []
    dlm_times: list[float] = []
    coexec_times: list[float] = []

    for rep in range(num_repeats):
        # Clear cache between measurements
        torch.cuda.empty_cache()

        t_ar = measure_ar_only(ar_model, ar_input_ids, num_ar_tokens)
        ar_times.append(t_ar)

        torch.cuda.empty_cache()

        t_dlm = measure_dlm_only(
            dlm_model, dlm_input_ids, dlm_attention_mask, num_dlm_steps
        )
        dlm_times.append(t_dlm)

        torch.cuda.empty_cache()

        t_coexec = measure_coexecution(
            ar_model, dlm_model,
            ar_input_ids, dlm_input_ids, dlm_attention_mask,
            num_ar_tokens, num_dlm_steps,
        )
        coexec_times.append(t_coexec)

    # Use medians for robustness
    ar_times.sort()
    dlm_times.sort()
    coexec_times.sort()
    mid = num_repeats // 2

    t_ar_median = ar_times[mid]
    t_dlm_median = dlm_times[mid]
    t_coexec_median = coexec_times[mid]
    t_sequential = t_ar_median + t_dlm_median

    # Compute metrics
    overhead_pct = (t_coexec_median - t_ar_median) / t_ar_median * 100.0
    free_fraction = 1.0 - (t_coexec_median - t_ar_median) / t_dlm_median
    concurrency_benefit = t_sequential / t_coexec_median

    result = {
        "ar_model": ar_model_name,
        "dlm_model": dlm_model_name,
        "batch_size": batch_size,
        "ctx_len": ctx_len,
        "draft_len_K": draft_len,
        "denoise_steps_T": num_dlm_steps,
        "num_ar_tokens": num_ar_tokens,
        "t_ar_only_ms": t_ar_median,
        "t_dlm_only_ms": t_dlm_median,
        "t_sequential_ms": t_sequential,
        "t_coexec_ms": t_coexec_median,
        "overhead_pct": overhead_pct,
        "free_fraction": free_fraction,
        "concurrency_benefit": concurrency_benefit,
        "ar_per_token_ms": t_ar_median / num_ar_tokens,
        "dlm_per_step_ms": t_dlm_median / num_dlm_steps,
        "all_ar_times_ms": ar_times,
        "all_dlm_times_ms": dlm_times,
        "all_coexec_times_ms": coexec_times,
    }

    logger.info(
        "  -> AR=%.1fms  DLM=%.1fms  CoExec=%.1fms  Overhead=%.1f%%  Free=%.1f%%",
        t_ar_median, t_dlm_median, t_coexec_median,
        overhead_pct, free_fraction * 100,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test co-execution of DLM + AR on same GPU."
    )
    parser.add_argument(
        "--ar_model",
        type=str,
        default="Qwen/Qwen2.5-7B",
        help="AR target model HuggingFace ID.",
    )
    parser.add_argument(
        "--dlm_model",
        type=str,
        default="Dream-org/Dream-v0-Base-7B",
        help="DLM drafter model identifier.",
    )
    parser.add_argument(
        "--batch_sizes",
        type=int,
        nargs="+",
        default=[1],
        help="Batch sizes to test.",
    )
    parser.add_argument(
        "--ctx_lengths",
        type=int,
        nargs="+",
        default=[1024],
        help="Context lengths to test.",
    )
    parser.add_argument(
        "--draft_lengths",
        type=int,
        nargs="+",
        default=[16, 32],
        help="Draft block lengths (K) to test.",
    )
    parser.add_argument(
        "--denoise_steps",
        type=int,
        nargs="+",
        default=[10, 20],
        help="DLM denoising steps (T) to test.",
    )
    parser.add_argument(
        "--num_ar_tokens",
        type=int,
        default=64,
        help="Number of AR decode tokens per trial.",
    )
    parser.add_argument(
        "--num_repeats",
        type=int,
        default=5,
        help="Number of measurement repeats.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/coexecution_results.json",
        help="Output JSON path.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16"],
        help="Model dtype.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = getattr(torch, args.dtype)

    # Load AR model
    logger.info("Loading AR model: %s", args.ar_model)
    from transformers import AutoModelForCausalLM

    ar_model = AutoModelForCausalLM.from_pretrained(
        args.ar_model,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    ar_model.eval()

    # Load DLM model
    logger.info("Loading DLM model: %s", args.dlm_model)
    try:
        dlm_model = AutoModelForCausalLM.from_pretrained(
            args.dlm_model,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
        )
    except Exception:
        from transformers import AutoModelForMaskedLM
        dlm_model = AutoModelForMaskedLM.from_pretrained(
            args.dlm_model,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True,
        )
    dlm_model.eval()

    # Run test grid
    results: list[dict] = []
    for bs in args.batch_sizes:
        for ctx_len in args.ctx_lengths:
            for K in args.draft_lengths:
                for T in args.denoise_steps:
                    try:
                        result = run_coexecution_test(
                            ar_model=ar_model,
                            dlm_model=dlm_model,
                            ar_model_name=args.ar_model,
                            dlm_model_name=args.dlm_model,
                            batch_size=bs,
                            ctx_len=ctx_len,
                            draft_len=K,
                            num_ar_tokens=args.num_ar_tokens,
                            num_dlm_steps=T,
                            device=device,
                            num_repeats=args.num_repeats,
                        )
                        results.append(result)
                    except torch.cuda.OutOfMemoryError:
                        logger.warning(
                            "OOM for bs=%d ctx=%d K=%d T=%d — skipping.",
                            bs, ctx_len, K, T,
                        )
                        torch.cuda.empty_cache()
                    except Exception as exc:
                        logger.error(
                            "Error for bs=%d ctx=%d K=%d T=%d: %s",
                            bs, ctx_len, K, T, exc,
                        )

    # Save results
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info("Results saved to %s (%d configs)", out_path, len(results))


if __name__ == "__main__":
    main()
