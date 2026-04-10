"""
Benchmark prompt loading utilities.

Supports loading prompts from:
- MT-Bench: Multi-turn benchmark for instruction-following
- HumanEval: Code generation benchmark
- GSM8K: Grade school math problems
- Custom prompt files (JSON/JSONL)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import torch
from transformers import PreTrainedTokenizer


def load_benchmark_prompts(
    benchmark: str,
    tokenizer: PreTrainedTokenizer,
    num_samples: Optional[int] = None,
    max_prompt_length: int = 512,
    seed: int = 42,
    data_dir: Optional[str] = None,
) -> list[dict]:
    """
    Load and tokenize benchmark prompts for evaluation.

    Args:
        benchmark: Benchmark name ("mt_bench", "humaneval", "gsm8k", or path to JSON file).
        tokenizer: Tokenizer for encoding prompts.
        num_samples: Maximum number of samples to load (None = all).
        max_prompt_length: Maximum prompt length in tokens (truncate if longer).
        seed: Random seed for sampling.
        data_dir: Optional directory containing benchmark data files.

    Returns:
        List of dicts with keys: "id", "prompt", "input_ids", "metadata".
    """
    if benchmark == "mt_bench":
        prompts = _load_mt_bench(data_dir)
    elif benchmark == "humaneval":
        prompts = _load_humaneval(data_dir)
    elif benchmark == "gsm8k":
        prompts = _load_gsm8k(data_dir)
    elif os.path.isfile(benchmark):
        prompts = _load_custom_file(benchmark)
    else:
        raise ValueError(
            f"Unknown benchmark: {benchmark}. "
            "Use 'mt_bench', 'humaneval', 'gsm8k', or a path to a JSON file."
        )

    # Subsample if requested
    if num_samples is not None and num_samples < len(prompts):
        import random
        rng = random.Random(seed)
        prompts = rng.sample(prompts, num_samples)

    # Tokenize all prompts
    for prompt in prompts:
        input_ids = tokenizer.encode(
            prompt["prompt"],
            return_tensors="pt",
            truncation=True,
            max_length=max_prompt_length,
        )
        # Squeeze batch dimension -> [seq_len]
        if isinstance(input_ids, torch.Tensor):
            prompt["input_ids"] = input_ids.squeeze(0)
        else:
            prompt["input_ids"] = torch.tensor(input_ids, dtype=torch.long).squeeze(0)

    return prompts


def _load_mt_bench(data_dir: Optional[str] = None) -> list[dict]:
    """
    Load MT-Bench prompts.

    Tries to load from HuggingFace datasets first, falls back to local file.
    """
    try:
        from datasets import load_dataset
        dataset = load_dataset("HuggingFaceH4/mt_bench_prompts", split="train")
        prompts = []
        for i, item in enumerate(dataset):
            # MT-Bench has multi-turn; use first turn
            if "prompt" in item:
                text = item["prompt"]
            elif "turns" in item:
                text = item["turns"][0] if isinstance(item["turns"], list) else item["turns"]
            else:
                continue
            prompts.append({
                "id": f"mt_bench_{i}",
                "prompt": text if isinstance(text, str) else str(text),
                "metadata": {"benchmark": "mt_bench", "original_idx": i},
            })
        return prompts
    except Exception:
        # Fallback: generate simple instruction prompts
        return _generate_fallback_prompts("mt_bench")


def _load_humaneval(data_dir: Optional[str] = None) -> list[dict]:
    """
    Load HumanEval prompts (function signatures for completion).
    """
    try:
        from datasets import load_dataset
        dataset = load_dataset("openai/openai_humaneval", split="test")
        prompts = []
        for i, item in enumerate(dataset):
            prompts.append({
                "id": f"humaneval_{item.get('task_id', i)}",
                "prompt": item["prompt"],
                "metadata": {
                    "benchmark": "humaneval",
                    "task_id": item.get("task_id", f"HumanEval/{i}"),
                    "entry_point": item.get("entry_point", ""),
                },
            })
        return prompts
    except Exception:
        return _generate_fallback_prompts("humaneval")


def _load_gsm8k(data_dir: Optional[str] = None) -> list[dict]:
    """
    Load GSM8K math word problems.
    """
    try:
        from datasets import load_dataset
        dataset = load_dataset("openai/gsm8k", "main", split="test")
        prompts = []
        for i, item in enumerate(dataset):
            prompts.append({
                "id": f"gsm8k_{i}",
                "prompt": item["question"],
                "metadata": {
                    "benchmark": "gsm8k",
                    "answer": item.get("answer", ""),
                },
            })
        return prompts
    except Exception:
        return _generate_fallback_prompts("gsm8k")


def _load_custom_file(filepath: str) -> list[dict]:
    """
    Load prompts from a custom JSON or JSONL file.

    Expected format:
    - JSON: list of dicts with at least a "prompt" field
    - JSONL: one dict per line with at least a "prompt" field
    """
    prompts = []

    if filepath.endswith(".jsonl"):
        with open(filepath, "r") as f:
            for i, line in enumerate(f):
                item = json.loads(line.strip())
                prompts.append({
                    "id": item.get("id", f"custom_{i}"),
                    "prompt": item["prompt"],
                    "metadata": {k: v for k, v in item.items() if k not in ("id", "prompt")},
                })
    else:
        with open(filepath, "r") as f:
            data = json.load(f)
        if isinstance(data, list):
            for i, item in enumerate(data):
                if isinstance(item, str):
                    prompts.append({
                        "id": f"custom_{i}",
                        "prompt": item,
                        "metadata": {},
                    })
                elif isinstance(item, dict):
                    prompts.append({
                        "id": item.get("id", f"custom_{i}"),
                        "prompt": item["prompt"],
                        "metadata": {k: v for k, v in item.items() if k not in ("id", "prompt")},
                    })

    return prompts


def _generate_fallback_prompts(benchmark: str, n: int = 50) -> list[dict]:
    """
    Generate simple fallback prompts when the benchmark dataset is not available.

    These are NOT real benchmark prompts; they are placeholders for testing
    the pipeline without network access.
    """
    if benchmark == "mt_bench":
        templates = [
            "Explain the concept of {topic} in simple terms.",
            "Write a short story about {topic}.",
            "What are the pros and cons of {topic}?",
            "How would you solve the problem of {topic}?",
            "Compare and contrast {topic} with a related concept.",
        ]
        topics = [
            "machine learning", "climate change", "quantum computing",
            "renewable energy", "artificial intelligence", "space exploration",
            "cryptocurrency", "genetic engineering", "autonomous vehicles",
            "cybersecurity",
        ]
    elif benchmark == "humaneval":
        templates = [
            "def {func}(n: int) -> int:\n    \"\"\"Return the {desc}.\"\"\"\n",
            "def {func}(s: str) -> str:\n    \"\"\"Return the {desc}.\"\"\"\n",
            "def {func}(lst: list) -> list:\n    \"\"\"Return the {desc}.\"\"\"\n",
        ]
        topics = [
            ("factorial", "factorial of n"),
            ("fibonacci", "nth fibonacci number"),
            ("reverse_string", "reversed string"),
            ("is_palindrome", "True if s is a palindrome"),
            ("sort_descending", "list sorted in descending order"),
        ]
    elif benchmark == "gsm8k":
        templates = [
            "Alice has {n1} apples. She gives {n2} to Bob. How many does she have left?",
            "A store sells {n1} items at ${n2} each. What is the total revenue?",
            "If a train travels {n1} miles in {n2} hours, what is its speed in mph?",
        ]
        topics = [(10, 3), (25, 4), (100, 2), (50, 5), (200, 8)]
    else:
        templates = ["Tell me about {topic}."]
        topics = [f"topic_{i}" for i in range(n)]

    prompts = []
    idx = 0
    for i in range(n):
        template = templates[i % len(templates)]
        if benchmark == "humaneval":
            func, desc = topics[i % len(topics)]
            text = template.format(func=func, desc=desc)
        elif benchmark == "gsm8k":
            n1, n2 = topics[i % len(topics)]
            text = template.format(n1=n1, n2=n2)
        else:
            topic = topics[i % len(topics)] if isinstance(topics[0], str) else str(topics[i % len(topics)])
            text = template.format(topic=topic)

        prompts.append({
            "id": f"{benchmark}_fallback_{idx}",
            "prompt": text,
            "metadata": {"benchmark": benchmark, "is_fallback": True},
        })
        idx += 1

    return prompts
