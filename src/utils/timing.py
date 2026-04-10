"""
CUDA event-based timing utilities.

Uses torch.cuda.Event for accurate GPU timing instead of time.perf_counter(),
which only measures CPU wall-clock time and can be misleading for GPU workloads
due to asynchronous execution.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
from typing import Callable, Optional

import torch


class CUDATimer:
    """
    CUDA event-based timer for accurate GPU timing.

    Uses torch.cuda.Event with enable_timing=True for precise measurement
    of GPU kernel execution time, accounting for asynchronous dispatch.

    Usage:
        timer = CUDATimer()

        # Context manager style
        with timer.measure("draft"):
            model.draft(...)
        print(f"Draft took {timer.get('draft'):.2f} ms")

        # Manual start/stop style
        timer.start("verify")
        model.verify(...)
        elapsed = timer.stop("verify")

        # Get all timings
        summary = timer.summary()
    """

    def __init__(self, device: Optional[str] = None):
        """
        Args:
            device: CUDA device string. If None, uses current device.
        """
        self._device = device
        self._start_events: dict[str, torch.cuda.Event] = {}
        self._end_events: dict[str, torch.cuda.Event] = {}
        self._elapsed_ms: dict[str, list[float]] = {}

    def _make_event(self) -> torch.cuda.Event:
        """Create a CUDA event with timing enabled."""
        return torch.cuda.Event(enable_timing=True)

    def start(self, name: str) -> None:
        """
        Record the start of a timed region.

        Args:
            name: Name/label for this timing region.
        """
        event = self._make_event()
        event.record()
        self._start_events[name] = event

    def stop(self, name: str) -> float:
        """
        Record the end of a timed region and return elapsed time in ms.

        Synchronizes the CUDA stream to ensure accurate measurement.

        Args:
            name: Name/label matching a previous start() call.

        Returns:
            Elapsed time in milliseconds.
        """
        if name not in self._start_events:
            raise ValueError(f"Timer '{name}' was never started")

        end_event = self._make_event()
        end_event.record()
        torch.cuda.synchronize()

        elapsed = self._start_events[name].elapsed_time(end_event)

        if name not in self._elapsed_ms:
            self._elapsed_ms[name] = []
        self._elapsed_ms[name].append(elapsed)

        # Clean up start event
        del self._start_events[name]

        return elapsed

    @contextmanager
    def measure(self, name: str):
        """
        Context manager for timing a code block.

        Usage:
            with timer.measure("forward_pass"):
                logits = model(input_ids)

        Args:
            name: Name/label for this timing region.
        """
        self.start(name)
        try:
            yield
        finally:
            self.stop(name)

    def get(self, name: str) -> float:
        """
        Get the most recent elapsed time for a named region.

        Args:
            name: Name/label of the timing region.

        Returns:
            Most recent elapsed time in ms, or 0.0 if not recorded.
        """
        if name in self._elapsed_ms and self._elapsed_ms[name]:
            return self._elapsed_ms[name][-1]
        return 0.0

    def get_all(self, name: str) -> list[float]:
        """
        Get all recorded times for a named region.

        Args:
            name: Name/label of the timing region.

        Returns:
            List of elapsed times in ms.
        """
        return self._elapsed_ms.get(name, [])

    def get_mean(self, name: str) -> float:
        """
        Get mean elapsed time for a named region.

        Args:
            name: Name/label of the timing region.

        Returns:
            Mean elapsed time in ms.
        """
        times = self.get_all(name)
        if not times:
            return 0.0
        return sum(times) / len(times)

    def summary(self) -> dict[str, dict[str, float]]:
        """
        Get a summary of all timing regions.

        Returns:
            Dict mapping region names to stats (mean, min, max, count, total).
        """
        result = {}
        for name, times in self._elapsed_ms.items():
            if times:
                result[name] = {
                    "mean_ms": sum(times) / len(times),
                    "min_ms": min(times),
                    "max_ms": max(times),
                    "total_ms": sum(times),
                    "count": len(times),
                }
        return result

    def reset(self, name: Optional[str] = None) -> None:
        """
        Reset timing records.

        Args:
            name: If provided, reset only this region. Otherwise reset all.
        """
        if name is not None:
            self._elapsed_ms.pop(name, None)
            self._start_events.pop(name, None)
        else:
            self._elapsed_ms.clear()
            self._start_events.clear()
            self._end_events.clear()


def cuda_timed(name: Optional[str] = None) -> Callable:
    """
    Decorator to time a function using CUDA events.

    The timing result is stored as an attribute `_last_cuda_time_ms` on the function.

    Args:
        name: Optional name for the timing region. Defaults to function name.

    Usage:
        @cuda_timed("my_function")
        def forward(self, x):
            return self.model(x)

        forward(input_data)
        print(f"Took {forward._last_cuda_time_ms:.2f} ms")
    """
    def decorator(func: Callable) -> Callable:
        timer_name = name or func.__name__

        @wraps(func)
        def wrapper(*args, **kwargs):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)

            start.record()
            result = func(*args, **kwargs)
            end.record()
            torch.cuda.synchronize()

            elapsed = start.elapsed_time(end)
            wrapper._last_cuda_time_ms = elapsed
            return result

        wrapper._last_cuda_time_ms = 0.0
        return wrapper
    return decorator


def warmup_cuda(func: Callable, args: tuple = (), kwargs: dict = None, num_warmup: int = 3) -> None:
    """
    Run warmup iterations of a function to prime CUDA kernels.

    CUDA kernels have overhead on first execution (compilation, memory allocation).
    Running a few warmup iterations before measurement ensures stable timing.

    Args:
        func: Function to warm up.
        args: Positional arguments for the function.
        kwargs: Keyword arguments for the function.
        num_warmup: Number of warmup iterations.
    """
    if kwargs is None:
        kwargs = {}

    for _ in range(num_warmup):
        with torch.no_grad():
            func(*args, **kwargs)

    torch.cuda.synchronize()
