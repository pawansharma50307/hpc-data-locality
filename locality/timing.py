"""
timing.py - small, dependable timing helpers for the benchmarks.

Why not just call time.time() once?
    A single run is noisy: the OS scheduler, CPU frequency scaling and
    other processes all add jitter. HPC benchmarking practice is to warm
    up first (so caches, page tables and the JIT are ready) and then take
    the best (minimum) of several repetitions. The minimum is the run that
    was least disturbed by outside noise, so it is the fairest number to
    compare two versions of the same kernel.

Author: Pawan Sharma
"""

import time
import statistics


def bench(func, *args, repeats=5, warmup=1):
    """Run ``func(*args)`` several times and return timing statistics.

    Parameters
    ----------
    func : callable
        The kernel to measure.
    *args :
        Arguments passed straight through to ``func``.
    repeats : int
        Number of timed runs.
    warmup : int
        Untimed runs done first. For Numba kernels the first call also
        triggers JIT compilation, which must never be counted as run time.

    Returns
    -------
    dict with ``best``, ``median`` (seconds) and ``result`` (the value the
    kernel returned, kept so callers can check correctness).
    """
    result = None
    for _ in range(warmup):
        result = func(*args)

    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = func(*args)
        times.append(time.perf_counter() - start)

    return {
        "best": min(times),
        "median": statistics.median(times),
        "result": result,
    }


def speedup(baseline_seconds, optimized_seconds):
    """How many times faster the optimized version is (baseline / optimized)."""
    return baseline_seconds / optimized_seconds
