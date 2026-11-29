"""
traversal.py - Experiment 2: loop order and spatial locality.

NumPy arrays are row-major (C order) by default: a[i, 0], a[i, 1], ...
sit next to each other in memory. Walking the array row by row reads
memory sequentially, so every 64-byte cache line delivers 8 useful float64
values and the hardware prefetcher can run ahead of the loop.

Walking column by column jumps ``n * 8`` bytes between consecutive reads.
Each read lands on a different cache line (and, for big arrays, often on a
different 4 KB page), so most of every line is thrown away before it is
used again.

This is the cp2k "non-linear access hurt spatial locality" fix in
Azad et al. (2023), reduced to its simplest form. The only difference
between the two kernels below is the order of the two ``for`` loops.

Author: Pawan Sharma
"""

import numpy as np
from numba import njit


def make_matrix(n, seed=7):
    """n x n float64 matrix in row-major (C) order."""
    return np.random.default_rng(seed).random((n, n))


@njit(cache=True)
def sum_row_major(a):
    """Cache-friendly: inner loop walks along a row (stride = 8 bytes)."""
    total = 0.0
    rows, cols = a.shape
    for i in range(rows):
        for j in range(cols):
            total += a[i, j]
    return total


@njit(cache=True)
def sum_col_major(a):
    """Cache-hostile: inner loop walks down a column (stride = n*8 bytes)."""
    total = 0.0
    rows, cols = a.shape
    for j in range(cols):
        for i in range(rows):
            total += a[i, j]
    return total
