"""
tiling.py - Experiment 4: loop tiling (cache blocking) for matrix transpose.

A transpose B[j, i] = A[i, j] can never be sequential on both sides at
once: if we read A along rows we must write B down columns, and vice versa.
For a large matrix every column write touches a new cache line, and by the
time we come back to that line it has already been evicted.

Tiling splits the matrix into small square blocks (e.g. 32 x 32 doubles =
8 KB per tile, so a source tile plus a destination tile fit comfortably in
the L1 data cache). Inside a block both the reads and the writes stay in
cache, so each cache line is fully used before it is evicted.

This is the "locality optimization" / "loop optimization" family that
Azad et al. (2023) found to be the single most common HPC fix.

Author: Pawan Sharma
"""

import numpy as np
from numba import njit


@njit(cache=True)
def transpose_naive(a, out):
    n = a.shape[0]
    for i in range(n):
        for j in range(n):
            out[j, i] = a[i, j]
    return out


@njit(cache=True)
def transpose_tiled(a, out, block):
    n = a.shape[0]
    for ii in range(0, n, block):
        i_end = min(ii + block, n)
        for jj in range(0, n, block):
            j_end = min(jj + block, n)
            # Work entirely inside one block that fits in L1 cache.
            for i in range(ii, i_end):
                for j in range(jj, j_end):
                    out[j, i] = a[i, j]
    return out
