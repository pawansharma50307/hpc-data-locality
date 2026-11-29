"""
layout.py - Experiment 1: Array-of-Structures (AoS) vs Structure-of-Arrays (SoA).

The scenario is a tiny particle simulation. Every particle has 8 float64
fields (x, y, z, vx, vy, vz, mass, charge) = 64 bytes, which is exactly one
cache line on modern x86 CPUs.

The kernel we time is a position update along one axis:

        x[i] = x[i] + vx[i] * dt

It only needs 2 of the 8 fields. That is the whole point:

* AoS  - fields of one particle sit next to each other in memory. Every
         cache line we load carries 8 fields but we use only 2, so 75% of
         the memory traffic is wasted.
* SoA  - each field is its own contiguous array. Every cache line we load
         from ``x`` or ``vx`` is 100% useful, and the loop is easy for the
         compiler to vectorize (SIMD).

This mirrors the "inefficient data structure" and "data locality" root
causes in Azad et al. (2023), e.g. CGAL replacing std::list with vector and
TileDB moving away from forward_list.

Four versions are provided:
    1. aos_python    - list of Python objects (how most people first write it)
    2. aos_numba     - NumPy structured array (true AoS, compiled with Numba)
    3. soa_numba     - separate NumPy arrays (SoA, compiled with Numba)
    4. soa_numpy     - SoA using NumPy vectorized expressions

Author: Pawan Sharma
"""

import numpy as np
from numba import njit

DT = 0.01

# One particle = 8 float64 values = 64 bytes = one cache line.
PARTICLE_DTYPE = np.dtype([
    ("x", np.float64), ("y", np.float64), ("z", np.float64),
    ("vx", np.float64), ("vy", np.float64), ("vz", np.float64),
    ("mass", np.float64), ("charge", np.float64),
])


class Particle:
    """Plain Python object. ``__slots__`` keeps it as small as Python allows."""
    __slots__ = ("x", "y", "z", "vx", "vy", "vz", "mass", "charge")

    def __init__(self, x, y, z, vx, vy, vz, mass, charge):
        self.x, self.y, self.z = x, y, z
        self.vx, self.vy, self.vz = vx, vy, vz
        self.mass, self.charge = mass, charge


# --------------------------------------------------------------------------
# Data builders - all four layouts hold exactly the same numbers.
# --------------------------------------------------------------------------
def make_data(n, seed=42):
    """Return the same particle data in AoS-object, AoS-array and SoA form."""
    rng = np.random.default_rng(seed)
    raw = rng.random((n, 8))

    aos = np.empty(n, dtype=PARTICLE_DTYPE)
    for k, name in enumerate(PARTICLE_DTYPE.names):
        aos[name] = raw[:, k]

    soa = {name: np.ascontiguousarray(raw[:, k])
           for k, name in enumerate(PARTICLE_DTYPE.names)}
    return aos, soa


def make_python_objects(n, seed=42):
    """List of Particle objects - each object lives somewhere on the heap."""
    rng = np.random.default_rng(seed)
    raw = rng.random((n, 8)).tolist()
    return [Particle(*row) for row in raw]


# --------------------------------------------------------------------------
# Kernels. Each returns a checksum so we can prove they agree.
# --------------------------------------------------------------------------
def aos_python(particles, dt=DT):
    """Baseline: loop over Python objects (pointer chasing + interpreter)."""
    total = 0.0
    for p in particles:
        p.x = p.x + p.vx * dt
        total += p.x
    return total


@njit(cache=True)
def aos_numba(aos, dt=DT):
    """AoS in contiguous memory, compiled. Loads 64 B per particle, uses 16 B."""
    total = 0.0
    for i in range(aos.shape[0]):
        aos[i].x = aos[i].x + aos[i].vx * dt
        total += aos[i].x
    return total


@njit(cache=True)
def soa_numba(x, vx, dt=DT):
    """SoA, compiled. Every byte brought into cache is used."""
    total = 0.0
    for i in range(x.shape[0]):
        x[i] = x[i] + vx[i] * dt
        total += x[i]
    return total


def soa_numpy(x, vx, dt=DT):
    """SoA with NumPy whole-array operations (C loops under the hood)."""
    x += vx * dt
    return float(x.sum())
