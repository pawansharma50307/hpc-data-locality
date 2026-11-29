# Data-Locality Optimization for HPC Data Structures (Python prototype)

**Author:** Pawan Sharma
**Course project:** Optimization in High-Performance Computing – Final Project Part 1

This prototype demonstrates **data-locality optimization**, the most common
fix for HPC performance bugs reported by Azad et al. (2023), *An Empirical
Study of High Performance Computing (HPC) Performance Bugs* (MSR 2023).
In that study, 42 of 186 fixes were locality optimizations and 36 bugs were
caused by poor data locality.

Each experiment pairs a baseline kernel with an optimized kernel that computes
the exact same result, so the only thing that changes is how the data sits in
memory and the order in which it is accessed.

| # | Experiment | Baseline | Optimized | File |
|---|---|---|---|---|
| 1 | Particle update | Array of Structures (AoS) | Structure of Arrays (SoA) | `locality/layout.py` |
| 2 | 2-D array sum | Column-major loop | Row-major loop | `locality/traversal.py` |
| 3 | Sequence traversal | Linked list (scattered nodes) | Contiguous array | `locality/linked.py` |
| 4 | Matrix transpose | Naive loops | Tiled / blocked loops | `locality/tiling.py` |

## Project layout

```
hpc-data-locality/
├── locality/
│   ├── timing.py        # warm-up + best-of-N timing helper
│   ├── layout.py        # Exp 1: AoS vs SoA
│   ├── traversal.py     # Exp 2: loop order
│   ├── linked.py        # Exp 3: linked list vs array
│   └── tiling.py        # Exp 4: cache blocking
├── tests/
│   └── test_correctness.py
├── run_all.py           # runs every experiment, writes results/results.json
├── plot_results.py      # draws the result charts into figures/
├── make_diagrams.py     # draws the concept diagrams into figures/
├── results/             # raw timings + captured console output
└── figures/             # PNG charts used in the report
```

## How to run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest -q                # 1. prove every version gives the same answer
python run_all.py --quick          # 2. fast smoke test (~5 s)
python run_all.py                  # 3. full benchmark (~1-2 min)
python plot_results.py             # 4. regenerate charts
python make_diagrams.py            # 5. regenerate concept diagrams
```

## Results on the test machine

Intel Xeon @ 2.10 GHz (2 vCPU, 48 KB L1d and 2 MB L2 per core), Python 3.13,
NumPy 2.5, Numba 0.68. Single-threaded. Times are best of 3–5 runs after warm-up.

| Experiment | Baseline | Optimized | Speedup |
|---|---|---|---|
| AoS → SoA (10 M particles, both compiled) | 46.1 ms | 13.7 ms | **3.4×** |
| Python objects → SoA + Numba | 686.6 ms | 13.7 ms | **50×** |
| Column → row traversal (8192², 512 MB) | 973 ms | 48.8 ms | **19.9×** |
| Scattered linked list → array (10 M) | 1,532 ms | 7.8 ms | **195×** |
| Naive → 32×32 tiled transpose (4096²) | 333 ms | 102 ms | **3.3×** |

Your numbers will differ by CPU, but the direction and rough size of each gap
should hold on any modern x86 or ARM machine.

## Reference

Azad, M. A. K., Iqbal, N., Hassan, F., & Roy, P. (2023). An empirical study of
high performance computing (HPC) performance bugs. *2023 IEEE/ACM 20th
International Conference on Mining Software Repositories (MSR)*.
https://doi.org/10.1109/MSR59073.2023.00037
