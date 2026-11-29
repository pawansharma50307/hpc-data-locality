"""
run_all.py - run every data-locality experiment and save the results.

Usage:
    python run_all.py            # full run (about 3-5 minutes)
    python run_all.py --quick    # smaller sizes for a fast smoke test

Outputs:
    results/results.json   every timing, so plots can be redrawn later
    console                a readable table for each experiment

Author: Pawan Sharma
"""

import argparse
import json
import os
import platform
import sys

import numpy as np
import numba

from locality.timing import bench, speedup
from locality import layout, traversal, linked, tiling

HERE = os.path.dirname(os.path.abspath(__file__))


def banner(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def row(label, seconds, base=None):
    extra = f"   {speedup(base, seconds):8.2f}x" if base else ""
    print(f"  {label:<38}{seconds * 1000:12.2f} ms{extra}")


# --------------------------------------------------------------------------
def exp1_layout(n, n_python):
    banner(f"EXPERIMENT 1  AoS vs SoA particle update  (N = {n:,})")
    aos, soa = layout.make_data(n)
    res = {"n": n, "n_python": n_python}

    # Pure-Python objects are far slower, so they get a smaller N and we
    # scale the time linearly to N for a like-for-like comparison.
    objs = layout.make_python_objects(n_python)
    t_py = bench(layout.aos_python, objs, repeats=3)["best"] * (n / n_python)

    t_aos = bench(layout.aos_numba, aos)["best"]
    t_soa = bench(layout.soa_numba, soa["x"], soa["vx"])["best"]
    t_np = bench(layout.soa_numpy, soa["x"], soa["vx"])["best"]

    print(f"  {'version':<38}{'best time':>15}   {'vs Python':>9}")
    row("1. AoS  - Python objects (scaled)", t_py)
    row("2. AoS  - structured array + Numba", t_aos, t_py)
    row("3. SoA  - separate arrays + Numba", t_soa, t_py)
    row("4. SoA  - NumPy vectorized", t_np, t_py)
    print(f"\n  Layout-only gain (AoS Numba -> SoA Numba): "
          f"{speedup(t_aos, t_soa):.2f}x")

    # Bytes actually pulled through the memory system per particle.
    print("  Bytes loaded per particle: AoS = 64 B, SoA = 16 B "
          "(useful data = 16 B)")
    res.update(python=t_py, aos_numba=t_aos, soa_numba=t_soa, soa_numpy=t_np)
    return res


def exp2_traversal(sizes):
    banner("EXPERIMENT 2  Row-major vs column-major traversal")
    print(f"  {'n x n':>8}{'MB':>9}{'row-major ms':>15}"
          f"{'col-major ms':>15}{'penalty':>10}")
    out = []
    for n in sizes:
        a = traversal.make_matrix(n)
        r = bench(traversal.sum_row_major, a)
        c = bench(traversal.sum_col_major, a, repeats=3)
        assert np.isclose(r["result"], c["result"])
        mb = a.nbytes / 2**20
        print(f"  {n:>8}{mb:>9.1f}{r['best']*1e3:>15.2f}"
              f"{c['best']*1e3:>15.2f}{c['best']/r['best']:>9.1f}x")
        out.append({"n": n, "mb": mb, "row": r["best"], "col": c["best"]})
        del a
    return out


def exp3_linked(sizes, n_python):
    banner("EXPERIMENT 3  Linked list vs contiguous array")
    print(f"  {'nodes':>12}{'array ms':>11}{'list-seq ms':>13}"
          f"{'list-scat ms':>14}{'ns/node scat':>14}")
    out = []
    for n in sizes:
        vals, seq_next, scat_next, scat_head = linked.make_lists(n)
        a = bench(linked.array_sum, vals)
        s = bench(linked.linked_traverse, vals, seq_next, 0)
        r = bench(linked.linked_traverse, vals, scat_next, scat_head,
                  repeats=3)
        assert np.isclose(a["result"], s["result"])
        assert np.isclose(a["result"], r["result"])
        print(f"  {n:>12,}{a['best']*1e3:>11.3f}{s['best']*1e3:>13.3f}"
              f"{r['best']*1e3:>14.3f}{r['best']/n*1e9:>14.2f}")
        out.append({"n": n, "array": a["best"], "seq": s["best"],
                    "scat": r["best"]})

    # Pure-Python linked list for reference.
    vals = np.random.default_rng(1).random(n_python)
    head = linked.make_python_linked_list(vals)
    t_pyl = bench(linked.python_linked_sum, head, repeats=3)["best"]
    t_arr = bench(linked.array_sum, vals)["best"]
    print(f"\n  Pure-Python linked list, {n_python:,} nodes: "
          f"{t_pyl*1e3:.2f} ms  ({t_pyl/n_python*1e9:.1f} ns/node)")
    print(f"  Numba contiguous array, same data:      "
          f"{t_arr*1e3:.3f} ms  ({speedup(t_pyl, t_arr):,.0f}x faster)")
    return {"sweep": out, "python_list": t_pyl, "python_n": n_python,
            "python_array": t_arr}


def exp4_tiling(n, blocks):
    banner(f"EXPERIMENT 4  Matrix transpose, naive vs tiled  (n = {n})")
    a = traversal.make_matrix(n)
    out = np.empty_like(a)
    naive = bench(tiling.transpose_naive, a, out, repeats=3)["best"]
    assert np.array_equal(out, a.T)
    print(f"  {'version':<38}{'best time':>15}   {'speedup':>9}")
    row("naive (row read / column write)", naive)
    tiled = {}
    for b in blocks:
        out[:] = 0
        t = bench(tiling.transpose_tiled, a, out, b, repeats=3)["best"]
        assert np.array_equal(out, a.T)
        tiled[b] = t
        row(f"tiled, block = {b} x {b}", t, naive)
    return {"n": n, "naive": naive, "tiled": tiled}


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.quick:
        cfg = dict(n1=1_000_000, n1py=100_000, sizes2=[256, 1024, 2048],
                   sizes3=[10_000, 1_000_000], n3py=200_000, n4=2048)
    else:
        cfg = dict(n1=10_000_000, n1py=1_000_000,
                   sizes2=[256, 512, 1024, 2048, 4096, 8192],
                   sizes3=[1_000, 10_000, 100_000, 1_000_000,
                           10_000_000, 50_000_000],
                   n3py=1_000_000, n4=4096)

    banner("ENVIRONMENT")
    env = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "numba": numba.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
    }
    for k, v in env.items():
        print(f"  {k:<10}{v}")

    results = {
        "env": env,
        "exp1": exp1_layout(cfg["n1"], cfg["n1py"]),
        "exp2": exp2_traversal(cfg["sizes2"]),
        "exp3": exp3_linked(cfg["sizes3"], cfg["n3py"]),
        "exp4": exp4_tiling(cfg["n4"], [8, 16, 32, 64, 128]),
    }

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    path = os.path.join(HERE, "results",
                        "results_quick.json" if args.quick else "results.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved results to {os.path.relpath(path, HERE)}")


if __name__ == "__main__":
    main()
