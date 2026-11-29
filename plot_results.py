"""
plot_results.py - turn results/results.json into the report figures.

Usage:
    python plot_results.py

Writes PNG files into figures/.

Author: Pawan Sharma
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

BASE = "#9aa5b1"     # baseline / unoptimized
OPT = "#1f6feb"      # optimized
ALT = "#e8833a"      # second optimized variant
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linestyle": "-",
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=200)
    plt.close(fig)


def fig_layout(r):
    labels = ["AoS\nPython objects", "AoS\nstructured + Numba",
              "SoA\nNumPy vectorized", "SoA\narrays + Numba"]
    vals = [r["python"], r["aos_numba"], r["soa_numpy"], r["soa_numba"]]
    vals = [v * 1000 for v in vals]
    colors = [BASE, BASE, ALT, OPT]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    bars = ax.bar(labels, vals, color=colors, width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:,.1f} ms",
                ha="center", va="bottom", fontsize=9)
    ax.set_yscale("log")
    ax.set_ylim(5, max(vals) * 4)
    ax.set_ylabel("Time per update step (ms, log scale)")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_layout.png")


def fig_traversal(rows):
    ns = [r["n"] for r in rows]
    mb = [r["mb"] for r in rows]
    pen = [r["col"] / r["row"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.plot(mb, pen, marker="o", color=OPT, lw=2)
    for x, y, n in zip(mb, pen, ns):
        ax.annotate(f"{n}x{n}\n{y:.1f}x", (x, y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=8)
    ax.axvline(4, color=BASE, ls="--", lw=1)
    ax.text(4.3, max(pen) * 0.95, "total L2\n(4 MB)", fontsize=8,
            color="#57606a", va="top")
    ax.set_xscale("log")
    ax.set_ylim(0, max(pen) * 1.25)
    ax.set_xlabel("Matrix size (MB, log scale)")
    ax.set_ylabel("Column-major slowdown (x)")
    save(fig, "fig_traversal.png")


def fig_linked(d):
    rows = d["sweep"]
    n = [r["n"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.plot(n, [r["array"] / r["n"] * 1e9 for r in rows], marker="o",
            color=OPT, lw=2, label="Contiguous array")
    ax.plot(n, [r["seq"] / r["n"] * 1e9 for r in rows], marker="s",
            color=ALT, lw=2, label="Linked list, nodes in order")
    ax.plot(n, [r["scat"] / r["n"] * 1e9 for r in rows], marker="^",
            color="#c0392b", lw=2, label="Linked list, nodes scattered")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of elements (log scale)")
    ax.set_ylabel("Time per element (ns, log scale)")
    ax.legend(frameon=False, fontsize=9)
    save(fig, "fig_linked.png")


def fig_tiling(d):
    blocks = sorted(int(b) for b in d["tiled"])
    labels = ["naive"] + [f"{b}x{b}" for b in blocks]
    vals = [d["naive"]] + [d["tiled"][str(b)] if str(b) in d["tiled"]
                           else d["tiled"][b] for b in blocks]
    vals = [v * 1000 for v in vals]
    best = min(vals[1:])
    colors = [BASE] + [OPT if v == best else "#8fb8f5" for v in vals[1:]]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    bars = ax.bar(labels, vals, color=colors, width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 5, f"{v:.0f}",
                ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Transpose time (ms)")
    ax.set_xlabel("Tile (block) size")
    ax.set_ylim(0, max(vals) * 1.15)
    ax.grid(axis="x", visible=False)
    save(fig, "fig_tiling.png")


def main():
    with open(os.path.join(HERE, "results", "results.json")) as f:
        r = json.load(f)
    fig_layout(r["exp1"])
    fig_traversal(r["exp2"])
    fig_linked(r["exp3"])
    fig_tiling(r["exp4"])
    print("Figures written to", FIG)


if __name__ == "__main__":
    main()
