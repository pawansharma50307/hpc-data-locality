"""
make_diagrams.py - concept diagrams used in the report.

  fig_study_fixes.png   optimization strategies reported by Azad et al. (2023)
  fig_aos_soa.png       memory layout of AoS vs SoA against 64-byte cache lines
  fig_hierarchy.png     memory hierarchy and approximate access latencies
  fig_workflow.png      how the prototype was built and measured

Author: Pawan Sharma
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

BLUE, GREY, ORANGE, RED = "#1f6feb", "#9aa5b1", "#e8833a", "#c0392b"


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=200, bbox_inches="tight")
    plt.close(fig)


def study_fixes():
    # Optimization strategies (RQ2) as counted in Azad et al. (2023), n = 186.
    data = [
        ("Micro-architecture-specific\n(incl. 42 locality fixes)", 64),
        ("Domain-specific optimization", 27),
        ("Guiding the compiler", 27),
        ("Algorithm / data-structure change", 17),
        ("Introducing parallelism", 17),
        ("Memory management", 13),
        ("Load balancing", 11),
        ("Removing unnecessary sync", 7),
    ][::-1]
    labels, vals = zip(*data)
    colors = [BLUE if v == 64 else GREY for v in vals]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    bars = ax.barh(labels, vals, color=colors, height=0.6)
    for b, v in zip(bars, vals):
        ax.text(v + 1, b.get_y() + b.get_height() / 2,
                f"{v}  ({v / 186:.1%})", va="center", fontsize=9)
    ax.set_xlim(0, 80)
    ax.set_xlabel("Number of performance-bug fixes (of 186)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, "fig_study_fixes.png")


def aos_soa():
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.set_xlim(0, 17)
    ax.set_ylim(0, 7.4)
    ax.axis("off")
    fields = ["x", "y", "z", "vx", "vy", "vz", "m", "q"]
    used = {"x", "vx"}

    def cell(x, y, text, on):
        ax.add_patch(Rectangle((x, y), 1, 0.8,
                               facecolor=BLUE if on else "#e6e9ed",
                               edgecolor="white", lw=1.5))
        ax.text(x + 0.5, y + 0.4, text, ha="center", va="center",
                fontsize=8, color="white" if on else "#57606a")

    # AoS: two particles = two cache lines
    ax.text(0, 6.9, "Array of Structures (AoS): one particle = one 64-byte "
            "cache line", fontsize=10, weight="bold")
    for p in range(2):
        for k, f in enumerate(fields):
            cell(0.5 + p * 8.2 + k, 5.6, f"{f}{p}", f in used)
        ax.annotate("", xy=(0.5 + p * 8.2, 5.4), xytext=(8.5 + p * 8.2, 5.4),
                    arrowprops=dict(arrowstyle="<->", color="#57606a"))
        ax.text(4.5 + p * 8.2, 5.0, f"cache line {p + 1}: 2 of 8 values used",
                ha="center", fontsize=8, color=RED)

    # SoA: x array and vx array
    ax.text(0, 3.9, "Structure of Arrays (SoA): each field is its own "
            "contiguous array", fontsize=10, weight="bold")
    for row, f in enumerate(["x", "vx"]):
        y = 2.6 - row * 1.2
        ax.text(0.0, y + 0.4, f, ha="left", va="center", fontsize=9,
                weight="bold")
        for k in range(8):
            cell(0.5 + k, y, f"{f}{k}", True)
        ax.text(8.7, y + 0.4, "...  one cache line = 8 useful values",
                va="center", fontsize=8, color=BLUE)
    ax.text(0, 0.1, "Blue = data the kernel x[i] += vx[i]*dt actually needs. "
            "Grey = bytes loaded but wasted.", fontsize=8, color="#57606a")
    save(fig, "fig_aos_soa.png")


def hierarchy():
    levels = [
        ("CPU registers", "< 1 ns", 3.0),
        ("L1 data cache  (48 KB/core)", "~1 ns", 4.0),
        ("L2 cache  (2 MB/core)", "~4 ns", 5.0),
        ("L3 cache  (shared)", "~10-20 ns", 6.0),
        ("Main memory (DRAM)", "~80-120 ns", 7.0),
    ]
    fig, ax = plt.subplots(figsize=(6.5, 3.3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    shades = ["#0b3d91", "#1f6feb", "#58a6ff", "#a5c8ff", "#d6e4ff"]
    for i, ((name, lat, w), c) in enumerate(zip(levels, shades)):
        y = 4.6 - i * 1.0
        x0 = 4.6 - w / 2
        ax.add_patch(FancyBboxPatch((x0, y), w, 0.8,
                                    boxstyle="round,pad=0.02",
                                    facecolor=c, edgecolor="white"))
        ax.text(x0 + w / 2, y + 0.4, name, ha="center", va="center",
                fontsize=8.5, color="white" if i < 2 else "#0b1f44")
        ax.text(8.2, y + 0.4, lat, ha="left", va="center", fontsize=9)
    ax.text(8.2, 5.5, "Latency", fontsize=9, weight="bold", va="center")
    ax.annotate("", xy=(0.3, 0.4), xytext=(0.3, 5.3),
                arrowprops=dict(arrowstyle="->", color="#57606a"))
    ax.text(-0.6, 2.8, "bigger,\nslower", fontsize=8, color="#57606a")
    save(fig, "fig_hierarchy.png")


def workflow():
    steps = [
        ("Study", "Azad et al.\n(2023): 186\nHPC perf. bugs"),
        ("Select", "Data-locality\noptimization"),
        ("Build", "Baseline vs\noptimized\nkernels"),
        ("Measure", "Warm-up, best\nof 3-5 runs,\nchecksums"),
        ("Compare", "Speedup vs\nthe study's\nexpectations"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 1.9))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 2.4)
    ax.axis("off")
    for i, (title, body) in enumerate(steps):
        x = 0.1 + i * 3.0
        ax.add_patch(FancyBboxPatch((x, 0.2), 2.5, 2.0,
                                    boxstyle="round,pad=0.05",
                                    facecolor="#eef4ff", edgecolor=BLUE))
        ax.text(x + 1.25, 1.75, title, ha="center", fontsize=10,
                weight="bold", color=BLUE)
        ax.text(x + 1.25, 0.9, body, ha="center", va="center", fontsize=8.5)
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 2.95, 1.2), xytext=(x + 2.6, 1.2),
                        arrowprops=dict(arrowstyle="->", color="#57606a"))
    save(fig, "fig_workflow.png")


if __name__ == "__main__":
    study_fixes()
    aos_soa()
    hierarchy()
    workflow()
    print("Diagrams written to", FIG)
