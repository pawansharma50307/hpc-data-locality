"""
test_correctness.py - an optimization is worthless if it changes the answer.

Every optimized kernel is checked against its baseline on the same input.
Run with:  python -m pytest -q

Author: Pawan Sharma
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from locality import layout, traversal, linked, tiling  # noqa: E402


def test_layout_versions_agree():
    n = 5_000
    aos, soa = layout.make_data(n)
    objs = layout.make_python_objects(n)
    x_np, vx_np = soa["x"].copy(), soa["vx"].copy()

    r_py = layout.aos_python(objs)
    r_aos = layout.aos_numba(aos)
    r_soa = layout.soa_numba(soa["x"], soa["vx"])
    r_np = layout.soa_numpy(x_np, vx_np)

    assert np.isclose(r_py, r_aos)
    assert np.isclose(r_aos, r_soa)
    assert np.isclose(r_soa, r_np)
    # The updated positions must match field by field, not just the sum.
    assert np.allclose(aos["x"], soa["x"])


def test_traversal_orders_agree():
    a = traversal.make_matrix(300)
    assert np.isclose(traversal.sum_row_major(a), traversal.sum_col_major(a))
    assert np.isclose(traversal.sum_row_major(a), a.sum())


def test_linked_list_visits_every_node_once():
    vals, seq_next, scat_next, head = linked.make_lists(10_000)
    expected = vals.sum()
    assert np.isclose(linked.array_sum(vals), expected)
    assert np.isclose(linked.linked_traverse(vals, seq_next, 0), expected)
    assert np.isclose(linked.linked_traverse(vals, scat_next, head), expected)
    py_head = linked.make_python_linked_list(vals)
    assert np.isclose(linked.python_linked_sum(py_head), expected)


def test_tiled_transpose_matches_numpy():
    for n in (64, 100, 257):          # includes sizes not divisible by block
        a = np.random.default_rng(n).random((n, n))
        out1 = tiling.transpose_naive(a, np.empty_like(a))
        out2 = tiling.transpose_tiled(a, np.empty_like(a), 32)
        assert np.array_equal(out1, a.T)
        assert np.array_equal(out2, a.T)
