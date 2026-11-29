"""
linked.py - Experiment 3: linked list vs contiguous array.

Azad et al. (2023) report HPC fixes where linked structures were swapped
for contiguous ones (TileDB forward_list -> vector, CGAL std::list ->
vector). The reason is pointer chasing: to reach node k+1 you must first
load node k to learn where k+1 lives. The CPU cannot prefetch ahead, and if
nodes are scattered in memory each hop can be a cache miss costing
~100 ns of DRAM latency.

To isolate the memory effect from Python interpreter overhead, the linked
list is modelled with two arrays (``values`` and ``next_idx``) inside a
Numba-compiled loop:

* ``linked_sequential`` - node i points to i+1. Same pointer chasing, but
  the nodes happen to sit in order in memory (best case for a list).
* ``linked_scattered``  - nodes are linked in a random order, which is
  what a long-lived heap-allocated list looks like after many inserts and
  deletes.
* ``array_sum``         - plain contiguous array, no pointers at all.

A pure-Python linked list of Node objects is also included as the
"as usually written" baseline.

Author: Pawan Sharma
"""

import numpy as np
from numba import njit


def make_lists(n, seed=11):
    """Return values, a sequential next-index chain and a scattered chain.

    Both chains visit every node exactly once, so all three kernels return
    the same sum - only the memory access pattern differs.
    """
    rng = np.random.default_rng(seed)
    values = rng.random(n)

    # Sequential chain: 0 -> 1 -> 2 -> ... -> n-1 -> end(-1)
    seq_next = np.arange(1, n + 1, dtype=np.int64)
    seq_next[-1] = -1

    # Scattered chain: visit nodes in a random permutation order.
    order = rng.permutation(n)
    scat_next = np.empty(n, dtype=np.int64)
    scat_next[order[:-1]] = order[1:]
    scat_next[order[-1]] = -1
    scat_head = int(order[0])

    return values, seq_next, scat_next, scat_head


@njit(cache=True)
def linked_traverse(values, next_idx, head):
    """Follow next pointers from ``head`` until -1, summing node values."""
    total = 0.0
    node = head
    while node != -1:
        total += values[node]
        node = next_idx[node]
    return total


@njit(cache=True)
def array_sum(values):
    """Contiguous array: sequential, prefetchable, vectorizable."""
    total = 0.0
    for i in range(values.shape[0]):
        total += values[i]
    return total


# ---------------- pure-Python baseline ----------------
class Node:
    __slots__ = ("value", "next")

    def __init__(self, value):
        self.value = value
        self.next = None


def make_python_linked_list(values):
    """Build a real singly linked list of Python objects."""
    head = None
    for v in reversed(values.tolist()):
        node = Node(v)
        node.next = head
        head = node
    return head


def python_linked_sum(head):
    total = 0.0
    node = head
    while node is not None:
        total += node.value
        node = node.next
    return total
