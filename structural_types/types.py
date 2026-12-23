"""Reduce divisions of a binary feature space to structural types.

A division of the 2**n combinations of n binary features is stored as an integer. Bit x is 1 when
combination x is in the category. Two divisions have the same type when permuting the features
and/or flipping their values turns one into the other.
"""

from collections import Counter
from functools import lru_cache
from itertools import permutations, product
from math import comb, factorial

import numpy as np


@lru_cache(maxsize=None)
def type_table(n):
    """Return (type of every division, whether every division is linearly separable). n <= 4."""
    if n > 4:
        raise ValueError("The full table is only practical for n <= 4.")
    cells = 1 << n
    divisions = np.arange(1 << cells)
    canonical = divisions.copy()
    for perm in permutations(range(n)):
        for flip in range(cells):
            image = np.zeros_like(divisions)
            for x in range(cells):
                y = sum(((x >> i) & 1) << perm[i] for i in range(n)) ^ flip
                image |= ((divisions >> x) & 1) << y
            canonical = np.minimum(canonical, image)
    corners = np.array([[(x >> i) & 1 for i in range(n)] for x in range(cells)])
    separable = np.zeros(1 << cells, bool)
    # Integer weights from -3 to 3 are enough to produce every threshold function for n <= 4.
    for weights in product(range(-3, 4), repeat=n):
        score = corners @ np.array(weights)
        for threshold in range(score.min(), score.max() + 2):
            separable[int((score >= threshold) @ (1 << np.arange(cells)))] = True
    return canonical, separable


def count_types(n):
    """Count divisions and types with Burnside's lemma.

    Returns (equal divisions, types of equal divisions, types of divisions of any size).
    """
    cells = 1 << n
    cycle_types = Counter()
    for perm in permutations(range(n)):
        moved = [sum(((x >> i) & 1) << perm[i] for i in range(n)) for x in range(cells)]
        for flip in range(cells):
            seen, cycles = bytearray(cells), []
            for x in range(cells):
                length, y = 0, x
                while not seen[y]:
                    seen[y] = 1
                    y = moved[y] ^ flip
                    length += 1
                if length:
                    cycles.append(length)
            cycle_types[tuple(sorted(cycles))] += 1
    equal = every = 0
    for cycles, times in cycle_types.items():
        poly = [1] + [0] * cells
        for length in cycles:
            for j in range(cells, length - 1, -1):
                poly[j] += poly[j - length]
        equal += times * poly[cells // 2]
        every += times * 2 ** len(cycles)
    group = cells * factorial(n)
    return comb(cells, cells // 2), equal // group, every // group
