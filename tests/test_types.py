import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from structural_types.analysis import compare
from structural_types.types import count_types, type_table


def test_shepard_hovland_jenkins():
    """70 equal divisions of three features reduce to six types."""
    assert count_types(3) == (70, 6, 22)
    canonical, _ = type_table(3)
    equal = [d for d in range(256) if bin(d).count("1") == 4]
    assert len(equal) == 70 and len(set(canonical[equal])) == 6


def test_two_methods_agree():
    for n in (1, 2, 3, 4):
        assert len(set(type_table(n)[0])) == count_types(n)[2]


def test_known_numbers_of_threshold_functions():
    assert [int(type_table(n)[1].sum()) for n in (1, 2, 3, 4)] == [4, 14, 104, 1882]


def test_category_defined_by_one_feature():
    """When one feature defines the category, a set with that feature gives a one-feature division,
    which is linearly separable."""
    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, (500, 8))
    result = compare(X, X[:, :1], 3, 1, rng, simulations=5)
    assert result["feature sets"] == 56
    assert result["observed"]["effective types"][0] < 20
    codes = X[:, :3] @ (1 << np.arange(3))
    sizes = np.bincount(codes, minlength=8)[None]
    hits = np.bincount(codes[X[:, 0] == 1], minlength=8)[None]
    from structural_types.analysis import summarize

    assert summarize(hits, sizes)[3] == 100
