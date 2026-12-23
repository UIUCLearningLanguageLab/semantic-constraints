"""Experiment 1: how many structural types do categories of nouns use?"""

import _setup
import numpy as np
from structural_types.analysis import compare, report
from structural_types.data import load_nouns

rng = np.random.default_rng(1)
results = []
for n, min_feature in ((3, 15), (4, 20)):
    X, Y, _, _ = load_nouns(min_feature)
    results.append(compare(X, Y, n, min_items=1, rng=rng))
report("Noun categories", results)
_setup.save("noun_categories", results)
