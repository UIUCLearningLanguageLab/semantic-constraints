"""Experiment 2: how many structural types do grammatical categories use?"""

import _setup
import numpy as np
from structural_types.analysis import compare, report
from structural_types.data import load_words

rng = np.random.default_rng(1)
X, Y, _, classes = load_words()
print(f"{len(X)} words, {X.shape[1]} context features, categories: {', '.join(classes)}")
results = [compare(X, Y, n, min_items=3, rng=rng, simulations=40, limit=1000) for n in (3, 4)]
report("Grammatical categories", results)
_setup.save("grammatical_categories", results)
