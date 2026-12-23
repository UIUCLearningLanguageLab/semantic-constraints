"""Experiment 3: does a learner that can use feature combinations beat an additive learner?

The test is run on real grammatical categories and on artificial categories, each a random division
over four of the same features.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import warnings

import _setup
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from structural_types.data import load_words

LEARNERS = {
    "additive": lambda: LogisticRegression(max_iter=2000, C=0.3),
    "neural network": lambda: MLPClassifier((100,), alpha=1, max_iter=200, random_state=0),
    "random forest": lambda: RandomForestClassifier(200, random_state=0),
}


def score(name, X, y):
    warnings.filterwarnings("ignore")
    folds = StratifiedKFold(5, shuffle=True, random_state=0)
    return cross_val_score(LEARNERS[name](), X, y, cv=folds).mean()


X, Y, _, _ = load_words()
labeled = Y.sum(1) == 1
real = Y[labeled].argmax(1)
rng = np.random.default_rng(5)
artificial = []
while len(artificial) < 24:
    features = rng.choice(X.shape[1], 4, replace=False)
    division = int(rng.integers(1, 65535))
    y = (division >> (X[:, features] @ (1 << np.arange(4)))) & 1
    if 0.25 < y.mean() < 0.75:
        artificial.append(y)

tasks = [(n, X[labeled], real) for n in LEARNERS] + [(n, X, y) for y in artificial for n in LEARNERS]
scores = Parallel(-1)(delayed(score)(*t) for t in tasks)
r, a = np.array(scores[:3]), np.array(scores[3:]).reshape(-1, 3)
results = {
    "real categories": {"most common class": np.bincount(real).max() / len(real), **dict(zip(LEARNERS, r))},
    "artificial categories": {
        "most common class": np.mean([max(y.mean(), 1 - y.mean()) for y in artificial]),
        **dict(zip(LEARNERS, a.mean(0))),
        "network beats additive (of 24)": int((a[:, 1] > a[:, 0]).sum()),
    },
}
for task, values in results.items():
    values = results[task] = {k: v if isinstance(v, int) else round(float(v), 3) for k, v in values.items()}
    print(task, values)
_setup.save("learners", results)
