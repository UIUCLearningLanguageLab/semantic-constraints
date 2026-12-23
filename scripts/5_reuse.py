"""Experiment 5: does a network reuse the structure of earlier categories to learn a new one?

A network first learns 32 categories of one type, or 32 categories of other types. It then learns a new
category, with new features, from 12 of its 16 objects, and is tested on the other four. An ideal
learner shows how much knowing the type could help.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
from copy import deepcopy

import _setup
import numpy as np
from joblib import Parallel, delayed
from structural_types.reuse import CELLS, Networks, equal_types, ideal_accuracy, labels

EARLIER = 32  # categories learned before the new one
UNSEEN = 4  # objects of the new category that are used only for testing
STEPS = 500
NETWORKS = {"one hidden layer": [32], "three hidden layers": [32, 32, 32], "narrow first layer": [4, 32, 32]}
TYPES, SEPARABLE = equal_types()
ALL = list(TYPES)


def draw(types, rng):
    return labels([rng.choice(TYPES[t]) for t in types])


def run(group, sizes, seed):
    """Return the accuracy on unseen objects of every network and of the ideal learners."""
    rng = np.random.default_rng([seed, group == "separable"])  # the same new categories for every network
    new = np.array(ALL if group == "all" else SEPARABLE * 25)
    y = draw(new, rng)
    seen = np.ones((len(new), CELLS), bool)
    for row in seen:
        row[rng.choice(CELLS, UNSEEN, replace=False)] = False
    out, y3, seen3 = {}, y[:, None], seen[:, None]

    def learn(net, name, share_learns):
        net = deepcopy(net)
        net.first = net.new_first(len(new), 1)
        net.train(y3, seen3, STEPS, share_learns=share_learns)
        right = (net.forward()[1] > 0.5)[:, 0] == y
        out[name] = [right[i, ~seen[i]].mean() for i in range(len(new))]
        out[name + ", seen objects"] = [right[i, seen[i]].mean() for i in range(len(new))]

    learn(Networks(len(new), 1, sizes, rng), "no earlier categories", True)
    for name in ("same type", "other types"):
        earlier = [
            [t] * EARLIER if name == "same type" else rng.choice([o for o in ALL if o != t], EARLIER) for t in new
        ]
        ys = np.array([draw(e, rng) for e in earlier])
        net = Networks(len(new), EARLIER, sizes, rng)
        net.train(ys, np.ones_like(ys, bool), STEPS)
        out[name + ", earlier objects"] = ((net.forward()[1] > 0.5) == ys).mean((1, 2)).tolist()
        learn(net, name + ", shared weights learn", True)
        learn(net, name + ", shared weights fixed", False)

    every = labels(np.concatenate([TYPES[t] for t in ALL]))
    prior = np.concatenate([np.full(len(TYPES[t]), 1 / len(TYPES[t])) for t in ALL])
    out["ideal, type known"] = [
        ideal_accuracy(labels(TYPES[t]), np.ones(len(TYPES[t])), y[i], seen[i]) for i, t in enumerate(new)
    ]
    out["ideal, type unknown"] = [ideal_accuracy(every, prior, y[i], seen[i]) for i in range(len(new))]
    return out


def estimate(values):
    """Mean and 95% interval, treating each network as one observation."""
    values = np.asarray(values, float)
    half = 1.96 * values.std(ddof=1) / len(values) ** 0.5
    return [round(float(v) * 100, 1) for v in (values.mean(), values.mean() - half, values.mean() + half)]


if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    jobs = [(g, n, s) for g in ("all", "separable") for n in NETWORKS for s in range(100, 100 + seeds)]
    runs = Parallel(-1)(delayed(run)(g, NETWORKS[n], s) for g, n, s in jobs)
    results = {}
    for group in ("all", "separable"):
        for name in NETWORKS:
            pooled = [r for (g, n, _), r in zip(jobs, runs) if (g, n) == (group, name)]
            data = {k: np.concatenate([r[k] for r in pooled]) for k in pooled[0]}
            row = {k: estimate(v) for k, v in data.items()}
            for how in ("learn", "fixed"):
                gain = data[f"same type, shared weights {how}"] - data[f"other types, shared weights {how}"]
                row[f"gain from same type, shared weights {how}"] = estimate(gain)
            results[f"{group} types, {name}"] = row
            print(f"\n{group} types, {name}, {len(gain)} networks")
            for k, (mean, low, high) in row.items():
                print(f"  {k:45} {mean:5} [{low}, {high}]")
    _setup.save("reuse", results)
