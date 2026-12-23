"""Compare the structural types that categories use with two baselines."""

from itertools import combinations

import numpy as np

from .types import type_table

MEASURES = ("types used", "effective types", "top three %", "separable %")


def feature_sets(X, n, min_items, limit=None, rng=None):
    """Yield-ready lists of the feature sets in which every combination holds >= min_items items.

    Returns (combination of each item, items per combination), one row per feature set.
    """
    sets = list(combinations(range(X.shape[1]), n))
    if limit:
        rng.shuffle(sets)
    codes, sizes = [], []
    for s in sets:
        code = X[:, s] @ (1 << np.arange(n))
        size = np.bincount(code, minlength=1 << n)
        if size.min() >= min_items:
            codes.append(code)
            sizes.append(size)
            if limit and len(codes) == limit:
                break
    return np.array(codes), np.array(sizes)


def fit_additive(hits, sizes, ridge=0.05, steps=60):
    """Fit a logistic model with one weight per feature and no interactions to every row."""
    n = int(np.log2(hits.shape[1]))
    D = np.array([[1] + [(x >> i) & 1 for i in range(n)] for x in range(1 << n)], float)
    penalty = np.eye(n + 1) * ridge
    penalty[0, 0] = 1e-3
    b = np.zeros((len(hits), n + 1))
    prob = lambda b: 1 / (1 + np.exp(-np.clip(b @ D.T, -30, 30)))
    for _ in range(steps):
        p = prob(b)
        gradient = (hits - sizes * p) @ D - b @ penalty
        hessian = np.einsum("bx,xi,xj->bij", sizes * p * (1 - p), D, D, optimize=True) + penalty
        b += np.clip(np.linalg.solve(hessian, gradient[..., None])[..., 0], -2, 2)
    return prob(b)


def summarize(hits, sizes):
    """Summarize the types of all divisions. A combination is in a category when the category is
    more common there than among all items."""
    n = int(np.log2(hits.shape[1]))
    canonical, separable = type_table(n)
    base = hits.sum(1, keepdims=True) / sizes.sum(1, keepdims=True)
    division = (hits / sizes > base) @ (1 << np.arange(1 << n))
    share = np.unique(canonical[division], return_counts=True)[1] / len(division)
    return (
        len(share),
        np.exp(-(share * np.log(share)).sum()),  # exponential of the entropy over types
        np.sort(share)[::-1][:3].sum() * 100,
        separable[division].mean() * 100,
    )


def compare(X, Y, n, min_items, rng, simulations=100, limit=None):
    """Run the comparison and return a dict of results, or None if too few feature sets qualify.

    X: items by features (0/1). Y: items by categories (0/1).
    """
    codes, sizes = feature_sets(X, n, min_items, limit, rng)
    if len(codes) < 30:
        return None
    onehot = np.eye(1 << n, dtype=np.float32)[codes]

    def hits(labels):
        h = np.einsum("smx,mc->scx", onehot, labels.astype(np.float32), optimize=True)
        return h.reshape(-1, 1 << n).round().astype(np.int64)

    repeated = np.repeat(sizes, Y.shape[1], 0)
    observed = hits(Y)
    p = fit_additive(observed, repeated)
    runs = {
        "observed": [summarize(observed, repeated)],
        "shuffled": [summarize(hits(Y[rng.permutation(len(Y))]), repeated) for _ in range(simulations)],
        "additive": [summarize(rng.binomial(repeated, p), repeated) for _ in range(simulations)],
    }
    out = {"features per set": n, "feature sets": len(codes), "categories": Y.shape[1]}
    for name, values in runs.items():
        values = np.array(values)
        out[name] = {
            m: [round(float(v), 1) for v in (values[:, i].mean(), *np.percentile(values[:, i], [2.5, 97.5]))]
            for i, m in enumerate(MEASURES)
        }
    return out


def report(title, results):
    print(title)
    for r in results:
        if r is None:
            print("  too few feature sets")
            continue
        print(f"  {r['features per set']} features, {r['feature sets']} sets, {r['categories']} categories")
        for name in ("observed", "shuffled", "additive"):
            print(f"    {name:9}", " | ".join(f"{m} {v[0]} [{v[1]}, {v[2]}]" for m, v in r[name].items()))
