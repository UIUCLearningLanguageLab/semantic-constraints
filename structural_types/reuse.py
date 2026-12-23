"""Networks that learn several categories in turn, and an ideal learner to compare them with.

Each category has four binary features of its own, coded -1 and 1. In the network, those features have
their own weights to the first hidden layer, and all later weights are shared by every category. Many
networks are trained at once, one per row of the arrays.
"""

from itertools import permutations

import numpy as np

from .types import type_table

N = 4
CELLS = 1 << N
CORNERS = np.array([[2 * ((x >> i) & 1) - 1 for i in range(N)] for x in range(CELLS)], np.float32)


def equal_types():
    """Return {type: its divisions} for the 74 types of equal divisions, and the separable types."""
    canonical, separable = type_table(N)
    divisions = np.array([d for d in range(1 << CELLS) if bin(d).count("1") == CELLS // 2])
    types = {int(t): divisions[canonical[divisions] == t] for t in np.unique(canonical[divisions])}
    return types, [t for t in types if separable[t]]


def labels(divisions):
    """Return 1 for each object in the category and 0 for each object outside it."""
    return (np.asarray(divisions)[..., None] >> np.arange(CELLS)) & 1


def ideal_accuracy(candidates, weights, truth, seen):
    """Accuracy on the unseen objects of a learner that knows which divisions are possible.

    candidates: labels of the possible divisions. weights: prior probability of each one.
    """
    fits = (candidates[:, seen] == truth[seen]).all(1)
    p = weights[fits] @ candidates[fits][:, ~seen] / weights[fits].sum()
    return np.where(np.isclose(p, 0.5), 0.5, (p > 0.5) == truth[~seen]).mean()


class Networks:
    """`count` separate networks, each with `depth` hidden layers of `units` units."""

    def __init__(self, count, categories, sizes, rng):
        self.rng, self.units = rng, sizes[0]
        self.first = self.new_first(count, categories)
        self.shared = []
        for a, b in zip(sizes, [*sizes[1:], 1]):
            self.shared.append(rng.normal(0, a**-0.5, (count, a, b)).astype(np.float32))
            self.shared.append(np.zeros((count, 1, b), np.float32))
        self.bias = np.zeros((count, 1, 1, self.units), np.float32)

    def new_first(self, count, categories):
        return self.rng.normal(0, N**-0.5, (count, categories, N, self.units)).astype(np.float32)

    def forward(self):
        count, categories = self.first.shape[:2]
        h = np.tanh(CORNERS @ self.first + self.bias).reshape(count, categories * CELLS, self.units)
        layers = [h]
        for w, b in zip(self.shared[:-2:2], self.shared[1:-2:2]):
            layers.append(np.tanh(layers[-1] @ w + b))
        score = (layers[-1] @ self.shared[-2] + self.shared[-1]).reshape(count, categories, CELLS)
        return layers, 1 / (1 + np.exp(-np.clip(score, -30, 30)))

    def train(self, y, seen, steps, rate=0.01, share_learns=True):
        """Train with Adam on the seen objects. y and seen: networks x categories x objects.

        Returns the first step at which each network classifies every seen object correctly."""
        count, categories = y.shape[:2]
        params = [self.first] + ([self.bias] + self.shared if share_learns else [])
        m, v = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
        done = np.full(count, steps)
        for step in range(1, steps + 1):
            layers, p = self.forward()
            right = (((p > 0.5) == y) | ~seen).all((1, 2))
            done = np.where(right & (done == steps), step - 1, done)
            back = ((p - y) * seen).astype(np.float32).reshape(count, -1, 1) / seen.sum((1, 2), dtype=np.float32)[:, None, None]
            grads = [back.sum(1, keepdims=True), layers[-1].swapaxes(1, 2) @ back]
            back = (back @ self.shared[-2].swapaxes(1, 2)) * (1 - layers[-1] ** 2)
            for i in range(len(layers) - 1, 0, -1):
                w = self.shared[2 * i - 2]
                grads += [back.sum(1, keepdims=True), layers[i - 1].swapaxes(1, 2) @ back]
                back = (back @ w.swapaxes(1, 2)) * (1 - layers[i - 1] ** 2)
            back = back.reshape(count, categories, CELLS, self.units)
            grads = [CORNERS.T @ back, back.sum((1, 2), keepdims=True)] + grads[::-1]
            for i, param in enumerate(params):
                m[i] = 0.9 * m[i] + 0.1 * grads[i]
                v[i] = 0.999 * v[i] + 0.001 * grads[i] ** 2
                param -= rate * (m[i] / (1 - 0.9**step)) / (np.sqrt(v[i] / (1 - 0.999**step)) + 1e-8)
        return done
