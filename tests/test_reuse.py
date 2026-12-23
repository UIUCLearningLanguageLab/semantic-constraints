import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from structural_types.reuse import CELLS, Networks, equal_types, ideal_accuracy, labels


def test_types():
    types, separable = equal_types()
    assert len(types) == 74 and len(separable) == 3
    assert sum(len(d) for d in types.values()) == 12870


def test_ideal_learner():
    """One feature defines the category, so 12 objects are enough when the type is known."""
    types, _ = equal_types()
    truth = labels(sum(1 << x for x in range(CELLS) if x & 1))
    seen = np.arange(CELLS) < 12
    one_feature = next(d for d in types.values() if len(d) == 8)
    assert ideal_accuracy(labels(one_feature), np.ones(8), truth, seen) == 1


def test_gradient_reduces_loss_and_fixed_weights_stay_fixed():
    rng = np.random.default_rng(0)
    y = labels(rng.choice(sum(map(list, equal_types()[0].values()), []), (5, 3)))
    net = Networks(5, 3, [8, 8], rng)
    net.train(y, np.ones_like(y, bool), 400)
    assert ((net.forward()[1] > 0.5) == y).mean() > 0.95
    before = [w.copy() for w in net.shared]
    net.first = net.new_first(5, 1)
    net.train(y[:, :1], np.ones((5, 1, CELLS), bool), 20, share_learns=False)
    assert all((a == b).all() for a, b in zip(before, net.shared))


def test_gradient_matches_finite_differences():
    """With one step of Adam, each weight moves by the learning rate against the sign of its gradient."""
    rng = np.random.default_rng(1)
    y = labels(rng.integers(1, 65535, (1, 2)))
    net = Networks(1, 2, [3, 4], rng)
    params = [net.first, net.bias, *net.shared]
    for p in params:
        p[...] = rng.normal(0, 0.7, p.shape)

    def loss():
        p = net.forward()[1].astype(float)
        return -np.log(np.where(y, p, 1 - p)).mean()

    slopes = []
    for p in params:
        slope = np.zeros(p.shape)
        for i in np.ndindex(p.shape):
            old = p[i]
            p[i] = old + 0.01
            up = loss()
            p[i] = old - 0.01
            slope[i] = (up - loss()) / 0.02
            p[i] = old
        slopes.append(slope)
    before = [p.copy() for p in params]
    net.train(y, np.ones_like(y, bool), 1)
    for a, p, slope in zip(before, params, slopes):
        clear = np.abs(slope) > 1e-3
        assert (np.sign(a - p)[clear] == np.sign(slope)[clear]).all()
