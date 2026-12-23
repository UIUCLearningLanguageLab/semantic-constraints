"""Load the two datasets. See data/README.md for how to get them."""

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"


def _matrix(members, items, minimum):
    names = [f for f in members if len(members[f]) >= minimum]
    M = np.zeros((items, len(names)), np.int64)
    for j, f in enumerate(names):
        M[list(members[f]), j] = 1
    return names, M


def load_nouns(min_feature, min_category=10, path=DATA / "mcrae" / "CONCS_FEATS_concstats_brm.txt"):
    """McRae et al. (2005) norms. Categories are the taxonomic features, such as a_bird."""
    with open(path, encoding="latin-1") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    index = {c: i for i, c in enumerate(sorted({r["Concept"] for r in rows}))}
    features, categories = defaultdict(set), defaultdict(set)
    for r in rows:
        target = categories if r["BR_Label"] == "taxonomic" else features
        target[r["Feature"]].add(index[r["Concept"]])
    fn, X = _matrix(features, len(index), min_feature)
    cn, Y = _matrix(categories, len(index), min_category)
    return X, Y, fn, cn


TAGS = (
    ("np", "name"), ("nns", "noun-plural"), ("nn", "noun-singular"), ("vbg", "verb-ing"),
    ("vbn", "verb-participle"), ("vbd", "verb-past"), ("vbz", "verb-s"), ("vb", "verb-base"),
    ("jj", "adjective"), ("rb", "adverb"), ("cd", "number"), ("in", "preposition"),
)


def _coarse(tag):
    tag = re.sub(r"(-hl|-tl|-nc)", "", tag)
    if "+" in tag or ("*" in tag and tag != "*"):
        return None
    for prefix, name in TAGS:
        if tag.startswith(prefix) and not tag.endswith("$"):
            return name
    return "other"


def load_words(min_count=40, frames=75, purity=0.8, min_category=20, path=DATA / "brown"):
    """Words of the Brown corpus. Features record whether a word occurs next to a frequent word
    more often than expected. Categories are grammatical classes."""
    sentences = []
    files = sorted(Path(path).glob("c[a-r][0-9][0-9]"))
    if not files:
        raise FileNotFoundError(f"No Brown corpus files in {path}. See data/README.md.")
    for file in files:
        for line in file.read_text(encoding="latin-1").splitlines():
            pairs = [t.rsplit("/", 1) for t in line.split()]
            if pairs:
                sentences.append([(w.lower(), _coarse(t)) for w, t in pairs])
    freq, tags = Counter(w for s in sentences for w, _ in s), defaultdict(Counter)
    for s in sentences:
        for w, t in s:
            tags[w][t] += 1
    top = [w for w, _ in freq.most_common(frames)]
    frame = {w: i for i, w in enumerate(top)}

    def keep(w):
        tag, count = tags[w].most_common(1)[0]
        return (
            freq[w] >= min_count and w not in frame and tag not in (None, "other")
            and count / freq[w] >= purity and re.fullmatch(r"[a-z][a-z'-]*|[0-9,.]+", w)
        )

    words = [w for w in freq if keep(w)]
    index = {w: i for i, w in enumerate(words)}
    seen = np.zeros((len(words), 2 * frames))
    for s in sentences:
        ws = [w for w, _ in s]
        for i, w in enumerate(ws):
            if w in index:
                if i and ws[i - 1] in frame:
                    seen[index[w], frame[ws[i - 1]]] += 1
                if i + 1 < len(ws) and ws[i + 1] in frame:
                    seen[index[w], frames + frame[ws[i + 1]]] += 1
    count = np.array([freq[w] for w in words], float)
    B = (seen > np.outer(count, seen.sum(0) / count.sum())) & (seen >= 2)
    used = (B.sum(0) >= 0.05 * len(words)) & (B.sum(0) <= 0.95 * len(words))
    names = [f"after {w}" for w in top] + [f"before {w}" for w in top]
    label = np.array([tags[w].most_common(1)[0][0] for w in words])
    classes = sorted(c for c in set(label) if (label == c).sum() >= min_category)
    Y = np.stack([label == c for c in classes], 1).astype(np.int64)
    return B[:, used].astype(np.int64), Y, [n for n, u in zip(names, used) if u], classes
