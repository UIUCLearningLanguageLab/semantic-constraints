# Semantic constraints

Code for a paper on how much of a learner's success is explained by the structure of the problem.

## Setup

```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Put the two datasets in `data/` (see `data/README.md`).

## Run

```
.venv/bin/python -m pytest
.venv/bin/python scripts/1_count_types.py
.venv/bin/python scripts/2_noun_categories.py
.venv/bin/python scripts/3_grammatical_categories.py
.venv/bin/python scripts/4_learners.py
.venv/bin/python scripts/5_reuse.py
```

| Script | Question |
|---|---|
| `1_count_types.py` | How many structural types are possible as features are added? |
| `2_noun_categories.py` | How many types do categories of nouns use? (Experiment 1) |
| `3_grammatical_categories.py` | How many types do grammatical categories use? (Experiment 2) |
| `4_learners.py` | Does a learner that can use feature combinations beat an additive learner? (Experiment 3) |
| `5_reuse.py` | Does a network reuse the structure of earlier categories to learn a new one? (Experiment 5) |

Scripts 2 to 5 save their results in `results/`. Script 5 needs no dataset and takes about 8 minutes on four cores. Experiment 4, with language models, is not written yet.

## License

The code is under the Apache License 2.0 (see `LICENSE`). The datasets have their own terms (see `data/README.md`).
