# Evaluation

* [`iter3/`](iter3/README.md) – reference answers and the scoring script (`iter3/evaluate_iter3.py`) used since iteration 3: dev, held-out, local, external and frozen photos.
* [`iter4/`](iter4/README.md) – iteration 4 additions: new openly licensed web photos (`web`, held out) and a second frozen set (`frozen2`, scored once), with sources and licences in `iter4/SOURCES.md`. The same script scores them.

Inference never reads any reference file. The iteration-1/2 regression files (`labels.json`, `evaluate.py`, `evaluate_text.py`) were removed in iteration 4; they are in the git history.
