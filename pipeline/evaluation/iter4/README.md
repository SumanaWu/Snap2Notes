# Iteration 4 evaluation additions

* `images/web/` – 6 new openly licensed photos (Chinese blackboard, coloured chalk plots, multi-colour whiteboards, a transformer diagram). Held out: only aggregate numbers are looked at.
* `images/frozen2/` – 6 more photos chosen in advance by sha256 of the name; scored once at the end of the iteration (milestone N8).
* `SOURCES.md` – Commons page, author and licence of every photo; `sources.json` is the same data as downloaded.
* `make_references.py` – hand transcriptions, written to `references/` in the iteration-3 format.

Score runs with the iteration-3 script, which reads both reference folders:

```sh
pipeline/.venv/bin/python pipeline/evaluation/iter3/evaluate_iter3.py <run-dir> [<run-dir> …] --label <name> --out <file>.json
```

Groups added in iteration 4: `web`, `frozen2` and `nondev_all` (every non-dev photo except `frozen2`). New metrics: `miscolor_rate` (share of black reference tokens that came out coloured), a colour confusion matrix (`color_confusion`, reference>output) and an error-type count (`error_types`: superscript, subscript, Greek, decimal point, digit, letter, symbol × wrong/missing/extra characters).

`results/` holds the end-of-iteration scores (milestone N8): `before_*` is the iteration-3 final code (`5ad19ef`) and `after_*` the iteration-4 final code, on the iteration-3 sets (dev, held-out, local, external, frozen) and on the new `web` and `frozen2` photos. `frozen2` was scored once, after all changes. See the [V7 record](../../development_history/07-accuracy.md).
