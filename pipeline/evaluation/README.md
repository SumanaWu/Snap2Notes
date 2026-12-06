# Development regression set

`labels.json` contains manually inspected regions and text from the supplied images. It is a development set consulted during improvements, not a held-out benchmark. Inference never loads this file.

Run `evaluate.py` for same-type visual ink coverage and background false capture; run `evaluate_text.py` for normalized text edit errors. Exact definitions and per-example outputs are included in the resulting JSON files. `change_manifest.json` records the configuration and confirms that no model weights were fine-tuned.
