# Contributing
1. `pip install -e ".[dev]"` then `pytest -q` and `ruff check src tests`.
2. Keep the core (`align`, `phonotactics`, `scoring`, `h2`, `metrics`) dependency-free.
3. Heavy model code lives only in `extract.py`, imported lazily.
4. This project is **defensive**. We do not accept code that generates poisoned
   or jailbreak audio. Evaluation data must come from your own controlled experiments.
