"""Benchmark-driven feedback loop.

Three steps: reference-free per-case diagnosis (diagnose) -> supply/demand cross audit
(supply + audit) -> base pool + targeted variant pool (pools / evolve). Entry point:
``python -m evosynth.feedback.run``.
"""