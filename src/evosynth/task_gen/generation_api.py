"""Public facade for the EvoSynth task-generation API.

The implementation lives in :mod:`evosynth.task_gen.generation`; callers
import ``generate_domain`` from this module.
"""
from __future__ import annotations

from .generation.pipeline import (
    EVOSYNTH_CONTRACT_FILES,
    EVOSYNTH_PIPELINE_VERSION,
    generate_domain,
)

__all__ = [
    "EVOSYNTH_CONTRACT_FILES",
    "EVOSYNTH_PIPELINE_VERSION",
    "generate_domain",
]
