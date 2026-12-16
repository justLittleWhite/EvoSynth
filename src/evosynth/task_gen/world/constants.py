"""Runtime constants for the World Simulator prompt path."""
from __future__ import annotations

from pathlib import Path

from evosynth.utils import prompts_dir

__all__ = ["WM_PROMPT_PATH"]

WM_PROMPT_PATH: Path = prompts_dir() / "mcp" / "system_prompt.txt"
