"""Centralized resolution for project, data, and output directories.

All paths are resolved relative to the repository root or explicit environment
variables, independent of the current working directory.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def project_path(*parts: str) -> Path:
    """Resolve a path relative to the repository root."""
    return PROJECT_ROOT.joinpath(*parts)


OUTPUT_ROOT = Path(os.environ.get("EVOSYNTH_OUTPUT_ROOT", PROJECT_ROOT / "outputs"))


def output_path(*parts: str) -> Path:
    return OUTPUT_ROOT.joinpath(*parts)


PERSONA_FILE = Path(os.environ.get(
    "EVOSYNTH_PERSONA_FILE",
    str(project_path("data", "personhub", "elite_personas_20k.jsonl"))))

def tool_info_dir() -> Path:
    """Directory containing domain tool-schema snapshots."""
    override = os.environ.get("EVOSYNTH_TOOL_INFO_DIR")
    return Path(override) if override else project_path("data", "tool_info")


def prompts_dir() -> Path:
    override = os.environ.get("EVOSYNTH_PROMPTS_DIR")
    return Path(override) if override else project_path("prompts")

