"""Robustly extract a JSON object from an LLM reply.

Models often wrap JSON in ```json fences or precede it with <think> reasoning.
Think blocks are stripped first; fenced blocks are tried before the whole text,
and each "{" position in a candidate is attempted in turn.
"""
from __future__ import annotations

import json
import re

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def extract_json(text: str | None) -> dict | None:
    """Return the first parseable JSON object, or None if none can be parsed."""
    text = _THINK_RE.sub("", text or "")
    for cand in [m.group(1) for m in _FENCE_RE.finditer(text)] + [text]:
        idx = cand.find("{")
        while idx != -1:
            try:
                obj = json.JSONDecoder().raw_decode(cand[idx:])[0]
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
            idx = cand.find("{", idx + 1)
    return None
