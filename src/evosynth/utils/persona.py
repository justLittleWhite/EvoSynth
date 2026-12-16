"""Persona corpus sampling backed by a byte-offset index.

Samples personas reproducibly from a JSONL persona corpus using a byte-offset
index. The repository typically ships only a sampled corpus file; the full
corpus can be pointed to via configuration. The index is stored next to the
corpus as ``.offsets.npy``.
"""
from __future__ import annotations

import json
import random
import threading
from pathlib import Path

from .paths import PERSONA_FILE

_PERSONA_SAMPLE_LINES = 20_000
_persona_index = None
_persona_index_lock = threading.Lock()


def _index_path() -> Path:
    return Path(str(PERSONA_FILE) + ".offsets.npy")


def _load_persona_index():
    """Byte-offset index of the first ``_PERSONA_SAMPLE_LINES`` lines, cached on disk after the first build."""
    global _persona_index
    if _persona_index is not None:
        return _persona_index
    with _persona_index_lock:
        if _persona_index is not None:
            return _persona_index
        import numpy as np
        index_path = _index_path()
        if index_path.exists():
            _persona_index = np.load(index_path, mmap_mode="r")
            return _persona_index
        if not PERSONA_FILE.is_file():
            raise FileNotFoundError(
                f"Persona corpus not found: {PERSONA_FILE}."
                " Place the sampled PersonHub jsonl under data/personhub/,"
                " or set EVOSYNTH_PERSONA_FILE.")
        offsets = np.empty(_PERSONA_SAMPLE_LINES, dtype=np.int64)
        pos = 0
        with open(PERSONA_FILE, "rb") as f:
            for i in range(_PERSONA_SAMPLE_LINES):
                offsets[i] = pos
                line = f.readline()
                if not line:
                    offsets = offsets[:i]
                    break
                pos += len(line)
        try:
            np.save(index_path, offsets)
        except OSError:
            pass  # Fall back to an in-memory index if the directory is read-only
        _persona_index = offsets
        return _persona_index


def sample_persona(seed: int, line_no: int | None = None) -> dict:
    """Sample one persona by seed; if ``line_no`` is given, return that line directly."""
    rng = random.Random(seed)
    target = line_no if line_no is not None else rng.randrange(_PERSONA_SAMPLE_LINES)
    index = _load_persona_index()
    if target >= len(index):
        raise ValueError("persona line out of range")
    with open(PERSONA_FILE, "rb") as f:
        f.seek(int(index[target]))
        line = f.readline()
    return {"line": target, **json.loads(line)}
