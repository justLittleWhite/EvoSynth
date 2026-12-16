"""API key resolution from environment variables and explicit key files."""
from __future__ import annotations

import os
from pathlib import Path

def resolve_api_key(name: str, *, file: str | Path | None = None,
                    default: str | None = None) -> str:
    """Read an API key from the environment variable, its ``*_FILE`` variable, or an explicit file."""
    value = os.environ.get(name)
    if value:
        return value
    key_file = os.environ.get(f"{name}_FILE") or (str(file) if file else None)
    if key_file:
        path = Path(key_file).expanduser()
        try:
            value = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise RuntimeError(f"API key file is not readable: {path}") from exc
        if not value:
            raise RuntimeError(f"API key file is empty: {path}")
        return value
    if default is not None:
        return default
    raise RuntimeError(f"Missing API key: {name} is not set and no readable key file was provided via {name}_FILE")


def read_api_key_file(file: str | Path) -> str:
    """Read an explicit key file; fail if it is unreadable or empty."""
    path = Path(file).expanduser()
    try:
        value = path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        raise ValueError(f"cannot read API key file: {path}") from exc
    if not value:
        raise ValueError(f"API key file is empty: {path}")
    return value
