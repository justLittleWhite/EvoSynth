"""Step 3: base pool + targeted variant pool. Base pool entries are kept as-is; variants are only
appended and never overwrite base triples.

Outputs (in the round directory):
- ``capabilities.json``: merged base + variant array, usable directly with ``--capabilities``.
  Besides archetype / archetype_desc / verify, each entry carries pool / parent / created_round /
  initial_world (world_init_hint). ``load_archetypes`` accepts the extra fields.
- ``curriculum.json``: used by ``CURRICULUM_JSON``; contains pool_mix / sampling_multipliers / anchor_hints.
- ``variants.json``: this round's variant pool, read by the next round via ``--prev-round-dir``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

CURRICULUM_SCHEMA = "feedback.curriculum"
DEFAULT_MIN_CALLS = 5
DEFAULT_BASE_SHARE = 0.3   # share of base tasks (under_sampled archetypes) among newly synthesized tasks only, not the training-set mix


def load_entries(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"archetype file must be a non-empty JSON array: {path}")
    entries = []
    for item in raw:
        entry = dict(item)
        entries.append(entry)
    return entries


def split_pools(entries: Sequence[Mapping[str, Any]]) -> tuple[list[dict], list[dict]]:
    base = [dict(e) for e in entries if (e.get("pool") or "base") == "base"]
    variants = [dict(e) for e in entries if (e.get("pool") or "base") == "variant"]
    return base, variants


def load_prev_state(round_dir: Path | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Read the previous round's variants.json -> (new dimensions promoted to the base pool,
    variants still attached to a parent family).

    A new_dimension extends the diagnosis space: from the next round on it is a base pool member
    (passed to Step 1). Parent-bound variants are only supply-side training prescriptions and
    never enter Step 1's candidate pool.
    """
    if round_dir is None:
        return [], []
    path = Path(round_dir) / "variants.json"
    rows = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    promoted = [{**r, "pool": "base"} for r in rows if r.get("kind") == "new_dimension"]
    return promoted, [r for r in rows if r.get("kind") != "new_dimension"]


def family_map(base: Sequence[Mapping], variants: Sequence[Mapping]) -> dict[str, str]:
    """Archetype name -> owning base archetype. New dimensions (no parent) form their own family."""
    mapping = {str(e["archetype"]): str(e["archetype"]) for e in base}
    for variant in variants:
        mapping[str(variant["archetype"])] = str(variant.get("parent") or variant["archetype"])
    return mapping


def load_prev_calls(round_dir: Path | None) -> dict[str, int]:
    """Read min_distinct_calls (per-archetype minimum step count) from the previous round's curriculum.json."""
    if round_dir is None:
        return {}
    path = Path(round_dir) / "curriculum.json"
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8")).get("min_distinct_calls") or {}
    return {str(k): int(v) for k, v in raw.items() if isinstance(v, (int, float))}


def variant_entry(targeted: Mapping[str, Any], *, parent: str | None, kind: str,
                  round_id: int, world_init_hint: str, multiplier: float,
                  min_distinct_calls: int = DEFAULT_MIN_CALLS) -> dict[str, Any]:
    return {"archetype": str(targeted["archetype"]),
            "min_distinct_calls": int(min_distinct_calls),
            "archetype_desc": str(targeted["archetype_desc"]),
            "verify": str(targeted["verify"]),
            "pool": "variant", "parent": parent, "kind": kind,
            "created_round": round_id, "initial_world": world_init_hint,
            "sampling_multiplier": multiplier, "state": "active", "zero_rounds": 0}


def _atomic_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def write_round(out_dir: Path, *, round_id: int, base: Sequence[Mapping],
                variants: Sequence[Mapping], new_dimensions: Sequence[Mapping],
                anchor_hints: Mapping[str, Mapping[str, float]],
                archetype_mix: Mapping[str, float] | None = None,
                min_distinct_calls: Mapping[str, int] | None = None,
                multipliers: Mapping[str, float] | None = None,
                base_focus: Sequence[str] = (), base_share: float = DEFAULT_BASE_SHARE) -> dict[str, Path]:
    """``base`` holds the base pool plus promoted new dimensions (pool=base); ``new_dimensions``
    are incubated this round, placed in the variant pool for targeted sampling now and promoted
    from the next round on.

    ``archetype_mix``: per-archetype target share (sums to 1), used directly by the sampler when
    present; ``min_distinct_calls``: effective K per base family, written into capabilities
    entries (read during task synthesis) and stored in the curriculum (inherited by the next
    round via ``--prev-round-dir``).
    """
    multipliers = dict(multipliers or {})
    archetype_mix = {str(k): float(v) for k, v in (archetype_mix or {}).items() if v > 0}
    calls = {str(k): int(v) for k, v in (min_distinct_calls or {}).items()}
    out_dir = Path(out_dir)
    base_entries = [{**dict(e), "pool": "base",
                     "min_distinct_calls": calls.get(
                         str(e["archetype"]),
                         int(e.get("min_distinct_calls") or DEFAULT_MIN_CALLS))}
                    for e in base]
    targeted = [dict(v) for v in [*variants, *new_dimensions]]
    names = [str(e["archetype"]) for e in [*base_entries, *targeted]]
    if len(set(names)) != len(names):
        raise ValueError("duplicate archetype names across base and variant pools")
    # Pool allocation for new tasks: base tasks go only to base_focus (under-supplied) archetypes, the rest to variants
    base_names = {str(e["archetype"]) for e in base_entries}
    if archetype_mix:
        # pool_mix / base_focus are summary fields only; the actual mix is archetype_mix
        unknown = set(archetype_mix) - set(names)
        if unknown:
            raise ValueError(f"archetype_mix has unknown archetypes: {sorted(unknown)}")
        base_focus = [n for n in archetype_mix if n in base_names]
        variant_share = round(sum(w for n, w in archetype_mix.items() if n not in base_names), 4)
    focus = [n for n in base_focus if n in base_names]
    if archetype_mix:
        pass
    elif not targeted:
        variant_share = 0.0
    elif not focus:
        variant_share = 1.0
    else:
        variant_share = round(1.0 - base_share, 4)
    curriculum = {
        "schema_version": CURRICULUM_SCHEMA, "round": round_id,
        "pool_mix": {"base": round(1.0 - variant_share, 4), "variant": variant_share},
        "base_focus": focus,
        "archetype_mix": {k: round(v, 4) for k, v in archetype_mix.items()},
        "min_distinct_calls": {**calls, **{str(v["archetype"]): int(
            v.get("min_distinct_calls") or DEFAULT_MIN_CALLS) for v in targeted}},
        "sampling_multipliers": {k: round(float(v), 3) for k, v in multipliers.items()},
        "anchor_hints": {k: dict(v) for k, v in anchor_hints.items()},
        # Lineage: variant -> parent family / creation round / state, for decay, retirement and rollback
        "lineage": {str(v["archetype"]): {
            "parent": v.get("parent"), "created_round": v.get("created_round"),
            "kind": v.get("kind"), "state": v.get("state", "active")} for v in targeted},
    }
    promoted = [dict(e) for e in base if e.get("kind") == "new_dimension"]
    paths = {"capabilities": out_dir / "capabilities.json",
             "curriculum": out_dir / "curriculum.json",
             "variants": out_dir / "variants.json"}
    _atomic_write(paths["capabilities"], base_entries + targeted)
    _atomic_write(paths["curriculum"], curriculum)
    # Persist all non-original entries: parent-bound variants + this round's new dimensions + promoted new dimensions
    _atomic_write(paths["variants"], [dict(v) for v in [*variants, *new_dimensions]] + promoted)
    return paths
