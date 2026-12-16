"""Archetype sampling and distribution control for open-knowledge domains.

Task type is determined solely by the archetype. Archetypes are not hard-coded or
tied to a domain: the caller passes an archetype JSON file (same shape as the
capability_split output), and sampling draws from the full catalog weighted by
coverage.

The sampler does not pre-generate a user-goal contract. Evidence topology is
computed from actual runtime dependencies after execution, rather than from
possible edges in a tool graph.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Mapping
from evosynth.task_gen.generation.tool_info import (
    AnchorPick,
    sample_anchor_candidates,
)
from evosynth.task_gen.common.distribution import (
    load_curriculum_biases,
    weighted_pick,
)

try:  # Cross-process write lock for concurrent batch generation
    from filelock import FileLock
except ImportError:  # pragma: no cover
    FileLock = None

DEFAULT_MIN_DISTINCT_CALLS = 5
MIN_DISTINCT_CALLS_FLOOR = 3


def load_archetypes(path: Path) -> dict[str, dict]:
    """Load a capability_split-style archetype JSON array.

    Each entry uses ``archetype``, ``archetype_desc`` and ``verify``. Returns ``{name: {"desc", "verify"}}`` for lookup during sampling and world construction.
    """
    source = Path(path)
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read archetype file {source}: {exc}") from exc
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"archetype file must be a non-empty JSON array: {source}")
    catalog: dict[str, dict[str, str]] = {}
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"archetype entry {index} is not an object: {source}")
        name = str(item.get("archetype") or "").strip()
        desc = str(item.get("archetype_desc") or item.get("desc") or "").strip()
        verify = str(item.get("verify") or "").strip()
        if not name or not desc:
            raise ValueError(
                f"archetype entry {index} missing archetype or archetype_desc: {source}")
        if name in catalog:
            raise ValueError(f"duplicate archetype {name!r}: {source}")
        # pool / initial_world are written by feedback: pool=base|variant; initial_world is a
        # structural hint for the World Initializer (read via archetype_initial_world).
        try:
            min_calls = int(item.get("min_distinct_calls") or DEFAULT_MIN_DISTINCT_CALLS)
        except (TypeError, ValueError):
            min_calls = DEFAULT_MIN_DISTINCT_CALLS
        catalog[name] = {
            "desc": desc, "verify": verify,
            "pool": str(item.get("pool") or "base").strip() or "base",
            "initial_world": str(
                item.get("initial_world") or item.get("world_init_hint") or "").strip(),
            # K in the research prompt's "at least K distinct successful tool calls"; tuned per
            # archetype by feedback based on Teacher Acc. Default 5, minimum 3.
            "min_distinct_calls": max(MIN_DISTINCT_CALLS_FLOOR, min_calls)}
    return catalog


# Count axes in coverage.json.
# Axes that drive sampling count only what published tasks actually use (rejected tasks are not counted):
#   archetype / domain / server / tool_fn (tool_fn is deduplicated per task and counts tasks)
#   server_anchored / server_anchor_realized: how many times a server was an anchor and how many
#   of those were actually used by the task; identifies servers that are often anchors but never produce tasks.
# The following three are diagnostic only and do not affect sampling weights:
#   server_offered (exposure) / server_picked (selected by the LLM) / server_vetoed (anchor rejected
#   as incompatible with the persona).
COUNT_AXES = ("archetype", "domain", "server", "tool_fn",
              "server_anchored", "server_anchor_realized",
              "server_offered", "server_picked", "server_vetoed")
PENDING_AXES = ("archetype", "domain", "server")
# A server anchored this many times without ever being used is considered stalled and is down-weighted.
ANCHOR_STALL_LIMIT = 6
# Inverse-frequency exponent for the archetype axis. Tasks in one world share an archetype and
# pass rates differ across archetypes, so alpha=1 corrects too weakly and published counts drift
# far apart; this axis uses a larger value. Domain / server / tool axes keep the constructor alpha.
ARCHETYPE_ALPHA = 3.0


def _load_pool_curriculum(path) -> tuple[dict, dict, dict, list]:
    """Read the pool fields of feedback.curriculum; any error silently yields empty values."""
    if not path or not os.path.exists(path):
        return {}, {}, {}, []
    try:
        data = json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        return {}, {}, {}, []
    if not isinstance(data, dict) or data.get("schema_version") != "feedback.curriculum":
        return {}, {}, {}, []
    mix = data.get("pool_mix") if isinstance(data.get("pool_mix"), dict) else {}
    multipliers = {str(k): float(v) for k, v in (data.get("sampling_multipliers") or {}).items()
                   if isinstance(v, (int, float)) and v > 0}
    hints = {str(a): {str(s): float(w) for s, w in h.items() if isinstance(w, (int, float)) and w > 0}
             for a, h in (data.get("anchor_hints") or {}).items() if isinstance(h, dict)}
    focus = [str(n) for n in (data.get("base_focus") or [])]
    return mix, multipliers, hints, focus


def _load_archetype_mix(path) -> dict[str, float]:
    """Read the curriculum's per-archetype target shares ``archetype_mix``; empty if absent."""
    if not path or not os.path.exists(path):
        return {}
    try:
        data = json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("schema_version") != "feedback.curriculum":
        return {}
    raw = data.get("archetype_mix")
    if not isinstance(raw, dict):
        return {}
    return {str(k): float(v) for k, v in raw.items()
            if isinstance(v, (int, float)) and v > 0}


class OpenDistributionController:
    """Task-generation sampler driven by quotas and inverse coverage frequency.

    Coverage control uses counts of what published tasks actually use. Servers are
    chosen by first picking an anchor by coverage gap, then letting the LLM judge
    whether it is compatible with the persona.

    Curriculum biases (EvoSynth feedback loop): the CURRICULUM_JSON environment
    variable points to the compiled feedback output; sampling_biases are loaded entry
    by entry (max for the same axis/value), and sampling uses a lambda=0.3 uniform
    floor (bias ignored with 30% probability). Without a curriculum no extra rng
    draws are consumed, so the sampling stream is unchanged; only biased axes use one
    extra rng.random() draw. The curriculum loads biases only for the archetype axis.
    """

    def __init__(self, state_path: Path, archetypes: Mapping[str, Mapping[str, str]],
                 alpha: float = 1.0, archetype_alpha: float = ARCHETYPE_ALPHA):
        if not archetypes:
            raise ValueError("evosynth sampling requires a non-empty archetype catalog")
        self.archetypes = {
            str(name): {"desc": str(config.get("desc") or ""),
                        "verify": str(config.get("verify") or ""),
                        "pool": str(config.get("pool") or "base")}
            for name, config in archetypes.items()
        }
        self.path = Path(state_path)
        self.alpha = alpha
        self.archetype_alpha = archetype_alpha
        self.counts = {axis: {} for axis in COUNT_AXES}
        if self.path.exists():
            self.counts = json.load(open(self.path))
        self.counts.pop("tier", None)
        for axis in COUNT_AXES:
            self.counts.setdefault(axis, {})
        # In-flight reservations: amounts already drawn whose tasks are not yet published or rejected.
        # Kept in memory only; added to published counts during sampling so concurrent groups do not
        # all pile onto the same gap.
        self.pending: dict[str, dict[str, int]] = {
            axis: {} for axis in PENDING_AXES}
        # Concurrent batch generation: record the baseline at load time; save merges only the delta into the on-disk version
        self._baseline = json.loads(json.dumps(self.counts))

        # Curriculum biases (missing file or env var -> empty biases, silent fallback).
        curriculum_path = os.environ.get("CURRICULUM_JSON")
        self.biases = load_curriculum_biases(
            curriculum_path,
            ("archetype",),
        )
        # feedback.curriculum: pool_mix / sampling_multipliers / anchor_hints.
        # All empty when the file is missing or has a different schema, leaving the sampling stream unchanged.
        self.pool_mix, self.multipliers, self.anchor_hints, self.base_focus = _load_pool_curriculum(
            curriculum_path)
        self.archetype_mix = _load_archetype_mix(curriculum_path)
        self.quota: dict[str, int] = {}

    def set_quota(self, quota: Mapping[str, int]) -> None:
        """Set this run's per-archetype publish quota (only values > 0 are kept)."""
        unknown = sorted(n for n in quota if n not in self.archetypes)
        if unknown:
            raise ValueError(f"archetype quota names not in capabilities: {unknown}")
        self.quota = {str(n): int(q) for n, q in quota.items() if int(q) > 0}

    def _effective(self, axis: str) -> dict[str, int]:
        """Published counts plus in-flight reservations, used as ``used`` during sampling."""
        merged = dict(self.counts.get(axis, {}))
        for key, value in self.pending.get(axis, {}).items():
            merged[key] = merged.get(key, 0) + value
        return merged

    def _reserve(self, axis: str, key: str, units: int) -> None:
        bucket = self.pending[axis]
        bucket[key] = bucket.get(key, 0) + units

    def _release(self, axis: str, key: str, units: int) -> None:
        bucket = self.pending[axis]
        left = bucket.get(key, 0) - units
        if left > 0:
            bucket[key] = left
        else:
            bucket.pop(key, None)

    def _bump(self, axis: str, key: str, units: int = 1) -> None:
        bucket = self.counts.setdefault(axis, {})
        bucket[key] = bucket.get(key, 0) + units

    def _pick(self, rng, axis, options: dict[str, float]) -> str:
        return weighted_pick(
            rng,
            options,
            used=self._effective(axis),
            biases=self.biases.get(axis),
            alpha=self.archetype_alpha if axis == "archetype" else self.alpha,
        )

    def _choose_archetype(self, rng) -> str:
        """Two-track base / variant pools: pick a pool by pool_mix, then pick within it by multiplier x inverse frequency.

        No extra rng draws are consumed when there are no variants or no pool_mix.
        """
        names = list(self.archetypes)
        # Strict quota (used by the fill_quota loop): draw only from buckets where quota - published - in-flight
        # is still positive, weighted by the remainder. If in-flight reservations fill every bucket before
        # publishing, fall back to quota - published so gaps are refilled if in-flight tasks fail.
        if self.quota:
            published = self.counts.get("archetype", {})
            pending = self.pending.get("archetype", {})
            open_net = {n: q - published.get(n, 0) - pending.get(n, 0)
                        for n, q in self.quota.items() if n in self.archetypes}
            cand = {n: v for n, v in open_net.items() if v > 0}
            if not cand:
                cand = {n: q - published.get(n, 0) for n, q in self.quota.items()
                        if n in self.archetypes and q - published.get(n, 0) > 0}
            if cand:
                point = rng.random() * sum(cand.values())
                acc = 0.0
                for name, weight in cand.items():
                    acc += weight
                    if point < acc:
                        return name
                return next(reversed(cand))
        # Per-archetype target shares (feedback's base/variant split): when present, draw directly by share
        # without inverse frequency; otherwise the alpha=3 correction would flatten ratios such as 30:70.
        mix = {n: w for n, w in self.archetype_mix.items() if n in self.archetypes}
        if mix:
            total = sum(mix.values())
            point = rng.random() * total
            acc = 0.0
            for name, weight in mix.items():
                acc += weight
                if point < acc:
                    return name
            return next(reversed(mix))
        variants = [n for n in names if self.archetypes[n].get("pool") == "variant"]
        bases = [n for n in names if n not in variants]
        # The base pool synthesizes only archetypes flagged as under-supplied (base_focus); no restriction if none are flagged
        focus = [n for n in bases if n in set(self.base_focus)]
        if focus:
            bases = focus
        if variants and self.pool_mix:
            variant_share = float(self.pool_mix.get("variant", 0.0))
            if variant_share >= 1.0:
                names = variants
            elif variant_share <= 0.0:
                names = bases
            else:
                names = variants if rng.random() < variant_share else bases
        else:
            names = bases + variants if not focus else bases
        return self._pick(rng, "archetype",
                          {name: self.multipliers.get(name, 1.0) for name in names})

    def sample_archetype(self, seed: int, units: int = 0) -> str:
        """Draw an archetype before server selection.

        With ``units > 0``, reserve ``units`` in-flight slots for this archetype (one per
        pending task), later settled via ``settle``; coverage is counted only when a task
        is published. ``units == 0`` neither reserves nor counts (dry run only).

        Uses the first draw of the same ``random.Random(seed)`` as ``sample_tool_spec``,
        so the result is identical for the same seed and coverage state.
        """
        rng = random.Random(seed)
        archetype = self._choose_archetype(rng)
        if units > 0:
            self._reserve("archetype", archetype, units)
        return archetype

    def stalled_servers(self) -> set[str]:
        """Servers repeatedly used as anchors that rarely yield tasks; down-weighted during sampling."""
        anchored = self.counts.get("server_anchored", {})
        realized = self.counts.get("server_anchor_realized", {})
        return {server for server, n in anchored.items()
                if n - realized.get(server, 0) >= ANCHOR_STALL_LIMIT
                and realized.get(server, 0) * 4 < n}

    def sample_anchor(self, pool, seed: int, units: int = 1,
                      companions: int = 3, archetype: str | None = None) -> AnchorPick:
        """Pick an anchor server and optional companions by coverage gap, reserving ``units`` in-flight slots.

        The reservation is recorded on both the anchor's domain and server, so other
        concurrent groups in the same batch see these gaps as being filled and target others.
        """
        pick = sample_anchor_candidates(
            pool, seed,
            tool_counts=self.counts.get("tool_fn", {}),
            domain_counts=self._effective("domain"),
            server_pending=self.pending["server"],
            stalled=self.stalled_servers(),
            companions=companions,
            alpha=self.alpha,
            server_bias=self.anchor_hints.get(archetype or ""),
        )
        self._reserve("domain", pick.domain, units)
        self._reserve("server", pick.anchor, units)
        for server in pick.candidates():
            self._bump("server_offered", server)
        return pick

    def release_anchor(self, pick: AnchorPick, units: int = 1) -> None:
        """Release an anchor reservation (e.g. when the persona vetoes it and a new anchor is drawn); coverage is not counted."""
        self._release("domain", pick.domain, units)
        self._release("server", pick.anchor, units)

    def note_veto(self, anchor: str) -> None:
        self._bump("server_vetoed", anchor)

    def note_picked(self, servers) -> None:
        for server in dict.fromkeys(str(s) for s in servers):
            self._bump("server_picked", server)

    def settle(self, *, archetype: str | None, pick: AnchorPick | None,
               published: bool, tools=(), server_of_tool: Mapping[str, str] | None = None,
               domain_of_server: Mapping[str, str] | None = None) -> None:
        """Settle a task's in-flight reservations; only when ``published`` are actually used amounts counted in coverage.

        ``tools`` are the knowledge-tool public_names in the task's reference calls, each
        counted once per task. Servers / domains are derived from these tools, so counts
        reflect what the task actually used rather than what was offered.
        """
        if archetype is not None:
            self._release("archetype", archetype, 1)
        if pick is not None:
            self._release("domain", pick.domain, 1)
            self._release("server", pick.anchor, 1)
            self._bump("server_anchored", pick.anchor)
        if not published:
            return
        if archetype is not None:
            self._bump("archetype", archetype)
        used_tools = list(dict.fromkeys(str(t) for t in tools))
        used_servers: dict[str, None] = {}
        for tool in used_tools:
            self._bump("tool_fn", tool)
            server = (server_of_tool or {}).get(tool)
            if server:
                used_servers[server] = None
        for server in used_servers:
            self._bump("server", server)
        for domain in dict.fromkeys(
                (domain_of_server or {}).get(s) for s in used_servers):
            if domain:
                self._bump("domain", domain)
        if pick is not None and pick.anchor in used_servers:
            self._bump("server_anchor_realized", pick.anchor)

    def sample_tool_spec(self, seed: int, domain: str, capabilities,
                         archetype: str | None = None) -> dict:
        """Sample an open-domain ``SynthSpec``.

        ``capabilities`` is the set of available knowledge capabilities; it only bounds
        which tools may serve as starting points and archetype feasibility. Final-answer
        fields and call order are never sampled. If ``archetype`` was drawn beforehand by
        the caller (see ``sample_archetype``), it is used directly and coverage is not
        counted again.
        """
        rng = random.Random(seed)
        # The tool declaration only bounds available capabilities; no fixed function chain is generated.
        knowledge = list(capabilities)
        if not knowledge:
            raise ValueError("open domain has no knowledge capabilities")
        if len(knowledge) < 2:
            raise ValueError(
                "highest-difficulty EvoSynth tasks require at least two knowledge tools")
        presampled = archetype is not None
        if presampled:
            if archetype not in self.archetypes:
                raise ValueError(f"unknown archetype: {archetype}")
        else:
            archetype = self._choose_archetype(rng)

        # The seed fixes only the starting point (which capabilities are available); the research
        # agent discovers which path leads to the answer by exploring the world. Pinning the answer
        # to a single (tool, field) would reduce the task to a field lookup and squeeze out
        # cross-condition / cross-tool reasoning. The research agent sees all knowledge tools in the domain.
        connected_tools = [tool.public_name for tool in knowledge]

        spec = {
            "environment": domain,
            "archetype": archetype,
            "archetype_desc": self.archetypes[archetype]["desc"],
            # No specific functions or call order are preselected; at least two knowledge capabilities must be available.
            # Non-knowledge tools such as calculate/calculator are removed before compilation.
            "target_tools": (2, len(knowledge)),
            # All knowledge tools in the domain; both the research agent and world construction see this full set.
            "connected_tools": connected_tools,
        }
        # Callers that draw the archetype here (dry runs, etc.) count it immediately.
        # Archetypes pre-drawn by sample_archetype go through settle and are counted after publishing.
        if not presampled:
            self._bump("archetype", archetype)
        return spec

    def save(self) -> None:
        """Concurrency-safe save: filelock mutual exclusion + delta merge (delta = counts added by this process) + atomic replace."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if FileLock is not None:
            with FileLock(str(self.path) + ".lock", timeout=120):
                self._merge_and_write()
        else:
            self._merge_and_write()

    def _merge_and_write(self) -> None:
        merged = self.counts
        if self.path.exists():
            try:
                disk = json.load(open(self.path))
            except (json.JSONDecodeError, OSError):
                disk = None
            if disk is not None:
                merged = disk
                merged.pop("tier", None)
                for axis, cnt in self.counts.items():
                    base_axis = self._baseline.get(axis, {})
                    dst = merged.setdefault(axis, {})
                    for k, v in cnt.items():
                        delta = v - base_axis.get(k, 0)
                        if delta > 0:
                            dst[k] = dst.get(k, 0) + delta
        tmp = f"{self.path}.tmp{os.getpid()}"
        json.dump(merged, open(tmp, "w"), ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)
        # Reset the baseline: the merged on-disk state becomes the new baseline (repeated saves in one process do not double-count)
        self.counts = json.loads(json.dumps(merged))
        self._baseline = json.loads(json.dumps(merged))

    def report(self) -> str:
        lines = []
        for axis, cnt in self.counts.items():
            total = sum(cnt.values()) or 1
            lines.append(f"  {axis}: " + ", ".join(
                f"{k}:{v}({v/total:.0%})" for k, v in sorted(cnt.items(), key=lambda x: -x[1])))
        return "\n".join(lines)
