"""Anchor-first MCP server selection for EvoSynth.

Coverage control first picks an anchor server by coverage gap (see
``tool_info.sample_anchor_candidates``). The LLM decides only two things: whether
the anchor works with the current persona / archetype, and which of the optional
companions to add. The LLM does not choose the anchor, so coverage-frequency
control is not diluted by LLM preferences. If the anchor is incompatible,
``compatible=False`` is returned and the caller resamples the persona.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from openai import OpenAI

from evosynth.task_gen.generation import prompt_loader, runtime
from evosynth.task_gen.generation.tool_info import (
    AnchorPick, count_knowledge_tools, pool_server_index, render_server_catalog,
)

MIN_KNOWLEDGE_TOOLS = 2


class ServerSelectionError(RuntimeError):
    """The LLM did not return a usable server selection."""


@dataclass(frozen=True)
class ServerSelection:
    anchor: str
    candidates: dict[str, list[str]]
    selected: tuple[str, ...]
    compatible: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"anchor": self.anchor,
                "candidates": {domain: list(names)
                               for domain, names in self.candidates.items()},
                "compatible": self.compatible,
                "selected": list(self.selected), "reason": self.reason}


def select_servers(*, pool: Mapping[str, Mapping[str, Any]], persona: str,
                   archetype: str, archetype_desc: str,
                   pick: AnchorPick) -> ServerSelection:
    domain_of, _ = pool_server_index(pool)
    names = list(pick.candidates())
    candidates: dict[str, list[str]] = {}
    for server in names:
        candidates.setdefault(domain_of[server], []).append(server)
    prompt = prompt_loader.render(
        "server_selection.txt", persona=persona, archetype=archetype,
        archetype_desc=archetype_desc, anchor=pick.anchor,
        servers=render_server_catalog(pool, names))
    allowed = set(names)

    def validate(payload: dict[str, Any]) -> ServerSelection:
        compatible = payload.get("compatible")
        if not isinstance(compatible, bool):
            raise ValueError("compatible must be true or false")
        reason = str(payload.get("reason") or "").strip()
        if not reason:
            raise ValueError("reason must be a non-empty string")
        raw = payload.get("servers")
        if not isinstance(raw, list):
            raise ValueError("servers must be a list")
        if not compatible:
            return ServerSelection(pick.anchor, candidates, (), False, reason)
        chosen: list[str] = []
        for item in raw:
            name = str(item).strip()
            if name not in allowed:
                raise ValueError(f"server {name!r} is not in the server list")
            if name not in chosen:
                chosen.append(name)
        if pick.anchor not in chosen:
            raise ValueError(
                f"servers must include the anchor {pick.anchor!r} when compatible; "
                "set compatible to false if the anchor cannot be used")
        if count_knowledge_tools(pool, chosen) < MIN_KNOWLEDGE_TOOLS:
            raise ValueError(
                f"selected servers offer fewer than {MIN_KNOWLEDGE_TOOLS} functions; "
                "add companion servers")
        return ServerSelection(pick.anchor, candidates, tuple(chosen), True, reason)

    config = runtime.runtime_config()
    client = OpenAI(base_url=config.agent_base_url,
                    api_key=runtime._evosynth_agent_key(),
                    timeout=600, max_retries=0)
    state: dict[str, Any] = {}
    try:
        return runtime._run_json_stage(
            client=client, prompt=prompt, stage="server_selection",
            validator=validate, state=state, temperature=0.3, max_attempts=3)
    except (TimeoutError, runtime._ModelInfrastructureError):
        raise
    except ValueError as exc:
        raise ServerSelectionError(str(exc)) from exc


__all__ = ["ServerSelection", "ServerSelectionError", "select_servers"]
