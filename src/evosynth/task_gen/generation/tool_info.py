"""Compile arbitrary ``tool_info`` into a declarative open-domain tool table.

This module only interprets tool declarations; it contains no tool-name recipes for
map, finance, search or medical domains. Grouping of domains into servers is supplied
by the caller; task type, complexity and call paths are decided by the shared
``SynthesisSpec``, the distribution controller and the research agent.

Input may use the common OpenAI tool-schema format or the project's internal
registry format:

``{server: [{type: function, function: {...}}]}``
``{servers: {server: {tools: [...]}}}``
``{domain: {server: [{type: function, function: {...}}]}}``
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import json
from pathlib import Path
import random
import re
from typing import Any, Iterable, Mapping, Sequence

from evosynth.task_gen.common.distribution import weighted_pick


_NON_KNOWLEDGE_NAMES = {"calculate", "calculator"}
_REASONING_NAMES = {"think", "reason", "reflect", "plan"}


def dumps_compact(value: Any) -> str:
    """Single-line JSON for compiled output: machine-readable without wasting prompt or file newlines."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False)


def _slug(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value)).strip("_")
    return text or "tool"


def _tool_kind(name: str, description: str, parameters: Mapping[str, Any]) -> str:
    name_lower = name.casefold()
    lowered = f"{name} {description}".casefold()
    if name_lower in _REASONING_NAMES:
        return "reasoning"
    # The function name is more reliable than cross-references in long descriptions. For example,
    # fetch descriptions often mention "search result", which must not classify fetch as search.
    if any(token in name_lower for token in ("search", "finder", "lookup")):
        return "search"
    if any(token in name_lower for token in ("fetch", "getter", "detail", "read")):
        return "detail"
    if any(token in lowered for token in ("search", "find ", "lookup", "query")):
        return "search"
    if any(token in lowered for token in ("fetch", "getter", "get detail", "retrieve", "read ")):
        return "detail"
    if any(token in lowered for token in ("predict", "estimate", "score")):
        return "derive"
    required = set(parameters.get("required") or ())
    if required:
        return "detail"
    return "lookup"


@dataclass(frozen=True)
class CompiledTool:
    domain: str
    server: str
    name: str
    public_name: str
    description: str
    parameters: Mapping[str, Any]
    output_schema: Any
    kind: str

    @property
    def tool_id(self) -> str:
        return f"{self.server}/{self.name}"

    @property
    def knowledge(self) -> bool:
        return self.kind != "reasoning"

    def public_schema(self) -> dict[str, Any]:
        return {"type": "function", "function": {
            "name": self.public_name,
            "description": self.description or self.name,
            "parameters": copy.deepcopy(dict(self.parameters)),
        }}

    def registry_record(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description,
                "parameters": copy.deepcopy(dict(self.parameters)),
                "output_schema": copy.deepcopy(self.output_schema)}


@dataclass(frozen=True)
class CompiledOpenDomain:
    name: str
    tools: tuple[CompiledTool, ...]
    registry: Mapping[str, Any]

    @property
    def servers(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(tool.server for tool in self.tools))

    @property
    def knowledge_tools(self) -> tuple[CompiledTool, ...]:
        return tuple(tool for tool in self.tools if tool.knowledge)

    def public_schemas(self, selected: Iterable[str] | None = None) -> list[dict[str, Any]]:
        chosen = set(selected or ())
        tools = self.tools if not chosen else tuple(
            tool for tool in self.tools if tool.public_name in chosen or tool.tool_id in chosen)
        return [tool.public_schema() for tool in tools]

    def by_public_name(self, name: str) -> CompiledTool:
        matches = [tool for tool in self.tools if tool.public_name == name]
        if len(matches) != 1:
            raise KeyError(f"unknown or ambiguous public tool: {name}")
        return matches[0]

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "servers": list(self.servers),
                "tools": [{"tool_id": tool.tool_id, "public_name": tool.public_name,
                           "kind": tool.kind}
                          for tool in self.tools]}


def _tool_entries(record: Any) -> list[Any] | None:
    """Return a tool list when ``record`` is one server, not a domain group."""
    if isinstance(record, list):
        return record
    if isinstance(record, Mapping):
        tools = record.get("tools")
        if isinstance(tools, list):
            return tools
    return None


def _iter_server_records(raw: Mapping[str, Any]) -> Iterable[tuple[str, list[Any]]]:
    """Yield ``(server, tool entries)`` for flat pools and domain-grouped pools.

    A domain group is ``{domain: {server: [tools...]}}``. Server names stay the
    inner keys, so a category label is never treated as an MCP server.
    """
    body = raw.get("servers") if isinstance(raw.get("servers"), Mapping) else raw
    if not isinstance(body, Mapping):
        return
    for key, record in body.items():
        if str(key) in {"metadata", "version"}:
            continue
        entries = _tool_entries(record)
        if entries is not None:
            if entries:
                yield str(key), entries
            continue
        if not isinstance(record, Mapping):
            continue
        for server, inner in record.items():
            inner_entries = _tool_entries(inner)
            if inner_entries:
                yield str(server), inner_entries


def _iter_source(raw: Mapping[str, Any], selected_servers: Sequence[str] | None
                 ) -> Iterable[tuple[str, Mapping[str, Any]]]:
    selected = set(selected_servers or ())
    for server, entries in _iter_server_records(raw):
        if selected and server not in selected:
            continue
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            function = entry.get("function") if isinstance(entry.get("function"), Mapping) else entry
            if function.get("name"):
                yield server, function


def _infer_domain(path_or_raw: str | Path | Mapping[str, Any]) -> str:
    """Infer a label when callers provide only ``tool_info``.

    The label is metadata used in task IDs and manifests; it never selects a
    tool recipe.  A file stem is preferred for reproducibility, while an
    in-memory registry falls back to its first server key.
    """
    if isinstance(path_or_raw, (str, Path)):
        stem = Path(path_or_raw).stem.strip()
        if stem:
            return stem
    if isinstance(path_or_raw, Mapping):
        servers = list_mcp_servers(path_or_raw)
        if servers:
            return servers[0]
    return "open_domain"


def list_mcp_servers(path_or_raw: str | Path | Mapping[str, Any]) -> list[str]:
    """List MCP servers with tool declarations in file order."""
    if isinstance(path_or_raw, Mapping):
        raw = path_or_raw
    else:
        raw = json.loads(Path(path_or_raw).read_text(encoding="utf-8"))
    return [server for server, _entries in _iter_server_records(raw)]


def load_mcp_pool(path: str | Path) -> dict[str, dict[str, list[Any]]]:
    """Load an MCP pool of the form ``{domain: {server: [tool, ...]}}``. Server names must be unique across the pool."""
    source = Path(path)
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read mcp pool {source}: {exc}") from exc
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError(f"mcp pool must be a non-empty JSON object: {source}")
    pool: dict[str, dict[str, list[Any]]] = {}
    seen: dict[str, str] = {}
    for domain, group in raw.items():
        if not isinstance(group, Mapping):
            raise ValueError(
                f"mcp pool domain {domain!r} must map server names to tool lists: {source}")
        pool[str(domain)] = {}
        for server, record in group.items():
            entries = _tool_entries(record)
            if entries is None:
                raise ValueError(f"mcp pool server {domain}/{server} has no tool list: {source}")
            if str(server) in seen:
                raise ValueError(
                    f"mcp pool server {server!r} appears in both "
                    f"{seen[str(server)]!r} and {domain!r}: {source}")
            seen[str(server)] = str(domain)
            pool[str(domain)][str(server)] = entries
    return pool


def _function_of(entry: Any) -> Mapping[str, Any]:
    if isinstance(entry, Mapping):
        function = entry.get("function")
        return function if isinstance(function, Mapping) else entry
    return {}


def _knowledge_functions(entries: Iterable[Any]) -> list[Mapping[str, Any]]:
    out = []
    for entry in entries:
        function = _function_of(entry)
        name = str(function.get("name") or "")
        if not name or name.casefold() in _NON_KNOWLEDGE_NAMES \
                or name.casefold() in _REASONING_NAMES:
            continue
        out.append(function)
    return out


def sample_pool_servers(pool: Mapping[str, Mapping[str, Any]], seed: int,
                        per_domain: int = 3, *,
                        used: Mapping[str, int] | None = None,
                        alpha: float = 1.0) -> dict[str, list[str]]:
    """Sample ``per_domain`` servers per domain (all if fewer are available).

    Only servers with knowledge tools are eligible; results are reproducible for the
    same seed and ``used``.

    When ``used`` is ``None``, ``per_domain`` servers are drawn uniformly at random
    within each domain.

    When ``used`` is ``{server: times used}``, sampling is frequency-controlled and
    **global across domains**: the total number of candidates is still
    ``per_domain x number of domains with knowledge servers``, but servers are drawn
    one by one without replacement from all servers, each weighted
    ``1 / (1 + used) ** alpha`` so less-used servers are preferred (the same mechanism
    as archetype inverse-coverage weighting). This prevents domains with few servers
    from being picked repeatedly just because each domain yields a fixed per_domain
    candidates. Servers missing from ``used`` count as 0. The result is still grouped
    by domain, preserving pool order.
    """
    if per_domain < 1:
        raise ValueError("per_domain must be positive")
    eligible_by_domain: dict[str, list[str]] = {}
    for domain, group in pool.items():
        eligible = [str(server) for server, entries in group.items()
                    if _knowledge_functions(entries)]
        if eligible:
            eligible_by_domain[str(domain)] = eligible
    if used is None:
        return {
            domain: random.Random(f"{seed}:{domain}").sample(
                eligible, min(per_domain, len(eligible)))
            for domain, eligible in eligible_by_domain.items()}

    remaining: dict[str, float] = {}
    domain_of: dict[str, str] = {}
    for domain, eligible in eligible_by_domain.items():
        for name in eligible:
            remaining.setdefault(name, 1.0)
            domain_of.setdefault(name, domain)
    take = min(per_domain * len(eligible_by_domain), len(remaining))
    rng = random.Random(f"{seed}:global")
    chosen: set[str] = set()
    for _ in range(take):
        pick = weighted_pick(rng, remaining, used=used, alpha=alpha)
        chosen.add(pick)
        del remaining[pick]
    sampled: dict[str, list[str]] = {}
    for domain, eligible in eligible_by_domain.items():
        group = [name for name in eligible if name in chosen and domain_of[name] == domain]
        if group:
            sampled[domain] = group
    return sampled


STALL_FACTOR = 0.1


@dataclass(frozen=True)
class AnchorPick:
    """Anchor server and optional companions produced by one sampling step.

    ``anchor`` is the server this group must cover (chosen by coverage gap, not by the
    LLM); ``companions`` are optional partners, any subset of which the LLM may use.
    """

    anchor: str
    domain: str
    companions: tuple[str, ...]

    def candidates(self) -> tuple[str, ...]:
        return (self.anchor, *self.companions)


def pool_server_index(pool: Mapping[str, Mapping[str, Any]]) -> tuple[
        dict[str, str], dict[str, list[str]]]:
    """Return ``(domain_of, tools_of)`` for servers with knowledge tools only.

    ``tools_of[server]`` lists the public_names of the server's knowledge tools, matching
    the names produced by ``compile_tool_info`` so they align with ``tool_fn`` in coverage.
    """
    domain_of: dict[str, str] = {}
    tools_of: dict[str, list[str]] = {}
    for domain, group in pool.items():
        for server, entries in group.items():
            functions = _knowledge_functions(entries)
            if not functions:
                continue
            domain_of[str(server)] = str(domain)
            tools_of[str(server)] = [
                f"{_slug(str(server))}__{_slug(str(fn['name']))}" for fn in functions]
    return domain_of, tools_of


def _draw(rng: random.Random, weights: Mapping[str, float]) -> str:
    total = sum(weights.values())
    target = rng.random() * total
    accumulated = 0.0
    for key, weight in weights.items():
        accumulated += weight
        if target <= accumulated:
            return key
    return list(weights)[-1]


def sample_anchor_candidates(
        pool: Mapping[str, Mapping[str, Any]], seed: int, *,
        tool_counts: Mapping[str, int],
        domain_counts: Mapping[str, int],
        server_pending: Mapping[str, int] | None = None,
        stalled: Iterable[str] = (),
        companions: int = 3,
        alpha: float = 1.0,
        server_bias: Mapping[str, float] | None = None) -> AnchorPick:
    """Pick an anchor server by coverage gap, plus several optional companions.

    Two levels, each weighted by target share x inverse frequency of current coverage:

    1. domain: target share proportional to ``sqrt(number of knowledge tools in the domain)``,
       weight ``sqrt(T_d) / (1 + domain_counts[d]) ** alpha``. The square root gives
       tool-rich domains a larger share without scaling linearly and swamping small domains.
    2. server within the domain: weight ``sqrt(n_tools) x mean tool gap / (1 + pending)``,
       where the mean tool gap is the mean of ``1 / (1 + tool_counts[t]) ** alpha`` over
       the server's tools. Driving by tool coverage rather than server selection count
       keeps tool-rich servers from being diluted.

    ``tool_counts`` and ``domain_counts`` should be published-task counts (callers may add
    in-flight reservations). ``server_pending`` holds in-flight reservations. Servers in
    ``stalled`` have their weight multiplied by ``STALL_FACTOR``: they were repeatedly
    anchors without producing tasks and should not consume the sampling budget.

    Companions are drawn without replacement from the remaining servers, across domains,
    using the same weights. Results are reproducible for the same ``seed`` and counts.
    """
    if companions < 0:
        raise ValueError("companions must be non-negative")
    domain_of, tools_of = pool_server_index(pool)
    if not domain_of:
        raise ValueError("mcp pool has no server with knowledge tools")
    pending = server_pending or {}
    stalled_set = set(stalled)
    rng = random.Random(f"{seed}:anchor")

    def server_weight(server: str) -> float:
        tools = tools_of[server]
        gap = sum(1.0 / (1 + tool_counts.get(tool, 0)) ** alpha
                  for tool in tools) / len(tools)
        weight = (len(tools) ** 0.5) * gap / (1 + pending.get(server, 0)) ** alpha
        weight *= (server_bias or {}).get(server, 1.0)  # anchor-compatibility preference from feedback
        return weight * (STALL_FACTOR if server in stalled_set else 1.0)

    servers_by_domain: dict[str, list[str]] = {}
    for server, domain in domain_of.items():
        servers_by_domain.setdefault(domain, []).append(server)
    domain_weight = {
        domain: (sum(len(tools_of[s]) for s in servers) ** 0.5)
        / (1 + domain_counts.get(domain, 0)) ** alpha
        for domain, servers in servers_by_domain.items()}
    domain = _draw(rng, domain_weight)
    anchor = _draw(rng, {s: server_weight(s) for s in servers_by_domain[domain]})

    rest = {s: server_weight(s) for s in domain_of if s != anchor}
    chosen: list[str] = []
    for _ in range(min(companions, len(rest))):
        pick = _draw(rng, rest)
        chosen.append(pick)
        del rest[pick]
    return AnchorPick(anchor=anchor, domain=domain, companions=tuple(chosen))


def _brief_description(text: Any) -> str:
    """Keep only the functional description: drop the docstring's parameter section and collapse whitespace."""
    body = re.split(r"\n\s*(?:Args|Arguments|Parameters|Params)\s*:", str(text or ""),
                    maxsplit=1)[0]
    return " ".join(body.split())


def _server_lookup(pool: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    return {str(server): entries for group in pool.values()
            for server, entries in group.items()}


def render_server_catalog(pool: Mapping[str, Mapping[str, Any]],
                          servers: Iterable[str]) -> str:
    """Render candidate servers as prompt text containing only function names and descriptions.

    ::

        Servers:
        [server]
        - function1: <desc>
        - function2: <desc>
    """
    lookup = _server_lookup(pool)
    lines = ["Servers:"]
    for server in servers:
        lines.append(f"[{server}]")
        for function in _knowledge_functions(lookup[str(server)]):
            name = str(function["name"])
            lines.append(f"- {name}: {_brief_description(function.get('description')) or name}")
    return "\n".join(lines)


def count_knowledge_tools(pool: Mapping[str, Mapping[str, Any]],
                          servers: Iterable[str]) -> int:
    lookup = _server_lookup(pool)
    return sum(len(_knowledge_functions(lookup[str(server)])) for server in servers)


def _coerce_parameter_schema(server: str, name: str, parameters: Any) -> dict[str, Any]:
    """Normalize tool parameters into a JSON Schema object.

    Some playground exports in the pool write parameters as
    ``[{name, required, type}, ...]`` instead of ``{type: object, properties}``.
    Only the declaration is transcribed; semantics of missing fields are not filled in.
    """
    if not parameters:
        return {"type": "object", "properties": {}}
    if isinstance(parameters, Mapping):
        return copy.deepcopy(dict(parameters))
    if isinstance(parameters, list):
        properties: dict[str, Any] = {}
        required: list[str] = []
        for index, item in enumerate(parameters):
            if not isinstance(item, Mapping) or not str(item.get("name") or "").strip():
                raise ValueError(
                    f"{server}/{name}: parameter[{index}] must be an object with a name")
            field = str(item["name"]).strip()
            if field in properties:
                raise ValueError(f"{server}/{name}: duplicate parameter {field}")
            prop: dict[str, Any] = {"type": str(item.get("type") or "string")}
            description = str(item.get("description") or "").strip()
            if description:
                prop["description"] = description
            properties[field] = prop
            if item.get("required") is True:
                required.append(field)
        schema: dict[str, Any] = {"type": "object", "properties": properties}
        if required:
            schema["required"] = required
        return schema
    raise ValueError(f"{server}/{name}: parameters must be an object schema")


def compile_tool_info(path_or_raw: str | Path | Mapping[str, Any], *, domain: str | None = None,
                      servers: Sequence[str] | None = None) -> CompiledOpenDomain:
    domain = str(domain or _infer_domain(path_or_raw))
    if isinstance(path_or_raw, Mapping):
        raw = copy.deepcopy(dict(path_or_raw))
    else:
        raw = json.loads(Path(path_or_raw).read_text(encoding="utf-8"))
    records = list(_iter_source(raw, servers))
    if not records:
        raise ValueError("tool_info contains no selected tools")
    tools: list[CompiledTool] = []
    for server, fn in records:
        name = str(fn["name"])
        if name.casefold() in _NON_KNOWLEDGE_NAMES:
            continue
        parameters = _coerce_parameter_schema(server, name, fn.get("parameters"))
        parameters.setdefault("type", "object")
        parameters.setdefault("properties", {})
        output_schema = copy.deepcopy(fn.get("output_schema"))
        public_name = f"{_slug(server)}__{_slug(name)}"
        description = str(fn.get("description") or "").strip()
        tools.append(CompiledTool(
            domain=domain, server=server, name=name, public_name=public_name,
            description=description, parameters=parameters, output_schema=output_schema,
            kind=_tool_kind(name, description, parameters),
        ))
    knowledge = [tool for tool in tools if tool.knowledge]
    if not knowledge:
        raise ValueError("domain has no knowledge tools after exclusions")
    registry_servers: dict[str, Any] = {}
    for server in dict.fromkeys(tool.server for tool in tools):
        server_tools = [tool.registry_record() for tool in tools if tool.server == server]
        registry_servers[server] = {"tools": server_tools, "fidelity": "schema_full",
                                    "role": "knowledge"}
    return CompiledOpenDomain(domain, tuple(tools), {"servers": registry_servers})


def write_compiled_registry(compiled: CompiledOpenDomain, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(dumps_compact(compiled.registry) + "\n", encoding="utf-8")
    return target


__all__ = ["CompiledTool", "CompiledOpenDomain", "compile_tool_info",
           "load_mcp_pool", "sample_pool_servers", "render_server_catalog",
           "count_knowledge_tools", "AnchorPick", "STALL_FACTOR",
           "pool_server_index", "sample_anchor_candidates",
           "write_compiled_registry", "dumps_compact"]
