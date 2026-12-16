"""Shared data structures, execution traces and quality gates for task generation.

Domain-specific world backends are injected through :class:`WorldBackend`; this
module records calls, computes complexity, builds task plans and runs generic
structural validation.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import copy
import json
import re
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class CallRecord:
    """Normalized record of a single backend call."""

    step: int
    tool: str
    arguments: Mapping[str, Any]
    observation: str = ""
    success: bool = True
    source: str = "execution"
    provenance: str | None = None
    # ``call_id`` and ``depends_on`` describe the real data-flow graph.  Call
    # order is deliberately not treated as dependency: two independent reads
    # remain depth one even if they happened one after another.
    call_id: str | None = None
    depends_on: tuple[str, ...] = ()
    produces: tuple[str, ...] = ()
    relevant: bool = True
    kind: str = "tool"
    # ``None`` means no per-call state snapshot was recorded and is treated
    # with success-based semantics; an explicit ``False`` can never fill
    # mutation complexity or enter the executable reference witness.
    state_changed: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "tool": self.tool,
            "arguments": copy.deepcopy(dict(self.arguments)),
            "observation": self.observation,
            "success": self.success,
            "source": self.source,
            "provenance": self.provenance,
            "call_id": self.call_id,
            "depends_on": list(self.depends_on),
            "produces": list(self.produces),
            "relevant": self.relevant,
            "kind": self.kind,
            "state_changed": self.state_changed,
        }

    @property
    def identity(self) -> str:
        return self.call_id or f"step-{self.step}"

    @property
    def is_derived(self) -> bool:
        return self.kind in {"compute", "derive", "decision"} \
            or self.provenance in {"local_compute", "derived"}


@dataclass(frozen=True)
class PersonaRef:
    """A traceable persona sample from PersonHub."""

    text: str
    line: int | None = None
    raw: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DerivationNode:
    """A domain observation, computation or decision node in the task semantic graph."""

    node_id: str
    operation: str
    inputs: tuple[str, ...] = ()
    kind: str = "derive"
    output_field: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "operation": self.operation,
            "inputs": list(self.inputs),
            "kind": self.kind,
            "output_field": self.output_field,
            "metadata": copy.deepcopy(dict(self.metadata)),
        }


@dataclass(frozen=True)
class DerivationGraph:
    """Domain-agnostic directed acyclic derivation graph.

    The graph describes how the answer is derived from world observations; it
    is not a call-order hint. Domain adapters may compile nodes into file
    changes, semantic claim expressions or local computations, but must not
    fabricate dependency edges.
    """

    nodes: tuple[DerivationNode, ...] = ()

    def validate(self) -> tuple[str, ...]:
        seen: set[str] = set()
        reasons: list[str] = []
        for node in self.nodes:
            if not node.node_id or node.node_id in seen:
                reasons.append(f"duplicate_or_empty_node:{node.node_id}")
                continue
            missing = [item for item in node.inputs if item not in seen]
            if missing:
                reasons.append(f"forward_or_missing_dependency:{node.node_id}:{','.join(missing)}")
            if node.node_id in node.inputs:
                reasons.append(f"self_dependency:{node.node_id}")
            if node.kind != "observation" and not node.inputs:
                reasons.append(f"ungrounded_derived_node:{node.node_id}")
            seen.add(node.node_id)
        return tuple(dict.fromkeys(reasons))

    @property
    def dependency_depth(self) -> int:
        depths: dict[str, int] = {}
        for node in self.nodes:
            depths[node.node_id] = 1 + max(
                (depths.get(parent, 0) for parent in node.inputs), default=0)
        return max(depths.values(), default=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": [node.to_dict() for node in self.nodes],
            "dependency_depth": self.dependency_depth,
            "validation": list(self.validate()),
        }


@dataclass(frozen=True)
class TaskPlan:
    """Task plan; domain details are kept in ``payload``."""

    task_id: str
    seed: int
    domain: str
    persona: PersonaRef
    archetype: str
    archetype_desc: str
    tier: str
    constraints: tuple[str, ...]
    target_complexity: Mapping[str, Any]
    derivation: DerivationGraph
    payload: Mapping[str, Any] = field(default_factory=dict)
    raw_spec: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "seed": self.seed,
            "domain": self.domain,
            "persona": self.persona.text,
            "persona_line": self.persona.line,
            "archetype": self.archetype,
            "archetype_desc": self.archetype_desc,
            "tier": self.tier,
            "constraints": list(self.constraints),
            "target_complexity": copy.deepcopy(dict(self.target_complexity)),
            "derivation": self.derivation.to_dict(),
            "payload": copy.deepcopy(dict(self.payload)),
            "raw_spec": copy.deepcopy(dict(self.raw_spec)),
        }


@dataclass(frozen=True)
class UserGoalContract:
    """Real user-goal contract; domain details are kept in ``payload``.

    The archetype only describes the hidden reasoning structure; public
    conditions must come from the real user goal. Constructor obligations such
    as deduplication, evidence coverage and replay consistency are kept in
    ``hidden_invariants`` and must not be read by the task-naturalization stage.

    This contract is used to deserialize task artifacts that carry it.
    Synthesis derives the public task from the sampled capability, persona,
    tool set, and materialized world.
    """

    scenario: str
    decision_or_need: str
    target_answer_semantics: str
    answer_mode: str = "observed_value"
    public_conditions: tuple[str, ...] = ()
    hidden_invariants: tuple[str, ...] = ()
    known_inputs: tuple[str, ...] = ()
    success_consequence: str = ""
    applicable_constraints: tuple[str, ...] = ()
    compatible_terminal_properties: tuple[Mapping[str, Any], ...] = ()

    def public_view(self) -> dict[str, Any]:
        """Return only information that may influence public task wording."""
        return {
            "scenario": self.scenario,
            "decision_or_need": self.decision_or_need,
            "target_answer_semantics": self.target_answer_semantics,
            "public_conditions": list(self.public_conditions),
            "known_inputs": list(self.known_inputs),
            "success_consequence": self.success_consequence,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario,
            "decision_or_need": self.decision_or_need,
            "target_answer_semantics": self.target_answer_semantics,
            "answer_mode": self.answer_mode,
            "public_conditions": list(self.public_conditions),
            "hidden_invariants": list(self.hidden_invariants),
            "known_inputs": list(self.known_inputs),
            "success_consequence": self.success_consequence,
            "applicable_constraints": list(self.applicable_constraints),
            "compatible_terminal_properties": [
                copy.deepcopy(dict(item))
                for item in self.compatible_terminal_properties
            ],
        }


@dataclass
class ExecutionTrace:
    """Serializable trace of the execution-first loop."""

    calls: list[CallRecord] = field(default_factory=list)
    conclusion: str = ""
    initial_snapshot: Any = None
    final_snapshot: Any = None

    @property
    def successful_calls(self) -> list[CallRecord]:
        return [c for c in self.calls if c.success]

    @property
    def relevant_calls(self) -> list[CallRecord]:
        return [c for c in self.calls if c.relevant]

    @property
    def relevant_successful_calls(self) -> list[CallRecord]:
        return [c for c in self.calls if c.success and c.relevant]

    @staticmethod
    def _is_mutation(call: CallRecord) -> bool:
        return call.kind == "mutation" or call.tool in {
            "write_file", "edit_file", "move_file", "delete_file",
        }

    @property
    def no_effect_mutation_calls(self) -> list[CallRecord]:
        """Successful mutation-intent calls proven not to change authority state."""
        return [c for c in self.relevant_successful_calls
                if self._is_mutation(c) and c.state_changed is False]

    @property
    def reference_calls(self) -> list[CallRecord]:
        """Executable witness calls, excluding audited no-effect mutations.

        Reads and setup calls remain because they can be necessary executable
        context.  Mutation records with ``state_changed=None`` are conservatively
        included.
        """
        return [c for c in self.relevant_successful_calls
                if not (self._is_mutation(c) and c.state_changed is False)]

    @property
    def complexity_calls(self) -> list[CallRecord]:
        """Calls allowed to contribute to complexity metrics."""
        return self.reference_calls

    @property
    def mutation_calls(self) -> list[CallRecord]:
        return [c for c in self.reference_calls if self._is_mutation(c)]

    def reference_solution(self) -> list[dict[str, Any]]:
        """Export the reference solution from real successful calls (using the pipeline field names)."""
        result: list[dict[str, Any]] = []
        for i, c in enumerate(self.reference_calls):
            item = {"step": i + 1, "tool": c.tool, "arguments": dict(c.arguments)}
            if c.call_id is not None:
                item["call_id"] = c.call_id
            if c.depends_on:
                item["depends_on"] = list(c.depends_on)
            if c.produces:
                item["produces"] = list(c.produces)
            if c.kind != "tool":
                item["kind"] = c.kind
            result.append(item)
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": [c.to_dict() for c in self.calls],
            "conclusion": self.conclusion,
            "initial_snapshot": copy.deepcopy(self.initial_snapshot),
            "final_snapshot": copy.deepcopy(self.final_snapshot),
        }

    @classmethod
    def from_call_log(cls, call_log: Iterable[Mapping[str, Any]], **kwargs: Any) -> "ExecutionTrace":
        """Build a trace from a ``call_log`` (fields: tool/args/observation/source)."""
        calls: list[CallRecord] = []
        for i, raw in enumerate(call_log, 1):
            obs = str(raw.get("observation", ""))
            state_changed = raw.get("state_changed")
            if not isinstance(state_changed, bool):
                state_changed = None
            calls.append(CallRecord(
                step=i, tool=str(raw.get("tool", "")),
                arguments=dict(raw.get("args") or raw.get("arguments") or {}),
                observation=obs,
                success=bool(raw.get("success", not obs.startswith("Error:"))),
                source=str(raw.get("source", "execution")),
                provenance=raw.get("provenance"),
                call_id=(str(raw["call_id"]) if raw.get("call_id") else None),
                depends_on=tuple(str(x) for x in raw.get("depends_on", ())),
                produces=tuple(str(x) for x in raw.get("produces", ())),
                relevant=bool(raw.get("relevant", True)),
                kind=str(raw.get("kind", "tool")),
                state_changed=state_changed))
        kwargs.pop("evidence_call_ids", None)
        return cls(calls=calls, **kwargs)


@dataclass(frozen=True)
class ComplexityMetrics:
    """Actual complexity metrics comparable across domains."""

    calls: int
    successful_calls: int
    mutations: int
    distinct_tools: int
    entities: int
    dependency_depth: int
    unique_calls: int = 0
    derived_calls: int = 0
    grounded_derived_calls: int = 0
    dependent_calls: int = 0
    knowledge_tools: int = 0
    logic_steps: int = 0
    facet_count: int = 0
    branch_count: int = 0
    derived_step_count: int = 0
    join_count: int = 0

    def to_dict(self) -> dict[str, int]:
        return {"calls": self.calls, "successful_calls": self.successful_calls,
                "mutations": self.mutations, "distinct_tools": self.distinct_tools,
                "entities": self.entities, "dependency_depth": self.dependency_depth,
                "unique_calls": self.unique_calls, "derived_calls": self.derived_calls,
                "grounded_derived_calls": self.grounded_derived_calls,
                "dependent_calls": self.dependent_calls,
                "knowledge_tools": self.knowledge_tools,
                "logic_steps": self.logic_steps, "facet_count": self.facet_count,
                "branch_count": self.branch_count,
                "derived_step_count": self.derived_step_count,
                "join_count": self.join_count}


def _entity_count(calls: Sequence[CallRecord]) -> int:
    """Conservatively estimate the entity count without relying on domain-specific field names."""
    values: set[str] = set()
    ignored = {"", "unknown", "null", "none", "true", "false"}
    for call in calls:
        # setup/noop calls may be necessary preconditions in the executable
        # witness, but they do not represent a domain entity the task actually
        # handled (e.g. helper directory state from a filesystem create_directory).
        if call.kind in {"setup", "noop"}:
            continue
        def add_selector(value: Any, prefix: str = "") -> None:
            if isinstance(value, (str, int, float)) and not isinstance(value, bool):
                text = str(value).strip().lower()
                if text not in ignored:
                    values.add(prefix + text)
            elif isinstance(value, (list, tuple, set, frozenset)):
                for item in value:
                    add_selector(item, prefix)

        def add_observed_ids(value: Any) -> None:
            if isinstance(value, Mapping):
                rid = value.get("rid") or value.get("resource_id")
                if isinstance(rid, (str, int)):
                    add_selector(rid, "resource:")
                ident = value.get("id")
                object_type = value.get("object")
                if isinstance(ident, (str, int)):
                    if isinstance(object_type, str) and object_type:
                        add_selector(f"{object_type}/{ident}", "resource:")
                    elif "/" in str(ident):
                        add_selector(ident, "resource:")
                for item in value.values():
                    add_observed_ids(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    add_observed_ids(item)

        # The WorldBackend normalizes real resource selectors into ``produces``.
        # This environment-agnostic evidence is preferred so entity counting
        # does not depend on a few argument field names such as path/symbol.
        # ``produces`` only comes from selector arguments, never body payloads,
        # so content words are not miscounted as entities.
        if call.produces:
            for selector in call.produces:
                add_selector(selector, "resource:")
            try:
                observed = json.loads(call.observation)
            except Exception:
                observed = None
            add_observed_ids(observed)
            continue

        def visit(v: Any) -> None:
            if isinstance(v, Mapping):
                for k, item in v.items():
                    key_lower = str(k).lower()
                    # Coordinates are structured entity selectors rather than
                    # ordinary scalar arguments.  Count each coordinate pair
                    # as one entity, while retaining the generic token rules
                    # for finance/search/directions domains.
                    if key_lower in {"locations", "coordinates", "points"} and isinstance(item, (list, tuple)):
                        for point in item:
                            if isinstance(point, Mapping) and {"latitude", "longitude"} <= set(point):
                                values.add("coord:" + str(point["latitude"]) + "," + str(point["longitude"]))
                            else:
                                visit(point)
                        continue
                    if {"latitude", "longitude"} <= set(v) and key_lower in {"latitude", "longitude"}:
                        # The enclosing mapping is handled by its locations
                        # parent; do not count each scalar separately.
                        continue
                    # For resource-based tools, an entity is the selected
                    # resource (e.g. path/rid); payloads such as edit content
                    # or replacement text are not entities.
                    if key_lower in {
                        "path", "paths", "source", "destination", "rid",
                        "resource_id", "resource_ids",
                    }:
                        add_selector(item, "resource:")
                    elif any(x in key_lower for x in
                             ("symbol", "ticker", "place", "address", "entity",
                              "query", "origin", "destination")):
                        add_selector(item)
                    visit(item)
            elif isinstance(v, (list, tuple)):
                for item in v:
                    visit(item)
        visit(call.arguments)
    return len(values)


def _stable_call_key(call: CallRecord) -> str:
    try:
        args = json.dumps(call.arguments, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)
    except Exception:
        args = repr(call.arguments)
    return f"{call.tool}\0{args}"


def dependency_violations(trace: ExecutionTrace) -> tuple[str, ...]:
    """Check that dependencies only point to earlier, successful, informative nodes."""
    seen: dict[str, CallRecord] = {}
    reasons: list[str] = []
    for call in trace.complexity_calls:
        ident = call.identity
        if ident in seen:
            reasons.append(f"duplicate_call_id:{ident}")
        for parent in call.depends_on:
            if parent == ident:
                reasons.append(f"self_dependency:{ident}")
            elif parent not in seen:
                reasons.append(f"forward_or_missing_dependency:{ident}:{parent}")
        seen[ident] = call
    return tuple(dict.fromkeys(reasons))


def _dependency_analysis(calls: Sequence[CallRecord]) -> tuple[int, int, int]:
    depths: dict[str, int] = {}
    grounded: dict[str, bool] = {}
    grounded_derived = 0
    dependent = 0
    for call in calls:
        parents = [item for item in call.depends_on if item in depths]
        if parents:
            dependent += 1
        depths[call.identity] = 1 + max((depths[item] for item in parents), default=0)
        if call.is_derived:
            grounded[call.identity] = bool(parents) and any(grounded[item] for item in parents)
            if grounded[call.identity]:
                grounded_derived += 1
        else:
            # A successful non-derived call is a world observation root.
            grounded[call.identity] = True
    return max(depths.values(), default=0), grounded_derived, dependent


def dependency_chain_depth(calls: Sequence[CallRecord]) -> int:
    """Return the longest dependency path, measured in call nodes."""
    depth, _, _ = _dependency_analysis(calls)
    return depth


def measure_complexity(trace: ExecutionTrace) -> ComplexityMetrics:
    # A successful mutation-intent call with an explicit unchanged snapshot is
    # still visible in the audit trace, but contributes to no complexity axis.
    # ``state_changed=None`` is treated as a contributing call.
    calls = trace.complexity_calls
    successful = trace.complexity_calls
    depth, grounded_derived, dependent = _dependency_analysis(successful)
    derived = [call for call in successful if call.is_derived]
    knowledge = [call for call in successful if not call.is_derived]
    return ComplexityMetrics(
        calls=len(calls), successful_calls=len(successful),
        mutations=len(trace.mutation_calls),
        distinct_tools=len({c.tool for c in successful}),
        entities=_entity_count(knowledge), dependency_depth=depth,
        unique_calls=len({_stable_call_key(call) for call in successful}),
        derived_calls=len(derived), grounded_derived_calls=grounded_derived,
        dependent_calls=dependent,
        knowledge_tools=len({call.tool for call in knowledge}))


def _observed_information_facets(trace: ExecutionTrace) -> set[str]:
    """Extract attribute coverage from leaf fields of real observations, independent of domain or tool names."""
    facets: set[str] = set()

    def visit(tool: str, value: Any) -> None:
        if isinstance(value, Mapping):
            for key, item in value.items():
                if isinstance(item, (Mapping, list, tuple)):
                    visit(tool, item)
                else:
                    facets.add(f"field:{tool.casefold()}:{str(key).casefold()}")
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(tool, item)
        else:
            facets.add(f"field:{tool.casefold()}:value")

    for call in trace.relevant_successful_calls:
        try:
            value = json.loads(call.observation)
        except Exception:
            value = call.observation
        # Some tools wrap objects as JSON strings.
        if isinstance(value, str) and value.strip()[:1] in "[{":
            try:
                value = json.loads(value)
            except Exception:
                pass
        visit(call.tool, value)
    return facets


def _logic_operation_evidence(operation: str, trace: ExecutionTrace,
                              metrics: ComplexityMetrics,
                              certificate: Mapping[str, Any] | None = None) -> bool:
    """Judge logic steps from the real execution trace, without extra certificate fields."""
    op = operation.casefold()
    if op == "collect":
        return metrics.successful_calls >= 2
    if op == "resolve":
        return metrics.entities >= 1
    if op == "verify":
        return metrics.unique_calls >= 2
    successful = trace.relevant_successful_calls
    if op == "join":
        return any(call.depends_on for call in successful) or len({call.tool for call in successful}) >= 2
    if op in {"synthesize", "scan"}:
        return len({call.tool for call in successful}) >= 2 or len(successful) >= 2
    return len(successful) >= 2


@runtime_checkable
class WorldBackend(Protocol):
    """Minimal interface of a task-generation world backend."""

    kind: str

    def bootstrap(self, *, seed: int | None = None, spec: Mapping[str, Any] | None = None) -> Any: ...
    def tool_schemas(self) -> list[dict[str, Any]]: ...
    def call(self, tool: str, arguments: Mapping[str, Any], *, source: str = "execution") -> str: ...
    def snapshot(self) -> Any: ...
    def diff(self, before: Any, after: Any) -> Mapping[str, Any]: ...
    def replay(self, reference: Sequence[Mapping[str, Any]], *, source: str = "replay") -> ExecutionTrace: ...
    def freeze(self) -> Any: ...


class _AdapterBase:
    kind = "unknown"

    def __init__(self, environment: Any):
        self.environment = environment
        self._initial: Any = None

    def bootstrap(self, *, seed: int | None = None, spec: Mapping[str, Any] | None = None) -> Any:
        del seed, spec
        self._initial = self.snapshot()
        return copy.deepcopy(self._initial)

    def tool_schemas(self) -> list[dict[str, Any]]:
        fn = getattr(self.environment, "agent_tools_schema", None)
        return list(fn() if callable(fn) else [])

    def call(self, tool: str, arguments: Mapping[str, Any], *, source: str = "execution") -> str:
        return str(self.environment.call(tool, dict(arguments), source=source))

    def snapshot(self) -> Any:
        raise NotImplementedError

    def diff(self, before: Any, after: Any) -> Mapping[str, Any]:
        if before == after:
            return {"changed": False}
        return {"changed": True}

    def replay(self, reference: Sequence[Mapping[str, Any]], *, source: str = "replay") -> ExecutionTrace:
        trace = ExecutionTrace()
        for i, step in enumerate(reference, 1):
            before = self.snapshot()
            try:
                obs = self.call(str(step["tool"]), step.get("arguments") or {}, source=source)
                after = self.snapshot()
                trace.calls.append(CallRecord(
                    i, str(step["tool"]), step.get("arguments") or {}, obs,
                    not obs.startswith("Error:"), source,
                    call_id=(str(step["call_id"]) if step.get("call_id") else None),
                    depends_on=tuple(str(x) for x in step.get("depends_on", ())),
                    produces=tuple(str(x) for x in step.get("produces", ())),
                    kind=str(step.get("kind", "tool")),
                    state_changed=before != after))
            except Exception as exc:  # replay must record failures rather than swallow audit information
                after = self.snapshot()
                trace.calls.append(CallRecord(
                    i, str(step.get("tool", "")), step.get("arguments") or {},
                    f"Error: {exc}", False, source,
                    call_id=(str(step["call_id"]) if step.get("call_id") else None),
                    depends_on=tuple(str(x) for x in step.get("depends_on", ())),
                    produces=tuple(str(x) for x in step.get("produces", ())),
                    kind=str(step.get("kind", "tool")),
                    state_changed=before != after))
        trace.final_snapshot = self.snapshot()
        return trace

    def freeze(self) -> Any:
        return copy.deepcopy(self.snapshot())


class EvoSynthBackend(_AdapterBase):
    """Wraps an ``OpenEnvironment``; fact crystallization is handled by its registry/lens."""
    kind = "open"

    def snapshot(self) -> Any:
        graph = getattr(self.environment, "graph", None)
        if graph is not None:
            return copy.deepcopy(getattr(graph, "data", {}))
        return copy.deepcopy(getattr(self.environment, "call_log", []))

    def diff(self, before: Any, after: Any) -> Mapping[str, Any]:
        return {"changed": before != after, "before": before, "after": after}


@dataclass(frozen=True)
class QualityReport:
    accepted: bool
    reasons: tuple[str, ...]
    metrics: ComplexityMetrics

    def to_dict(self) -> dict[str, Any]:
        return {"accepted": self.accepted, "reasons": list(self.reasons),
                "metrics": self.metrics.to_dict()}


class SharedQualityGate:
    """Cross-domain quality gate rejecting single-tool/single-call tasks and task-text leaks."""

    def __init__(self, *, enforce_complexity: bool = True):
        # Complexity enforcement is on by default. EvoSynth steers complexity
        # from the sampled spec during construction, so afterwards the gate
        # only needs to rule on hard correctness.
        self.enforce_complexity = enforce_complexity

    def evaluate(self, trace: ExecutionTrace, *, spec: Mapping[str, Any] | None = None,
                 task_text: str = "", tool_schemas: Sequence[Mapping[str, Any]] = (),
                 derivation: DerivationGraph | None = None,
                 private_values: Iterable[Any] = (),
                 public_values: Iterable[Any] = (),
                 semantic_certificate: Mapping[str, Any] | None = None) -> QualityReport:
        if isinstance(spec, SynthesisSpec):
            spec = dict(spec.raw) or {
                "read_calls_range": spec.target_calls,
                "entities_range": spec.target_entities,
            }
        spec = spec or {}
        semantic_certificate = semantic_certificate or {}
        m = measure_complexity(trace)
        reasons: list[str] = []
        if trace.no_effect_mutation_calls:
            reasons.append("no_effect_mutation")
        failed_calls = [c for c in trace.calls if not c.success]
        if spec.get("reject_failed_calls") and failed_calls:
            total_calls = len(trace.calls)
            failed_ratio = len(failed_calls) / total_calls if total_calls > 0 else 0
            # Reject when the failure ratio exceeds 15%.
            if failed_ratio > 0.15:
                reasons.append("failed_tool_call")
        # Complexity must come from combining conditions across categories,
        # not from call counts, so successful calls are not compared against
        # the tier's observation lower bound. Only an existence floor that
        # counts neither calls nor tools is enforced: without any successful
        # observation there can be no observation-grounded answer, and the
        # checks below (require_nontrivial_logic / grounded derived /
        # duplicate_call_used_as_complexity / empty_task) all presuppose at
        # least one real call.
        if self.enforce_complexity and not m.successful_calls:
            reasons.append("no_successful_call")
        mutation_range = spec.get("mutation_chain_range")
        if self.enforce_complexity and isinstance(mutation_range, (list, tuple)) and mutation_range:
            # Baseline for state-changing tasks: the total call count cannot
            # substitute for a real state-change chain, otherwise repeated
            # list/read calls would fake complexity.
            required_mutations = max(1, int(mutation_range[0]))
            if m.mutations < required_mutations:
                reasons.append(f"mutations<{required_mutations}")
            if len(mutation_range) > 1:
                maximum_mutations = int(mutation_range[1])
                if m.mutations > maximum_mutations:
                    reasons.append(f"mutations>{maximum_mutations}")
        entities_range = spec.get("target_entities", spec.get("entities_range"))
        if (self.enforce_complexity
                and isinstance(entities_range, (list, tuple)) and entities_range):
            if m.entities < int(entities_range[0]):
                reasons.append(f"entities<{int(entities_range[0])}")
        # The number of distinct tools is not a proxy for difficulty: enforcing
        # it only forces redundant calls (fetching the same information through
        # another interface) and lets tasks that merely look multi-tool pass.
        # Multi-tool usage should follow from task semantics (conditions
        # spanning >= 2 categories), which is handled by sampling and the
        # prompts, so no tool count is checked here. m.distinct_tools is still
        # reported in ComplexityMetrics for analysis.
        if self.enforce_complexity and spec.get("require_nontrivial_logic"):
            certificate_rows = [item for item in
                                (semantic_certificate.get("claims") or ())
                                if isinstance(item, Mapping)]
            certificate_call_ids = {
                str((item.get("provenance") or {}).get("call_id"))
                for item in certificate_rows
                if (item.get("provenance") or {}).get("call_id")}
            # The task must rest on >= 2 mutually independent facts (two
            # certificate claims with different provenance). The criterion only
            # considers what the certificate proves; it counts neither tools
            # nor calls.
            if len(certificate_call_ids) < 2:
                reasons.append("missing_nontrivial_logic")
        target_depth = int(spec.get("target_depth", 1) or 1)
        if self.enforce_complexity and m.dependency_depth < target_depth:
            reasons.append(f"dependency_depth<{target_depth}")
        reasons.extend(dependency_violations(trace))
        if m.derived_calls and m.grounded_derived_calls < m.derived_calls:
            reasons.append("ungrounded_derived_call")
        if spec.get("require_grounded_derivation") and not m.grounded_derived_calls:
            reasons.append("missing_grounded_derivation")
        if (self.enforce_complexity and spec.get("reject_duplicate_queries")
                and m.unique_calls < m.successful_calls):
            reasons.append("duplicate_call_used_as_complexity")
        if derivation is not None:
            reasons.extend(derivation.validate())
            if (self.enforce_complexity
                    and derivation.dependency_depth != m.dependency_depth):
                reasons.append(
                    f"trace_plan_depth_mismatch:{m.dependency_depth}!={derivation.dependency_depth}")
        names = set()
        for schema in tool_schemas:
            fn = schema.get("function", schema) if isinstance(schema, Mapping) else {}
            if isinstance(fn, Mapping) and fn.get("name"):
                names.add(str(fn["name"]).lower())
        # A public tool name may itself be an ordinary natural-language verb
        # (e.g. ``search``, ``fetch``, ``read``). A bare word in the user
        # request is not an implementation leak, otherwise "search for a topic"
        # would be misflagged. Only code/interface context or namespaced
        # machine identifiers count as tool-name leaks; an explicit
        # "call the search tool" is still caught. The last pattern covers the
        # Chinese equivalents of "tool/function/interface/call".
        leaked = []
        lowered_task = task_text.lower()
        for name in names:
            if not name:
                continue
            escaped = re.escape(name)
            explicit = (
                rf"`{escaped}`", rf"[\"']{escaped}[\"']",
                rf"\b{escaped}\s*\(",
                rf"\b(?:tool|function|api|interface)\s+{escaped}\b",
                rf"\b{escaped}\s+(?:tool|function|api|interface)\b",
                rf"(?:\u5de5\u5177|\u51fd\u6570|\u63a5\u53e3|\u8c03\u7528)\s*{escaped}\b",
            )
            machine_name = ("__" in name or "/" in name or
                            ("-" in name and len(name) > 4))
            if any(re.search(pattern, lowered_task) for pattern in explicit):
                leaked.append(name)
            elif machine_name and re.search(
                    rf"(?<![\w.-]){escaped}(?![\w.-])", lowered_task):
                leaked.append(name)
        if leaked:
            reasons.append("tool_name_leak:" + ",".join(sorted(leaked)[:3]))
        # The task text may only express goals and constraints; it must not leak tool parameters or call shapes.
        parameters = set()
        for schema in tool_schemas:
            fn = schema.get("function", schema) if isinstance(schema, Mapping) else {}
            if isinstance(fn, Mapping):
                parameters.update(str(k).lower() for k in
                                  ((fn.get("parameters") or {}).get("properties") or {}))
        # Ordinary domain nouns ("locations", "ticker", "origin") may be
        # necessary to identify the user's entities.  Treat a parameter as a
        # leak only when it is exposed in code/assignment form or explicitly
        # called a parameter; plain prose is not an API hint.
        parameter_leaks = []
        # A field name is not a leak merely because it is an ordinary word in
        # the request (``content``, ``files``, ``draft`` and ``type`` are all
        # common domain language).  Require an unambiguous API/code context:
        # an assignment, a JSON object key, a function-call argument, or an
        # explicit statement that the word is a parameter/field.  In
        # particular, do not treat prose such as ``type: description`` or a
        # bolded noun as an interface specification.
        lowered_task = task_text.lower()
        for parameter in parameters:
            if len(parameter) <= 2:
                continue
            escaped = re.escape(parameter)
            patterns = (
                # Python/JS-style assignment, or a named argument in a call.
                rf"(?<![\w.-]){escaped}\s*=",
                rf"\([^)]*\b{escaped}\s*=",
                # JSON/mapping key: require an opening delimiter so ordinary
                # prose like ``type: description`` is not classified as code.
                rf"[{{[,]]\s*[\"']{escaped}[\"']\s*:",
                # Explicit API terminology (English, then the Chinese
                # equivalents of parameter/argument/field/property/key).
                rf"\b(?:parameter|argument|field|property|key)\s+[`\"']?{escaped}\b",
                rf"(?:\u53c2\u6570|\u5b9e\u53c2|\u5b57\u6bb5|\u5c5e\u6027|\u952e)\s*[`\"']?{escaped}\b",
            )
            if any(re.search(pattern, lowered_task) for pattern in patterns):
                parameter_leaks.append(parameter)
        if parameter_leaks:
            reasons.append("parameter_name_leak:" + ",".join(sorted(parameter_leaks)[:3]))
        lowered = task_text.lower()
        # Chinese equivalents of "call first", "then call", "call in order",
        # "call one by one", followed by English phrasings.
        explicit_order = any(token in lowered for token in (
            "\u5148\u8c03\u7528", "\u518d\u8c03\u7528", "\u6309\u987a\u5e8f\u8c03\u7528",
            "\u4f9d\u6b21\u8c03\u7528", "first call", "then call"))
        explicit_order = explicit_order or bool(re.search(
            r"\b(?:call|invoke|use)\b.{0,60}\bin order\b", lowered))
        if explicit_order:
            reasons.append("call_order_leak")
        if not task_text.strip():
            reasons.append("empty_task")

        def primitives(values: Iterable[Any]) -> list[Any]:
            output: list[Any] = []
            def visit(value: Any) -> None:
                if isinstance(value, Mapping):
                    for item in value.values():
                        visit(item)
                elif isinstance(value, (list, tuple, set, frozenset)):
                    for item in value:
                        visit(item)
                elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
                    output.append(value)
            for value in values:
                visit(value)
            return output

        public_tokens = {str(value).strip().lower() for value in primitives(public_values)}
        public_phrases = tuple(item for item in public_tokens if item)
        answer_leaks: list[str] = []
        for value in primitives(private_values):
            token = str(value).strip()
            if not token:
                continue
            lowered_token = token.lower()
            # A derived winner may legitimately be one member of a public
            # candidate string (for example ``Stone Harbor`` inside the public
            # input ``Stone Harbor, New Jersey``). Publishing the candidate is
            # not publishing the observed winning relation. Only values absent
            # from every public input remain private leak candidates.
            public_candidate = any(
                re.search(rf"(?<![\w]){re.escape(lowered_token)}(?![\w])", phrase)
                for phrase in public_phrases)
            if lowered_token in public_tokens or public_candidate:
                continue
            if isinstance(value, str):
                # Short/generic strings are too collision-prone to be a useful
                # mechanical leak signal. Long frozen names and identifiers are
                # checked as complete case-insensitive phrases.
                if len(token) >= 5 and token.lower() in lowered:
                    answer_leaks.append(token[:40])
            else:
                # Ignore small integers commonly used for counts/precision.
                try:
                    if float(value).is_integer() and abs(float(value)) < 20:
                        continue
                except Exception:
                    pass
                pattern = rf"(?<![\d.]){re.escape(token)}(?![\d.])"
                if re.search(pattern, task_text):
                    answer_leaks.append(token[:40])
        if answer_leaks:
            reasons.append("private_value_leak:" + ",".join(answer_leaks[:3]))
        return QualityReport(not reasons, tuple(dict.fromkeys(reasons)), m)


@dataclass(frozen=True)
class SynthesisSpec:
    """Minimal task-spec projection shared by all world backends.

    ``raw`` keeps the unnormalized input fields so callers can pass the
    original spec losslessly.
    """

    archetype: str
    tier: str
    constraints: tuple[str, ...] = ()
    raw: Mapping[str, Any] = field(default_factory=dict)
    # The fields below hold generator audit metadata; defaults apply when absent.
    persona: str = ""
    persona_line: int | None = None
    target_calls: tuple[int, int] = (2, 4)
    target_entities: tuple[int, int] = (1, 1)
    target_tools: tuple[int, int] = (1, 1)
    target_depth: int = 1

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "SynthesisSpec":
        return cls(
            archetype=str(value.get("archetype", "unknown")),
            tier=str(value.get("tier", "S")),
            constraints=tuple(str(x) for x in value.get("constraints", ())),
            raw=dict(value), persona=str(value.get("persona", "")),
            persona_line=value.get("persona_line"),
            target_calls=tuple(value.get("target_calls", value.get("read_calls_range", (2, 4)))),
            target_entities=tuple(value.get("target_entities", value.get("entities_range", (1, 1)))),
            target_tools=tuple(value.get("target_tools", (1, 1))),
            target_depth=int(value.get("target_depth", 1)))

    @property
    def target_complexity(self) -> dict[str, Any]:
        return {"calls": list(self.target_calls), "entities": list(self.target_entities),
                "tools": list(self.target_tools), "dependency_depth": self.target_depth,
                "constraints": len(self.constraints)}


class ExecutionFirstSynthesizer:
    """Shared execution-first driver.

    It deliberately contains no LLM prompt: the research agent is supplied by
    the caller as ``executor(backend, spec)``, while the driver freezes the
    initial state, collects real calls, computes complexity and runs the shared
    quality gate. World backends therefore differ only in bootstrap/call.
    """

    def __init__(self, backend: WorldBackend, quality_gate: SharedQualityGate | None = None):
        self.backend = backend
        self.quality_gate = quality_gate or SharedQualityGate()

    def synthesize(self, spec: SynthesisSpec,
                   executor: Any, *, task_builder: Any = None,
                   metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Unified ``synthesize`` entry point for task generation.

        ``executor`` may return a normalized ``ExecutionTrace`` or a plain list
        of call records; the task builder only receives the spec, the trace and
        the world diff, enabling reverse proposal after execution.
        """
        raw = spec.raw or {"archetype": spec.archetype, "tier": spec.tier,
                           "constraints": list(spec.constraints),
                           "read_calls_range": spec.target_calls}
        initial = self.backend.bootstrap(spec=raw)
        result = executor(self.backend, raw)
        if isinstance(result, ExecutionTrace):
            trace = result
        elif isinstance(result, Mapping) and "calls" in result:
            trace = ExecutionTrace.from_call_log(
                result.get("calls") or [],
                conclusion=str(result.get("conclusion", "")))
        elif isinstance(result, Iterable) and not isinstance(result, (str, bytes, Mapping)):
            trace = ExecutionTrace.from_call_log(result)
        else:
            trace = ExecutionTrace.from_call_log(
                getattr(self.backend, "call_log", []) or
                getattr(getattr(self.backend, "environment", None), "call_log", []),
                conclusion=str(result.get("conclusion", "") if isinstance(result, Mapping) else ""))
        trace.initial_snapshot = initial
        trace.final_snapshot = self.backend.snapshot()
        world_diff = self.backend.diff(initial, trace.final_snapshot)
        task_text = task_builder(spec, trace, world_diff) if callable(task_builder) else ""
        report = self.quality_gate.evaluate(trace, spec=spec, task_text=task_text,
                                            tool_schemas=self.backend.tool_schemas())
        return {
            "trace": trace,
            "task_natural": task_text,
            "reference_solution": trace.reference_solution(),
            "world_diff": copy.deepcopy(dict(world_diff or {})),
            "quality": report.to_dict(),
            "metadata": {"persona": spec.persona, "persona_line": spec.persona_line,
                         "archetype": spec.archetype, "tier": spec.tier,
                         "constraints": list(spec.constraints),
                         "target_complexity": spec.target_complexity,
                         "actual_complexity": report.metrics.to_dict(),
                         **dict(metadata or {})},
            "world": self.backend.freeze(),
        }

    def run(self, spec: Mapping[str, Any] | SynthesisSpec,
            executor: Any, *, task_text: str = "") -> dict[str, Any]:
        raw_spec = spec.raw if isinstance(spec, SynthesisSpec) else dict(spec)
        initial = self.backend.bootstrap(spec=raw_spec)
        result = executor(self.backend, raw_spec)
        if isinstance(result, ExecutionTrace):
            trace = result
        elif isinstance(result, Mapping) and "calls" in result:
            trace = ExecutionTrace.from_call_log(result["calls"],
                                                 conclusion=str(result.get("conclusion", "")))
        else:
            # Fall back to the environment call log; never fabricate a reference solution.
            trace = ExecutionTrace.from_call_log(
                getattr(getattr(self.backend, "environment", None), "call_log", []),
                conclusion=str((result or {}).get("conclusion", "") if isinstance(result, Mapping) else ""))
        trace.initial_snapshot = initial
        trace.final_snapshot = self.backend.snapshot()
        report = self.quality_gate.evaluate(
            trace, spec=raw_spec, task_text=task_text,
            tool_schemas=self.backend.tool_schemas())
        return {
            "trace": trace,
            "reference_solution": trace.reference_solution(),
            "initial_snapshot": initial,
            "final_snapshot": trace.final_snapshot,
            "diff": self.backend.diff(initial, trace.final_snapshot),
            "complexity": report.metrics.to_dict(),
            "quality": report.to_dict(),
        }


@dataclass(frozen=True)
class SynthesisHooks:
    """Domain strategy hooks for the shared seven-stage pipeline.

    Domain implementations may supply different execution prompts and
    certificate compilers, while stage ordering, trace provenance,
    post-naturalization gating and replay rules are fixed by
    :class:`ExecutionFirstPipeline`.
    """

    execute: Callable[[TaskPlan, WorldBackend], ExecutionTrace]
    propose: Callable[[TaskPlan, ExecutionTrace, Mapping[str, Any]], Mapping[str, Any]]
    compile_certificate: Callable[[TaskPlan, ExecutionTrace, Mapping[str, Any], Mapping[str, Any]], Any]
    naturalize: Callable[[TaskPlan, Mapping[str, Any]], str]
    public_values: Callable[[TaskPlan], Iterable[Any]] = lambda _plan: ()
    private_values: Callable[[TaskPlan, ExecutionTrace, Any], Iterable[Any]] = lambda _plan, _trace, _cert: ()
    replay: Callable[[TaskPlan, WorldBackend, ExecutionTrace], Mapping[str, Any]] | None = None
    # Optional hook to compile the derivation graph from the full trace when
    # real dependencies are only known from executed arguments; falls back to
    # plan.derivation when omitted.
    compile_derivation: Callable[[TaskPlan, ExecutionTrace], DerivationGraph] | None = None


class ExecutionFirstPipeline:
    """Full execution order of the task-generation pipeline.

    The only fact source allowed before task-text generation is the successful
    calls from ``execute``. The certificate is compiled from the same trace and
    frozen outcome; leak and complexity gates run after naturalization; finally
    the reference witness is replayed without decisions. Callers cannot skip or
    reorder these stages.
    """

    def __init__(self, backend: WorldBackend,
                 quality_gate: SharedQualityGate | None = None):
        self.backend = backend
        self.quality_gate = quality_gate or SharedQualityGate()

    def construct(self, plan: TaskPlan, hooks: SynthesisHooks) -> dict[str, Any]:
        raw_spec = dict(plan.raw_spec)
        raw_spec.setdefault("archetype", plan.archetype)
        raw_spec.setdefault("tier", plan.tier)
        raw_spec.setdefault("constraints", list(plan.constraints))
        target = dict(plan.target_complexity)
        raw_spec.setdefault("target_calls", target.get("calls", (2, 99)))
        raw_spec.setdefault("read_calls_range", target.get("calls", (2, 99)))
        raw_spec.setdefault("target_entities", target.get("entities", (1, 99)))
        raw_spec.setdefault("entities_range", target.get("entities", (1, 99)))
        raw_spec.setdefault("target_tools", target.get("tools", (1, 99)))
        raw_spec.setdefault("target_depth", target.get("dependency_depth", 1))

        initial = self.backend.bootstrap(seed=plan.seed, spec=raw_spec)
        trace = hooks.execute(plan, self.backend)
        if not isinstance(trace, ExecutionTrace):
            raise TypeError("execute hook must return ExecutionTrace")
        trace.initial_snapshot = copy.deepcopy(initial)
        trace.final_snapshot = self.backend.snapshot()
        derivation = (
            hooks.compile_derivation(plan, trace)
            if hooks.compile_derivation is not None
            else plan.derivation
        )
        if not isinstance(derivation, DerivationGraph):
            raise TypeError("compile_derivation hook must return DerivationGraph")
        # Before execute, plan only holds targets; all subsequent stages see
        # effective_plan compiled from actual execution so domain hooks do not
        # fall back to a placeholder derivation graph.
        effective_plan = replace(plan, derivation=derivation)
        outcome = {
            "diff": copy.deepcopy(dict(self.backend.diff(initial, trace.final_snapshot) or {})),
            "frozen_world": self.backend.freeze(),
        }
        proposal = dict(hooks.propose(effective_plan, trace, outcome) or {})
        proposal_text = str(
            proposal.get("task_instruct")
            or proposal.get("task_natural")
            or proposal.get("task")
            or ""
        ).strip()
        proposal_reason = None
        if not proposal_text:
            status = str(proposal.get("_proposal_parse_status") or "missing_task_text")
            proposal_reason = f"proposal_invalid:{status}"
        # ``propose`` may normalize trace annotations. Recompile the derivation
        # graph afterward so later stages always consume the final trace view.
        if hooks.compile_derivation is not None:
            derivation = hooks.compile_derivation(effective_plan, trace)
            effective_plan = replace(effective_plan, derivation=derivation)
        if proposal_reason:
            # A parse failure or empty proposal must halt the task-text stage
            # immediately. Never pass an empty string to naturalize, which
            # would let the model hallucinate an unrelated task from persona alone.
            certificate = {}
            task_natural = ""
        else:
            certificate = hooks.compile_certificate(effective_plan, trace, outcome, proposal)
            task_natural = str(hooks.naturalize(effective_plan, proposal) or "").strip()
        report = self.quality_gate.evaluate(
            trace, spec=raw_spec, task_text=task_natural,
            tool_schemas=self.backend.tool_schemas(),
            # State-diff certificates do not require an artificial derivation
            # graph; explicit derivation nodes are still validated strictly.
            derivation=derivation if derivation.nodes else None,
            private_values=hooks.private_values(effective_plan, trace, certificate),
            public_values=hooks.public_values(effective_plan),
            semantic_certificate=(certificate if isinstance(certificate, Mapping) else None),
        )

        replay = (
            dict(hooks.replay(effective_plan, self.backend, trace) or {})
            if hooks.replay is not None
            else self._default_replay(trace)
        )
        reasons = list(report.reasons)
        if proposal_reason:
            reasons.append(proposal_reason)
        if not replay.get("passed", False):
            reasons.append("mechanical_replay_failed")
        quality = report.to_dict()
        quality["reasons"] = list(dict.fromkeys(reasons))
        quality["accepted"] = not quality["reasons"]
        return {
            "plan": effective_plan.to_dict(),
            "trace": trace,
            "proposal": proposal,
            "task_natural": task_natural,
            "certificate": certificate,
            "reference_solution": trace.reference_solution(),
            "outcome": outcome,
            "replay": replay,
            "quality": quality,
            "metadata": {
                "persona": plan.persona.text,
                "persona_line": plan.persona.line,
                "archetype": plan.archetype,
                "tier": plan.tier,
                "constraints": list(plan.constraints),
                "target_complexity": target,
                "actual_complexity": report.metrics.to_dict(),
                "derivation": derivation.to_dict(),
            },
        }

    def _default_replay(self, trace: ExecutionTrace) -> dict[str, Any]:
        replay_trace = self.backend.replay(trace.reference_solution(), source="replay")
        expected = trace.reference_calls
        actual = replay_trace.reference_calls
        same = len(expected) == len(actual) and all(
            left.tool == right.tool
            and dict(left.arguments) == dict(right.arguments)
            and left.observation == right.observation
            for left, right in zip(expected, actual)
        )
        return {
            "passed": same and len(actual) == len(replay_trace.calls),
            "expected_calls": len(expected),
            "successful_calls": len(actual),
            "observations_identical": same,
        }


__all__ = ["CallRecord", "ExecutionTrace", "ComplexityMetrics", "measure_complexity",
           "dependency_violations", "dependency_chain_depth", "PersonaRef",
           "DerivationNode", "DerivationGraph", "TaskPlan",
           "WorldBackend", "EvoSynthBackend", "QualityReport",
           "SharedQualityGate", "SynthesisSpec", "ExecutionFirstSynthesizer",
           "SynthesisHooks", "ExecutionFirstPipeline"]
