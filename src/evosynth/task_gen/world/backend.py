"""Generic EvoSynth backend used by the shared synthesis pipeline.

The backend performs EvoSynth's two-level observation resolution: frozen
observations are read first; valid queries with new arguments to tools
registered in ``tool_info`` can be simulated on demand by the World Simulator
and cached for the current episode. Explicit reference replay is read-only.
Task sampling, agent planning, reverse proposal and quality gates are handled
by the root ``synthesis`` module; this module is domain-agnostic.
"""
from __future__ import annotations

from dataclasses import asdict
import copy
import os
from pathlib import Path
import re
from typing import Any, Callable, Iterable, Mapping, Sequence

from jsonschema import validate as validate_json

from evosynth.task_gen.common.json_utils import canonical_json
from evosynth.task_gen.common.synthesis import CallRecord, ExecutionTrace
from evosynth.task_gen.world.controlled import (
    ControlledWorld, FrozenObservation, WorldInfrastructureError,
    WorldMaterializationError,
)
from evosynth.task_gen.world.frozen_knowledge import (
    FrozenEpisodeState, FrozenKnowledgeIndex,
)
from evosynth.task_gen.generation.tool_info import CompiledOpenDomain, CompiledTool
from evosynth.task_gen.world.universal import UniversalWorldContract


# A single tool simulation failure is treated as a recoverable call error and
# the investigation continues: the error is returned to the research agent as
# ordinary tool-observation text so it can retry with different arguments.
# Only several consecutive failures escalate to a WorldMaterializationError
# that abandons the seed.
_MATERIALIZATION_ESCALATION_THRESHOLD = max(1, int(os.environ.get(
    "EVOSYNTH_MATERIALIZATION_ESCALATION_THRESHOLD", "3")))

# Minimum contiguous restated run needed to decide that a column was actually
# consumed by the research. A single value appearing repeatedly is not
# evidence. The threshold is max(_FACET_MIN_REPEATED_VALUES, len(values) // 3).
# Discovery-token handling is kept separate from ordinary input values.
# Consumed columns (longest_run/n) fall in 0.32-1.00, while unused columns of
# the same shape (High/Low/Open/Volume/Dividends/Stock Splits) are all <= 0.27;
# 1/3 sits between the two clusters with margin above the noise cluster. The
# absolute floor of 8 keeps short columns from being misjudged on scattered hits.
_FACET_MIN_REPEATED_VALUES = 8
_FACET_REPEATED_RUN_DENOMINATOR = 3


def _apply_defaults(schema: Mapping[str, Any], value: Any) -> Any:
    if not isinstance(value, Mapping):
        return copy.deepcopy(value)
    result = copy.deepcopy(dict(value))
    properties = schema.get("properties") or {}
    if not isinstance(properties, Mapping):
        return result
    for name, child in properties.items():
        if not isinstance(child, Mapping):
            continue
        if name not in result and "default" in child:
            result[name] = copy.deepcopy(child["default"])
        elif name in result and isinstance(result[name], Mapping):
            result[name] = _apply_defaults(child, result[name])
    return result


def normalize_arguments(tool: CompiledTool, arguments: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(arguments, Mapping):
        raise TypeError(f"{tool.public_name}: arguments must be an object")
    normalized = _apply_defaults(tool.parameters, arguments)
    validate_json(normalized, tool.parameters)
    return dict(normalized)


def _primitive_values(value: Any, prefix: str = "") -> list[tuple[str, Any]]:
    output: list[tuple[str, Any]] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            escaped = str(key).replace("~", "~0").replace("/", "~1")
            output.extend(_primitive_values(item, prefix + "/" + escaped))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            output.extend(_primitive_values(item, prefix + f"/{index}"))
    elif value is None or isinstance(value, (str, int, float, bool)):
        output.append((prefix or "/", value))
    return output


def _dependency_token(value: Any) -> str | None:
    """Strong dependency token trusted unconditionally (long strings / large numbers, naturally low collision rate)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        token = value.strip()
        if len(token) < 4:
            return None
        return "s:" + token.casefold()
    if isinstance(value, (int, float)):
        # Small counts and page numbers collide too often to prove data flow without provenance.
        if abs(float(value)) < 20:
            return None
        return "n:" + repr(value)
    return None


def _weak_dependency_token(value: Any) -> str | None:
    """Weak tokens exempt from discovery tracking: short strings and small numbers.

    A weak token does not by itself prove data flow. ``infer_runtime_dependencies``
    adds an edge only when it exactly equals a whole field value from an earlier
    observation (field-level provenance, not a substring hit; observation-side
    tokens are computed from whole leaf values via ``_primitive_values``) and it
    does not come from the task's known_inputs (it was discovered during the
    investigation, not given in the task text). Collisions are controlled by
    provenance rather than a length threshold, so short identifiers (such as a
    2-character ticker) can still form provable dependency edges.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, str):
        token = value.strip()
        if not token:
            return None
        return "s:" + token.casefold()
    if isinstance(value, (int, float)):
        return "n:" + repr(value)
    return None


def known_input_tokens(known_inputs: Iterable[Any]) -> set[str]:
    """Tokenize the task's known_inputs (whole text + words + both numeric reprs).

    known_inputs are free-text clues / root inputs, and short identifiers (such
    as tickers) are often embedded in sentences. Word-level tokens are therefore
    registered in addition to the whole-text token, so values given directly in
    the task text cannot form edges through the discovery exemption (a task-level
    analogue of ``previously_supplied``).
    """
    tokens: set[str] = set()
    for item in known_inputs or ():
        text = str(item).strip()
        if not text:
            continue
        tokens.add("s:" + text.casefold())
        for word in re.findall(r"[\w.'\-]+", text):
            word = word.strip(".'-")
            if not word:
                continue
            tokens.add("s:" + word.casefold())
            try:
                number = float(word)
            except ValueError:
                continue
            tokens.add("n:" + repr(number))
            if number.is_integer():
                tokens.add("n:" + repr(int(number)))
    return tokens


def infer_runtime_dependencies(*, current_arguments: Mapping[str, Any],
                               previous: Sequence[tuple[CallRecord, Any]],
                               previously_supplied: set[str],
                               known_inputs: Iterable[Any] = ()) -> tuple[str, ...]:
    """Prove dependencies only from actual value flow, never from call order alone.

    A strong token (long string / large number) forms an edge when it is novel
    (not previously supplied by the agent) and matches a field of an earlier
    observation. A weak token (short string / small number, discovery-exempt)
    must additionally be absent from the task's known_inputs: a short value forms
    an edge only when it was first disclosed by an observed field and then reused
    as an argument as a genuine discovery.

    The known_inputs block applies to all tokens (strong and weak): reusing a
    value given directly in the task text, regardless of length, never forms a
    discovery edge (a task-level analogue of ``previously_supplied``).
    """
    known = known_input_tokens(known_inputs)
    novel: set[str] = set()
    for _path, value in _primitive_values(current_arguments):
        strong = _dependency_token(value)
        if strong is not None:
            if strong not in previously_supplied and strong not in known:
                novel.add(strong)
            continue
        weak = _weak_dependency_token(value)
        if weak is not None and weak not in previously_supplied \
                and weak not in known:
            novel.add(weak)
    if not novel:
        return ()
    parents: list[str] = []
    for call, observation in previous:
        # Observation-side tokens use whole leaf values (weak tokens are a superset of strong tokens): field-level provenance.
        observed = {_weak_dependency_token(value)
                    for _path, value in _primitive_values(observation)}
        observed.discard(None)
        if novel & observed:
            parents.append(call.identity)
    return tuple(dict.fromkeys(parents))


def all_dependency_tokens(value: Any) -> set[str]:
    """Full set of strong and weak tokens, used for ``previously_supplied``
    bookkeeping in the research loop so that short values the agent already
    supplied as arguments are not mistaken for new discoveries when echoed back
    in observations."""
    tokens = {_weak_dependency_token(item)
              for _path, item in _primitive_values(value)}
    tokens.discard(None)
    return {str(item) for item in tokens}


class GenericEvoSynthBackend:
    """Schema-driven EvoSynth implementation of ``WorldBackend``."""

    kind = "open"

    def __init__(self, compiled: CompiledOpenDomain, *, registry_path: Path,
                 world_path: Path, allow_materialize: bool = True,
                 materialize_generate: Callable[[str], str] | None = None,
                 replay_mode: str = "exact",
                 queue_wait_observer: Callable[[float], None] | None = None):
        self.compiled = compiled
        self.registry_path = Path(registry_path)
        self.world_path = Path(world_path)
        self.allow_materialize = allow_materialize
        self.materialize_generate = materialize_generate
        # Complexity's entity range describes the investigation/world as a
        # whole.  It must not be projected onto every array returned by every
        # search-like tool: a coherent multi-entity investigation can
        # legitimately receive one recommendation, one route, or one matching
        # record from an individual call.
        self.world = ControlledWorld(
            self.registry_path, self.world_path,
            queue_wait_observer=queue_wait_observer)
        self.base_digests = frozenset(self.world.rows)
        if replay_mode not in {"exact", "indexed"}:
            raise ValueError(f"unknown frozen replay mode: {replay_mode}")
        self.replay_mode = replay_mode
        self.episode_state = FrozenEpisodeState([], [], {})
        self.knowledge_index = (
            FrozenKnowledgeIndex(self.world.rows, compiled.tools)
            if not allow_materialize else None
        )
        self.last_row: FrozenObservation | None = None
        self.call_log: list[dict[str, Any]] = []
        self._materialization_failure_streak = 0
        self._initial: Any = None
        self.initial_world: UniversalWorldContract | None = None
        self.state_version = 0
        self.world_events: list[dict[str, Any]] = []

    def bootstrap(self, *, seed: int | None = None,
                  spec: Mapping[str, Any] | None = None) -> Any:
        del seed, spec
        self._initial = self.snapshot()
        return copy.deepcopy(self._initial)

    def pin_initial_world(self, contract: UniversalWorldContract) -> None:
        """Pin the world profile as the consistency anchor for later materialization.

        The profile only describes entities and does not preset tool
        observations. All research-agent calls are materialized on demand;
        unknown servers need no registered Python handler or domain backend.
        """
        self.initial_world = contract
        self.state_version = 0
        self.world_events = []
        self.world.world_context = contract.to_dict()

    def checkpoint(self) -> dict[str, Any]:
        """Capture the open-world state before a research attempt.

        A failed attempt is rerun from the same initial state, and observations
        materialized during the failed attempt must not leak into the next one.
        The checkpoint only copies generic frozen observations and episode
        state; it is agnostic to domains, tools and fields.
        """
        return {
            "rows": copy.deepcopy(self.world.rows),
            "episode_state": copy.deepcopy(self.episode_state),
            "call_log": copy.deepcopy(self.call_log),
            "state_version": self.state_version,
            "world_events": copy.deepcopy(self.world_events),
        }

    def restore(self, checkpoint: Mapping[str, Any]) -> None:
        """Restore a research-attempt checkpoint; the final ``freeze`` only sees retained attempts."""
        self.world.rows = copy.deepcopy(dict(checkpoint.get("rows") or {}))
        episode = checkpoint.get("episode_state")
        if isinstance(episode, FrozenEpisodeState):
            self.episode_state = copy.deepcopy(episode)
        else:
            self.episode_state = FrozenEpisodeState([], [], {})
        self.call_log = copy.deepcopy(list(checkpoint.get("call_log") or ()))
        self.state_version = int(checkpoint.get("state_version") or 0)
        self.world_events = copy.deepcopy(
            list(checkpoint.get("world_events") or ()))
        self.last_row = None
        self._materialization_failure_streak = 0

    def tool_schemas(self) -> list[dict[str, Any]]:
        return self.compiled.public_schemas()

    def call(self, tool: str, arguments: Mapping[str, Any], *,
             source: str = "execution") -> str:
        compiled_tool = self.compiled.by_public_name(tool)
        normalized = normalize_arguments(compiled_tool, arguments)
        state_key = str(self.state_version) if self.initial_world is not None else None
        if self.initial_world is not None:
            self.world.world_context = {
                "initial_world": self.initial_world.to_dict(),
                "successful_episode_events": copy.deepcopy(self.world_events),
            }
        try:
            self.world.last_materialization_meta = {}
            if self.allow_materialize:
                from evosynth.task_gen.world.controlled import versioned_query_digest
                digest = versioned_query_digest(
                    compiled_tool.server, compiled_tool.name, normalized, state_key)
                if digest in self.base_digests:
                    provenance = "pinned_controlled_world"
                elif digest in self.world.rows:
                    provenance = "episode_materialized_cache"
                else:
                    provenance = "world_simulator_materialized"
                row = self.world.materialize(
                    compiled_tool.server, compiled_tool.name, normalized,
                    generate=self.materialize_generate,
                    state_version=state_key)
            else:
                try:
                    row = self.world.execute(
                        compiled_tool.server, compiled_tool.name, normalized,
                        state_version=state_key)
                except RuntimeError:
                    if self.replay_mode != "indexed" or self.knowledge_index is None:
                        raise
                    template = self.knowledge_index.template(
                        compiled_tool.server, compiled_tool.name)
                    if template is None:
                        raise
                    row = self.knowledge_index.resolve(
                        template, normalized, self.episode_state)
                    if row is None:
                        raise RuntimeError(
                            f"frozen index miss for {compiled_tool.server}/{compiled_tool.name}")
                provenance = "pinned_controlled_world"
            self.last_row = row
            observation = canonical_json(row.observation)
            success = True
            effect = "read"
            event = {"state_version_before": self.state_version,
                     "tool": tool, "arguments": copy.deepcopy(normalized),
                     "observation": copy.deepcopy(row.observation),
                     "effect": effect}
            if effect in {"write", "mixed"}:
                self.state_version += 1
            event["state_version_after"] = self.state_version
            self.world_events.append(event)
        except WorldInfrastructureError:
            # An infrastructure failure is not a tool observation the research
            # agent can correct. Wrapping it as ``Error: ...`` would make the
            # outer loop redo the investigation and amplify tail latency.
            raise
        except WorldMaterializationError as exc:
            # World Simulator responded without matching the registered output schema.
            # This call failed, not the whole investigation: return it as a
            # retryable ordinary tool error so the research agent can continue
            # with different arguments; only several consecutive failures
            # escalate to abandoning the seed.
            self._materialization_failure_streak += 1
            if self._materialization_failure_streak >= \
                    _MATERIALIZATION_ESCALATION_THRESHOLD:
                raise
            self.last_row = None
            observation = f"Error: WorldMaterializationError: {exc}"
            provenance = "materialization_error"
            success = False
        except Exception as exc:
            self.last_row = None
            observation = f"Error: {type(exc).__name__}: {exc}"
            provenance = "error"
            success = False
        else:
            self._materialization_failure_streak = 0
        materialization_meta = copy.deepcopy(self.world.last_materialization_meta)
        self.call_log.append({"step_index": len(self.call_log), "tool": tool, "tool_id": compiled_tool.tool_id,
                              "tool_schema": compiled_tool.registry_record(),
                              "args": normalized, "observation": observation,
                              "success": success, "source": source,
                              "provenance": provenance,
                              "is_frozen_hit": provenance == "pinned_controlled_world",
                              "is_dynamic_materialization": provenance == "world_simulator_materialized",
                              **materialization_meta,
                              "state_version": self.state_version,
                              "episode_state": self.episode_state.snapshot()})
        return observation

    def snapshot(self) -> dict[str, Any]:
        return {"state_version": self.state_version,
                "world_events": copy.deepcopy(self.world_events),
                "observations": {digest: asdict(row)
                                 for digest, row in sorted(self.world.rows.items())}}

    def diff(self, before: Any, after: Any) -> Mapping[str, Any]:
        left_map = (before or {}).get("observations", before or {}) \
            if isinstance(before, Mapping) else {}
        right_map = (after or {}).get("observations", after or {}) \
            if isinstance(after, Mapping) else {}
        left = set(left_map)
        right = set(right_map)
        before_version = int((before or {}).get("state_version", 0)) \
            if isinstance(before, Mapping) else 0
        after_version = int((after or {}).get("state_version", 0)) \
            if isinstance(after, Mapping) else 0
        return {"changed": left != right or before_version != after_version,
                "state_version_before": before_version,
                "state_version_after": after_version,
                "observations_added": len(right - left),
                "observation_digests": sorted(right - left)}

    def replay(self, reference: Sequence[Mapping[str, Any]], *,
               source: str = "replay") -> ExecutionTrace:
        # freeze() is called before replay in the shared pipeline; a fresh
        # instance guarantees replay cannot read mutable in-memory objects from
        # construction.
        replay_backend = GenericEvoSynthBackend(
            self.compiled, registry_path=self.registry_path, world_path=self.world_path,
            allow_materialize=False, replay_mode=self.replay_mode)
        if self.initial_world is not None:
            replay_backend.pin_initial_world(self.initial_world)
        calls: list[CallRecord] = []
        for index, step in enumerate(reference, 1):
            name = str(step.get("tool") or "")
            args = step.get("arguments") or {}
            observation = replay_backend.call(name, args, source=source)
            calls.append(CallRecord(
                index, name, dict(args), observation,
                not observation.startswith("Error:"), source, "pinned_controlled_world",
                call_id=(str(step["call_id"]) if step.get("call_id") else None),
                depends_on=tuple(str(item) for item in step.get("depends_on", ())),
                produces=tuple(str(item) for item in step.get("produces", ())),
                relevant=True, kind=str(step.get("kind", "observation")),
                state_changed=False))
        return ExecutionTrace(calls=calls, final_snapshot=replay_backend.snapshot())

    def freeze(self) -> Mapping[str, Any]:
        digest = self.world.freeze()
        return {"bundle_hash": digest, "world_path": str(self.world_path),
                "observations": len(self.world.rows),
                "replay_mode": self.replay_mode,
                "state_version": self.state_version,
                "world_events": len(self.world_events),
                "episode_state": self.episode_state.snapshot()}




__all__ = ["GenericEvoSynthBackend", "infer_runtime_dependencies",
           "all_dependency_tokens", "known_input_tokens", "normalize_arguments",
           "canonical_json"]
