"""EvoSynth research prompts, real execution, and evidence-trace handling."""
from __future__ import annotations

from hashlib import sha256
import json
import random
import time
from typing import Any, Mapping, Sequence

from openai import OpenAI

from evosynth.task_gen.generation import prompt_loader
from evosynth.task_gen.common.synthesis import (
    CallRecord, DerivationGraph, DerivationNode, ExecutionTrace, TaskPlan,
)
from evosynth.task_gen.world.backend import (
    GenericEvoSynthBackend, all_dependency_tokens, canonical_json,
    infer_runtime_dependencies, normalize_arguments,
)
from evosynth.task_gen.world.controlled import (
    WorldInfrastructureError, WorldMaterializationError,
)
from evosynth.task_gen.generation.tool_info import CompiledOpenDomain

from . import runtime

MAX_RESEARCH_ATTEMPTS = 2

def _initial_world_payload(initial_world: Any) -> dict[str, Any]:
    if initial_world is None:
        return {}
    if hasattr(initial_world, "to_dict"):
        payload = initial_world.to_dict()
    elif isinstance(initial_world, Mapping):
        payload = dict(initial_world)
    else:
        return {}
    payload.pop("version", None)
    return payload


def _world_entities(initial_world: Any) -> list[dict[str, Any]]:
    raw = list(_initial_world_payload(initial_world).get("entities") or [])
    return [dict(item) for item in raw if isinstance(item, Mapping)]


def allocate_seed_entities(initial_world: Any,
                           task_seeds: Sequence[int]) -> dict[int, dict[str, Any]]:
    """Allocate investigation starting entities within one initial world without replacement.

    Tasks start concurrently, so allocation must happen before research begins.
    Once an entity is used, later tasks in the same world cannot draw it. If
    there are not enough entities, allocation fails rather than reusing one.
    """
    entities = _world_entities(initial_world)
    seeds = [int(seed) for seed in task_seeds]
    if len(seeds) > len({seed for seed in seeds}):
        raise ValueError("duplicate task seeds in one world entity allocation")
    if len(seeds) > len(entities):
        raise ValueError(
            f"initial world has {len(entities)} entities for {len(seeds)} tasks; "
            "refusing to sample an entity twice")
    rng = random.Random(min(seeds) if seeds else 0)
    order = list(range(len(entities)))
    rng.shuffle(order)
    chosen = [entities[index] for index in order[:len(seeds)]]
    return {seed: entity for seed, entity in zip(sorted(seeds), chosen)}


def _sample_seed_entity(initial_world: Any, rng_seed: int,
                        assigned: Mapping[str, Any] | None = None) -> str:
    """Return the investigation starting entity. Batched tasks in one world must pass the allocated entity."""
    if assigned:
        return json.dumps(dict(assigned), ensure_ascii=False, indent=2)
    entities = _world_entities(initial_world)
    if not entities:
        return ""
    picked = random.Random(rng_seed).choice(entities)
    return json.dumps(picked, ensure_ascii=False, indent=2)


_RESEARCH_SYSTEM = "You are a helpful assistant."


def _research_user(plan: TaskPlan, compiled: CompiledOpenDomain,
                   initial_world: Any = None,
                   prompt_name: str = "research_agent.txt") -> str:
    """Research brief: act as this person's research assistant and investigate from the seed entity.

    No synthesizer metadata, size ranges, or identity-disclosure snippets are
    injected. The loop's step cap only guards against infinite loops and is not
    stated in the prompt. The research agent sees all knowledge tools of the
    domain. The prompt contains a single entity, not the whole world. In batch
    generation that entity comes from without-replacement allocation within the
    world; single-task research draws it from plan.seed.
    """
    del compiled
    return prompt_loader.render(
        prompt_name,
        persona=plan.persona.text,
        seed=_sample_seed_entity(
            initial_world, plan.seed,
            assigned=plan.payload.get("seed_entity")
            if isinstance(plan.payload, Mapping) else None),
        archetype=plan.archetype,
        archetype_desc=plan.archetype_desc,
        verify=plan.raw_spec.get("archetype_verify", ""),
        min_calls=_plan_min_calls(plan),
    )


def _plan_min_calls(plan: TaskPlan) -> int:
    """min_distinct_calls for this task's archetype (tuned by feedback from Teacher Acc; default 5)."""
    from . import proposal
    return proposal.min_calls_of(plan.raw_spec.get("archetype_min_distinct_calls"))

def evidence_topology_for_trace(calls: Sequence[CallRecord]) -> dict[str, Any]:
    """Determine the evidence_topology of the evidence sub-trace after execution.

    Evidence topology is derived from actual runtime dependencies. A possible
    edge in the tool graph does not imply that a trajectory transferred a value;
    only dependencies proven from call arguments are recorded.

    Rule: if any call in the evidence witness has a parent that is also in the
    witness (i.e. there is a real handoff edge), the kind is
    ``linked_retrieval``; otherwise it is ``independent_observations``. This is
    observational only: the value is written to task metadata and audit results
    for analysis/filtering, and no gate checks it.
    """
    by_id = {call.identity: call for call in calls}
    handoffs = [
        {"from_call": parent, "to_call": call.identity,
         "from_tool": by_id[parent].tool, "to_tool": call.tool}
        for call in calls for parent in call.depends_on if parent in by_id
    ]
    if not handoffs:
        return {"kind": "independent_observations", "handoffs": []}
    return {
        "kind": "linked_retrieval",
        "handoffs": sorted(handoffs, key=lambda item: (item["to_call"],
                                                       item["from_call"])),
    }

def _assistant_turn(message: Any) -> dict[str, Any]:
    """Keep the model's full content and reasoning for this turn, without truncation."""
    content = getattr(message, "content", None)
    reasoning = getattr(message, "reasoning_content", None)
    extra = getattr(message, "model_extra", None) or {}
    if reasoning is None and isinstance(extra, dict):
        reasoning = extra.get("reasoning_content")
    if hasattr(message, "model_dump"):
        dumped = message.model_dump()
        if content is None:
            content = dumped.get("content")
        if reasoning is None:
            reasoning = dumped.get("reasoning_content")
    tool_calls = []
    for call in list(getattr(message, "tool_calls", None) or []):
        function = getattr(call, "function", None)
        tool_calls.append({
            "id": getattr(call, "id", None),
            "name": getattr(function, "name", None),
            "arguments": getattr(function, "arguments", None),
        })
    return {
        "content": content if content is not None else "",
        "reasoning_content": reasoning if reasoning is not None else "",
        "tool_calls": tool_calls,
    }


def _dependency_cursor(trace: ExecutionTrace) -> tuple[list[tuple[CallRecord, Any]], set[str]]:
    """Rebuild value-passing bookkeeping from an existing trace so the same dialogue can keep calling tools."""
    previous: list[tuple[CallRecord, Any]] = []
    supplied: set[str] = set()
    for record in trace.calls:
        if not (record.success and record.relevant):
            continue
        try:
            parsed = json.loads(record.observation)
        except Exception:
            parsed = record.observation
        previous.append((record, parsed))
        supplied.update(all_dependency_tokens(record.arguments))
    return previous, supplied


def continue_research_after_review(
        plan: TaskPlan, backend: GenericEvoSynthBackend,
        compiled: CompiledOpenDomain, client: OpenAI,
        state: dict[str, Any], reason: str) -> ExecutionTrace:
    """Append a round of review feedback to the original research dialogue and have the assistant rewrite the task and answer."""
    messages = state.get("research_messages")
    trace = state.get("research_trace")
    if not isinstance(messages, list) or not isinstance(trace, ExecutionTrace):
        raise runtime._ResearchAttemptIncomplete(
            "research dialogue is unavailable for a coherence revision")
    return _execute_research_once(
        plan, backend, compiled, client, state,
        resume_messages=messages,
        resume_trace=trace,
        resume_user=prompt_loader.render(
            "research_coherence_revise.txt", reason=str(reason)[:2000],
            min_calls=_plan_min_calls(plan)),
    )


def _conclusion_problem(conclusion: str, trace: ExecutionTrace) -> str:
    """Check whether the conclusion is usable downstream; return "" if so, otherwise a concrete problem for the agent."""
    from . import proposal
    if not conclusion.strip():
        return "the reply was empty"
    try:
        _question, _answer, evidence = proposal._task_and_answer(conclusion)
    except runtime._ResearchAttemptIncomplete as exc:
        return str(exc)
    return proposal.evidence_format_problems(trace, evidence)


def _repair_conclusion(conclusion: str, *, trace: ExecutionTrace,
                       messages: list[dict[str, Any]], client: OpenAI,
                       assistant_turns: list[Any], enable_thinking: bool,
                       max_repairs: int = 2, min_calls: int = 5) -> str:
    """Have the agent fix the conclusion on the spot when tags are missing, evidence is
    malformed, or it cites failed calls.

    Only the final output is rewritten; the investigation is not rerun and no
    tools are called. If repair fails, the original conclusion is passed to
    downstream validation.
    """
    successful = ", ".join(call.identity for call in trace.calls if call.success) or "none"
    for _ in range(max_repairs):
        problem = _conclusion_problem(conclusion, trace)
        if not problem:
            return conclusion
        if conclusion.strip():
            messages_tail = {"role": "user", "content": prompt_loader.render(
                "research_finalize_repair.txt", problem=problem,
                successful=successful, min_calls=min_calls)}
        else:
            messages_tail = {"role": "user", "content": prompt_loader.render(
                "research_finalize_repair.txt", problem="the reply was empty",
                successful=successful, min_calls=min_calls)}
        messages.append(messages_tail)
        response = runtime._chat(
            client, model=runtime.runtime_config().agent_model,
            messages=messages, temperature=0.1,
            max_tokens=runtime.GENERATION_MAX_TOKENS,
            extra_body={"enable_thinking": enable_thinking})
        reply = response.choices[0].message
        assistant_turns.append(_assistant_turn(reply))
        messages.append(runtime._message_dict(reply))
        repaired = str(reply.content or "").strip()
        if repaired:
            conclusion = repaired
    return conclusion


def _execute_research_once(plan: TaskPlan, backend: GenericEvoSynthBackend,
                           compiled: CompiledOpenDomain, client: OpenAI,
                           state: dict[str, Any] | None = None,
                           retry_feedback: str = "",
                           user_prompt_name: str = "research_agent.txt",
                           enable_thinking: bool = True,
                           resume_messages: list[dict[str, Any]] | None = None,
                           resume_trace: ExecutionTrace | None = None,
                           resume_user: str = "") -> ExecutionTrace:
    state = state if state is not None else {}
    assistant_turns = state.setdefault("assistant_turns", [])
    if resume_messages is None:
        assistant_turns.clear()
    # The research agent sees all knowledge tools of the domain by default;
    # connected_tools in raw_spec holds that full set, and falls back to all
    # tools when missing.
    connected = list(plan.raw_spec.get("connected_tools") or ())
    selected = connected or [tool.public_name for tool in compiled.tools]
    schemas = compiled.public_schemas(selected)
    if resume_messages is not None:
        messages = resume_messages
        trace = resume_trace if resume_trace is not None else ExecutionTrace()
        trace.conclusion = ""
        if resume_user:
            messages.append({"role": "user", "content": resume_user})
        previous, supplied = _dependency_cursor(trace)
    else:
        messages = [
            {"role": "system", "content": _RESEARCH_SYSTEM},
            {"role": "user", "content": _research_user(
                plan, compiled, backend.initial_world, prompt_name=user_prompt_name)},
        ]
        if retry_feedback:
            messages.append({"role": "user", "content": prompt_loader.render(
                "research_agent_retry.txt", feedback=retry_feedback[:4000])})
        trace = ExecutionTrace()
        previous = []
        supplied = set()
    final_conclusion = ""
    consecutive_failures = 0
    forced_continuations = 0
    force_tool_next = False

    # Tool declarations within the connected_tools subset are always visible.
    # The execution agent chooses actions only from its current purpose, the
    # tool declarations, and observations returned so far; dataset coverage and
    # cross-round history never enter its context. Distribution-level
    # anti-collapse happens only when the connected_tools subset is sampled.

    def coverage_gaps() -> list[str]:
        """Return gaps in the facts the answer still lacks, not gaps in contractual obligations.

        Only one mechanical gap is checked: no successful observation at all.
        No specific tool is required to succeed, and other semantic constraints
        are left to the research agent and the coherence check. The goal is not
        to satisfy a contract but to reach a point where the answer can be
        determined.

        Early wrap-up is recoverable: when this returns a non-empty list, the
        execution loop forces one more valid tool call.
        """
        successful = trace.relevant_successful_calls
        gaps: list[str] = []
        if not successful:
            gaps.append("no knowledge observation has been attempted")
        return gaps
    # The step limit is only a process safety cap; it is not stated in the
    # prompt and is not used as a "budget exhausted" reason to stop.
    step_limit = 28
    wrapup_at = step_limit - 8
    wrapup_sent = False
    for step_index in range(step_limit):
        runtime._check_task_deadline("research loop")
        if step_index >= wrapup_at and not wrapup_sent:
            wrapup_sent = True
            messages.append({"role": "user", "content": prompt_loader.render(
                "research_wrapup_reminder.txt",
                used=str(len(trace.calls)), limit=str(step_limit))})
        # Expose only declarations within the connected_tools subset; the execution agent chooses based on current observations.
        active_schemas = schemas
        response = runtime._chat(
            client, model=runtime.runtime_config().agent_model,
            messages=messages, tools=active_schemas,
            tool_choice="required" if force_tool_next else "auto",
            parallel_tool_calls=False,
            temperature=0.35, max_tokens=runtime.GENERATION_MAX_TOKENS,
            extra_body={"enable_thinking": enable_thinking})
        force_tool_next = False
        message = response.choices[0].message
        assistant_turns.append(_assistant_turn(message))
        messages.append(runtime._message_dict(message))
        if not message.tool_calls:
            missing = coverage_gaps()
            if missing and forced_continuations < step_limit:
                messages.append({"role": "user", "content": prompt_loader.render(
                    "research_continue.txt", missing="; ".join(missing))})
                forced_continuations += 1
                force_tool_next = True
                continue
            final_conclusion = str(message.content or "").strip()
            break
        raw_call = message.tool_calls[0]
        public_name = str(raw_call.function.name)
        try:
            arguments = json.loads(raw_call.function.arguments or "{}")
            if not isinstance(arguments, Mapping):
                raise TypeError("tool arguments must be an object")
        except Exception as exc:
            observation = f"Error: invalid arguments: {exc}"
            trace.calls.append(CallRecord(
                len(trace.calls) + 1, public_name, {}, observation, False,
                "execution", "invalid_arguments", call_id=f"q{len(trace.calls) + 1}",
                relevant=True, kind="observation", state_changed=False))
            messages.append({"role": "tool", "tool_call_id": raw_call.id,
                             "content": observation})
            consecutive_failures += 1
            if consecutive_failures >= runtime.MAX_CONSECUTIVE_TOOL_FAILURES:
                raise runtime._ResearchAttemptIncomplete(
                    "consecutive invalid tool calls exhausted recovery budget")
            continue
        try:
            tool = compiled.by_public_name(public_name)
            arguments = normalize_arguments(tool, arguments)
        except Exception as exc:
            observation = f"Error: {type(exc).__name__}: {str(exc)[:1200]}"
            trace.calls.append(CallRecord(
                len(trace.calls) + 1, public_name, dict(arguments), observation, False,
                "execution", "invalid_tool_call", call_id=f"q{len(trace.calls) + 1}",
                relevant=True, kind="observation", state_changed=False))
            messages.append({"role": "tool", "tool_call_id": raw_call.id,
                             "content": observation})
            consecutive_failures += 1
            if consecutive_failures >= runtime.MAX_CONSECUTIVE_TOOL_FAILURES:
                raise runtime._ResearchAttemptIncomplete(
                    "consecutive invalid tool calls exhausted recovery budget")
            continue
        # During execution there are no "inputs already given by the task text",
        # so an empty list is passed. Any value disclosed by an observation
        # therefore counts as real value passing, even if it later also appears
        # in the task text (which is written after execution).
        dependencies = infer_runtime_dependencies(
            current_arguments=arguments, previous=previous,
            previously_supplied=supplied, known_inputs=[])
        # Tool declarations may have required fields; a missing field on the
        # model's first try must not crash the whole synthesis attempt. Backend
        # validation errors are returned to the agent as ordinary tool errors so
        # it can fix the arguments next turn. This layer is domain- and
        # tool-agnostic.
        observation = "Error: tool call did not run"
        row = None
        success = False
        for recovery_attempt in range(runtime.MAX_TOOL_RECOVERY_ATTEMPTS):
            runtime._check_task_deadline("tool materialization")
            try:
                observation = backend.call(public_name, arguments, source="execution")
                row = backend.last_row
                success = not observation.startswith("Error:") and row is not None
            except (WorldInfrastructureError, WorldMaterializationError):
                raise
            except Exception as exc:
                observation = f"Error: {type(exc).__name__}: {str(exc)[:1200]}"
                row = None
                success = False
            runtime._log_event("tool_call", phase="execution", tool=public_name,
                       arguments=dict(arguments), observation=observation,
                       success=success, recovery_attempt=recovery_attempt + 1,
                       backend_event=(backend.call_log[-1]
                                      if backend.call_log else None))
            if success:
                break
            if not runtime._recoverable_tool_failure(observation):
                break
            if recovery_attempt + 1 < runtime.MAX_TOOL_RECOVERY_ATTEMPTS:
                time.sleep(min(2, recovery_attempt + 1))
        relevant = tool.knowledge
        call_id = f"q{len(trace.calls) + 1}"
        produces = tuple(
            "claim:" + sha256(canonical_json([
                call_id, item.get("predicate"), item.get("row"), item.get("value")
            ]).encode()).hexdigest()[:20]
            for item in (row.claims if row is not None else ()))
        record = CallRecord(
            len(trace.calls) + 1, public_name, dict(arguments), observation, success,
            "execution", str(backend.call_log[-1].get("provenance", "error"))
            if backend.call_log else "error", call_id=call_id,
            depends_on=dependencies if relevant else (), produces=produces,
            relevant=relevant, kind="observation" if relevant else "reasoning",
            state_changed=False)
        trace.calls.append(record)
        if success and relevant:
            consecutive_failures = 0
            try:
                parsed_observation = json.loads(observation)
            except Exception:
                parsed_observation = observation
            previous.append((record, parsed_observation))
            supplied.update(all_dependency_tokens(arguments))
        elif not success:
            # A world-side materialization failure is not an agent call error: it
            # has its own consecutive-failure limit (the backend escalates to
            # WorldMaterializationError after >=3 in a row and abandons the seed),
            # so it does not consume the agent's failure budget and the
            # investigation may continue with different arguments.
            last_provenance = str(
                backend.call_log[-1].get("provenance") or ""
            ) if backend.call_log else ""
            if last_provenance != "materialization_error":
                consecutive_failures += 1
        messages.append({"role": "tool", "tool_call_id": raw_call.id,
                         "content": observation[:16000]})
        if consecutive_failures >= runtime.MAX_CONSECUTIVE_TOOL_FAILURES:
            raise runtime._ResearchAttemptIncomplete(
                "consecutive tool failures exhausted recovery budget")
    # EvoSynth keeps the execution agent's observation-based conclusion as is,
    # with no separate completion-audit loop.
    if not final_conclusion:
        budget_user = {"role": "user", "content": prompt_loader.load_prompt(
            "research_budget_exhausted.txt")}
        messages.append(budget_user)
        for _closing_try in range(2):
            response = runtime._chat(
                client, model=runtime.runtime_config().agent_model,
                messages=messages,
                temperature=0.1, max_tokens=runtime.GENERATION_MAX_TOKENS,
                extra_body={"enable_thinking": enable_thinking})
            closing = response.choices[0].message
            assistant_turns.append(_assistant_turn(closing))
            messages.append(runtime._message_dict(closing))
            final_conclusion = str(closing.content or "").strip()
            if final_conclusion:
                break
            messages.append({"role": "user", "content": "Your reply was empty. "
                             + prompt_loader.load_prompt("research_budget_exhausted.txt")})
    final_conclusion = _repair_conclusion(
        final_conclusion, trace=trace, messages=messages, client=client,
        assistant_turns=assistant_turns, enable_thinking=enable_thinking,
        min_calls=_plan_min_calls(plan))
    if not final_conclusion:
        # Keep the context so the next attempt can resume from existing observations instead of starting over.
        state["research_messages"] = messages
        state["research_trace"] = trace
        raise ValueError("research execution produced no conclusion")
    trace.conclusion = final_conclusion
    state["research_messages"] = messages
    state["research_trace"] = trace
    return trace


def construction_trace_payload(*, task_id: str, state: Mapping[str, Any],
                               trace: ExecutionTrace) -> dict[str, Any]:
    """Full research-agent dialogue, including each turn's reasoning_content, saved alongside the published task."""
    return {
        "task_id": task_id,
        "assistant_turns": list(state.get("assistant_turns") or []),
        "messages": list(state.get("research_messages") or []),
        "calls": [call.to_dict() for call in trace.calls],
        "conclusion": trace.conclusion,
        "evidence": list(state.get("evidence") or ()),
        "coherence_turns": list(state.get("coherence_turns") or []),
    }

def _compile_derivation(_plan: TaskPlan, trace: ExecutionTrace) -> DerivationGraph:
    nodes = tuple(DerivationNode(
        node_id=call.identity, operation=call.tool, inputs=call.depends_on,
        kind="observation", metadata={"arguments": dict(call.arguments)})
        for call in trace.relevant_successful_calls)
    return DerivationGraph(nodes)
