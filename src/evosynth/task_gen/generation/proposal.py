"""Extract the task text and answer from the research conclusion and run one task-coherence check."""
from __future__ import annotations

import re
from typing import Any, Mapping

from openai import OpenAI

from evosynth.utils import extract_json
from evosynth.task_gen.generation import prompt_loader
from evosynth.task_gen.common.synthesis import ExecutionTrace, TaskPlan

from . import runtime

_QUESTION_RE = re.compile(r"<question>\s*(.*?)\s*</question>", re.I | re.S)
_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.I | re.S)
_EVIDENCE_RE = re.compile(r"<evidence>\s*(.*?)\s*</evidence>", re.I | re.S)
_OUTPUT_RE = re.compile(r"<output>\s*(.*?)\s*</output>", re.I | re.S)
_COHERENCE_RETRY = (
    "Return the verdict inside <output></output>. The tag must contain JSON "
    "with exactly two fields: \"coherent\" (boolean) and \"reason\" (string). "
    "No other fields."
)


def _task_and_answer(conclusion: str) -> tuple[str, str, list[str]]:
    """Extract the task plus the lightweight evidence block from the conclusion."""
    question_match = _QUESTION_RE.search(conclusion or "")
    answer_match = _ANSWER_RE.search(conclusion or "")
    question = " ".join(question_match.group(1).split()).strip() if question_match else ""
    answer = " ".join(answer_match.group(1).split()).strip() if answer_match else ""
    if not question or not answer:
        raise runtime._ResearchAttemptIncomplete(
            "research conclusion is missing a non-empty <question> or <answer>")
    evidence_match = _EVIDENCE_RE.search(conclusion or "")
    evidence = [line.strip() for line in (evidence_match.group(1).splitlines()
                                          if evidence_match else ())
                if line.strip()]
    return question, answer, evidence


# Lenient parsing: arrows may be written as ``<-`` / ``←`` / ``<=`` etc., the
# ``call_id=`` and ``field=`` prefixes are optional, and the separator may be a
# comma or semicolon. A stricter format would reject evidence with correct content.
_EVIDENCE_LINE_RE = re.compile(
    r"^[-*•]\s*(?P<value>.+?)\s*(?:<-+|<=+|←|⟵|⬅|\u27f5)\s*"
    r"(?:call[_ ]?id\s*[=:]\s*)?`?(?P<call>q\d+)`?\s*[,;]\s*"
    r"(?:field\s*[=:]\s*)?(?P<field>.+?)\s*$", re.I)


def evidence_format_problems(trace: ExecutionTrace,
                             evidence: list[str]) -> str:
    """Check only evidence format and call references (not count); return "" if no problems.

    Used during research wrap-up so the agent can fix issues on the spot instead
    of the whole task being rejected at publish time.
    """
    if not evidence:
        return "the <evidence> block is missing or empty"
    by_id = {call.identity: call for call in trace.calls}
    problems: list[str] = []
    for line in evidence:
        match = _EVIDENCE_LINE_RE.match(line)
        if match is None:
            problems.append(f"malformed evidence line: {line[:120]}")
            continue
        call_id = match.group("call").lower()
        call = by_id.get(call_id)
        if call is None:
            problems.append(f"{call_id} does not exist")
        elif not call.success:
            problems.append(f"{call_id} is a FAILED call and cannot be cited")
    return "; ".join(dict.fromkeys(problems))[:1500]


_MIN_EVIDENCE_CALLS = 5
_MIN_EVIDENCE_CALLS_FLOOR = 3


def min_calls_of(value: Any) -> int:
    """Normalize an archetype's min_distinct_calls: default 5, minimum 3."""
    try:
        return max(_MIN_EVIDENCE_CALLS_FLOOR, int(value))
    except (TypeError, ValueError):
        return _MIN_EVIDENCE_CALLS


def validate_evidence(*, trace: ExecutionTrace, evidence: list[str],
                      min_calls: int = _MIN_EVIDENCE_CALLS) -> tuple[bool, str]:
    """Validate evidence citation structure: format, successful calls, and at least min_calls distinct call_ids."""
    min_calls = min_calls_of(min_calls)
    if not evidence:
        return False, "missing evidence block"
    by_id = {call.identity: call for call in trace.calls}
    source_ids: set[str] = set()
    for line in evidence:
        match = _EVIDENCE_LINE_RE.match(line)
        if match is None:
            return False, f"malformed evidence line: {line[:200]}"
        value = match.group("value").strip()
        call_id = match.group("call").lower()
        field = match.group("field").strip()
        call = by_id.get(call_id)
        if call is None or not call.success:
            return False, f"evidence cites unsuccessful or unknown call {call_id}"
        if not value or not field:
            return False, "evidence value and field must be non-empty"
        source_ids.add(call_id)
    if len(source_ids) < min_calls:
        return False, (
            f"evidence cites {len(source_ids)} distinct successful "
            f"call(s); computing the answer must require observations from "
            f"at least {min_calls} distinct successful calls. "
            "Add a natural condition that needs an independent observation "
            "from another call, and cite that call.")
    return True, ""


def _coherence_verdict(raw: str) -> dict[str, Any] | None:
    """Accept only a JSON object inside the <output> tag with exactly coherent/reason."""
    match = _OUTPUT_RE.search(raw or "")
    if match is None:
        return None
    parsed = extract_json(match.group(1))
    audit = dict(parsed) if isinstance(parsed, Mapping) else {}
    if (set(audit) == {"coherent", "reason"}
            and isinstance(audit.get("coherent"), bool)
            and isinstance(audit.get("reason"), str)):
        return audit
    return None


def _audit_task_coherence(
        task_text: str, answer: str, client: OpenAI,
        state: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """Task Coherence / Semantic Consistency: one model check of internal consistency.

    Judges only three things: whether conditions contradict each other, whether
    the wording is natural and unambiguous, and whether
    question→conditions→answer all refer to the same thing. It does not judge
    task quality, difficulty, or benchmark-likeness. The verdict is read only
    from JSON inside the <output> tag. Fails closed if neither of two rounds
    yields a valid verdict.
    """
    prompt = prompt_loader.render(
        "task_coherence_audit.txt",
        task_text=task_text,
        answer=answer,
    )
    messages = [{"role": "user", "content": prompt}]
    attempts: list[dict[str, Any]] = []
    for attempt in range(2):
        response = runtime._chat(
            client, model=runtime.runtime_config().agent_model,
            temperature=0, max_tokens=4096, messages=messages,
            extra_body={"enable_thinking": True})
        message = response.choices[0].message
        raw = message.content or ""
        audit = _coherence_verdict(raw)
        valid = audit is not None
        debug = {
            "attempt": attempt + 1,
            "finish_reason": str(getattr(response.choices[0], "finish_reason", "") or ""),
            "content": raw,
            "reasoning_content": getattr(message, "reasoning_content", None) or "",
            "validation_status": "ok" if valid else "invalid_contract",
        }
        attempts.append(debug)
        coherence_turns = state.setdefault("coherence_turns", [])
        coherence_turns.append({
            "content": raw,
            "reasoning_content": debug["reasoning_content"],
        })
        state["task_coherence_debug"] = {**debug, "attempts": attempts}
        if audit is not None:
            return (bool(audit["coherent"]), str(audit["reason"])[:500],
                    state["task_coherence_debug"])
        if attempt == 0:
            messages.extend([
                {"role": "assistant", "content": raw},
                {"role": "user", "content": _COHERENCE_RETRY},
            ])
    return (False, "task_coherence_check_returned_no_valid_verdict",
            state["task_coherence_debug"])


def _propose(plan: TaskPlan, trace: ExecutionTrace, _outcome: Mapping[str, Any],
             _client: OpenAI, state: dict[str, Any]) -> Mapping[str, Any]:
    """Task text and answer both come from the research conclusion."""
    del plan
    question, answer, evidence = _task_and_answer(trace.conclusion)
    state["task_text"] = question
    state["answer"] = answer
    state["evidence"] = evidence
    state["naturalized_task"] = question
    state["private_values"] = [answer]
    state["public_values"] = [
        dict(call.arguments) for call in trace.relevant_successful_calls]
    return {"task_instruct": question, "answer": answer,
            "evidence": evidence}


def _naturalize(_plan: TaskPlan, proposal: Mapping[str, Any]) -> str:
    return str(proposal.get("task_instruct") or "").strip()
