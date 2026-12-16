"""Minimal answer envelope required for publication.

The answer is the ``<answer>`` text from the research conclusion, written to
the task metadata as ``correct_answer``.
"""
from __future__ import annotations

from typing import Any, Mapping

from evosynth.task_gen.common.synthesis import ExecutionTrace, TaskPlan

ANSWER_ENVELOPE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"answer": {}},
    "required": ["answer"],
    "additionalProperties": False,
}


def _compile_certificate(_plan: TaskPlan, trace: ExecutionTrace,
                         _outcome: Mapping[str, Any], proposal: Mapping[str, Any],
                         state: Mapping[str, Any]) -> Mapping[str, Any]:
    """Record the extracted answer. The reference call trace is not written to the task bundle."""
    del _plan, trace, _outcome
    answer = str(state.get("answer") or proposal.get("answer") or "").strip()
    if not answer:
        raise ValueError("research answer is missing before publication")
    return {"correct_answer": {"answer": answer}}
