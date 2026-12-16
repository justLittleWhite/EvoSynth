"""Render OpenAI-format trajectories as Qwen chat-template messages.

Every assistant turn carries a ``<think>`` block (rendered empty when there is
no reasoning, matching the Qwen3 no-think format). Tool results are wrapped in
``<tool_response>`` and tool calls in ``<tool_call>``.
"""
from __future__ import annotations

import json
from pathlib import Path

QWEN_TOOLS_BLOCK = (Path(__file__).resolve().parents[3] / "prompts/messages/qwen_tools_block.txt").read_text(encoding="utf-8")


def to_qwen_messages(system_text: str, tools: list[dict], raw_log: list[dict]) -> list[dict]:
    """Convert an OpenAI trajectory into Qwen chat-template text messages.

    raw_log entries: {"role": "user"/"assistant"/"tool", "content": str,
                   "tool_call": {"name","arguments"} | None,
                   "reasoning": str | None}
    """
    tool_lines = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
    out = [{"role": "system",
            "content": system_text + QWEN_TOOLS_BLOCK.format(tool_lines=tool_lines)}]
    for m in raw_log:
        if m["role"] == "user":
            out.append({"role": "user", "content": m["content"]})
        elif m["role"] == "tool":
            out.append({"role": "user",
                        "content": f"<tool_response>\n{m['content']}\n</tool_response>"})
        elif m["role"] == "assistant":
            # Every assistant turn carries a <think> block; render it empty when
            # there is no reasoning (Qwen3 no-think format) for consistent training data.
            parts = [f"<think>\n{m.get('reasoning') or ''}\n</think>"]
            if m.get("content"):
                parts.append(m["content"])
            if m.get("tool_call"):
                tc = json.dumps(m["tool_call"], ensure_ascii=False)
                parts.append(f"<tool_call>\n{tc}\n</tool_call>")
            out.append({"role": "assistant", "content": "\n".join(parts)})
    return out
