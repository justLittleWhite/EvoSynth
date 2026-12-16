"""Step 1: reference-free per-case diagnosis (Trace-Level Post-Mortem).

Produces one Failure Card for each failed benchmark case using only the task prompt,
available tools, and the agent's trajectory. Results are appended to a JSONL file
one by one, so runs can be resumed.
"""
from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import llm, prompts
from .records import BenchmarkCase

FITS = {"exact", "too_broad", "missing"}
STAGES = {"tool_routing", "argument_grounding", "incomplete_exploration",
          "state_recovery", "computation_and_synthesis"}
BLIND_SIGNALS = {"constraint_omission", "tool_anomaly", "premature_stop", "synthesis_error"}


def normalize_card(raw: Mapping[str, Any], pool_names: set[str]) -> dict[str, Any]:
    """Validate and normalize a diagnosis; raise ValueError if invalid (the caller records an error card)."""
    fit = str(raw.get("archetype_fit") or "").strip()
    stage = str(raw.get("failure_stage") or "").strip()
    gap = str(raw.get("structural_gap") or "").strip()
    rule = str(raw.get("missing_verify_rule") or "").strip()
    if fit not in FITS or stage not in STAGES or not gap or not rule:
        raise ValueError(f"invalid diagnosis fields: fit={fit!r} stage={stage!r}")
    matched = raw.get("matched_archetype")
    matched = str(matched).strip() if matched not in (None, "", "null", "none") else None
    if matched is not None and matched not in pool_names:
        # The model named an archetype not in the pool: treat it as having no matching archetype
        matched, fit = None, "missing"
    if matched is None:
        fit = "missing"
    signal = raw.get("blind_signal")
    signal = signal if signal in BLIND_SIGNALS else None
    try:
        turn = int(raw.get("first_error_turn"))
    except (TypeError, ValueError):
        turn = None
    return {"matched_archetype": matched, "archetype_fit": fit, "failure_stage": stage,
            "blind_signal": signal, "first_error_turn": turn,
            "structural_gap": gap, "missing_verify_rule": rule}


def diagnose_case(case: BenchmarkCase, pool: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    prompt = prompts.render(
        prompts.DIAGNOSE,
        benchmark_question=case.question,
        benchmark_tools=json.dumps(case.tools, ensure_ascii=False),
        model_trajectory=case.trajectory,
        archetype_pool_json=json.dumps(prompts.pool_for_prompt(list(pool)),
                                       ensure_ascii=False, indent=1))
    card = {"case_id": case.case_id, "benchmark": case.benchmark,
            "mode": "blind", "status": "ok"}
    names = {str(e["archetype"]) for e in pool}
    last = ""
    for _ in range(2):  # Retry once with the rejection reason if fields are invalid
        try:
            raw = llm.call_json(prompt + (f"\n\nPREVIOUS ANSWER REJECTED: {last}" if last else ""),
                                max_tokens=12000, temperature=0.6)
            card.update(normalize_card(raw, names))
            return card
        except Exception as exc:  # A single failure must not break the batch; record an error card
            last = f"{type(exc).__name__}: {str(exc)[:300]}"
            if "no parsable JSON" in str(exc):
                break  # call_json already retried with a hint and a larger budget; do not resend the whole round
    card.update(status="error", error=last)
    return card


def load_cards(path: Path) -> list[dict[str, Any]]:
    if not Path(path).exists():
        return []
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def run_diagnosis(cases: Sequence[BenchmarkCase], pool: Sequence[Mapping[str, Any]],
                  out_path: Path, *, workers: int = 8, resume: bool = True) -> list[dict[str, Any]]:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {c["case_id"]: c for c in load_cards(out_path)
            if resume and c.get("status") == "ok"}
    if not resume and out_path.exists():
        out_path.unlink()
    elif done:  # Rewrite the file keeping only successful cards; error cards are re-run
        out_path.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n"
                                    for c in done.values()), encoding="utf-8")
    pending = [c for c in cases if c.case_id not in done]
    lock = threading.Lock()
    cards = list(done.values())
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool_exec, \
            open(out_path, "a", encoding="utf-8") as handle:
        futures = [pool_exec.submit(diagnose_case, case, pool) for case in pending]
        for index, future in enumerate(as_completed(futures), 1):
            card = future.result()
            with lock:
                cards.append(card)
                handle.write(json.dumps(card, ensure_ascii=False) + "\n")
                handle.flush()
            print(f"[diagnose] {index}/{len(pending)} {card['case_id']} "
                  f"{card.get('archetype_fit') or card.get('error')}", flush=True)
    wanted = {c.case_id for c in cases}
    return [c for c in cards if c["case_id"] in wanted]
