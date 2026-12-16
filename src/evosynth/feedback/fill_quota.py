"""Quota-fill loop: synthesize tasks -> teacher rollout+check -> count passes per bucket ->
top up only buckets with a deficit until every bucket is full.

Goal: ``--target-total`` new tasks that are both published and judged PASS in rollout, with
each synthesis object (base archetype / variant) matching the integer quota derived from
``archetype_mix * target_total``.

Flow (one subdirectory ``<work-dir>/rounds/round_XX`` per round; all state is on disk, so a
run can be interrupted and resumed at any time):

1. Read ``archetype_mix`` from the feedback output and convert it with the largest-remainder
   method into integer quotas ``Q_b`` summing to ``target_total``.
2. Scan existing rounds: per-bucket published count and rollout-passed count.
3. Deficit ``D_b = Q_b - passed``. If all are <= 0, finalize.
4. For each bucket with a deficit, request ``ceil(D_b * margin / yield_b)`` published tasks.
   ``yield_b`` is the bucket's post-publish rollout pass rate: initialized from the parent
   family's trace_check_pass_rate and blended with observed counts via pseudo-count smoothing.
5. Run strict-quota synthesis with ``--archetype-quota`` (only unfilled buckets are sampled;
   excess tasks for full buckets are not published), then run teacher rollout on the new tasks.
   Return to step 2.
6. Finalize: randomly trim each bucket's passed tasks to exactly ``Q_b``, symlink them into
   ``final/tasks`` and ``final/rollout``, and write ``final/manifest.json``.

See scripts/fill_quota.sh for usage.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import threading
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import supply

PRIOR_WEIGHT = 10        # pseudo-count weight for the yield prior
DEFAULT_YIELD = 0.7      # fallback post-publish pass rate when no prior is available
MIN_YIELD = 0.25         # floor on estimated pass rate to prevent request blow-up
SEED_STRIDE = 10_000_000  # seed stride between rounds so task ids never collide


def largest_remainder(mix: Mapping[str, float], total: int) -> dict[str, int]:
    """Convert proportions into integer quotas summing to total (largest-remainder method, ties broken stably by name)."""
    weights = {k: float(v) for k, v in mix.items() if v > 0}
    norm = sum(weights.values())
    if not weights or norm <= 0:
        raise ValueError("archetype_mix is empty")
    exact = {k: total * v / norm for k, v in weights.items()}
    quota = {k: int(math.floor(v)) for k, v in exact.items()}
    left = total - sum(quota.values())
    order = sorted(exact, key=lambda k: (exact[k] - quota[k], k), reverse=True)
    for name in order[:left]:
        quota[name] += 1
    return quota


def yield_priors(audit_report: Mapping[str, Any] | None, capabilities: Sequence[Mapping[str, Any]],
                 buckets: Sequence[str]) -> dict[str, float]:
    """Post-publish pass-rate prior per bucket: variants use their parent family's trace_check_pass_rate."""
    parent_of = {str(e["archetype"]): str(e.get("parent") or e["archetype"]) for e in capabilities}
    families = (audit_report or {}).get("families") or {}
    priors = {}
    for name in buckets:
        rate = (families.get(parent_of.get(name, name)) or {}).get("trace_check_pass_rate")
        priors[name] = min(1.0, max(MIN_YIELD, float(rate))) if rate else DEFAULT_YIELD
    return priors


_ROLLOUT_FINAL_STATUSES = {"PASS", "FAIL", "answer_judge_error", "exception"}


def _rollout_statuses(round_dir: Path) -> dict[str, tuple[str, str]]:
    status: dict[str, tuple[str, str]] = {}
    for path in (round_dir / "rollout").glob("uwg_*.json"):
        if path.name.endswith(".public.json"):
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        st = str(payload.get("status") or "")
        ans = str(payload.get("answer_correct") or "")
        if st in _ROLLOUT_FINAL_STATUSES:
            status[path.stem] = (st, ans)
    return status


def scan_rounds(work_dir: Path) -> dict[str, Any]:
    """Scan all rounds: per-bucket published / evaluated / passed counts, plus passed task ids mapped to their round."""
    published: Counter = Counter()
    evaluated: Counter = Counter()
    qualified: Counter = Counter()
    passed: dict[str, list[tuple[str, str]]] = {}   # bucket -> [(round_name, task_id)]
    unrolled = 0
    for round_dir in sorted((work_dir / "rounds").glob("round_*")):
        index = supply.task_archetypes(round_dir)
        status = _rollout_statuses(round_dir)
        for task_id, archetype in index.items():
            published[archetype] += 1
            if task_id not in status:
                unrolled += 1
            else:
                evaluated[archetype] += 1
                st, ans = status[task_id]
                if st == "PASS" and ans == "PASS":
                    qualified[archetype] += 1
                    passed.setdefault(archetype, []).append((round_dir.name, task_id))
    return {"published": published, "evaluated": evaluated, "qualified": qualified,
            "passed": passed, "unrolled": unrolled}


def plan_round(quota: Mapping[str, int], state: Mapping[str, Any], priors: Mapping[str, float],
               margin: float) -> dict[str, int]:
    """Number of published tasks to request per bucket this round; buckets with no deficit are omitted."""
    request: dict[str, int] = {}
    evaluated = state.get("evaluated") or state["published"]
    for name, target in quota.items():
        deficit = target - state["qualified"].get(name, 0)
        if deficit <= 0:
            continue
        ev, qual = evaluated.get(name, 0), state["qualified"].get(name, 0)
        est = (qual + PRIOR_WEIGHT * priors[name]) / (ev + PRIOR_WEIGHT)
        est = max(MIN_YIELD, min(1.0, est))
        request[name] = max(deficit, math.ceil(deficit * margin / est))
    return request


def _run(cmd: Sequence[str], env: Mapping[str, str], log_path: Path) -> int:
    """Tee subprocess output to both the terminal and a log file in chunks, preserving ``\\r`` progress-bar updates."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("[fill] $", " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        list(cmd), env=dict(env), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert proc.stdout is not None

    def _forward() -> None:
        with open(log_path, "ab") as log:
            while True:
                chunk = proc.stdout.read(4096)
                if not chunk:
                    break
                log.write(chunk)
                log.flush()
                sys.stdout.buffer.write(chunk)
                sys.stdout.buffer.flush()

    copier = threading.Thread(target=_forward)
    copier.start()
    code = proc.wait()
    copier.join()
    sys.stdout.buffer.write(b"\n")
    sys.stdout.buffer.flush()
    return code


def finalize(work_dir: Path, quota: Mapping[str, int], state: Mapping[str, Any], seed: int) -> dict[str, Any]:
    """Randomly trim each bucket to exactly Q_b passed tasks and symlink them into final/tasks and final/rollout."""
    final = work_dir / "final"
    tasks_out, rollout_out = final / "tasks", final / "rollout"
    for folder in (tasks_out, rollout_out):
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.iterdir():
            old.unlink()
    rng = random.Random(seed)
    selected: dict[str, list[str]] = {}
    shortfall: dict[str, int] = {}
    for name, target in quota.items():
        pool = sorted(state["passed"].get(name, []))
        chosen = pool if len(pool) <= target else sorted(rng.sample(pool, target))
        selected[name] = [task_id for _, task_id in chosen]
        shortfall[name] = max(0, target - len(chosen))
        for round_name, task_id in chosen:
            round_dir = work_dir / "rounds" / round_name
            for suffix in (".json", ".public.json", ".construction_trace.json"):
                src = round_dir / "tasks" / f"{task_id}{suffix}"
                if src.exists():
                    (tasks_out / src.name).symlink_to(src.resolve())
            src = round_dir / "rollout" / f"{task_id}.json"
            if src.exists():
                (rollout_out / src.name).symlink_to(src.resolve())
    total = sum(len(v) for v in selected.values())
    manifest = {
        "target_total": sum(quota.values()), "selected_total": total,
        "complete": not any(shortfall.values()),
        "buckets": {name: {
            "quota": quota[name], "selected": len(selected[name]),
            "share": round(len(selected[name]) / total, 4) if total else 0.0,
            "target_share": round(quota[name] / max(1, sum(quota.values())), 4),
            "published": state["published"].get(name, 0),
            "qualified": state["qualified"].get(name, 0),
            "surplus_dropped": max(0, state["qualified"].get(name, 0) - quota[name]),
            "shortfall": shortfall[name]} for name in quota},
        "task_ids": {name: ids for name, ids in selected.items()},
    }
    (final / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--feedback-dir", type=Path, required=True,
                   help="output directory of a feedback round (containing capabilities.json / curriculum.json / audit_report.json)")
    p.add_argument("--target-total", type=int, required=True, help="total new tasks to accumulate (published and rollout PASS)")
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--tool-info", type=Path, required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--api-key-file", type=Path, required=True)
    p.add_argument("--world-base-url", required=True)
    p.add_argument("--world-model", required=True)
    p.add_argument("--world-api-key-file", type=Path, required=True)
    p.add_argument("--rollout-model", default=None, help="teacher rollout model; defaults to --model")
    p.add_argument("--workers", type=int, default=90, help="synthesis concurrency")
    p.add_argument("--rollout-workers", type=int, default=100)
    p.add_argument("--companions", type=int, default=8)
    p.add_argument("--world-samples-per-initial-world", type=int, default=3)
    p.add_argument("--seed-start", type=int, default=20261020)
    p.add_argument("--margin", type=float, default=1.15, help="request safety factor (>1 reduces extra rounds)")
    p.add_argument("--max-rounds", type=int, default=8)
    p.add_argument("--select-seed", type=int, default=0, help="random seed for final trimming")
    p.add_argument("--dry-run", action="store_true", help="print quotas and first-round request only; make no LLM calls")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    fb = args.feedback_dir
    curriculum = json.loads((fb / "curriculum.json").read_text(encoding="utf-8"))
    mix = curriculum.get("archetype_mix") or {}
    if not mix:
        print("[fill] curriculum.json has no archetype_mix", file=sys.stderr)
        return 2
    capabilities = json.loads((fb / "capabilities.json").read_text(encoding="utf-8"))
    names = {str(e["archetype"]) for e in capabilities}
    missing = sorted(set(mix) - names)
    if missing:
        print(f"[fill] archetype_mix names not in capabilities.json: {missing}", file=sys.stderr)
        return 2
    audit_path = fb / "audit_report.json"
    audit_report = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else None

    quota = largest_remainder(mix, args.target_total)
    priors = yield_priors(audit_report, capabilities, list(quota))
    work = args.work_dir
    work.mkdir(parents=True, exist_ok=True)
    (work / "quota_target.json").write_text(json.dumps(quota, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[fill] target {args.target_total}: {quota}", flush=True)

    state = scan_rounds(work)
    if args.dry_run:
        print(f"[fill] yield priors: {priors}")
        print(f"[fill] first-round request: {plan_round(quota, state, priors, args.margin)}")
        return 0

    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2]) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["CURRICULUM_JSON"] = str(fb / "curriculum.json")   # anchor_hints etc. still apply; quota overrides archetype sampling
    env["EVOSYNTH_WORLD_SAMPLES_PER_INITIAL_WORLD"] = str(args.world_samples_per_initial_world)
    # Match generate_tasks.sh: print synthesis-stage events to the terminal.
    # Subprocess stdout is a pipe, so disable buffering or progress only flushes in full blocks.
    env["EVOSYNTH_STDOUT_PROGRESS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    # Share the banned-seed list with generate_tasks.sh when running this module directly.
    env.setdefault(
        "EVOSYNTH_BANNED_SEEDS",
        str(Path(__file__).resolve().parents[3] / "outputs/banned_seeds.json"))
    env.setdefault("EVOSYNTH_PUBLISH_REBUILD_ATTEMPTS", "2")
    py = sys.executable
    log_dir = work / "logs"

    def rollout(round_dir: Path) -> int:
        cmd = [py, "-m", "evosynth.task_infer.rollout_tasks",
               "--tasks-dir", str(round_dir / "tasks"), "--output-dir", str(round_dir / "rollout"),
               "--workers", str(args.rollout_workers),
               "--base-url", args.base_url, "--model", args.rollout_model or args.model,
               "--api-key-file", str(args.api_key_file)]
        return _run(cmd, env, log_dir / f"{round_dir.name}.rollout.log")

    for round_index in range(args.max_rounds):
        # First finish rollouts for any existing rounds left incomplete by an earlier interruption
        for round_dir in sorted((work / "rounds").glob("round_*")):
            if scan_rounds_dir_unrolled(round_dir):
                rollout(round_dir)
        state = scan_rounds(work)
        request = plan_round(quota, state, priors, args.margin)
        report = {name: {"quota": quota[name], "published": state["published"].get(name, 0),
                         "qualified": state["qualified"].get(name, 0)} for name in quota}
        print(f"[fill] round {round_index} status: {json.dumps(report, ensure_ascii=False)}", flush=True)
        if not request:
            print("[fill] all buckets filled", flush=True)
            break
        round_dir = work / "rounds" / f"round_{len(list((work / 'rounds').glob('round_*'))):02d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        (round_dir / "request.json").write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[fill] {round_dir.name} request: {request}", flush=True)
        cmd = [py, "-m", "evosynth.task_gen.generate_tasks",
               "--tool-info", str(args.tool_info), "--capabilities", str(fb / "capabilities.json"),
               "--companions", str(args.companions), "--output-dir", str(round_dir),
               "--archetype-quota", str(round_dir / "request.json"),
               "--seed-start", str(args.seed_start + SEED_STRIDE * int(round_dir.name.split("_")[1])),
               "--workers", str(args.workers),
               "--base-url", args.base_url, "--model", args.model, "--api-key-file", str(args.api_key_file),
               "--world-base-url", args.world_base_url, "--world-model", args.world_model,
               "--world-api-key-file", str(args.world_api_key_file),
               "--log-path", str(round_dir / "synthesis.jsonl")]
        code = _run(cmd, env, log_dir / f"{round_dir.name}.generate.log")
        print(f"[fill] generate exit={code} (non-zero means this round did not meet the requested count; deficit carries over)", flush=True)
        rollout(round_dir)
        after = scan_rounds(work)
        gained = sum(after["qualified"].values()) - sum(state["qualified"].values())
        if gained <= 0:
            print("[fill] this round produced no qualified task; stopping to avoid a dead loop", flush=True)
            break

    state = scan_rounds(work)
    manifest = finalize(work, quota, state, args.select_seed)
    print(json.dumps({k: manifest[k] for k in ("target_total", "selected_total", "complete")}
                     | {"buckets": {n: {kk: b[kk] for kk in ("quota", "selected", "share", "target_share", "shortfall")}
                                    for n, b in manifest["buckets"].items()}},
                     ensure_ascii=False, indent=2))
    return 0 if manifest["complete"] else 1


def scan_rounds_dir_unrolled(round_dir: Path) -> bool:
    """Whether the round has published tasks that have not finished rollout+judge (including answer_correct)."""
    index = supply.task_archetypes(round_dir)
    if not index:
        return False
    rollout_dir = round_dir / "rollout"
    for task_id in index:
        path = rollout_dir / f"{task_id}.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return True
        st = str(payload.get("status") or "")
        if st not in _ROLLOUT_FINAL_STATUSES:
            return True
        if st != "exception" and payload.get("answer_correct") not in {"PASS", "FAIL"}:
            return True
    return False


if __name__ == "__main__":
    raise SystemExit(main())
