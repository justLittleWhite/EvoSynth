"""Feedback loop entry point: diagnosis -> supply/demand audit -> next-round capabilities / curriculum.

    python -m evosynth.feedback.run --records <records.jsonl|run_dir> ... \
        --capabilities <base_pool.json> --gen-dir <generate output dir> \
        [--rollout-dir <rollout output dir>] [--log-path <synthesis log.jsonl>] \
        --out-dir <this round's feedback dir> --round 1 [--prev-round-dir <previous round's feedback dir>]

``--capabilities`` always takes the original base pool file, which is never modified; variants
are written only to out-dir.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import diagnose, llm, pools, records, supply
from .audit import AuditConfig, run_audit


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("diagnose", "audit", "all"), default="all",
                   help="diagnose: Step 1 only; audit: Step 2/3 from existing failure_cards; all: everything")
    p.add_argument("--records", type=Path, nargs="*", default=[],
                   help="evaluation records.jsonl or run directory (containing normalized/records.jsonl)")
    p.add_argument("--blind", action=argparse.BooleanOptionalAction, default=True,
                   help="Blind diagnosis (default). Use --no-blind to include optional evaluator feedback.")
    p.add_argument("--tools-file", type=Path, default=None,
                   help='optional JSON: {"<benchmark>": [tool names or OpenAI tool schemas]}')
    p.add_argument("--capabilities", type=Path, required=True, help="base pool archetype JSON (never modified)")
    p.add_argument("--prev-round-dir", type=Path, default=None, help="previous round's feedback directory (its variants.json is read)")
    p.add_argument("--gen-dir", type=Path, nargs="+", default=None,
                   help="synthesis output directories for this round (containing tasks/ server_selection/). "
                        "The first is the primary directory (full task bank/funnel); the others only "
                        "fill in training-set tasks missing from the primary directory")
    p.add_argument("--train-set", type=Path, nargs="*", default=[],
                   help="jsonl of the data actually used for training (one id per line). If given, "
                        "final_training_count/share counts only these ids; otherwise the whole gen-dir task bank")
    p.add_argument("--rollout-dir", type=Path, default=None, help="rollout+judge output directory for the synthesized tasks")
    p.add_argument("--log-path", type=Path, default=None, help="full synthesis log from generate_tasks --log-path")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--round", type=int, default=1, dest="round_id")
    p.add_argument("--base-share", type=float, default=pools.DEFAULT_BASE_SHARE,
                   help="share of base tasks (under_sampled archetypes only) among newly synthesized tasks; the rest go to the variant pool")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--max-error-ratio", type=float, default=0.1,
                   help="abort before the audit if the share of failed diagnosis cards exceeds this (default 10%%)")
    p.add_argument("--base-url", default=llm.DEFAULT_BASE_URL)
    p.add_argument("--model", default=llm.DEFAULT_MODEL)
    p.add_argument("--api-key-file", type=Path, default=llm.DEFAULT_API_KEY_FILE)
    d = AuditConfig()
    p.add_argument("--uncovered-ratio", type=float, default=d.uncovered_ratio)
    p.add_argument("--min-cluster", type=int, default=d.min_cluster)
    p.add_argument("--min-fail-count", type=int, default=d.min_fail_count)
    p.add_argument("--top-k-demand", type=int, default=d.top_k_demand)
    p.add_argument("--low-supply-factor", type=float, default=d.low_supply_factor)
    p.add_argument("--high-pass-rate", type=float, default=d.high_pass_rate)
    p.add_argument("--max-new-archetypes", type=int, default=d.max_new_archetypes)
    p.add_argument("--max-variants", type=int, default=d.max_variants)
    p.add_argument("--variant-input", choices=("all", "clustered"), default=d.variant_input,
                   help="how too_broad cards feed variant derivation: all = all at once; clustered = cluster first")
    p.add_argument("--max-variants-per-family", type=int, default=d.max_variants_per_family,
                   help="max variants derived per family (the model decides how many from the data)")
    p.add_argument("--cluster-max", type=int, default=d.cluster_max,
                   help="max clusters when variant-input=clustered")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 0.0 < args.base_share <= 1.0:
        parser.error("--base-share must be in (0, 1]")
    if args.stage in {"diagnose", "all"} and not args.records:
        parser.error("--records is required for diagnose")
    if args.stage in {"audit", "all"} and args.gen_dir is None:
        parser.error("--gen-dir is required for audit")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cards_path = out_dir / "failure_cards.jsonl"

    original, variants_in_file = pools.split_pools(pools.load_entries(args.capabilities))
    if variants_in_file:
        parser.error("--capabilities must be the original base pool (found pool=variant entries)")
    promoted, prev_variants = pools.load_prev_state(args.prev_round_dir)
    base = [*original, *promoted]  # Extended base: Step 1 sees only this, not <base>__<tag> variants
    pool = base
    llm.configure_from_file(base_url=args.base_url, model=args.model, api_key_file=args.api_key_file)

    if args.stage in {"diagnose", "all"}:
        tools = (json.loads(args.tools_file.read_text(encoding="utf-8"))
                 if args.tools_file else None)
        cases, case_stats = records.load_failed_cases(
            args.records, blind=args.blind, tools_by_benchmark=tools)
        print(f"[feedback] benchmark records: {case_stats}", flush=True)
        cards = diagnose.run_diagnosis(cases, pool, cards_path, workers=args.workers,
                                       resume=not args.no_resume)
        (out_dir / "case_stats.json").write_text(
            json.dumps(case_stats, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        cards = diagnose.load_cards(cards_path)
    errored = sum(1 for c in cards if c.get("status") != "ok")
    if cards and errored / len(cards) > args.max_error_ratio:
        print(f"[feedback] ABORT: {errored}/{len(cards)} diagnosis cards failed "
              f"(> {args.max_error_ratio:.0%}); audit on partial cards would be biased. "
              "Re-run to retry failed cards (resume keeps the good ones).", flush=True)
        return 3
    if args.stage == "diagnose":
        return 0 if cards else 1

    train_ids = supply.load_train_ids(args.train_set) if args.train_set else None
    profile = supply.build_supply_profile(
        args.gen_dir[0], [e["archetype"] for e in [*pool, *prev_variants]],
        rollout_dir=args.rollout_dir, log_path=args.log_path,
        extra_gen_dirs=args.gen_dir[1:], train_ids=train_ids)
    if train_ids is not None:
        totals = profile["totals"]
        print(f"[feedback] train set: {totals['train_set_size']} ids, "
              f"unresolved {totals['train_unresolved']}", flush=True)
    (out_dir / "supply_profile.json").write_text(
        json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf-8")
    cfg = AuditConfig(
        uncovered_ratio=args.uncovered_ratio, min_cluster=args.min_cluster,
        min_fail_count=args.min_fail_count, top_k_demand=args.top_k_demand,
        low_supply_factor=args.low_supply_factor,
        high_pass_rate=args.high_pass_rate, max_new_archetypes=args.max_new_archetypes,
        max_variants=args.max_variants, variant_input=args.variant_input,
        max_variants_per_family=args.max_variants_per_family, cluster_max=args.cluster_max)
    audit = run_audit(cards, profile, base, prev_variants, args.round_id, cfg,
                      prev_calls=pools.load_prev_calls(args.prev_round_dir))
    paths = pools.write_round(
        out_dir, round_id=args.round_id, base=base, variants=audit["variants"],
        new_dimensions=audit["new_dimensions"],
        anchor_hints=audit["anchor_hints"],
        archetype_mix=audit["archetype_mix"],
        min_distinct_calls=audit["min_distinct_calls"])
    (out_dir / "audit_report.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    decisions = {n: r["decision"] for n, r in audit["families"].items()}
    print(json.dumps({"decisions": decisions, "uncovered": audit["uncovered"],
                      "variants": [v["archetype"] for v in audit["variants"]],
                      "new_dimensions": [v["archetype"] for v in audit["new_dimensions"]],
                      "retired": audit["retired_variants"],
                      "outputs": {k: str(v) for k, v in paths.items()}},
                     ensure_ascii=False, indent=2))
    return 0 if not audit["errors"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
