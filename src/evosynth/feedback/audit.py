"""Step 2: Supply-Demand Cross Audit.

Demand side = Failure Cards from Step 1 (annotated against the base pool only); supply side =
supply profile. Both are matched per base archetype family (training samples of a variant count
towards the supply of its parent family) and routed automatically:

* Capability blind spot (uncovered): the share of archetype_fit==missing cards is
  >= ``uncovered_ratio`` and there are >= ``min_cluster`` such cards.

Family handling rules (independent conditions, no chained thresholds). A family is handled if
it needs intervention or meets the variant condition. Each handled family gets a target weight M
(proportional to its failure share, normalized to sum to 1 over handled families):

1. Adjust step count K (``min_distinct_calls``, default 5, floor 3) based only on the family's
   Teacher Acc (trace_check_pass_rate), golden band [0.65, 0.80]: > 0.80 -> K+3; < 0.65 -> K-1;
   unchanged inside the band.
2. Routing:
   * exact-dominated (variant condition not met): no variants; K updated as above; the base
     archetype gets 1.0*M.
   * significant too_broad (too_broad >= 4, or needs intervention and too_broad >= 2): derive
     ``<base>__<tag>`` variants from the too_broad cards. Teacher Acc inside the band -> K
     unchanged, variants get 1.0*M; outside the band -> K updated per the rule, the base
     archetype (new K) gets 0.3*M and the variants get 0.7*M.
   Variants keep the previous K (they carry the structural guidance from too_broad, not the
   step-count adjustment).
3. Per-bucket cap ``max_bucket_share`` (default 0.35): any object above the cap is clipped to
   it and the excess is split evenly among the remaining variants (not the base archetype).
   This repeats while any bucket exceeds the cap, until no variant can absorb more.

Needs intervention (high demand): fail_count >= 2 and (failure_share >= 1/N_active or failure
rank <= 3). N_active is the number of families with at least one failure this round; the rank
fallback keeps the top weakness from crowding out the second and third.

Variant lifecycle (tied to the parent family rather than to whether the variant itself still
matches failures; failures disappearing after a variant takes effect is a sign that it works):
* Parent failure_share drops > 30% from its baseline at creation, or falls below 1/N_active ->
  maintenance (weight * ``maintenance_weight``=0.7, floor 1.0). The baseline
  ``parent_failure_share`` is only raised while the variant is active and the share hits a new
  high, and is not overwritten in maintenance; otherwise an unchanged share next round would be
  compared against the new baseline, misjudged as "not decayed", and reactivated.
* Parent family produced new variants this round -> old variants are replaced and retired.
* Parent family has zero failures for ``retire_zero_rounds`` consecutive rounds -> retired.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

from . import evolve, pools


@dataclass
class AuditConfig:
    uncovered_ratio: float = 0.15      # share threshold for missing cards (denominator: all valid diagnoses this run)
    min_cluster: int = 2               # minimum failure cards per cluster; also the minimum total of missing cards
    min_fail_count: int = 2            # minimum failures before a family is intervened on
    broad_min_count: int = 4           # too_broad >= this -> derive variants
    broad_need_min_count: int = 2      # or: needs intervention and too_broad >= this -> derive variants
    acc_low: float = 0.65              # Teacher Acc golden band
    acc_high: float = 0.80
    k_default: int = 5                 # initial min_distinct_calls
    k_floor: int = 3                   # hard floor
    k_up_step: int = 3                 # Acc > acc_high (too easy) -> K += this
    k_down_step: int = 1               # Acc < acc_low (too hard) -> K -= this
    base_share_when_split: float = 0.3  # base archetype's share of M when Acc is outside the band; the rest goes to variants
    new_dimension_share: float = 0.1   # combined share of new tasks for dimensions incubated this round
    max_bucket_share: float = 0.35     # cap on one synthesis object's share of new tasks; excess is split among other variants
    variant_input: str = "all"         # how too_broad cards feed EVOLVE: all = all at once; clustered = cluster first
    max_variants_per_family: int = 3   # max variants per family (the model decides how many from the data)
    cluster_max: int = 4               # max clusters when variant_input=clustered
    top_k_demand: int = 3              # families in the top k by failure count are intervened on even below 1/N_active
    low_supply_factor: float = 0.7     # supply share < factor / N counts as "insufficient quantity"
    high_pass_rate: float = 0.8        # trace check pass rate >= this counts as "too easy"
    # Without rollouts, synthesis-time / rollout complexity serves as supporting evidence that synthesized tasks are too easy
    simple_cache_hit: float = 0.85
    simple_cross_server: float = 0.3
    simple_tool_calls: float = 2.5
    decay_drop: float = 0.3            # parent failure share dropping by more than this -> maintenance
    maintenance_weight: float = 0.7    # decay factor for maintenance variants' sampling multiplier (floor 1.0)
    retire_zero_rounds: int = 2
    max_new_archetypes: int = 2
    max_variants: int = 20
    anchor_min_attempts: int = 2
    multiplier_range: tuple[float, float] = (1.5, 3.0)


def _anchor_hints(row: Mapping[str, Any], min_attempts: int) -> dict[str, float]:
    hints = {}
    for anchor, info in (row.get("anchor_compat") or {}).items():
        if info["attempts"] >= min_attempts and info["rate"] is not None:
            hints[anchor] = round(0.5 + 1.5 * info["rate"], 3)
    return hints


def simplicity_evidence(row: Mapping[str, Any], cfg: AuditConfig) -> list[str]:
    """Evidence that synthesized tasks are too easy, based only on trajectory complexity from teacher rollouts."""
    evidence = []
    hit = row.get("cache_hit_rate")
    if hit is not None and hit >= cfg.simple_cache_hit:
        evidence.append(f"cache_hit_rate={hit}>={cfg.simple_cache_hit}")
    cross = row.get("cross_server_rate")
    if cross is not None and cross <= cfg.simple_cross_server:
        evidence.append(f"cross_server_rate={cross}<={cfg.simple_cross_server}")
    calls = row.get("avg_tool_calls")
    if calls is not None and calls <= cfg.simple_tool_calls:
        evidence.append(f"avg_tool_calls={calls}<={cfg.simple_tool_calls}")
    return evidence


def cap_bucket_share(mix: Mapping[str, float], variant_names: Sequence[str],
                     cap: float) -> dict[str, float]:
    """Clip any bucket above cap to cap and split the excess evenly among the other variants. The total is preserved."""
    mix = {str(k): float(v) for k, v in mix.items() if v > 0}
    if not mix or not 0 < cap < 1:
        return mix
    variants = {str(n) for n in variant_names}
    for _ in range(len(mix)):
        over = {n: w - cap for n, w in mix.items() if w > cap + 1e-12}
        if not over:
            break
        eligible = [n for n in mix if n in variants and n not in over and mix[n] < cap - 1e-12]
        if not eligible:
            break
        extra = sum(over.values()) / len(eligible)
        for name in over:
            mix[name] = cap
        for name in eligible:
            mix[name] += extra
    return mix


def in_golden_band(pass_rate: float | None, cfg: AuditConfig) -> bool:
    """Whether Teacher Acc is in the golden band; without rollout data it is treated as inside the band (K unchanged)."""
    return pass_rate is None or cfg.acc_low <= pass_rate <= cfg.acc_high


def adjust_k(k: int, pass_rate: float | None, cfg: AuditConfig) -> int:
    """Adjust min_distinct_calls by Teacher Acc: too easy +3, too hard -1, unchanged inside the band; floor k_floor."""
    if pass_rate is None:
        return max(cfg.k_floor, k)
    if pass_rate > cfg.acc_high:
        return max(cfg.k_floor, k + cfg.k_up_step)
    if pass_rate < cfg.acc_low:
        return max(cfg.k_floor, k - cfg.k_down_step)
    return max(cfg.k_floor, k)


def run_audit(cards: Sequence[Mapping[str, Any]], supply: Mapping[str, Any],
              base: Sequence[Mapping[str, Any]], prev_variants: Sequence[Mapping[str, Any]],
              round_id: int, cfg: AuditConfig | None = None,
              prev_calls: Mapping[str, int] | None = None) -> dict[str, Any]:
    """``base`` = base pool plus promoted new dimensions; ``prev_variants`` contains only variants
    bound to a parent family; ``prev_calls`` = each family's min_distinct_calls from the previous
    round (defaults to the base entry's own value, then to k_default)."""
    cfg = cfg or AuditConfig()
    prev_calls = dict(prev_calls or {})
    ok = [c for c in cards if c.get("status") == "ok"]
    total = len(ok)
    n_base = len(base)
    uniform = 1.0 / n_base
    fam = pools.family_map(base, prev_variants)
    rows = supply["archetypes"]
    total_final = max(1, supply["totals"]["final_training"])

    missing = [c for c in ok if c["archetype_fit"] == "missing"]
    by_family: dict[str, list[Mapping[str, Any]]] = {str(e["archetype"]): [] for e in base}
    for card in ok:
        if card["archetype_fit"] != "missing" and card["matched_archetype"] in by_family:
            by_family[card["matched_archetype"]].append(card)

    n_active = max(1, sum(1 for v in by_family.values() if v))
    ranked = sorted(by_family, key=lambda n: len(by_family[n]), reverse=True)
    rank_of = {name: i + 1 for i, name in enumerate(ranked)}

    taken = {str(e["archetype"]) for e in base} | {str(v["archetype"]) for v in prev_variants}
    new_variants: list[dict[str, Any]] = []     # derived this round (attached to parent family)
    new_dimensions: list[dict[str, Any]] = []   # incubated this round (promoted to base pool next round)
    min_calls: dict[str, int] = {}              # effective K per base family this round
    plans: dict[str, dict[str, Any]] = {}       # handled family -> {raw, base_frac, variant}
    anchor_hints: dict[str, dict[str, float]] = {}
    report_rows: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    # Derive variants concurrently for all families meeting open_variant (variant names are prefixed with <family>__, so they never collide)
    derive_jobs: dict[str, tuple[Mapping[str, Any], list[Mapping[str, Any]], list[dict[str, Any]]]] = {}
    for entry in base:
        name = str(entry["archetype"])
        family_cards = by_family[name]
        share = len(family_cards) / total if total else 0.0
        need = (len(family_cards) >= cfg.min_fail_count
                and (share >= 1.0 / n_active or rank_of[name] <= cfg.top_k_demand))
        too_broad = [c for c in family_cards if c["archetype_fit"] == "too_broad"]
        if len(too_broad) >= cfg.broad_min_count or (need and len(too_broad) >= cfg.broad_need_min_count):
            existing = [v for v in prev_variants if v.get("parent") == name]
            derive_jobs[name] = (entry, too_broad, existing)

    derive_results: dict[str, tuple[list[dict[str, Any]] | None, Exception | None]] = {}
    if derive_jobs:
        def _run_derive(item: tuple[str, tuple[Mapping[str, Any], list[Mapping[str, Any]], list[dict[str, Any]]]]):
            fam_name, (ent, tb, ex) = item
            local_taken = set(taken)
            try:
                res = evolve.derive_variants(
                    ent, tb, ex, local_taken, mode=cfg.variant_input,
                    max_variants=cfg.max_variants_per_family, cluster_max=cfg.cluster_max)
                return fam_name, res, None
            except Exception as exc:
                return fam_name, None, exc

        with ThreadPoolExecutor(max_workers=len(derive_jobs)) as ex_pool:
            for fam_name, res, exc in ex_pool.map(_run_derive, derive_jobs.items()):
                derive_results[fam_name] = (res, exc)
                if res:
                    for d in res:
                        taken.add(str(d["targeted"]["archetype"]))

    for entry in base:
        name = str(entry["archetype"])
        family_cards = by_family[name]
        share = len(family_cards) / total if total else 0.0
        row = rows.get(name, {})
        supply_share = sum(rows.get(n, {}).get("final_training_share", 0.0)
                           for n, f in fam.items() if f == name)
        pass_rate = row.get("trace_check_pass_rate")
        evidence = simplicity_evidence(row, cfg)
        too_broad = [c for c in family_cards if c["archetype_fit"] == "too_broad"]
        info: dict[str, Any] = {
            "failures": len(family_cards), "failure_share": round(share, 4),
            "rank": rank_of[name], "supply_share": round(supply_share, 4),
            "trace_check_pass_rate": pass_rate, "simplicity_evidence": evidence,
            "too_broad": len(too_broad),
            "stages": dict(Counter(c["failure_stage"] for c in family_cards)),
            "decision": "no_action", "reason": ""}
        report_rows[name] = info
        need = (len(family_cards) >= cfg.min_fail_count
                and (share >= 1.0 / n_active or rank_of[name] <= cfg.top_k_demand))
        broad = len(too_broad)
        k_cur = max(cfg.k_floor, int(prev_calls.get(name) or entry.get("min_distinct_calls")
                                     or cfg.k_default))
        k_new = adjust_k(k_cur, pass_rate, cfg)
        band_ok = in_golden_band(pass_rate, cfg)
        min_calls[name] = k_cur
        info.update(k_prev=k_cur, k_new=k_cur, acc_in_band=band_ok, base_weight=0.0,
                    variant_weight=0.0)
        open_variant = (broad >= cfg.broad_min_count
                        or (need and broad >= cfg.broad_need_min_count))
        if not need and not open_variant:
            info["reason"] = (f"{len(family_cards)} failures (share {share:.2f}, rank "
                              f"{rank_of[name]}) below intervention rule; "
                              f"too_broad {broad} below variant rule")
            continue

        created: list[dict[str, Any]] = []   # variants derived for this family this round (the model decides how many from the data)
        reasons: list[str] = []
        if open_variant:
            derived_list, exc = derive_results[name]
            if exc is not None or derived_list is None:
                reasons.append(f"derive_failed: {type(exc).__name__}: {str(exc)[:200]}")
                errors.append(f"{name}: {reasons[-1]}")
            else:
                for derived in derived_list:
                    variant = pools.variant_entry(
                        derived["targeted"], parent=name, kind="difficulty_gap", round_id=round_id,
                        world_init_hint=derived["world_init_hint"], multiplier=derived["multiplier"],
                        min_distinct_calls=k_cur)  # variants keep the previous K
                    variant["parent_failure_share"] = round(share, 4)
                    created.append(variant)
                new_variants.extend(created)

        if not created and not need:
            info["decision"] = "derive_failed"
            info["reason"] = "; ".join(reasons)
            continue
        names_text = ", ".join(v["archetype"] for v in created)
        if created and band_ok:
            # Teacher Acc in band: K unchanged, variants take all of M (split evenly among them)
            base_frac, decision = 0.0, "variant_only"
            reasons.append(f"too_broad {broad}/{len(family_cards)} -> {len(created)} variant(s) {names_text}; "
                           f"acc {pass_rate} in [{cfg.acc_low},{cfg.acc_high}] -> K={k_cur}, "
                           "100% variant")
        elif created:
            # Outside band: update K; base archetype (new K) 0.3, variants 0.7 combined
            min_calls[name] = k_new
            base_frac, decision = cfg.base_share_when_split, "variant_split"
            reasons.append(f"too_broad {broad}/{len(family_cards)} -> {len(created)} variant(s) {names_text}; "
                           f"acc {pass_rate} outside band -> K {k_cur}->{k_new}, "
                           f"{base_frac:.0%} base / {1 - base_frac:.0%} variant")
        else:
            # exact-dominated (or derivation failed): no variants, update K, base archetype takes all of M
            min_calls[name] = k_new
            base_frac, decision = 1.0, "base_only"
            reasons.append(f"exact-dominated (too_broad {broad}/{len(family_cards)}); "
                           + (f"acc {pass_rate} outside band -> K {k_cur}->{k_new}; "
                              if not band_ok else f"acc {pass_rate} in band -> K={k_cur}; ")
                           + "100% base")
        if base_frac > 0:
            anchor_hints[name] = _anchor_hints(row, cfg.anchor_min_attempts)
        plans[name] = {"raw": share, "base_frac": base_frac,
                       "variants": [v["archetype"] for v in created]}
        info.update(decision=decision, k_new=min_calls[name],
                    variants=[v["archetype"] for v in created],
                    channels=[decision])
        info["reason"] = "; ".join(reasons)

    # ---- Variant lifecycle: decays with the parent family's failure share, not with the variant's own matched failures ----
    replaced_parents = {v["parent"] for v in new_variants}
    kept: list[dict[str, Any]] = []
    retired: list[dict[str, Any]] = []
    for old in prev_variants:
        variant = dict(old)
        parent = str(variant.get("parent"))
        info = report_rows.get(parent)
        if info is None or parent in replaced_parents:
            retired.append({"archetype": variant["archetype"],
                            "reason": "replaced by new variant" if info else "parent not in base"})
            continue
        if info["failures"] == 0:
            variant["zero_rounds"] = int(variant.get("zero_rounds", 0)) + 1
            if variant["zero_rounds"] >= cfg.retire_zero_rounds:
                retired.append({"archetype": variant["archetype"],
                                "reason": f"parent had zero failures for {variant['zero_rounds']} rounds"})
                continue
            variant["state"] = "maintenance"
        else:
            variant["zero_rounds"] = 0
            baseline = float(variant.get("parent_failure_share") or 0.0)
            current = info["failure_share"]
            decayed = baseline > 0 and current <= baseline * (1 - cfg.decay_drop)
            variant["state"] = ("maintenance" if decayed or current < 1.0 / n_active
                                else "active")
            # The baseline is anchored at creation; it is raised only while active and at a new high, never in maintenance
            if variant["state"] == "active" and current > baseline:
                variant["parent_failure_share"] = current
        kept.append(variant)

    uncovered_report: dict[str, Any] = {
        "missing_cards": len(missing), "ratio": round(len(missing) / total, 4) if total else 0.0,
        "triggered": False, "created": [], "dropped_clusters": []}
    if total and len(missing) / total >= cfg.uncovered_ratio and len(missing) >= cfg.min_cluster:
        uncovered_report["triggered"] = True
        pool_view = [*base, *kept, *new_variants]
        groups = sorted(evolve.cluster_missing(missing, max_clusters=cfg.max_new_archetypes + 1),
                        key=lambda g: len(g[1]), reverse=True)
        for label, members in groups:
            if len(uncovered_report["created"]) >= cfg.max_new_archetypes \
                    or len(members) < cfg.min_cluster:
                uncovered_report["dropped_clusters"].append({"label": label, "size": len(members)})
                continue
            try:
                made = evolve.incubate_archetype(label, members, pool_view, taken)
            except Exception as exc:
                errors.append(f"uncovered/{label}: {type(exc).__name__}: {str(exc)[:200]}")
                continue
            taken.add(made["targeted"]["archetype"])
            created = pools.variant_entry(
                made["targeted"], parent=None, kind="new_dimension", round_id=round_id,
                world_init_hint=made["world_init_hint"], multiplier=made["multiplier"])
            new_dimensions.append(created)
            pool_view.append(created)
            uncovered_report["created"].append(
                {"archetype": created["archetype"], "cluster": label, "size": len(members)})

    variants = (kept + new_variants)
    if cfg.max_variants and len(variants) > cfg.max_variants:
        variants.sort(key=lambda v: (v.get("state") == "active", v.get("created_round", 0)), reverse=True)
        for dropped in variants[cfg.max_variants:]:
            retired.append({"archetype": dropped["archetype"], "reason": "variant cap"})
        variants = variants[:cfg.max_variants]
        surviving = {str(v["archetype"]) for v in variants}
        for name, plan in plans.items():
            plan["variants"] = [v for v in plan["variants"] if v in surviving]
            report_rows[name]["variants"] = list(plan["variants"])

    # ---- Per-archetype target share: M_f = failure share (normalized to 1 over handled families) x base/variant split ----
    # If a parent family derived no new variants this round but has active old variants, those take the variant share with the same split.
    kept_by_parent: dict[str, list[dict[str, Any]]] = {}
    for variant in variants:
        if variant.get("parent") and variant not in new_variants:
            kept_by_parent.setdefault(str(variant["parent"]), []).append(variant)
    for name, plan in plans.items():
        carried = kept_by_parent.get(name)
        if not plan["variants"] and carried:
            band_ok = report_rows[name]["acc_in_band"]
            plan["base_frac"] = cfg.base_share_when_split if not band_ok else 0.0
            if not band_ok:
                min_calls[name] = report_rows[name]["k_new"]
            else:
                min_calls[name] = report_rows[name]["k_prev"]
            plan["carried"] = [str(v["archetype"]) for v in carried]
            report_rows[name].update(
                decision="variant_split" if not band_ok else "variant_only",
                k_new=min_calls[name], base_weight=0.0, variant_weight=0.0)
    raw_total = sum(p["raw"] for p in plans.values())
    mix: dict[str, float] = {}
    for name, plan in plans.items():
        weight = plan["raw"] / raw_total if raw_total else 0.0
        base_w = weight * plan["base_frac"]
        variant_w = weight - base_w
        if base_w > 0:
            mix[name] = mix.get(name, 0.0) + base_w
        targets = plan["variants"] or plan.get("carried", [])
        if targets:
            for target in targets:
                mix[target] = mix.get(target, 0.0) + variant_w / len(targets)
        else:
            mix[name] = mix.get(name, 0.0) + variant_w   # no variants available: fall back to the base archetype
        report_rows[name].update(M=round(weight, 4), base_weight=round(base_w, 4),
                                 variant_weight=round(variant_w if targets else 0.0, 4))
    if new_dimensions:
        # Newly incubated dimensions share new_dimension_share in total; everything else is scaled proportionally
        scale = 1.0 - cfg.new_dimension_share if mix else 0.0
        mix = {k: v * scale for k, v in mix.items()}
        for dim in new_dimensions:
            mix[str(dim["archetype"])] = cfg.new_dimension_share / len(new_dimensions)
    # Maintenance variant shares x maintenance_weight, then renormalize
    for variant in variants:
        key = str(variant["archetype"])
        if variant.get("state") == "maintenance" and key in mix:
            mix[key] *= cfg.maintenance_weight
    mix_total = sum(mix.values())
    mix = {k: v / mix_total for k, v in mix.items()} if mix_total else {}
    variant_names = [str(v["archetype"]) for v in [*variants, *new_dimensions]]
    mix = cap_bucket_share(mix, variant_names, cfg.max_bucket_share)
    mix = {k: round(v, 4) for k, v in mix.items()}
    drift = round(1.0 - sum(mix.values()), 4) if mix else 0.0
    if drift:
        # Give the rounding residual to the largest variant still below the cap, so capped buckets are not pushed back up
        room = [n for n in variant_names if n in mix and mix[n] < cfg.max_bucket_share]
        if room:
            pick = max(room, key=lambda n: mix[n])
            mix[pick] = round(mix[pick] + drift, 4)
    for name, plan in plans.items():
        targets = plan["variants"] or plan.get("carried", [])
        report_rows[name]["base_weight"] = round(mix.get(name, 0.0), 4)
        report_rows[name]["variant_weight"] = round(sum(mix.get(t, 0.0) for t in targets), 4)
    return {
        "round": round_id, "thresholds": asdict(cfg),
        "totals": {"ok_cards": total, "error_cards": len(cards) - total,
                   "missing": len(missing), "n_active_families": n_active},
        "families": report_rows, "uncovered": uncovered_report,
        "variants": variants, "new_dimensions": new_dimensions,
        "retired_variants": retired, "archetype_mix": mix,
        "min_distinct_calls": min_calls,
        "anchor_hints": anchor_hints, "errors": errors}
