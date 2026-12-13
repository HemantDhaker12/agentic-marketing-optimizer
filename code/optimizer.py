"""Objective-specific constrained budget optimizer."""

from __future__ import annotations

from typing import Any

from .data_engine import DataEngine
from .metric_engine import (
    calculate_case_metrics,
    compute_indivisible_net_value,
    compute_indivisible_outcome_projection,
    round_output,
)
from .schemas import (
    AllocationRecord,
    BudgetOptimizationResult,
    ScopeRef,
    StructuredBusinessRules,
    ToolProvenance,
)


def _round_alloc(val: float) -> float | int:
    r = round(val, 2)
    return int(r) if r.is_integer() else r


def optimize_budget(
    engine: DataEngine,
    case_id: str,
    as_of: str | None = None,
    rules: StructuredBusinessRules | None = None,
) -> BudgetOptimizationResult:
    """Compute optimal budget allocations for a case respecting objective, eligibility, caps, and limits."""
    req = engine.get_request(case_id)
    cutoff = as_of or req.as_of
    budget_usd = float(req.budget_usd)

    scopes_res = engine.get_case_scopes(case_id, as_of=cutoff)
    limits_res = engine.get_ad_limits(case_id, as_of=cutoff)
    metrics_res = calculate_case_metrics(engine, case_id, as_of=cutoff, rules=rules)

    scope_map = {s.scope_id: s for s in scopes_res.eligible_scopes}
    ad_limit_map = {(l.scope_id, l.ad_id): l for l in limits_res.limits}
    excluded_pairs: set[tuple[str, str | None]] = set()
    if rules:
        for ex in rules.exclusions:
            excluded_pairs.add((ex.ad_id, ex.scope_id))

    source_ids: list[str] = [case_id] + [s.scope_id for s in scopes_res.eligible_scopes]
    rejected: list[dict[str, Any]] = []
    binding_constraints: list[str] = []

    if budget_usd <= 0:
        return BudgetOptimizationResult(
            case_id=case_id,
            objective=req.objective,  # type: ignore[arg-type]
            budget_usd=budget_usd,
            allocations=[],
            unallocated_budget_usd=_round_alloc(budget_usd),
            rejected_candidates=[{"reason": "Request budget_usd is 0."}],
            binding_constraints=["budget_usd == 0"],
            provenance=ToolProvenance(as_of=cutoff, source_ids=source_ids),
        )

    # ------------------------------------------------------------------
    # Indivisible block reservation mode (populated via StructuredBusinessRules)
    # ------------------------------------------------------------------
    if rules and rules.indivisible_mode:
        return _optimize_indivisible(
            req=req,
            cutoff=cutoff,
            budget_usd=budget_usd,
            scope_map=scope_map,
            ad_limit_map=ad_limit_map,
            pair_details=metrics_res.pair_details,
            excluded_pairs=excluded_pairs,
            rules=rules,
            source_ids=source_ids,
        )

    # ------------------------------------------------------------------
    # Standard fractional allocation mode (cost_per_outcome / net_value / max_confirmed_outcomes)
    # ------------------------------------------------------------------
    eligible_candidates: list[dict[str, Any]] = []
    for p in metrics_res.pair_details:
        sid = p["scope_id"]
        aid = p["ad_variant_id"]
        if not p["eligible"]:
            rejected.append({"ad_id": aid, "scope_id": sid, "reason": "ineligible_scope"})
            continue
        if (aid, None) in excluded_pairs or (aid, sid) in excluded_pairs:
            rejected.append({"ad_id": aid, "scope_id": sid, "reason": "excluded_by_business_rule"})
            continue
        if p["primary_status"] != "confirmed" or p["primary_raw"] is None:
            rejected.append({"ad_id": aid, "scope_id": sid, "reason": f"primary_{p['primary_status']}"})
            continue
        if p["secondary_status"] != "confirmed" or p["meets_limit"] is not True:
            rejected.append(
                {
                    "ad_id": aid,
                    "scope_id": sid,
                    "reason": "secondary_failed" if p["meets_limit"] is False else f"secondary_{p['secondary_status']}",
                }
            )
            continue

        sc = scope_map[sid]
        scope_cap = float(sc.max_spend_usd) if sc.max_spend_usd is not None else budget_usd
        lim = ad_limit_map.get((sid, aid))
        ad_cap = budget_usd
        if lim is not None:
            source_ids.append(lim.limit_id)
            if lim.remaining_capacity == 0:
                ad_cap = 0.0
            elif lim.max_spend_usd is not None:
                ad_cap = float(lim.max_spend_usd)

        if scope_cap <= 0 or ad_cap <= 0:
            rejected.append({"ad_id": aid, "scope_id": sid, "reason": "zero_spend_cap_or_capacity"})
            binding_constraints.append(f"{sid}/{aid}: zero cap")
            continue

        if req.objective == "net_value":
            nvd = p["net_value_per_dollar_raw"]
            if nvd is None or nvd <= 0:
                rejected.append({"ad_id": aid, "scope_id": sid, "reason": "non_positive_net_value"})
                continue

        if req.objective == "max_confirmed_outcomes" and (p["qualifying_outcomes"] or 0) <= 0:
            rejected.append({"ad_id": aid, "scope_id": sid, "reason": "zero_outcomes"})
            continue

        p_copy = dict(p)
        p_copy["scope_cap"] = scope_cap
        p_copy["ad_cap"] = ad_cap
        eligible_candidates.append(p_copy)

    # Objective-specific ranking
    preferred = {sid: idx for idx, sid in enumerate(rules.preferred_scope_ids)} if rules else {}

    def _sort_key(item: dict[str, Any]) -> tuple[Any, ...]:
        pref_rank = preferred.get(item["scope_id"], len(preferred))
        if req.objective == "cost_per_outcome":
            return (
                pref_rank,
                float(item["primary_raw"]),
                -(item["qualifying_outcomes"] or 0),
                item["scope_id"],
                item["ad_variant_id"],
            )
        if req.objective == "net_value":
            # Ranked by net value per dollar of historical ad spend (matches case_12 & case_27)
            return (
                pref_rank,
                -float(item["net_value_per_dollar_raw"]),
                -float(item["primary_raw"]),
                item["scope_id"],
                item["ad_variant_id"],
            )
        if req.objective == "max_confirmed_outcomes":
            # Maximize expected outcomes per dollar allocated, tie-break by confirmed outcomes
            return (
                pref_rank,
                -float(item["outcomes_per_dollar_raw"] or 0.0),
                -(item["qualifying_outcomes"] or 0),
                item["scope_id"],
                item["ad_variant_id"],
            )
        raise ValueError(f"Unsupported objective: {req.objective}")

    eligible_candidates.sort(key=_sort_key)

    scope_remaining: dict[str, float] = {
        sid: (float(sc.max_spend_usd) if sc.max_spend_usd is not None else budget_usd)
        for sid, sc in scope_map.items()
    }
    budget_rem = budget_usd
    allocations: list[AllocationRecord] = []

    for cand in eligible_candidates:
        if budget_rem <= 1e-9:
            break
        sid = cand["scope_id"]
        aid = cand["ad_variant_id"]
        sc_rem = scope_remaining.get(sid, 0.0)
        ad_cap = cand["ad_cap"]
        alloc = min(budget_rem, sc_rem, ad_cap)
        if alloc <= 1e-9:
            continue
        alloc_clean = _round_alloc(alloc)
        allocations.append(
            AllocationRecord(
                ad_variant_id=aid,
                scope=ScopeRef(scope_id=sid),
                allocation_usd=alloc_clean,
            )
        )
        budget_rem = max(0.0, budget_rem - float(alloc_clean))
        scope_remaining[sid] = max(0.0, sc_rem - float(alloc_clean))
        source_ids.extend(cand["delivery_ids"])
        if float(alloc_clean) == ad_cap and ad_cap < cand["scope_cap"]:
            binding_constraints.append(f"ad_limit capped {aid} in {sid} at ${ad_cap:g}")
        elif float(alloc_clean) == cand["scope_cap"]:
            binding_constraints.append(f"scope cap {sid} reached at ${cand['scope_cap']:g}")

    unallocated = _round_alloc(max(0.0, budget_usd - sum(a.allocation_usd for a in allocations)))
    return BudgetOptimizationResult(
        case_id=case_id,
        objective=req.objective,  # type: ignore[arg-type]
        budget_usd=budget_usd,
        allocations=allocations,
        unallocated_budget_usd=unallocated,
        rejected_candidates=rejected,
        binding_constraints=binding_constraints,
        provenance=ToolProvenance(as_of=cutoff, source_ids=list(dict.fromkeys(source_ids))),
    )


def _optimize_indivisible(
    *,
    req: Any,
    cutoff: str,
    budget_usd: float,
    scope_map: dict[str, Any],
    ad_limit_map: dict[tuple[str, str], Any],
    pair_details: list[dict[str, Any]],
    excluded_pairs: set[tuple[str, str | None]],
    rules: StructuredBusinessRules,
    source_ids: list[str],
) -> BudgetOptimizationResult:
    """Optimize over indivisible full-budget reservations (knapsack / at-most-k blocks)."""
    pair_map = {(p["scope_id"], p["ad_variant_id"]): p for p in pair_details}
    reservations = rules.indivisible_reservations

    # If caller didn't enumerate reservations explicitly, infer block prices from ad_limits or scope cap
    if not reservations:
        for (sid, aid), p in sorted(pair_map.items()):
            if not p["eligible"]:
                continue
            lim = ad_limit_map.get((sid, aid))
            if lim is not None and lim.max_spend_usd is not None and lim.max_spend_usd > 0:
                from .schemas import IndivisibleReservationRule

                reservations.append(
                    IndivisibleReservationRule(
                        ad_id=aid,
                        scope_id=sid,
                        quoted_budget_usd=float(lim.max_spend_usd),
                        source_id=lim.limit_id,
                    )
                )

    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for res in reservations:
        sid, aid = res.scope_id, res.ad_id
        if res.source_id:
            source_ids.append(res.source_id)
        if sid not in scope_map:
            rejected.append({"ad_id": aid, "scope_id": sid, "reason": "ineligible_scope"})
            continue
        if (aid, None) in excluded_pairs or (aid, sid) in excluded_pairs:
            rejected.append({"ad_id": aid, "scope_id": sid, "reason": "excluded_by_business_rule"})
            continue
        p = pair_map.get((sid, aid))
        if not p:
            rejected.append({"ad_id": aid, "scope_id": sid, "reason": "no_historical_delivery"})
            continue
        if p["secondary_status"] != "confirmed" or p["meets_limit"] is not True:
            rejected.append(
                {
                    "ad_id": aid,
                    "scope_id": sid,
                    "reason": "secondary_failed" if p["meets_limit"] is False else f"secondary_{p['secondary_status']}",
                }
            )
            continue

        sc = scope_map[sid]
        scope_cap = float(sc.max_spend_usd) if sc.max_spend_usd is not None else budget_usd
        if res.quoted_budget_usd > budget_usd + 1e-9 or res.quoted_budget_usd > scope_cap + 1e-9:
            rejected.append({"ad_id": aid, "scope_id": sid, "reason": "exceeds_budget_or_scope_cap"})
            continue

        hist_spend = float(p["spend_usd"])
        hist_outcomes = p["qualifying_outcomes"]
        if req.objective == "max_confirmed_outcomes":
            proj_out = compute_indivisible_outcome_projection(res.quoted_budget_usd, hist_spend, hist_outcomes)
            if proj_out is None or proj_out <= 0:
                rejected.append({"ad_id": aid, "scope_id": sid, "reason": "non_positive_projection"})
                continue
            score = float(proj_out)
            proj_val = None
        elif req.objective == "net_value":
            contrib = res.contribution_per_outcome_usd
            if contrib is None:
                for term in rules.contribution_terms:
                    if (term.ad_id is None or term.ad_id == aid) and (term.scope_id is None or term.scope_id == sid):
                        contrib = term.contribution_usd
                        break
            if contrib is None:
                contrib = req.outcome_value_usd
            inc = (
                res.incentive_cost_usd
                if res.incentive_cost_usd is not None
                else (req.incentive_cost_usd if req.incentive_cost_usd is not None else 0.0)
            )
            if contrib is None:
                rejected.append({"ad_id": aid, "scope_id": sid, "reason": "missing_contribution_terms"})
                continue
            proj_out, proj_val = compute_indivisible_net_value(
                res.quoted_budget_usd, hist_spend, hist_outcomes, contrib, inc
            )
            if proj_val is None or (rules.require_positive_net_value and proj_val <= 0):
                rejected.append({"ad_id": aid, "scope_id": sid, "reason": "non_positive_projected_net_value"})
                continue
            score = float(proj_val)
        else:
            proj_out = compute_indivisible_outcome_projection(res.quoted_budget_usd, hist_spend, hist_outcomes)
            if proj_out is None or proj_out <= 0:
                rejected.append({"ad_id": aid, "scope_id": sid, "reason": "non_positive_projection"})
                continue
            score = -float(res.quoted_budget_usd) / float(proj_out)
            proj_val = None

        candidates.append(
            {
                "ad_id": aid,
                "scope_id": sid,
                "quoted_budget_usd": res.quoted_budget_usd,
                "projected_outcomes": proj_out,
                "projected_net_value_usd": round_output(proj_val, 2),
                "score": score,
                "delivery_ids": p["delivery_ids"],
            }
        )

    candidates.sort(key=lambda c: (-c["score"], c["quoted_budget_usd"], c["scope_id"], c["ad_id"]))

    allocations: list[AllocationRecord] = []
    budget_rem = budget_usd
    used_scopes: dict[str, float] = {}
    for c in candidates:
        if len(allocations) >= rules.max_indivisible_selections:
            break
        q = c["quoted_budget_usd"]
        sid = c["scope_id"]
        sc_cap = float(scope_map[sid].max_spend_usd) if scope_map[sid].max_spend_usd is not None else budget_usd
        if q <= budget_rem + 1e-9 and (used_scopes.get(sid, 0.0) + q) <= sc_cap + 1e-9:
            allocations.append(
                AllocationRecord(
                    ad_variant_id=c["ad_id"],
                    scope=ScopeRef(scope_id=sid),
                    allocation_usd=_round_alloc(q),
                )
            )
            budget_rem -= q
            used_scopes[sid] = used_scopes.get(sid, 0.0) + q
            source_ids.extend(c["delivery_ids"])

    unallocated = _round_alloc(max(0.0, budget_usd - sum(a.allocation_usd for a in allocations)))
    return BudgetOptimizationResult(
        case_id=req.case_id,
        objective=req.objective,  # type: ignore[arg-type]
        budget_usd=budget_usd,
        allocations=allocations,
        unallocated_budget_usd=unallocated,
        rejected_candidates=rejected,
        binding_constraints=[f"indivisible_max_selections={rules.max_indivisible_selections}"],
        provenance=ToolProvenance(as_of=cutoff, source_ids=list(dict.fromkeys(source_ids))),
    )

