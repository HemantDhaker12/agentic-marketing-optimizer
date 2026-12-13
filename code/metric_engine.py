"""Deterministic Metric Engine with full internal precision and exact threshold checks."""

from __future__ import annotations

import math
from collections import defaultdict
from decimal import Decimal
from typing import Any

from .data_engine import DataEngine
from .schemas import (
    DecisionMetricRecord,
    DeliveryPerformanceSnapshot,
    MetricCalculationResult,
    MetricStatus,
    PrimaryMetricRecord,
    ScopeRef,
    SecondaryMetricRecord,
    SecondaryOperator,
    StructuredBusinessRules,
    ToolProvenance,
)


def round_output(value: float | None, decimals: int = 2) -> float | None:
    if value is None:
        return None
    return round(float(value), decimals)


def compute_cost_per_outcome(spend_usd: float, outcomes: int | None) -> float | None:
    """Return full-precision cost per qualifying outcome, or None if undefined."""
    if outcomes is None or outcomes <= 0:
        return None
    return float(spend_usd) / float(outcomes)


def compute_net_value(
    outcomes: int | None,
    spend_usd: float,
    outcome_value_usd: float | None,
    incentive_cost_usd: float = 0.0,
) -> float | None:
    """Compute net value: outcomes * (outcome_value_usd - incentive_cost_usd) - spend_usd."""
    if outcomes is None or outcome_value_usd is None:
        return None
    net_unit = float(outcome_value_usd) - float(incentive_cost_usd)
    return float(outcomes) * net_unit - float(spend_usd)


def compute_net_contribution_per_dollar(net_value_usd: float | None, spend_usd: float) -> float | None:
    """Compute net contribution per historical ad dollar spent."""
    if net_value_usd is None or spend_usd <= 0:
        return None
    return float(net_value_usd) / float(spend_usd)


def compute_secondary_rate(numerator: int | None, denominator: int | None) -> float | None:
    """Return full-precision percentage (0-100), or None if pending/unavailable."""
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return 100.0 * float(numerator) / float(denominator)


def check_secondary_constraint(
    numerator: int | None,
    denominator: int | None,
    operator: SecondaryOperator | str,
    limit_pct: float,
) -> bool | None:
    """Exact rational comparison using Decimal to avoid IEEE-754 boundary errors."""
    if numerator is None or denominator is None or denominator <= 0:
        return None
    lhs = Decimal(numerator) * Decimal(100)
    rhs = Decimal(str(limit_pct)) * Decimal(denominator)
    if operator == "<=":
        return lhs <= rhs
    if operator == ">=":
        return lhs >= rhs
    raise ValueError(f"Unsupported secondary operator: {operator}")


def compute_indivisible_outcome_projection(
    quoted_budget_usd: float,
    hist_spend_usd: float,
    hist_outcomes: int | None,
) -> int | None:
    """Project whole qualifying outcomes: floor((quoted_budget / hist_spend) * hist_outcomes)."""
    if hist_outcomes is None or hist_spend_usd <= 0 or quoted_budget_usd < 0:
        return None
    raw = (Decimal(str(quoted_budget_usd)) / Decimal(str(hist_spend_usd))) * Decimal(hist_outcomes)
    return int(math.floor(float(raw)))


def compute_indivisible_net_value(
    quoted_budget_usd: float,
    hist_spend_usd: float,
    hist_outcomes: int | None,
    contribution_per_outcome_usd: float,
    incentive_cost_usd: float = 0.0,
) -> tuple[int | None, float | None]:
    """Return (projected_whole_outcomes, projected_net_value_usd) for an indivisible reservation."""
    proj = compute_indivisible_outcome_projection(quoted_budget_usd, hist_spend_usd, hist_outcomes)
    if proj is None:
        return None, None
    net_unit = float(contribution_per_outcome_usd) - float(incentive_cost_usd)
    net_val = float(proj) * net_unit - float(quoted_budget_usd)
    return proj, net_val


def compute_video_segment_cta_rate(cta_clicks: int | None, playbacks_at_start: int) -> float | None:
    """Return CTA clicks per 100 playback starts in a video segment."""
    if cta_clicks is None or playbacks_at_start <= 0:
        return None
    return 100.0 * float(cta_clicks) / float(playbacks_at_start)


def compute_percentage_point_cushion(
    numerator: int | None,
    denominator: int | None,
    operator: SecondaryOperator | str,
    limit_pct: float,
) -> float | None:
    """Positive cushion means inside limit; negative means gap/breach."""
    rate = compute_secondary_rate(numerator, denominator)
    if rate is None:
        return None
    if operator == "<=":
        return float(limit_pct) - rate
    if operator == ">=":
        return rate - float(limit_pct)
    raise ValueError(f"Unsupported secondary operator: {operator}")


def compute_additional_failure_sensitivity(
    numerator: int | None,
    denominator: int | None,
    delta: int = 1,
    operator: SecondaryOperator | str = "<=",
    limit_pct: float | None = None,
) -> dict[str, Any]:
    """Evaluate rate and limit compliance if `delta` additional failures occur (or pass-count drops for >=)."""
    if numerator is None or denominator is None or denominator <= 0:
        return {"new_numerator": None, "denominator": denominator, "new_rate_pct": None, "meets_limit": None}
    new_num = numerator + delta if operator == "<=" else max(0, numerator - delta)
    new_rate = compute_secondary_rate(new_num, denominator)
    meets = (
        check_secondary_constraint(new_num, denominator, operator, limit_pct)
        if limit_pct is not None
        else None
    )
    return {
        "new_numerator": new_num,
        "denominator": denominator,
        "new_rate_pct": round_output(new_rate, 2),
        "meets_limit": meets,
    }


def compute_max_tolerable_failures(
    denominator: int | None,
    operator: SecondaryOperator | str,
    limit_pct: float,
) -> int | None:
    """Max integer numerator for <= (or max failures = denom - min passes for >=)."""
    if denominator is None or denominator <= 0:
        return None
    if operator == "<=":
        return int(math.floor(float(Decimal(str(limit_pct)) * Decimal(denominator) / Decimal(100))))
    if operator == ">=":
        min_passes = int(math.ceil(float(Decimal(str(limit_pct)) * Decimal(denominator) / Decimal(100))))
        return max(0, denominator - min_passes)
    raise ValueError(f"Unsupported secondary operator: {operator}")


def compute_relative_and_absolute_diff(value_a: float | None, value_b: float | None) -> dict[str, float | None]:
    """Compute (value_b - value_a) and percentage change relative to value_a."""
    if value_a is None or value_b is None:
        return {"absolute_diff": None, "relative_change_pct": None}
    abs_diff = float(value_b) - float(value_a)
    rel_pct = (100.0 * abs_diff / float(value_a)) if value_a != 0 else None
    return {
        "absolute_diff": round_output(abs_diff, 4),
        "relative_change_pct": round_output(rel_pct, 2),
    }


def aggregate_delivery_snapshots(
    snapshots: list[DeliveryPerformanceSnapshot],
) -> dict[str, Any]:
    """Pool raw spend, qualifying outcomes, and secondary numerators/denominators across deliveries."""
    total_spend = sum(s.spend_usd for s in snapshots)
    delivery_ids = [s.delivery_id for s in snapshots]
    report_ids: list[str] = []

    # Outcome pooling: confirmed only if ALL snapshots have confirmed outcomes (no partial/pending mixing)
    out_statuses = [s.outcome_status for s in snapshots]
    if all(st == "confirmed" for st in out_statuses) and snapshots:
        total_outcomes: int | None = sum(s.outcome_count or 0 for s in snapshots)
        out_status: MetricStatus = "confirmed"
    elif any(st == "pending" for st in out_statuses):
        total_outcomes = None
        out_status = "pending"
    else:
        total_outcomes = None
        out_status = "unavailable"

    for s in snapshots:
        if s.outcome_report_id:
            report_ids.append(s.outcome_report_id)

    # Secondary pooling: confirmed only if ALL snapshots have confirmed secondary reports
    sec_statuses = [s.secondary_status for s in snapshots]
    if all(st == "confirmed" for st in sec_statuses) and snapshots:
        total_num: int | None = sum(s.secondary_numerator or 0 for s in snapshots)
        total_den: int | None = sum(s.secondary_denominator or 0 for s in snapshots)
        sec_status: MetricStatus = "confirmed" if (total_den or 0) > 0 else "unavailable"
    elif any(st == "pending" for st in sec_statuses):
        total_num = None
        total_den = sum(s.secondary_denominator or 0 for s in snapshots) if any(s.secondary_denominator is not None for s in snapshots) else None
        sec_status = "pending"
    else:
        total_num = None
        total_den = None
        sec_status = "unavailable"

    for s in snapshots:
        if s.secondary_report_id:
            report_ids.append(s.secondary_report_id)

    return {
        "delivery_ids": delivery_ids,
        "report_ids": report_ids,
        "spend_usd": total_spend,
        "qualifying_outcomes": total_outcomes,
        "outcome_status": out_status,
        "secondary_numerator": total_num,
        "secondary_denominator": total_den,
        "secondary_status": sec_status,
    }


def _resolve_contrib_and_incentive(
    ad_id: str,
    scope_id: str,
    default_val: float | None,
    default_inc: float | None,
    rules: StructuredBusinessRules | None,
) -> tuple[float | None, float]:
    val = default_val
    inc = default_inc if default_inc is not None else 0.0
    if rules:
        for term in rules.contribution_terms:
            ad_match = term.ad_id is None or term.ad_id == ad_id
            sc_match = term.scope_id is None or term.scope_id == scope_id
            if ad_match and sc_match:
                val = term.contribution_usd
                if term.incentive_cost_usd is not None:
                    inc = term.incentive_cost_usd
    return val, inc


def calculate_case_metrics(
    engine: DataEngine,
    case_id: str,
    as_of: str | None = None,
    rules: StructuredBusinessRules | None = None,
    include_ineligible_in_details: bool = True,
) -> MetricCalculationResult:
    """Compute exact DecisionMetricRecords for every eligible (ad_id, scope_id) pair in a case."""
    req = engine.get_request(case_id)
    cutoff = as_of or req.as_of
    perf = engine.query_performance(case_id, as_of=cutoff, include_ineligible=True, include_peer_ads=False)
    scopes_res = engine.get_case_scopes(case_id, as_of=cutoff)
    eligible_scope_ids = {s.scope_id for s in scopes_res.eligible_scopes}

    # Group deliveries by (scope_id, ad_id) without double counting
    grouped: dict[tuple[str, str], list[DeliveryPerformanceSnapshot]] = defaultdict(list)
    for snap in perf.client_deliveries:
        grouped[(snap.scope_id, snap.ad_id)].append(snap)

    decision_metrics: list[DecisionMetricRecord] = []
    pair_details: list[dict[str, Any]] = []
    source_ids: list[str] = [case_id]

    for (scope_id, ad_id) in sorted(grouped.keys()):
        snaps = grouped[(scope_id, ad_id)]
        is_eligible = scope_id in eligible_scope_ids
        if not is_eligible and not include_ineligible_in_details:
            continue

        agg = aggregate_delivery_snapshots(snaps)
        spend_usd = agg["spend_usd"]
        outcomes = agg["qualifying_outcomes"]
        out_status: MetricStatus = agg["outcome_status"]

        # Primary metric calculation
        prim_unit = "count" if req.objective == "max_confirmed_outcomes" else "USD"
        prim_val_raw: float | int | None = None
        prim_status: MetricStatus = out_status

        if req.objective == "cost_per_outcome":
            if out_status == "confirmed":
                prim_val_raw = compute_cost_per_outcome(spend_usd, outcomes)
                if prim_val_raw is None:
                    prim_status = "unavailable"
        elif req.objective == "max_confirmed_outcomes":
            if out_status == "confirmed":
                prim_val_raw = outcomes
        elif req.objective == "net_value":
            val_usd, inc_usd = _resolve_contrib_and_incentive(
                ad_id, scope_id, req.outcome_value_usd, req.incentive_cost_usd, rules
            )
            if out_status == "confirmed":
                if val_usd is not None:
                    prim_val_raw = compute_net_value(outcomes, spend_usd, val_usd, inc_usd)
                else:
                    prim_status = "unavailable"
        else:
            raise ValueError(f"Unsupported objective: {req.objective}")

        prim_val_out: float | int | None
        if prim_val_raw is None:
            prim_val_out = None
        elif req.objective == "max_confirmed_outcomes":
            prim_val_out = int(prim_val_raw)
        else:
            prim_val_out = round_output(float(prim_val_raw), 2)

        # Secondary metric calculation
        sec_num = agg["secondary_numerator"]
        sec_den = agg["secondary_denominator"]
        sec_status: MetricStatus = agg["secondary_status"]
        sec_rate_raw = compute_secondary_rate(sec_num, sec_den) if sec_status == "confirmed" else None
        sec_rate_out = round_output(sec_rate_raw, 2) if sec_rate_raw is not None else None
        meets = (
            check_secondary_constraint(sec_num, sec_den, req.secondary_operator, req.secondary_limit_pct)
            if sec_status == "confirmed"
            else None
        )

        record = DecisionMetricRecord(
            ad_variant_id=ad_id,
            scope=ScopeRef(scope_id=scope_id),
            spend_usd=round_output(spend_usd, 2),
            qualifying_outcomes=outcomes,
            primary=PrimaryMetricRecord(
                name=req.objective,
                value=prim_val_out,
                unit=prim_unit,
                status=prim_status,
            ),
            secondary=SecondaryMetricRecord(
                name=req.secondary_metric,
                value=sec_rate_out,
                unit="percent",
                status=sec_status,
                operator=req.secondary_operator,  # type: ignore[arg-type]
                limit=float(req.secondary_limit_pct),
                meets_limit=meets,
            ),
        )

        net_per_dollar = (
            compute_net_contribution_per_dollar(float(prim_val_raw), spend_usd)
            if req.objective == "net_value" and prim_val_raw is not None
            else None
        )
        efficiency = (float(outcomes) / spend_usd) if (outcomes is not None and spend_usd > 0) else None

        pair_details.append(
            {
                "ad_variant_id": ad_id,
                "scope_id": scope_id,
                "eligible": is_eligible,
                "delivery_ids": agg["delivery_ids"],
                "spend_usd": spend_usd,
                "qualifying_outcomes": outcomes,
                "primary_raw": prim_val_raw,
                "primary_rounded": prim_val_out,
                "primary_status": prim_status,
                "net_value_per_dollar_raw": net_per_dollar,
                "outcomes_per_dollar_raw": efficiency,
                "secondary_numerator": sec_num,
                "secondary_denominator": sec_den,
                "secondary_rate_raw": sec_rate_raw,
                "secondary_rate_rounded": sec_rate_out,
                "secondary_status": sec_status,
                "meets_limit": meets,
                "cushion_pct": round_output(
                    compute_percentage_point_cushion(sec_num, sec_den, req.secondary_operator, req.secondary_limit_pct),
                    2,
                ),
            }
        )

        if is_eligible:
            decision_metrics.append(record)
            source_ids.extend(agg["delivery_ids"])
            source_ids.extend(agg["report_ids"])
            source_ids.append(scope_id)
            source_ids.append(ad_id)

    return MetricCalculationResult(
        case_id=case_id,
        decision_metrics=decision_metrics,
        pair_details=pair_details,
        provenance=ToolProvenance(
            as_of=cutoff,
            source_ids=list(dict.fromkeys(source_ids)),
        ),
    )

