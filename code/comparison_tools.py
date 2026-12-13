"""A/B comparison analysis and proposed experiment feasibility tools."""

from __future__ import annotations

import math
from collections import defaultdict
from datetime import date, timedelta
from typing import Any

from .data_engine import DataEngine
from .metric_engine import (
    aggregate_delivery_snapshots,
    check_secondary_constraint,
    compute_cost_per_outcome,
    compute_net_value,
    compute_relative_and_absolute_diff,
    compute_secondary_rate,
    round_output,
)
from .schemas import (
    ArmMetrics,
    CompletedComparisonResult,
    DeliveryPerformanceSnapshot,
    MetricStatus,
    SecondaryOperator,
    TestFeasibilityResult,
    TestSpecRule,
    ToolProvenance,
)


def _assess_isolation(
    arm_snaps: dict[str, list[DeliveryPerformanceSnapshot]],
    changed_texts: list[str],
    held_fixed_texts: list[str],
) -> tuple[bool | None, str]:
    """Check whether observed creative/delivery attributes support single-element attribution."""
    if len(arm_snaps) != 2:
        return False, "Comparison does not have exactly two arms."

    arm_ids = sorted(arm_snaps.keys())
    s_a = arm_snaps[arm_ids[0]]
    s_b = arm_snaps[arm_ids[1]]

    diffs: list[str] = []
    copies_a = {s.ad_copy for s in s_a}
    copies_b = {s.ad_copy for s in s_b}
    ctas_a = {s.cta for s in s_a}
    ctas_b = {s.cta for s in s_b}
    media_a = {tuple(s.media_paths) for s in s_a}
    media_b = {tuple(s.media_paths) for s in s_b}
    scopes_a = {s.scope_id for s in s_a}
    scopes_b = {s.scope_id for s in s_b}
    dates_a = {s.delivery_date for s in s_a}
    dates_b = {s.delivery_date for s in s_b}
    spend_a = sum(s.spend_usd for s in s_a)
    spend_b = sum(s.spend_usd for s in s_b)

    if copies_a != copies_b:
        diffs.append("ad_copy")
    if ctas_a != ctas_b:
        diffs.append("cta")
    if media_a != media_b:
        diffs.append("media_asset")
    if scopes_a != scopes_b:
        diffs.append("scope")
    if dates_a != dates_b:
        diffs.append("delivery_date")
    if abs(spend_a - spend_b) > 1e-6:
        diffs.append("spend_usd")

    # Also check if media is identical but video segment playback windows differ
    vwin_a = {tuple((v["segment_start_ms"], v["segment_end_ms"]) for v in s.video_segments) for s in s_a}
    vwin_b = {tuple((v["segment_start_ms"], v["segment_end_ms"]) for v in s.video_segments) for s in s_b}
    if media_a == media_b and vwin_a != vwin_b:
        diffs.append("video_playback_window")

    changed_joined = " | ".join(dict.fromkeys(changed_texts))
    held_joined = " | ".join(dict.fromkeys(held_fixed_texts))

    if len(diffs) == 0 or (len(diffs) == 1 and diffs[0] == "cta"):
        note = (
            f"Single structural difference observed ({diffs[0] if diffs else 'none in DB fields'}). "
            f"Recorded changed_element: {changed_joined}"
        )
        return True, note

    if len(diffs) == 1 and diffs[0] in ("media_asset", "ad_copy", "video_playback_window"):
        note = (
            f"Single asset dimension changed ({diffs[0]}); creative/multimodal inspection of changed_element "
            f"is required to verify whether one or multiple creative elements varied. "
            f"changed_element={changed_joined}"
        )
        return None, note

    note = (
        f"Multiple dimensions differ across arms ({', '.join(diffs)}); "
        f"attribution applies to the tested variants as a bundle unless visually/textually verified as a single change. "
        f"changed_element={changed_joined}; held_fixed={held_joined}"
    )
    return False, note


def analyze_completed_comparison(
    engine: DataEngine,
    comparison_id: str,
    as_of: str,
    success_event: str,
    secondary_metric: str,
    secondary_operator: SecondaryOperator | str,
    secondary_limit_pct: float,
    objective: str = "cost_per_outcome",
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float = 0.0,
) -> CompletedComparisonResult:
    """Analyze a completed A/B comparison visible by as_of, pooling multi-delivery arms."""
    rows = [r for r in engine.ab_rows_by_comparison.get(comparison_id, []) if r.reported_on <= as_of]
    if not rows:
        raise KeyError(f"No ab_tests records for {comparison_id} with reported_on <= {as_of}")

    by_arm: dict[str, list[Any]] = defaultdict(list)
    for r in rows:
        by_arm[r.arm_id].append(r)

    arm_snaps: dict[str, list[DeliveryPerformanceSnapshot]] = {}
    arm_metrics_list: list[ArmMetrics] = []
    source_ids: list[str] = [comparison_id]
    changed_texts: list[str] = []
    held_fixed_texts: list[str] = []

    for arm_id in sorted(by_arm.keys()):
        arm_rows = sorted(by_arm[arm_id], key=lambda x: x.delivery_id)
        snaps: list[DeliveryPerformanceSnapshot] = []
        for r in arm_rows:
            d = engine.deliveries[r.delivery_id]
            if d.delivery_date > as_of:
                continue
            snap, _, srcs = engine._build_delivery_snapshot(d, as_of, success_event, secondary_metric)
            snaps.append(snap)
            source_ids.extend(srcs)
            changed_texts.append(r.changed_element)
            held_fixed_texts.append(r.held_fixed)

        arm_snaps[arm_id] = snaps
        agg = aggregate_delivery_snapshots(snaps)
        spend_usd = agg["spend_usd"]
        outcomes = agg["qualifying_outcomes"]
        out_status: MetricStatus = agg["outcome_status"]

        prim_unit = "count" if objective == "max_confirmed_outcomes" else "USD"
        prim_val_raw: float | int | None = None
        if out_status == "confirmed":
            if objective == "cost_per_outcome":
                prim_val_raw = compute_cost_per_outcome(spend_usd, outcomes)
            elif objective == "max_confirmed_outcomes":
                prim_val_raw = outcomes
            elif objective == "net_value":
                prim_val_raw = compute_net_value(outcomes, spend_usd, outcome_value_usd, incentive_cost_usd)

        prim_val_out = (
            int(prim_val_raw)
            if (prim_val_raw is not None and objective == "max_confirmed_outcomes")
            else round_output(float(prim_val_raw), 2)
            if prim_val_raw is not None
            else None
        )

        sec_num = agg["secondary_numerator"]
        sec_den = agg["secondary_denominator"]
        sec_status: MetricStatus = agg["secondary_status"]
        sec_val = round_output(compute_secondary_rate(sec_num, sec_den), 2) if sec_status == "confirmed" else None
        meets = (
            check_secondary_constraint(sec_num, sec_den, secondary_operator, secondary_limit_pct)
            if sec_status == "confirmed"
            else None
        )

        arm_metrics_list.append(
            ArmMetrics(
                arm_id=arm_id,
                delivery_ids=agg["delivery_ids"],
                ad_ids=list(dict.fromkeys(s.ad_id for s in snaps)),
                scope_ids=list(dict.fromkeys(s.scope_id for s in snaps)),
                spend_usd=round_output(spend_usd, 2) or 0.0,
                qualifying_outcomes=outcomes,
                outcome_status=out_status,
                primary_value=prim_val_out,
                primary_unit=prim_unit,
                secondary_numerator=sec_num,
                secondary_denominator=sec_den,
                secondary_value=sec_val,
                secondary_status=sec_status,
                meets_secondary_limit=meets,
                assignment_method=arm_rows[0].assignment_method,
                changed_element=arm_rows[0].changed_element,
                held_fixed=arm_rows[0].held_fixed,
                reported_on=arm_rows[0].reported_on,
            )
        )

    isolated, attr_notes = _assess_isolation(arm_snaps, changed_texts, held_fixed_texts)

    diff_abs: float | None = None
    diff_rel: float | None = None
    if len(arm_metrics_list) == 2:
        v0 = arm_metrics_list[0].primary_value
        v1 = arm_metrics_list[1].primary_value
        diffs = compute_relative_and_absolute_diff(
            float(v0) if v0 is not None else None,
            float(v1) if v1 is not None else None,
        )
        diff_abs = diffs["absolute_diff"]
        diff_rel = diffs["relative_change_pct"]

    return CompletedComparisonResult(
        comparison_id=comparison_id,
        arms=arm_metrics_list,
        varied=list(dict.fromkeys(changed_texts)),
        held_fixed=list(dict.fromkeys(held_fixed_texts)),
        supports_isolated_attribution=isolated,
        attribution_notes=attr_notes,
        primary_difference_abs=diff_abs,
        primary_relative_change_pct=diff_rel,
        provenance=ToolProvenance(as_of=as_of, source_ids=list(dict.fromkeys(source_ids))),
    )


def calculate_test_feasibility(
    available_for_test_usd: float,
    as_of: str,
    spec: TestSpecRule | None = None,
    arms: int = 2,
    media_per_arm_usd: float | None = None,
    one_time_fee_usd: float = 0.0,
    start_date: str | None = None,
    target_per_arm: int | None = None,
    daily_capacity_per_arm: int | None = None,
    review_delay_days: int | None = None,
    result_deadline: str | None = None,
    source_ids: list[str] | None = None,
) -> TestFeasibilityResult:
    """Evaluate budget and timeline feasibility of a proposed A/B test without inventing parameters."""
    if spec is not None:
        arms = spec.arms
        media_per_arm_usd = spec.media_per_arm_usd if media_per_arm_usd is None else media_per_arm_usd
        one_time_fee_usd = spec.one_time_fee_usd if one_time_fee_usd == 0.0 else one_time_fee_usd
        start_date = spec.start_date if start_date is None else start_date
        target_per_arm = spec.target_per_arm if target_per_arm is None else target_per_arm
        daily_capacity_per_arm = (
            spec.daily_capacity_per_arm if daily_capacity_per_arm is None else daily_capacity_per_arm
        )
        review_delay_days = spec.review_delay_days if review_delay_days is None else review_delay_days
        result_deadline = spec.result_deadline if result_deadline is None else result_deadline
        source_ids = list(dict.fromkeys((source_ids or []) + spec.source_ids))

    missing: list[str] = []

    estimated_cost: float | None = None
    fits_budget: bool | None = None
    balance_after: float | None = None
    if media_per_arm_usd is not None:
        estimated_cost = round_output(float(arms) * float(media_per_arm_usd) + float(one_time_fee_usd), 2)
        assert estimated_cost is not None
        fits_budget = float(available_for_test_usd) + 1e-9 >= estimated_cost
        balance_after = round_output(float(available_for_test_usd) - estimated_cost, 2)
    else:
        missing.append("media_per_arm_usd")

    delivery_days: int | None = None
    expected_result_date: str | None = None
    fits_deadline: bool | None = None

    if target_per_arm is not None and daily_capacity_per_arm is not None:
        delivery_days = int(math.ceil(float(target_per_arm) / float(daily_capacity_per_arm)))
    else:
        if target_per_arm is None:
            missing.append("target_per_arm")
        if daily_capacity_per_arm is None:
            missing.append("daily_capacity_per_arm")

    if start_date is None:
        missing.append("start_date")
    if review_delay_days is None:
        missing.append("review_delay_days")

    if start_date is not None and delivery_days is not None and review_delay_days is not None:
        d0 = date.fromisoformat(start_date)
        exp_d = d0 + timedelta(days=delivery_days + int(review_delay_days))
        expected_result_date = exp_d.isoformat()
        if result_deadline is not None:
            fits_deadline = exp_d <= date.fromisoformat(result_deadline)
        else:
            missing.append("result_deadline")

    return TestFeasibilityResult(
        arms=arms,
        media_per_arm_usd=round_output(media_per_arm_usd, 2),
        one_time_fee_usd=round_output(one_time_fee_usd, 2) or 0.0,
        estimated_cost_usd=estimated_cost,
        available_for_test_usd=round_output(available_for_test_usd, 2) or 0.0,
        fits_budget=fits_budget,
        budget_balance_after_test_usd=balance_after,
        start_date=start_date,
        delivery_days=delivery_days,
        review_delay_days=review_delay_days,
        expected_result_date=expected_result_date,
        result_deadline=result_deadline,
        fits_deadline=fits_deadline,
        missing_parameters=missing,
        provenance=ToolProvenance(as_of=as_of, source_ids=source_ids or []),
    )
