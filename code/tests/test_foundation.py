"""Comprehensive unit tests for data engine, metric engine, optimizer, comparisons, and schemas."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from code.comparison_tools import analyze_completed_comparison, calculate_test_feasibility
from code.data_engine import DataEngine
from code.metric_engine import (
    calculate_case_metrics,
    check_secondary_constraint,
    compute_additional_failure_sensitivity,
    compute_cost_per_outcome,
    compute_indivisible_net_value,
    compute_indivisible_outcome_projection,
    compute_max_tolerable_failures,
    compute_net_contribution_per_dollar,
    compute_net_value,
    compute_percentage_point_cushion,
    compute_video_segment_cta_rate,
)
from code.optimizer import optimize_budget
from code.schemas import (
    OUTPUT_COLUMNS,
    AllocationRecord,
    CampaignPlanRecord,
    ComparisonRecord,
    EvidenceRefRecord,
    IndivisibleReservationRule,
    ScopeRef,
    StructuredBusinessRules,
    TestSpecRule,
)
from code.tools import CampaignToolkit, get_openai_tool_schemas


@unittest.skipUnless(
    (Path(__file__).resolve().parents[2] / "dataset").exists(),
    "Requires competition dataset/ directory (excluded from portfolio repository).",
)
class FoundationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        repo_root = Path(__file__).resolve().parents[2]
        cls.engine = DataEngine(repo_root / "dataset")
        cls.toolkit = CampaignToolkit(cls.engine)

    def test_future_data_leakage_blocked(self) -> None:
        # case_59 has as_of=2026-07-24; ad-limit_738 is effective_on/reported_on=2026-07-25
        lims = self.engine.get_ad_limits("case_59", as_of="2026-07-24")
        ids = {l.limit_id for l in lims.limits}
        self.assertIn("ad-limit_737", ids)
        self.assertNotIn("ad-limit_738", ids)
        self.assertGreater(lims.filtered_future_count, 0)

        # case_88 has as_of=2026-01-27; ad-limit_14 is effective_on=2026-01-28
        lims_88 = self.engine.get_ad_limits("case_88", as_of="2026-01-27")
        ids_88 = {l.limit_id for l in lims_88.limits}
        self.assertIn("ad-limit_13", ids_88)
        self.assertNotIn("ad-limit_14", ids_88)

    def test_snapshot_revision_uses_latest_not_sum(self) -> None:
        # delivery_825 (case_54, as_of=2026-03-26) has outcome snapshots 228 (03-16) and 108 (03-18)
        perf = self.engine.query_performance("case_54", as_of="2026-03-26")
        d825 = next(d for d in perf.client_deliveries if d.delivery_id == "delivery_825")
        self.assertEqual(d825.outcome_count, 108)
        self.assertEqual(d825.outcome_report_id, "outcome-report_1654")

        # If evaluated at 2026-03-17 (before 03-18 revision), must return 228
        perf_early = self.engine.query_performance("case_54", as_of="2026-03-17")
        d825_early = next(d for d in perf_early.client_deliveries if d.delivery_id == "delivery_825")
        self.assertEqual(d825_early.outcome_count, 228)

    def test_zero_outcomes_and_proxy_funnel_never_substituted(self) -> None:
        # compute_cost_per_outcome returns None for 0 outcomes
        self.assertIsNone(compute_cost_per_outcome(100.0, 0))
        self.assertIsNone(compute_cost_per_outcome(100.0, None))

        # case_46 has delivery_1963 with only outbound_click funnel event, no outcome event
        perf = self.engine.query_performance("case_46")
        d1963 = next(d for d in perf.client_deliveries if d.delivery_id == "delivery_1963")
        self.assertEqual(d1963.outcome_status, "unavailable")
        self.assertIsNone(d1963.outcome_count)
        self.assertEqual(d1963.secondary_status, "unavailable")
        self.assertTrue(any(f["event"] == "outbound_click" for f in d1963.funnel_events))

    def test_pending_outcomes_and_secondary_excluded_from_allocation(self) -> None:
        # case_13 has pending secondary metrics and failing settled option -> $0 allocated, $200 unallocated
        opt = optimize_budget(self.engine, "case_13")
        self.assertEqual(opt.allocations, [])
        self.assertEqual(opt.unallocated_budget_usd, 200)

    def test_shared_scope_cap_and_ad_limit_splitting(self) -> None:
        # case_16: scope_93 cap=$75, ad_69 capped at $30 (ad-limit_05), remaining $45 goes to ad_70, plus scope_121 $89
        opt = optimize_budget(self.engine, "case_16")
        by_pair = {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in opt.allocations}
        self.assertEqual(by_pair[("ad_69", "scope_93")], 30)
        self.assertEqual(by_pair[("ad_70", "scope_93")], 45)
        self.assertEqual(by_pair[("ad_70", "scope_121")], 89)
        self.assertEqual(opt.unallocated_budget_usd, 36)

    def test_multi_delivery_ab_arm_pooling(self) -> None:
        # ab-test_107 has arm_02 spanning 2 deliveries (delivery_574, delivery_575)
        rows = self.engine.ab_rows_by_comparison["ab-test_107"]
        d0 = self.engine.deliveries[rows[0].delivery_id]
        sc = self.engine.scopes[d0.scope_id]
        req = self.engine.get_request(sc.case_id)  # type: ignore[arg-type]
        res = analyze_completed_comparison(
            engine=self.engine,
            comparison_id="ab-test_107",
            as_of=req.as_of,
            success_event=req.success_event,
            secondary_metric=req.secondary_metric,
            secondary_operator=req.secondary_operator,
            secondary_limit_pct=req.secondary_limit_pct,
            objective=req.objective,
        )
        arm2 = next(a for a in res.arms if a.arm_id == "arm_02")
        self.assertEqual(len(arm2.delivery_ids), 2)
        # Verify raw pooled spend equals sum of both deliveries
        expected_spend = round(
            sum(self.engine.deliveries[did].spend_usd for did in arm2.delivery_ids), 2
        )
        self.assertEqual(arm2.spend_usd, expected_spend)

        # ab-test_32 differs on media_asset (two images), so isolation requires creative verification (None)
        res32 = analyze_completed_comparison(
            engine=self.engine,
            comparison_id="ab-test_32",
            as_of="2026-07-12",
            success_event="fulfilled_paid_featured_tiramisu_drink_order",
            secondary_metric="paid_pickup_cancellation_rate",
            secondary_operator="<=",
            secondary_limit_pct=8.0,
        )
        self.assertIsNone(res32.supports_isolated_attribution)

    def test_exact_thresholds_ieee754_safe(self) -> None:
        # 29/100 * 100 in float is 28.999999999999996; exact Decimal check must pass >= 29
        self.assertTrue(check_secondary_constraint(29, 100, ">=", 29.0))
        self.assertTrue(check_secondary_constraint(47, 50, ">=", 94.0))
        self.assertFalse(check_secondary_constraint(46, 50, ">=", 94.0))
        self.assertTrue(check_secondary_constraint(1, 20, "<=", 5.0))
        self.assertFalse(check_secondary_constraint(2, 21, "<=", 9.0))

    def test_indivisible_reservations_and_net_value(self) -> None:
        # Standard net value + per-dollar ranking (case_12)
        nv = compute_net_value(16, 73.0, 26.0, 0.0)
        self.assertEqual(nv, 343.0)
        self.assertAlmostEqual(compute_net_contribution_per_dollar(nv, 73.0) or 0.0, 343.0 / 73.0)

        # Indivisible max_confirmed_outcomes projection (case_54: ad_41 quote $150, hist spend $1453.08, out 108)
        proj_41 = compute_indivisible_outcome_projection(150.0, 1453.08, 108)
        self.assertEqual(proj_41, 11)  # floor(150 / 1453.08 * 108) = floor(11.1487) = 11

        # Indivisible net_value projection with incentive (case_59)
        proj_59, net_59 = compute_indivisible_net_value(135.0, 1024.20, 220, 6.30, 0.55)
        self.assertEqual(proj_59, 28)  # floor(135 / 1024.20 * 220) = floor(28.998) = 28
        self.assertAlmostEqual(net_59 or 0.0, 28 * (6.30 - 0.55) - 135.0)

        # Optimizer in indivisible mode chooses at most 1 block
        rules = StructuredBusinessRules(
            indivisible_mode=True,
            max_indivisible_selections=1,
            indivisible_reservations=[
                IndivisibleReservationRule(ad_id="ad_41", scope_id="scope_336", quoted_budget_usd=150.0),
                IndivisibleReservationRule(ad_id="ad_42", scope_id="scope_336", quoted_budget_usd=71.0),
            ],
        )
        opt_54 = optimize_budget(self.engine, "case_54", rules=rules)
        self.assertEqual(len(opt_54.allocations), 1)
        self.assertEqual(opt_54.allocations[0].ad_variant_id, "ad_41")
        self.assertEqual(opt_54.allocations[0].allocation_usd, 150)
        self.assertEqual(opt_54.unallocated_budget_usd, 10)

    def test_sensitivity_and_video_segment_metrics(self) -> None:
        # case_34: video-segment_473 has 29 clicks on 549 starts -> 5.28 per 100
        self.assertAlmostEqual(compute_video_segment_cta_rate(29, 549) or 0.0, 5.2823315118)
        # case_03: denom=23, limit <= 6% -> max tolerable = floor(0.06 * 23) = 1
        self.assertEqual(compute_max_tolerable_failures(23, "<=", 6.0), 1)
        # case_28: 1 of 21 <= 9% passes; +1 -> 2 of 21 = 9.52% fails
        sens = compute_additional_failure_sensitivity(1, 21, delta=1, operator="<=", limit_pct=9.0)
        self.assertEqual(sens["new_rate_pct"], 9.52)
        self.assertFalse(sens["meets_limit"])
        # case_21: cushion 10.0 - (100*1/17) = 4.1176
        self.assertAlmostEqual(compute_percentage_point_cushion(1, 17, "<=", 10.0) or 0.0, 10.0 - 100.0 / 17.0)

    def test_test_feasibility_calculations(self) -> None:
        # case_88 spec: $22/arm, $6 setup, start 2026-01-28, target=15, daily=18 -> 1 day + 2 review = 2026-01-31
        spec = TestSpecRule(
            arms=2,
            media_per_arm_usd=22.0,
            one_time_fee_usd=6.0,
            start_date="2026-01-28",
            target_per_arm=15,
            daily_capacity_per_arm=18,
            review_delay_days=2,
            result_deadline="2026-01-31",
            source_ids=["ad-limit_13"],
        )
        feas = calculate_test_feasibility(available_for_test_usd=50.0, as_of="2026-01-27", spec=spec)
        self.assertEqual(feas.estimated_cost_usd, 50.0)
        self.assertTrue(feas.fits_budget)
        self.assertEqual(feas.delivery_days, 1)
        self.assertEqual(feas.expected_result_date, "2026-01-31")
        self.assertTrue(feas.fits_deadline)

        # Missing parameter must not be invented
        feas_partial = calculate_test_feasibility(available_for_test_usd=30.0, as_of="2026-01-27", media_per_arm_usd=25.0)
        self.assertFalse(feas_partial.fits_budget)
        self.assertIsNone(feas_partial.fits_deadline)
        self.assertIn("start_date", feas_partial.missing_parameters)

    def test_pydantic_schemas_and_tool_schemas(self) -> None:
        plan = CampaignPlanRecord(
            case_id="case_test",
            allocations=[AllocationRecord(ad_variant_id="ad_1", scope=ScopeRef(scope_id="scope_1"), allocation_usd=50)],
            unallocated_budget_usd=10,
            decision_metrics=[],
            creative_recommendations=[],
            comparisons=[
                ComparisonRecord(
                    status="proposed",
                    comparison_id=None,
                    arms=["A", "B"],
                    varied=["opening"],
                    held_fixed=["audience"],
                    decision_rule="Switch if CPO drops.",
                )
            ],
            evidence_refs=[EvidenceRefRecord(source_id="case_test", detail="Budget $60")],
            rationale="Test rationale.",
        )
        row = plan.to_csv_row()
        self.assertEqual(list(row.keys()), OUTPUT_COLUMNS)
        self.assertEqual(json.loads(row["allocations_json"])[0]["allocation_usd"], 50)

        schemas = get_openai_tool_schemas()
        names = [s["function"]["name"] for s in schemas]
        self.assertEqual(
            names,
            [
                "get_campaign_brief",
                "get_case_scopes",
                "query_performance",
                "get_ad_limits",
                "calculate_metrics",
                "analyze_completed_comparison",
                "calculate_test_feasibility",
                "optimize_budget",
            ],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
