"""Standalone integration & regression suite against the synthetic demo_dataset (zero paid/live API calls)."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from code.agent import CampaignAgent
from code.comparison_tools import analyze_completed_comparison, calculate_test_feasibility
from code.creative_engine import CreativeCache, CreativeEngine, extract_video_frames
from code.data_engine import DataEngine
from code.evaluation.main import evaluate_case_row, evaluate_csv
from code.llm_client import (
    BillingQuotaExhaustedError,
    LLMClient,
    LLMConfig,
    LLMResponse,
    ModelTarget,
    PaidProviderBlockedError,
    ToolCallRequest,
)
from code.main import BatchRunner
from code.metric_engine import calculate_case_metrics
from code.optimizer import optimize_budget
from code.schemas import OUTPUT_COLUMNS, TestSpecRule

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = REPO_ROOT / "demo_dataset"


class MockDemoBackend:
    """Deterministic scripted LLMBackend for offline demonstration & portfolio verification."""

    def __init__(self) -> None:
        self.calls = 0

    def invoke(
        self,
        target: ModelTarget,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        timeout_sec: float = 60.0,
    ) -> LLMResponse:
        self.calls += 1
        last = messages[-1]

        # Vision request handler (image_url content)
        if isinstance(last.get("content"), list):
            return LLMResponse(
                provider=target.provider,
                model=target.model,
                content=json.dumps(
                    {
                        "product_visibility": "Synthetic brand card and product order-ahead screen visible.",
                        "on_screen_text": ["APEX BREW COLD FOAM", "ORDER AHEAD IN APP"],
                        "product_count": 1,
                        "offers_and_incentives": ["$5 bonus on $25+ digital gift cards"],
                        "branding": "Apex Brew / Northstar Cloud",
                        "composition": "Bold headline over centered CTA button",
                        "cta_visibility": "Visible high-contrast CTA button",
                        "visual_summary": "Shows brand headline, order-ahead framing, and visible CTA button.",
                        "timeline_observations": [
                            {"timestamp_ms": 0, "timestamp_label": "00:00", "observation": "APEX BREW COLD FOAM intro"},
                            {"timestamp_ms": 1800, "timestamp_label": "00:01.8", "observation": "ORDER AHEAD IN APP frame"},
                        ],
                    }
                ),
                input_tokens=180,
                output_tokens=85,
                total_tokens=265,
                finish_reason="stop",
                raw_message={"role": "assistant", "content": "{}"},
            )

        user_txt = str(messages[1]["content"])
        if "Case: case_901" in user_txt:
            tool_msgs = [m for m in messages if m.get("role") == "tool"]
            if not tool_msgs:
                t1 = ToolCallRequest(
                    id="call_vseg",
                    name="inspect_video_segment",
                    arguments_json=json.dumps(
                        {"ad_id": "ad_902", "segment_start_ms": 0, "segment_end_ms": 3000, "delivery_id": "delivery_901"}
                    ),
                )
                t2 = ToolCallRequest(
                    id="call_feas",
                    name="calculate_test_feasibility",
                    arguments_json=json.dumps(
                        {
                            "available_for_test_usd": 15.0,
                            "spec": {
                                "arms": 2,
                                "media_per_arm_usd": 30.0,
                                "one_time_fee_usd": 10.0,
                                "start_date": "2026-06-08",
                                "target_per_arm": 20,
                                "daily_capacity_per_arm": 10,
                                "review_delay_days": 2,
                                "result_deadline": "2026-06-20",
                            },
                        }
                    ),
                )
                return LLMResponse(
                    provider=target.provider,
                    model=target.model,
                    content=None,
                    tool_calls=[t1, t2],
                    input_tokens=420,
                    output_tokens=90,
                    total_tokens=510,
                    finish_reason="tool_calls",
                    raw_message={
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": t.id, "type": "function", "function": {"name": t.name, "arguments": t.arguments_json}}
                            for t in (t1, t2)
                        ],
                    },
                )
            payload = {
                "creative_recommendations": [
                    {
                        "ad_variant_id": "ad_902",
                        "element": "video opening (00:00-00:03)",
                        "reference": "00:00-00:03",
                        "proposed_change": "Front-load clearer expectation framing in 00:00-00:03 to lower 12% uninstalls.",
                        "source_id": "video-segment_901",
                    }
                ],
                "comparisons": [
                    {
                        "status": "analyzed",
                        "comparison_id": "ab-test_901",
                        "arms": ["arm_01", "arm_02"],
                        "varied": ["video format vs static image format"],
                        "held_fixed": ["copy, CTA, North audience"],
                        "finding": "Video (ad_902, delivery_901) achieved $6.00 CPO but failed 10% uninstall_rate at 12.0%; static (ad_901, delivery_902) passed at 4.0% with $9.00 CPO.",
                    },
                    {
                        "status": "proposed",
                        "comparison_id": None,
                        "arms": ["current video opening", "revised opening"],
                        "varied": ["opening scene"],
                        "held_fixed": ["North audience", "copy", "CTA"],
                        "decision_rule": "Adopt if CPO improves while keeping uninstall_rate <= 10%.",
                        "estimated_cost_usd": 70.0,
                        "available_for_test_usd": 15.0,
                        "fits_budget": False,
                        "fits_deadline": True,
                    },
                ],
                "evidence_refs": [
                    {"source_id": "case_901", "detail": "$180 budget, uninstall_rate <= 10%"},
                    {"source_id": "ab-test_901", "detail": "North video vs image comparison"},
                    {"source_id": "ad-limit_901", "detail": "ad_901 in scope_901 capped at $55"},
                    {"source_id": "video-segment_901", "detail": "00:00-00:03 video segment metrics"},
                ],
                "rationale": (
                    "Allocate $110 to ad_902 in scope_902 (East, delivery_903) at $6.00 CPO (8.0% uninstall_rate <= 10%), "
                    "and allocate $55 to ad_901 in scope_901 (North, delivery_902) capped by ad-limit_901 at $9.00 CPO (4.0% uninstall_rate), leaving $15 unallocated. "
                    "Do not fund delivery_901 (ad_902 in scope_901), because it failed uninstall_rate at 12.0%. "
                    "Exclude ineligible scope_903 and pending delivery_904 in scope_902. "
                    "The proposed $70 follow-up test ($30x2 + $10 fee) fits the 2026-06-20 deadline (ends 2026-06-12) but exceeds the $15 remaining budget."
                ),
                "unresolved_ambiguities": [],
            }
            return _ok_json(target, payload)

        if "Case: case_902" in user_txt:
            payload = {
                "creative_recommendations": [],
                "comparisons": [],
                "evidence_refs": [
                    {"source_id": "case_902", "detail": "$150 budget, $30 value, $5 incentive, churn_rate <= 15%"},
                    {"source_id": "delivery_906", "detail": "Pooled West delivery 1"},
                    {"source_id": "delivery_907", "detail": "Pooled West delivery 2"},
                    {"source_id": "delivery_908", "detail": "Midwest delivery"},
                ],
                "rationale": (
                    "Fund ad_903 in scope_904 (West, pooled delivery_906 and delivery_907: $60 spend, 12 trials, $240 net contribution or $4.00/dollar, 10.0% churn_rate <= 15%) up to its $90 scope cap, "
                    "and allocate the remaining $60 to ad_903 in scope_905 (Midwest, delivery_908: $50 spend, 5 trials, $75 net contribution or $1.50/dollar, 10.0% churn_rate), leaving $0 unallocated. "
                    "Delivery delivery_909 (ad_904 in scope_905) has pending churn_rate, scope_906 (London) is ineligible, and peer ad ad_999 is never funded."
                ),
                "unresolved_ambiguities": [],
            }
            return _ok_json(target, payload)

        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        if not tool_msgs:
            tc = ToolCallRequest(
                id="call_car",
                name="inspect_creative",
                arguments_json=json.dumps({"ad_id": "ad_905"}),
            )
            return LLMResponse(
                provider=target.provider,
                model=target.model,
                content=None,
                tool_calls=[tc],
                input_tokens=360,
                output_tokens=45,
                total_tokens=405,
                finish_reason="tool_calls",
                raw_message={
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments_json}}
                    ],
                },
            )
        payload = {
            "creative_recommendations": [
                {
                    "ad_variant_id": "ad_905",
                    "element": "carousel offer framing",
                    "proposed_change": "Highlight the $5 bonus earlier on slide 1 alongside instant delivery.",
                    "source_id": "ad_905",
                }
            ],
            "comparisons": [],
            "evidence_refs": [
                {"source_id": "case_903", "detail": "$100 budget, refund_rate <= 10%"},
                {"source_id": "ad-limit_902", "detail": "ad_905 capped at $65 in scope_907"},
                {"source_id": "ad_905", "detail": "Carousel creative inspected"},
            ],
            "rationale": (
                "Allocate $65 to ad_905 in scope_907 (East, delivery_911, 15 confirmed orders on $60 spend, exact 10.0% boundary refund_rate <= 10%), capped by ad-limit_902, "
                "leaving $35 unallocated because no additional eligible placements exist."
            ),
            "unresolved_ambiguities": [],
        }
        return _ok_json(target, payload)


def _ok_json(target: ModelTarget, payload: dict[str, Any]) -> LLMResponse:
    txt = json.dumps(payload, separators=(",", ":"))
    return LLMResponse(
        provider=target.provider,
        model=target.model,
        content=txt,
        input_tokens=380,
        output_tokens=160,
        total_tokens=540,
        finish_reason="stop",
        raw_message={"role": "assistant", "content": txt},
    )


class DemoPortfolioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = DataEngine(DEMO_DIR)

    def test_temporal_cutoff_and_snapshot_revision_on_demo(self) -> None:
        lims = self.engine.get_ad_limits("case_901", as_of="2026-06-05")
        self.assertEqual({l.limit_id for l in lims.limits}, {"ad-limit_901"})
        self.assertEqual(lims.filtered_future_count, 1)

        perf = self.engine.query_performance("case_902", as_of="2026-07-05")
        d906 = next(d for d in perf.client_deliveries if d.delivery_id == "delivery_906")
        self.assertEqual(d906.outcome_count, 6)
        self.assertEqual(d906.outcome_report_id, "outcome-report_916")

    def test_objectives_pooling_boundary_and_ab_comparison(self) -> None:
        opt1 = optimize_budget(self.engine, "case_901")
        alloc1 = {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in opt1.allocations}
        self.assertEqual(alloc1, {("ad_902", "scope_902"): 110, ("ad_901", "scope_901"): 55})
        self.assertEqual(opt1.unallocated_budget_usd, 15)

        ab = analyze_completed_comparison(
            self.engine, "ab-test_901", as_of="2026-06-05",
            success_event="confirmed_order", secondary_metric="uninstall_rate",
            secondary_operator="<=", secondary_limit_pct=10.0, objective="cost_per_outcome",
        )
        # Video vs static image differs in media_asset, flagging multimodal inspection needed (None)
        self.assertIsNone(ab.supports_isolated_attribution)
        self.assertEqual([a.arm_id for a in ab.arms], ["arm_01", "arm_02"])

        feas = calculate_test_feasibility(
            available_for_test_usd=15.0,
            as_of="2026-06-05",
            spec=TestSpecRule(
                arms=2, media_per_arm_usd=30.0, one_time_fee_usd=10.0,
                start_date="2026-06-08", target_per_arm=20, daily_capacity_per_arm=10,
                review_delay_days=2, result_deadline="2026-06-20",
            ),
        )
        self.assertEqual(feas.estimated_cost_usd, 70.0)
        self.assertFalse(feas.fits_budget)
        self.assertTrue(feas.fits_deadline)

        m2 = calculate_case_metrics(self.engine, "case_902")
        west = next(d for d in m2.pair_details if d["scope_id"] == "scope_904" and d["ad_variant_id"] == "ad_903")
        self.assertEqual(west["qualifying_outcomes"], 12)
        self.assertAlmostEqual(west["net_value_per_dollar_raw"], 4.0)
        opt2 = optimize_budget(self.engine, "case_902")
        alloc2 = {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in opt2.allocations}
        self.assertEqual(alloc2, {("ad_903", "scope_904"): 90, ("ad_903", "scope_905"): 60})
        self.assertEqual(opt2.unallocated_budget_usd, 0)

        opt3 = optimize_budget(self.engine, "case_903")
        self.assertEqual([(a.ad_variant_id, a.allocation_usd) for a in opt3.allocations], [("ad_905", 65)])
        self.assertEqual(opt3.unallocated_budget_usd, 35)

    def test_video_frame_extraction_and_paid_guardrails(self) -> None:
        frames, dur = extract_video_frames(DEMO_DIR / "media" / "apex_video.mp4", start_ms=0, end_ms=3000, max_frames=4)
        self.assertGreaterEqual(dur, 3500)
        self.assertEqual(len(frames), 4)
        self.assertTrue(all(0 <= ts <= 3000 for ts, _ in frames))

        paid_cli = LLMClient(config=LLMConfig(provider="openai", model="gpt-4.1-mini", allow_paid_calls=False))
        with self.assertRaises(PaidProviderBlockedError):
            paid_cli.chat([{"role": "user", "content": "hi"}])

        class FakeFailoverBackend:
            def invoke(self, target: ModelTarget, *args: Any, **kwargs: Any) -> LLMResponse:
                if target.provider == "groq":
                    raise BillingQuotaExhaustedError("TPD exhausted", provider="groq", model=target.model, status_code=429)
                return LLMResponse(provider=target.provider, model=target.model, content="OK", input_tokens=5, output_tokens=2, total_tokens=7)

        failover_cli = LLMClient(
            config=LLMConfig(
                provider="groq",
                model="openai/gpt-oss-120b",
                fallback_targets=[ModelTarget("gemini", "gemini-3.5-flash-lite")],
            ),
            backend=FakeFailoverBackend(),
        )
        res = failover_cli.chat([{"role": "user", "content": "hello"}])
        self.assertEqual(res.provider, "gemini")

    def test_end_to_end_demo_batch_and_independent_evaluator(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            backend = MockDemoBackend()
            cli = LLMClient(config=LLMConfig(provider="gemini", model="gemini-3.5-flash-lite"), backend=backend)
            ce = CreativeEngine(self.engine, llm_client=cli, cache=CreativeCache(tmp / "creative_cache.json"))
            agent = CampaignAgent(self.engine, ce, cli)
            runner = BatchRunner(agent=agent, checkpoint_dir=tmp / "cp", trace_dir=tmp / "traces", workers=1)

            out_csv = tmp / "demo_output.csv"
            summary = runner.run(
                case_ids=["case_901", "case_902", "case_903"],
                output_csv=out_csv,
                resume=False,
                usage_report_path=tmp / "usage_report.md",
                run_id="demo_test",
            )
            self.assertEqual(summary["completed"], 3)
            self.assertEqual(summary["failed"], 0)
            self.assertTrue((tmp / "usage_report.md").exists())

            with out_csv.open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                self.assertEqual(list(reader.fieldnames or []), OUTPUT_COLUMNS)
                rows = {r["case_id"]: r for r in reader}
            self.assertEqual(len(rows), 3)

            ev = evaluate_csv(
                csv_path=out_csv,
                dataset_dir=DEMO_DIR,
                mode="scored",
                trace_dir=tmp / "traces",
                report_out=tmp / "evaluation.md",
            )
            self.assertEqual(ev["schema_errors"], [])
            self.assertEqual(ev["counts"].get("PASS", 0), 3)
            self.assertEqual(ev["counts"].get("FAIL", 0), 0)

            bad_row = dict(rows["case_902"])
            bad_row["rationale"] = (
                "Net contribution per dollar is $5.00/dollar without deducting spend, delivered via delivery_906 in scope_905."
            )
            bad_v = evaluate_case_row(self.engine, bad_row)
            self.assertEqual(bad_v["verdict"], "FAIL")
            self.assertFalse(bad_v["dimensions"]["evidence_grounding"])
            self.assertFalse(bad_v["dimensions"]["numerical_correctness"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
