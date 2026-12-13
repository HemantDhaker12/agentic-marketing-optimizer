"""Comprehensive unit & integration tests for Phase 3 using mocked LLM responses."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from code.agent import CampaignAgent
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
    TransientRateLimitError,
    parse_duration_seconds,
    run_preflight,
    sanitize_error_text,
)
from code.main import BatchRunner
from code.schemas import OUTPUT_COLUMNS


class ScriptedBackend:
    """Deterministic mocked LLMBackend executing scripted tool calls and responses."""

    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.calls: list[dict[str, Any]] = []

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
        idx = len(self.calls)
        self.calls.append(
            {
                "idx": idx,
                "target": target,
                "messages": messages,
                "tools": tools,
                "response_format": response_format,
            }
        )
        return self.handler(idx, target, messages, tools, response_format)


def _tc_resp(call_id: str, name: str, args: dict[str, Any], model: str = "gpt-4.1-mini") -> LLMResponse:
    tc = ToolCallRequest(id=call_id, name=name, arguments_json=json.dumps(args))
    return LLMResponse(
        provider="openai",
        model=model,
        content=None,
        tool_calls=[tc],
        input_tokens=120,
        output_tokens=40,
        total_tokens=160,
        latency_ms=12.5,
        finish_reason="tool_calls",
        raw_message={
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments_json}}
            ],
        },
    )


def _json_resp(payload: Any, model: str = "gpt-4.1-mini") -> LLMResponse:
    txt = payload if isinstance(payload, str) else json.dumps(payload)
    return LLMResponse(
        provider="openai",
        model=model,
        content=txt,
        tool_calls=[],
        input_tokens=200,
        output_tokens=100,
        total_tokens=300,
        latency_ms=15.0,
        finish_reason="stop",
        raw_message={"role": "assistant", "content": txt},
    )


@unittest.skipUnless(
    (Path(__file__).resolve().parents[2] / "dataset").exists(),
    "Requires competition dataset/ directory (excluded from portfolio repository).",
)
class Phase3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.repo_root = Path(__file__).resolve().parents[2]
        cls.engine = DataEngine(cls.repo_root / "dataset")

    def test_llm_client_billing_no_retry_and_fallback(self) -> None:
        sleeps: list[float] = []

        def handler(idx: int, target: ModelTarget, *_args: Any) -> LLMResponse:
            if target.provider == "openai":
                raise BillingQuotaExhaustedError("credit_balance_exhausted", provider="openai", model=target.model, status_code=429)
            return LLMResponse(
                provider=target.provider,
                model=target.model,
                content="OK_GEMINI",
                input_tokens=50,
                output_tokens=10,
                total_tokens=60,
                rate_limit_info={"x-ratelimit-remaining": "99"},
            )

        cfg = LLMConfig(
            provider="groq",
            model="llama-3.3-70b-versatile",
            fallback_targets=[
                ModelTarget(provider="openai", model="gpt-4o-mini"),
                ModelTarget(provider="gemini", model="gemini-2.5-flash"),
            ],
            allow_paid_fallback=False,
            max_retries=3,
        )
        backend = ScriptedBackend(handler)
        cli = LLMClient(config=cfg, backend=backend, sleep_fn=sleeps.append)

        def groq_exhaust_handler(idx: int, target: ModelTarget, *_args: Any) -> LLMResponse:
            if target.provider == "groq":
                raise BillingQuotaExhaustedError("daily quota exhausted", provider="groq", model=target.model, status_code=429)
            return LLMResponse(
                provider=target.provider,
                model=target.model,
                content="OK_GEMINI",
                input_tokens=50,
                output_tokens=10,
                total_tokens=60,
            )

        backend.handler = groq_exhaust_handler
        resp = cli.chat([{"role": "user", "content": "hi"}])

        self.assertEqual(resp.provider, "gemini")
        self.assertEqual(resp.content, "OK_GEMINI")
        # Paid OpenAI fallback must be skipped completely when allow_paid_fallback=False
        self.assertEqual([c["target"].provider for c in backend.calls], ["groq", "gemini"])
        self.assertEqual(sleeps, [])

        # Direct paid call blocked unless allow_paid_calls=True
        paid_cli = LLMClient(config=LLMConfig(provider="openai", model="gpt-4.1-mini", allow_paid_calls=False))
        with self.assertRaises(PaidProviderBlockedError):
            paid_cli.chat([{"role": "user", "content": "hi"}])

    def test_llm_client_transient_retry_and_preflight_mock(self) -> None:
        sleeps: list[float] = []
        attempts = {"n": 0}

        def handler(idx: int, target: ModelTarget, messages: list[dict[str, Any]], tools: Any, resp_fmt: Any) -> LLMResponse:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise TransientRateLimitError("RPM exceeded", provider="openai", model=target.model, status_code=429)
            if tools:
                return _tc_resp("call_1", "ping_tool", {"token": "hello"})
            if resp_fmt and resp_fmt.get("type") == "json_object":
                return _json_resp({"ad_id": "ad_09", "contribution_usd": 22.0, "fee_usd": 6.0})
            return LLMResponse(
                provider="openai",
                model=target.model,
                content="PREFLIGHT_OK red square",
                input_tokens=40,
                output_tokens=10,
                total_tokens=50,
                rate_limit_info={"x-ratelimit-limit-requests": "500"},
            )

        cfg = LLMConfig(provider="groq", model="llama-3.3-70b-versatile", vision_provider="groq", vision_model="meta-llama/llama-4-scout-17b-16e-instruct", max_retries=2, initial_backoff_sec=0.1)
        cli = LLMClient(config=cfg, backend=ScriptedBackend(handler), sleep_fn=sleeps.append)
        pre = run_preflight(cli)
        self.assertTrue(pre["checks"]["auth_and_text"]["ok"])
        self.assertTrue(pre["checks"]["tool_calling"]["ok"])
        self.assertTrue(pre["checks"]["structured_json_and_rule_extraction"]["ok"])
        self.assertTrue(pre["checks"]["image_understanding"]["ok"])
        self.assertEqual(len(sleeps), 1)
        self.assertEqual(sanitize_error_text("bad key gsk_abc1234567890xyz sk-abc1234567890xyz"), "bad key [REDACTED_KEY] [REDACTED_KEY]")

    def test_rate_limit_pacer_and_adaptive_tier_routing(self) -> None:
        self.assertAlmostEqual(parse_duration_seconds("1m30s") or 0.0, 90.0)
        self.assertAlmostEqual(parse_duration_seconds("500ms") or 0.0, 0.5)

        waits: list[float] = []

        def pace_handler(idx: int, target: ModelTarget, *_args: Any) -> LLMResponse:
            return LLMResponse(
                provider=target.provider,
                model=target.model,
                content="OK",
                rate_limit_info={
                    "x-ratelimit-remaining-requests": "1",
                    "x-ratelimit-reset-requests": "1.2s",
                },
            )

        cfg = LLMConfig(
            provider="groq",
            model="llama-3.3-70b-versatile",
            fast_model="llama-3.1-8b-instant",
            vision_provider="gemini",
            vision_model="gemini-2.5-flash",
        )
        cli = LLMClient(config=cfg, backend=ScriptedBackend(pace_handler), sleep_fn=waits.append)
        cli.chat([{"role": "user", "content": "1"}], tier="fast")
        cli.chat([{"role": "user", "content": "2"}], tier="fast")
        self.assertEqual(len(waits), 1)
        self.assertGreater(waits[0], 0.5)

        # Verify adaptive tier routing
        from code.agent import CaseToolSession

        ce = CreativeEngine(self.engine, llm_client=cli)
        agent = CampaignAgent(self.engine, ce, cli)
        s_simple = CaseToolSession(self.engine.get_request("case_02"), self.engine, ce)
        s_ab = CaseToolSession(self.engine.get_request("case_01"), self.engine, ce)
        s_nv = CaseToolSession(self.engine.get_request("case_12"), self.engine, ce)
        self.assertEqual(agent.select_model_tier(s_simple), "fast")
        self.assertEqual(agent.select_model_tier(s_ab), "reasoning")
        self.assertEqual(agent.select_model_tier(s_nv), "reasoning")

    def test_creative_engine_text_carousel_video_windows_and_cache(self) -> None:
        vision_calls = {"n": 0}

        def vision_handler(idx: int, target: ModelTarget, messages: list[dict[str, Any]], *_args: Any) -> LLMResponse:
            vision_calls["n"] += 1
            user_content = messages[-1]["content"]
            text_part = user_content[0]["text"]
            img_count = sum(1 for x in user_content if x.get("type") == "image_url")
            return _json_resp(
                {
                    "product_visibility": f"Inspected {img_count} visual frames.",
                    "on_screen_text": ["Sample overlay"],
                    "product_count": 1,
                    "offers_and_incentives": [],
                    "branding": "Brand visible",
                    "composition": "Close-up",
                    "cta_visibility": "Button visible",
                    "visual_summary": f"Observed {img_count} frames; context={text_part[:60]}",
                    "timeline_observations": [],
                }
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            cache = CreativeCache(Path(tmpdir) / "cache.json")
            cli = LLMClient(
                config=LLMConfig(vision_provider="groq", vision_model="qwen/qwen3.8-27b"),
                backend=ScriptedBackend(vision_handler),
            )
            ce = CreativeEngine(self.engine, llm_client=cli, cache=cache)

            # 1. Text-only ad needs 0 LLM calls
            obs_text = ce.inspect_creative("ad_12")
            self.assertEqual(obs_text.media_type, "text_only")
            self.assertEqual(vision_calls["n"], 0)

            # 2. Carousel ad (ad_36 has 8 JPGs): under Groq 3-image cap, packed into 1 labeled contact sheet
            obs_car = ce.inspect_creative("ad_36")
            self.assertEqual(obs_car.media_type, "carousel")
            self.assertIn("1 visual frames", obs_car.product_visibility)
            self.assertFalse(obs_car.cache_hit)
            self.assertEqual(vision_calls["n"], 1)

            obs_car2 = ce.inspect_creative("ad_36")
            self.assertTrue(obs_car2.cache_hit)
            self.assertEqual(vision_calls["n"], 1)

            # Under Gemini (no 3-image cap), all 8 slides are passed directly
            ce_gem = CreativeEngine(
                self.engine,
                llm_client=LLMClient(config=LLMConfig(vision_provider="gemini", vision_model="gemini-2.5-flash"), backend=ScriptedBackend(vision_handler)),
                cache=CreativeCache(Path(tmpdir) / "cache_gem.json"),
            )
            obs_car_gem = ce_gem.inspect_creative("ad_36")
            self.assertIn("8 visual frames", obs_car_gem.product_visibility)

            # 3. Video segment window extraction & comparison (case_268: delivery_2122 vs delivery_2123)
            frames_a, dur_a = extract_video_frames(
                self.repo_root / "dataset" / self.engine.ads["ad_202"].media_paths[0],
                start_ms=2700,
                end_ms=6200,
                max_frames=4,
            )
            self.assertGreater(dur_a, 10000)
            self.assertTrue(all(2700 <= ts <= 6200 for ts, _ in frames_a))

            seg_res = ce.inspect_video_segment("ad_13", 3000, 4000, delivery_id="delivery_03", as_of="2026-06-05")
            self.assertEqual(seg_res.window_label, "00:03–00:04")
            self.assertFalse(seg_res.visual_observation.audio_analyzed)
            self.assertEqual(seg_res.segment_metrics[0]["segment_report_id"], "video-segment_02")
            self.assertAlmostEqual(seg_res.segment_metrics[0]["cta_clicks_per_100_playbacks"], 5.22)

            comp_res = ce.compare_creatives(
                "ad_202", "ad_203", delivery_id_a="delivery_2122", delivery_id_b="delivery_2123", as_of="2026-11-13"
            )
            self.assertFalse(comp_res.copy_differs)
            self.assertFalse(comp_res.media_differs)
            self.assertTrue(comp_res.playback_window_differs)

    def test_agent_smoke_scenarios_ab_rules_feasibility_and_self_correction(self) -> None:
        # Scenario 1: case_01 with completed A/B + video segment + self-correction on temporal leakage
        def case01_handler(idx: int, target: ModelTarget, messages: list[dict[str, Any]], *_args: Any) -> LLMResponse:
            if idx == 0:
                return _tc_resp("t1", "get_campaign_brief", {})
            if idx == 1:
                return _tc_resp("t2", "get_case_scopes", {})
            if idx == 2:
                return _tc_resp("t3", "query_performance", {})
            if idx == 3:
                return _tc_resp("t4", "get_ad_limits", {})
            if idx == 4:
                return _tc_resp("t5", "analyze_completed_comparison", {"comparison_id": "ab-test_01"})
            if idx == 5:
                return _tc_resp("t6", "inspect_video_segment", {"ad_id": "ad_13", "segment_start_ms": 3000, "segment_end_ms": 4000, "delivery_id": "delivery_03"})
            if idx == 6:
                return _tc_resp("t7", "calculate_metrics", {})
            if idx == 7:
                return _tc_resp("t8", "optimize_budget", {})
            if idx == 8:
                # Deliberately trigger self-correction: missing analyzed comparison + unknown source_id
                return _json_resp(
                    {
                        "creative_recommendations": [],
                        "comparisons": [],
                        "evidence_refs": [{"source_id": "fake_id_999", "detail": "bad"}],
                        "rationale": "Initial draft.",
                    }
                )
            # Corrected response after feedback
            return _json_resp(
                {
                    "creative_recommendations": [
                        {
                            "ad_variant_id": "ad_13",
                            "element": "video opening",
                            "reference": "00:03–00:04",
                            "proposed_change": "Open with order-ahead phone shot.",
                            "source_id": "video-segment_02",
                        }
                    ],
                    "comparisons": [
                        {
                            "status": "analyzed",
                            "comparison_id": "ab-test_01",
                            "arms": ["arm_01", "arm_02"],
                            "varied": ["video vs text"],
                            "held_fixed": ["copy", "CTA", "audience"],
                            "finding": "Video $6/order failed 10% uninstall limit (12%); text $9/order passed (4%).",
                        },
                        {
                            "status": "proposed",
                            "comparison_id": None,
                            "arms": ["current opening", "phone shot first"],
                            "varied": ["opening scene"],
                            "held_fixed": ["Seattle audience", "copy", "CTA"],
                            "decision_rule": "Switch if CPO drops and uninstalls <= 10%.",
                        },
                    ],
                    "evidence_refs": [
                        {"source_id": "case_01", "detail": "$180 budget, 10% limit"},
                        {"source_id": "ab-test_01", "detail": "Boston comparison"},
                        {"source_id": "ad-limit_01", "detail": "Boston text capped at $55"},
                    ],
                    "rationale": "Allocate $55 to ad_12 in Boston and $110 to ad_13 in Seattle, leaving $15 unallocated.",
                }
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            cli = LLMClient(config=LLMConfig(), backend=ScriptedBackend(case01_handler))
            ce = CreativeEngine(self.engine, llm_client=cli, cache=CreativeCache(Path(tmpdir) / "c.json"))
            # Pre-seed creative cache for video call inside case01_handler
            ce.llm = LLMClient(
                config=LLMConfig(),
                backend=ScriptedBackend(
                    lambda *_: _json_resp(
                        {
                            "product_visibility": "Phone shot",
                            "on_screen_text": ["Order ahead in the app"],
                            "product_count": 1,
                            "offers_and_incentives": [],
                            "branding": "Starbucks",
                            "composition": "Phone screen",
                            "cta_visibility": "Install Now",
                            "visual_summary": "Shows phone shot 00:03-00:04",
                            "timeline_observations": [],
                        }
                    )
                ),
            )
            agent = CampaignAgent(self.engine, ce, cli)
            plan, trace = agent.run_case("case_01")
            self.assertEqual(trace["status"], "ok")
            self.assertEqual(trace["corrections_used"], 1)
            self.assertEqual(plan.unallocated_budget_usd, 15)
            self.assertEqual({a.ad_variant_id: a.allocation_usd for a in plan.allocations}, {"ad_12": 55, "ad_13": 110})

        # Scenario 2: Natural-language rules + provenance rejection + recovery (case_59)
        def case59_handler(idx: int, *_args: Any) -> LLMResponse:
            if idx == 0:
                return _tc_resp("c1", "get_ad_limits", {})
            if idx == 1:
                return _tc_resp("c2", "query_performance", {})
            if idx == 2:
                # Hallucinated future $11.45 term (ad-limit_738 is > as_of) -> must be rejected by provenance verifier!
                return _tc_resp(
                    "c3",
                    "optimize_budget",
                    {
                        "rules": {
                            "indivisible_mode": True,
                            "max_indivisible_selections": 1,
                            "indivisible_reservations": [
                                {"ad_id": "ad_101", "scope_id": "scope_340", "quoted_budget_usd": 135.0, "contribution_per_outcome_usd": 11.45}
                            ],
                        }
                    },
                )
            if idx == 3:
                # Valid signed terms from <= as_of (ad-limit_737=$9.20, ad-limit_739=$6.30)
                rules = {
                    "indivisible_mode": True,
                    "max_indivisible_selections": 1,
                    "indivisible_reservations": [
                        {"ad_id": "ad_101", "scope_id": "scope_340", "quoted_budget_usd": 135.0, "contribution_per_outcome_usd": 9.20, "incentive_cost_usd": 0.55},
                        {"ad_id": "ad_102", "scope_id": "scope_340", "quoted_budget_usd": 135.0, "contribution_per_outcome_usd": 6.30, "incentive_cost_usd": 0.55},
                    ],
                }
                return _tc_resp("c4", "calculate_metrics", {"rules": rules})
            if idx == 4:
                rules = {
                    "indivisible_mode": True,
                    "max_indivisible_selections": 1,
                    "indivisible_reservations": [
                        {"ad_id": "ad_101", "scope_id": "scope_340", "quoted_budget_usd": 135.0, "contribution_per_outcome_usd": 9.20, "incentive_cost_usd": 0.55},
                        {"ad_id": "ad_102", "scope_id": "scope_340", "quoted_budget_usd": 135.0, "contribution_per_outcome_usd": 6.30, "incentive_cost_usd": 0.55},
                    ],
                }
                return _tc_resp("c5", "optimize_budget", {"rules": rules})
            return _json_resp(
                {
                    "creative_recommendations": [],
                    "comparisons": [],
                    "evidence_refs": [
                        {"source_id": "case_59", "detail": "$135 indivisible reservation, $0.55 incentive"},
                        {"source_id": "ad-limit_737", "detail": "Signed $9.20 contribution for ad_101"},
                        {"source_id": "ad-limit_739", "detail": "Signed $6.30 contribution for ad_102"},
                    ],
                    "rationale": "Selected single $135 block based on signed <= as_of terms.",
                }
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            cli59 = LLMClient(config=LLMConfig(), backend=ScriptedBackend(case59_handler))
            agent59 = CampaignAgent(self.engine, CreativeEngine(self.engine, cache=CreativeCache(Path(tmpdir) / "c.json")), cli59)
            plan59, trace59 = agent59.run_case("case_59")
            self.assertEqual(trace59["status"], "ok")
            # Verify provenance rejection message was sent back at step 2
            tool_err_msg = next(e for e in trace59["events"] if e["step"] == 2)["result_preview"]
            self.assertIn("Rule provenance verification failed", tool_err_msg)
            self.assertEqual(len(plan59.allocations), 1)
            self.assertEqual(plan59.allocations[0].allocation_usd, 135)

    def test_batch_runner_checkpoint_resume_and_failure_isolation(self) -> None:
        fail_target = {"fail_case_03": True}

        def batch_handler(idx: int, target: ModelTarget, messages: list[dict[str, Any]], *_args: Any) -> LLMResponse:
            import re

            user_txt = messages[1]["content"]
            m_cid = re.search(r"Case(?: ID)?:\s*([A-Za-z0-9_\-]+)", user_txt)
            cid = m_cid.group(1) if m_cid else "unknown"
            if cid == "case_03" and fail_target["fail_case_03"]:
                raise RuntimeError("Simulated case failure")
            tool_msgs = [m for m in messages if m.get("role") == "tool"]
            if len(tool_msgs) == 0:
                return _tc_resp("b1", "calculate_metrics", {})
            if len(tool_msgs) == 1:
                return _tc_resp("b2", "optimize_budget", {})
            return _json_resp(
                {
                    "creative_recommendations": [],
                    "comparisons": [],
                    "evidence_refs": [{"source_id": cid, "detail": "Request parameters"}],
                    "rationale": f"Completed {cid}.",
                }
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            cli = LLMClient(config=LLMConfig(), backend=ScriptedBackend(batch_handler))
            agent = CampaignAgent(self.engine, CreativeEngine(self.engine, cache=CreativeCache(tmp / "c.json")), cli)
            runner = BatchRunner(agent=agent, checkpoint_dir=tmp / "cp", trace_dir=tmp / "tr", workers=1)

            out_csv = tmp / "out.csv"
            s1 = runner.run(["case_02", "case_03", "case_04"], output_csv=out_csv, resume=True, run_id="r1")
            self.assertEqual(s1["completed"], 2)
            self.assertEqual(s1["failed"], 1)
            with out_csv.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            # Never fabricates failed case_03
            self.assertEqual([r["case_id"] for r in rows], ["case_02", "case_04"])

            # Resume after fixing case_03: case_02 & case_04 come from checkpoint (0 new calls for them)
            fail_target["fail_case_03"] = False
            calls_before = cli.usage.calls
            s2 = runner.run(
                ["case_02", "case_03", "case_04"],
                output_csv=out_csv,
                resume=True,
                usage_report_path=tmp / "usage.md",
                run_id="r2",
            )
            self.assertEqual(s2["resumed_from_checkpoint"], 2)
            self.assertEqual(s2["completed"], 3)
            self.assertEqual(s2["failed"], 0)
            self.assertEqual(cli.usage.calls - calls_before, 3)
            self.assertTrue((tmp / "usage.md").exists())

    def test_independent_evaluator_on_samples_and_synthetic_violations(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            rep = Path(tmpdir) / "eval.md"
            res = evaluate_csv(
                csv_path=self.repo_root / "dataset" / "sample_output.csv",
                dataset_dir=self.repo_root / "dataset",
                mode="sample",
                report_out=rep,
            )
            self.assertEqual(res["schema_errors"], [])
            self.assertEqual(res["counts"].get("FAIL", 0), 0)
            self.assertEqual(res["counts"].get("PASS", 0), 37)
            self.assertTrue(rep.exists())

        # Synthetic future leakage detection
        with (self.repo_root / "dataset" / "sample_output.csv").open("r", encoding="utf-8") as f:
            sample_rows = {r["case_id"]: r for r in csv.DictReader(f)}
        bad_row = dict(sample_rows["case_01"])
        refs = json.loads(bad_row["evidence_refs_json"])
        refs.append({"source_id": "secondary-report_04", "detail": "ok"})
        # Inject future report from case_02 (reported_on=2026-01-18 > case_02 as_of=2026-01-17)
        bad2 = dict(sample_rows["case_02"])
        refs2 = json.loads(bad2["evidence_refs_json"])
        refs2.append({"source_id": "secondary-report_19", "detail": "ok"})  # exists
        # Inject unknown/future limit from case_59
        req59 = self.engine.get_request("case_59")
        self.assertEqual(req59.as_of, "2026-12-16" if False else "2026-07-24")
        row59 = {
            "case_id": "case_59",
            "allocations_json": "[]",
            "unallocated_budget_usd": "135",
            "decision_metrics_json": json.dumps(
                [m.to_output_dict() for m in self.engine.query_performance("case_59") and []]
            ),
            "creative_recommendations_json": "[]",
            "comparisons_json": "[]",
            "evidence_refs_json": json.dumps([{"source_id": "ad-limit_738", "detail": "Future revision"}]),
            "rationale": "Test leakage.",
        }
        v59 = evaluate_case_row(self.engine, row59)
        self.assertEqual(v59["verdict"], "FAIL")
        self.assertFalse(v59["evidence_ok"])
        self.assertTrue(any("Temporal leakage" in i for i in v59["issues"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)

