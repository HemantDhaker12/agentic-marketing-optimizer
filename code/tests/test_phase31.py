"""Phase 3.1 regression tests: compact packets, deterministic repairs, routing, quotas, evaluator facts, resume."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from code.agent import CampaignAgent, CaseToolSession
from code.creative_engine import CreativeCache, CreativeEngine
from code.data_engine import DataEngine
from code.evaluation.main import evaluate_case_row, expected_test_cost_from_question
from code.llm_client import (
    BillingQuotaExhaustedError,
    LLMClient,
    LLMConfig,
    LLMResponse,
    ModelTarget,
    OpenAICompatBackend,
    QuotaTracker,
    TransientRateLimitError,
    _classify_http_or_sdk_error,
)
from code.main import BatchRunner
from code.schemas import CampaignPlanRecord

REPO_ROOT = Path(__file__).resolve().parents[2]


class _FakeHttpResponse:
    def __init__(self, status_code: int, body: dict[str, Any]) -> None:
        self.status_code = status_code
        self._body = body
        self.text = json.dumps(body)
        self.headers: dict[str, str] = {}

    def json(self) -> dict[str, Any]:
        return self._body


class _FakeHttpClient:
    def __init__(self, responses: list[_FakeHttpResponse]) -> None:
        self.responses = responses
        self.payloads: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []
        self.params: list[Any] = []

    def post(self, url: str, headers: dict[str, str] | None = None, json: dict[str, Any] | None = None, params: Any = None) -> _FakeHttpResponse:
        self.payloads.append(json or {})
        self.headers.append(headers or {})
        self.params.append(params)
        return self.responses.pop(0)


def _quota_429(quota_id: str, retry: str) -> _FakeHttpResponse:
    return _FakeHttpResponse(
        429,
        {
            "error": {
                "code": 429,
                "message": "You exceeded your current quota, please check your plan and billing details.",
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaId": quota_id, "quotaValue": "15"}]},
                    {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry},
                ],
            }
        },
    )


class _StatusExc(Exception):
    def __init__(self, resp: _FakeHttpResponse) -> None:
        super().__init__(resp.text)
        self.status_code = resp.status_code
        self.response = resp


def _resp(provider: str, model: str, content: str = "ok") -> LLMResponse:
    return LLMResponse(provider=provider, model=model, content=content, input_tokens=10, output_tokens=2, total_tokens=12)


@unittest.skipUnless(
    (REPO_ROOT / "dataset").exists(),
    "Requires competition dataset/ directory (excluded from portfolio repository).",
)
class Phase31Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = DataEngine(REPO_ROOT / "dataset")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.ce = CreativeEngine(cls.engine, llm_client=None, cache=CreativeCache(Path(cls.tmp.name) / "c.json"))
        cls.agent = CampaignAgent(cls.engine, cls.ce, llm_client=None)  # type: ignore[arg-type]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def _packet(self, case_id: str) -> tuple[str, CaseToolSession, list[dict[str, Any]]]:
        req = self.engine.get_request(case_id)
        s = CaseToolSession(req, self.engine, self.ce)
        b, sc, pf, lm = s.get_campaign_brief(), s.get_case_scopes(), s.query_performance(), s.get_ad_limits()
        m, o = s.calculate_metrics(), s.optimize_budget()
        abs_ = [s.analyze_completed_comparison(c) for c in s.ab_comparisons_available]
        return self.agent._build_compact_evidence_packet(req, b, sc, pf, lm, m, o, ab_pkts=abs_), s, abs_

    # --- Compact evidence packets -------------------------------------------------------------
    def test_packet_preloads_completed_ab_test_and_prunes_tool(self) -> None:
        pkt, session, abs_ = self._packet("case_01")
        self.assertTrue(abs_ and "error" not in abs_[0], abs_)
        self.assertIn("ABTest ab-test_01", pkt)
        self.assertIn("arm_01(", pkt)
        self.assertIn("arm_02(", pkt)
        names = {t["function"]["name"] for t in self.agent._select_active_tools(session, session.get_ad_limits())}
        self.assertNotIn("analyze_completed_comparison", names)
        self.assertIn("analyze_completed_comparison", session.called_tools)

    def test_packet_spells_out_gross_vs_net_and_booking_order(self) -> None:
        pkt, _, _ = self._packet("case_12")
        # ad_53@scope_101: 15 retained orders x $26 = $390 gross, minus $61 spend = $329 net, 5.39 per dollar
        self.assertIn("ad_53@scope_101", pkt)
        self.assertIn("gross=$390 net=$329 nv/usd=5.39", pkt)
        self.assertIn("1) ad_53@scope_101:$75.0, 2) ad_53@scope_46:$50.0", pkt)

    def test_packet_stays_compact(self) -> None:
        sizes = [len(self._packet(cid)[0]) for cid in ("case_01", "case_02", "case_12", "case_26", "case_34")]
        self.assertLess(max(sizes), 9000, sizes)  # ~2.3k tokens worst case

    # --- Deterministic output assembly / repairs ----------------------------------------------
    def test_deterministic_repairs_fix_mechanical_slips_only(self) -> None:
        _, session, _ = self._packet("case_01")
        unalloc = float(session.latest_optimization.unallocated_budget_usd)  # type: ignore[union-attr]
        raw = {
            "comparisons": [
                {"status": "analyzed", "comparison_id": "ab-test_01", "arms": ["ad_12", "ad_13"], "varied": ["v"], "held_fixed": ["h"], "finding": "f"},
                {"status": "proposed", "comparison_id": "ab-test_99", "arms": ["A", "B"], "varied": ["v"], "held_fixed": ["h"],
                 "decision_rule": "r", "estimated_cost_usd": 10.0, "available_for_test_usd": 999.0, "fits_budget": "no", "fits_deadline": "yes"},
            ],
            "evidence_refs": [{"source_id": "case_01", "detail": "d"}, {"source_id": "EligPairs[0]", "detail": "x"}],
            "rationale": "keep me",
        }
        notes = self.agent._repair_raw_draft(session, raw)
        self.assertEqual(raw["comparisons"][0]["arms"], ["arm_01", "arm_02"])
        prop = raw["comparisons"][1]
        self.assertIsNone(prop["comparison_id"])
        self.assertEqual(prop["available_for_test_usd"], unalloc)
        self.assertIs(prop["fits_deadline"], True)
        self.assertIs(prop["fits_budget"], unalloc >= 10.0)
        self.assertEqual([r["source_id"] for r in raw["evidence_refs"]], ["case_01"])
        self.assertEqual(raw["rationale"], "keep me")
        self.assertTrue(notes)

    def test_repairs_normalise_optional_key_markers(self) -> None:
        # Seen live on gemini-3.5-flash-lite: schema "key?" markers copied verbatim into the answer
        _, session, _ = self._packet("case_636")
        raw = {
            "comparisons": [{"status": "proposed", "comparison_id": None, "arms": ["A", "B"], "varied": ["v"],
                             "held_fixed": ["h"], "decision_rule?": "fund B if CPA < $5", "notes": "x"}],
            "creative_recommendations": [{"ad_variant_id": None, "element": "e", "proposed_change": "p", "reference?": "line 1"}],
            "evidence_refs": [{"source_id": "case_636", "detail": "d"}],
            "rationale": "r.",
        }
        self.agent._repair_raw_draft(session, raw)
        self.assertEqual(raw["comparisons"][0]["decision_rule"], "fund B if CPA < $5")
        self.assertNotIn("notes", raw["comparisons"][0])
        self.assertEqual(raw["creative_recommendations"][0]["reference"], "line 1")

    def test_rules_sent_to_calculate_metrics_also_drive_allocation(self) -> None:
        req = self.engine.get_request("case_36")
        s = CaseToolSession(req, self.engine, self.ce)
        for f in (s.get_campaign_brief, s.get_case_scopes, s.query_performance, s.get_ad_limits):
            f()
        s.optimize_budget()
        self.assertEqual(s.latest_optimization.allocations, [])  # type: ignore[union-attr]
        rules = {"contribution_terms": [{"ad_id": "ad_09", "contribution_usd": 22}, {"ad_id": "ad_11", "contribution_usd": 25}]}
        out = s.calculate_metrics(rules=rules)
        self.assertEqual(out["allocations"], [{"ad": "ad_09", "scope": "scope_1379", "usd": 125.0}])
        self.assertEqual([a.ad_variant_id for a in s.latest_optimization.allocations], ["ad_09"])  # type: ignore[union-attr]

    def test_noop_rule_calls_are_short_circuited(self) -> None:
        _, session, _ = self._packet("case_02")
        out = json.loads(session.dispatch("optimize_budget", "{}"))
        self.assertIn("note", out)
        out2 = json.loads(session.dispatch("calculate_metrics", json.dumps({"rules": {}})))
        self.assertIn("note", out2)

    # --- Provider routing (Gemini thought signatures, Groq message hygiene) ---------------------
    def test_gemini_signature_preserved_and_replayed(self) -> None:
        be = OpenAICompatBackend(gemini_mode="native")
        fc_parts = [{"functionCall": {"name": "inspect_creative", "args": {"ad_id": "ad_13"}}, "thoughtSignature": "SIG123"}]
        fake = _FakeHttpClient(
            [
                _FakeHttpResponse(200, {"candidates": [{"content": {"parts": fc_parts}}], "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 3, "thoughtsTokenCount": 4, "totalTokenCount": 12}}),
                _FakeHttpResponse(200, {"candidates": [{"content": {"parts": [{"text": "x", "thought": True}, {"text": "{}"}]}}], "usageMetadata": {}}),
            ]
        )
        be._get_http_client = lambda _t: fake  # type: ignore[assignment]
        be._get_api_key = lambda _p: "dummy-gemini-test-key"  # type: ignore[assignment]
        tgt = ModelTarget("gemini", "gemini-3.5-flash-lite")
        msgs: list[dict[str, Any]] = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        r1 = be.invoke(tgt, msgs, tools=[{"type": "function", "function": {"name": "inspect_creative", "parameters": {"type": "object"}}}])
        self.assertEqual(r1.output_tokens, 7)  # thinking tokens count as output
        self.assertEqual(r1.raw_message["_gemini_parts"], fc_parts)
        msgs += [r1.raw_message, {"role": "tool", "tool_call_id": r1.tool_calls[0].id, "name": "inspect_creative", "content": '{"ok":true}'}]
        r2 = be.invoke(tgt, msgs)
        model_turn = fake.payloads[1]["contents"][1]
        self.assertEqual(model_turn["role"], "model")
        self.assertEqual(model_turn["parts"][0]["thoughtSignature"], "SIG123")
        self.assertEqual(fake.payloads[1]["contents"][2]["parts"][0]["functionResponse"]["response"]["result"], {"ok": True})
        self.assertEqual(r2.content, "{}")  # thought part filtered out
        self.assertEqual(fake.payloads[0]["generationConfig"]["thinkingConfig"], {"thinkingLevel": "minimal"})
        # Key travels in a header, never in the URL/query
        self.assertIn("x-goog-api-key", fake.headers[0])
        self.assertIsNone(fake.params[0])

    def test_foreign_tool_call_gets_bypass_signature_for_gemini(self) -> None:
        be = OpenAICompatBackend(gemini_mode="native")
        fake = _FakeHttpClient([_FakeHttpResponse(200, {"candidates": [{"content": {"parts": [{"text": "{}"}]}}], "usageMetadata": {}})])
        be._get_http_client = lambda _t: fake  # type: ignore[assignment]
        be._get_api_key = lambda _p: "k"  # type: ignore[assignment]
        groq_turn = {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "t", "arguments": "{}"}}]}
        be.invoke(ModelTarget("gemini", "gemini-3.1-flash-lite"), [{"role": "user", "content": "u"}, groq_turn, {"role": "tool", "name": "t", "content": "{}"}])
        self.assertEqual(fake.payloads[0]["contents"][1]["parts"][0]["thoughtSignature"], "skip_thought_signature_validator")

    def test_groq_payload_strips_private_gemini_parts(self) -> None:
        captured: dict[str, Any] = {}

        class _Raw:
            headers: dict[str, str] = {}

            def parse(self) -> Any:
                msg = type("M", (), {"content": "ok", "tool_calls": None})()
                choice = type("C", (), {"message": msg, "finish_reason": "stop"})()
                return type("P", (), {"choices": [choice], "usage": None})()

        class _Completions:
            class with_raw_response:  # noqa: N801
                @staticmethod
                def create(**kw: Any) -> _Raw:
                    captured.update(kw)
                    return _Raw()

        fake_client = type("Cl", (), {"chat": type("Ch", (), {"completions": _Completions})()})()
        be = OpenAICompatBackend()
        be._get_client = lambda _p, _t: fake_client  # type: ignore[assignment]
        msgs = [{"role": "user", "content": "u"}, {"role": "assistant", "content": None, "_gemini_parts": [{"x": 1}], "tool_calls": []}]
        be.invoke(ModelTarget("groq", "openai/gpt-oss-120b"), msgs)
        self.assertNotIn("_gemini_parts", captured["messages"][1])
        self.assertIn("_gemini_parts", msgs[1])  # caller history untouched

    # --- Quota exhaustion ------------------------------------------------------------------------
    def test_gemini_429_classified_by_quota_id(self) -> None:
        per_min = _classify_http_or_sdk_error(_StatusExc(_quota_429("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "20s")), "gemini", "m")
        self.assertIsInstance(per_min, TransientRateLimitError)
        self.assertEqual(per_min.retry_after_sec, 20.0)
        per_day = _classify_http_or_sdk_error(_StatusExc(_quota_429("GenerateRequestsPerDayPerProjectPerModel-FreeTier", "55522s")), "gemini", "m")
        self.assertIsInstance(per_day, BillingQuotaExhaustedError)
        self.assertIn("try again in 55522s", str(per_day))

    def test_daily_exhaustion_fails_over_and_is_remembered(self) -> None:
        calls: list[str] = []

        class _Backend:
            def invoke(self, target: ModelTarget, *a: Any, **k: Any) -> LLMResponse:
                calls.append(target.model)
                if target.model == "gemini-3.5-flash-lite":
                    raise BillingQuotaExhaustedError("gemini daily quota exhausted; try again in 3600s", provider="gemini", model=target.model, status_code=429)
                return _resp(target.provider, target.model)

        with tempfile.TemporaryDirectory() as td:
            qt = QuotaTracker(state_path=Path(td) / "q.json")
            cfg = LLMConfig(provider="gemini", model="gemini-3.5-flash-lite", fallback_targets=[ModelTarget("gemini", "gemini-3.1-flash-lite")])
            cli = LLMClient(config=cfg, backend=_Backend(), sleep_fn=lambda _s: None, quota_tracker=qt)
            self.assertEqual(cli.chat([{"role": "user", "content": "x"}]).model, "gemini-3.1-flash-lite")
            self.assertEqual(cli.chat([{"role": "user", "content": "x"}]).model, "gemini-3.1-flash-lite")
            self.assertEqual(calls, ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.1-flash-lite"])
            # Persisted: a new tracker on the same state file still sees the model as exhausted
            self.assertFalse(QuotaTracker(state_path=Path(td) / "q.json").is_available("gemini", "gemini-3.5-flash-lite"))

    def test_long_per_minute_wait_fails_over_instead_of_sleeping(self) -> None:
        slept: list[float] = []

        class _Backend:
            def invoke(self, target: ModelTarget, *a: Any, **k: Any) -> LLMResponse:
                if target.model == "a":
                    raise TransientRateLimitError("rpm", provider="gemini", model="a", status_code=429, retry_after_sec=50.0)
                return _resp(target.provider, target.model)

        cfg = LLMConfig(provider="gemini", model="a", fallback_targets=[ModelTarget("gemini", "b")])
        cli = LLMClient(config=cfg, backend=_Backend(), sleep_fn=slept.append, quota_tracker=QuotaTracker())
        self.assertEqual(cli.chat([{"role": "user", "content": "x"}]).model, "b")
        self.assertEqual(slept, [])

    def test_reset_survives_utc_date_roll_and_rolling_tpd_expires(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            qt = QuotaTracker(state_path=Path(td) / "q.json")
            now = 1_000_000.0
            qt.mark_exhausted("gemini", "g", reset_seconds=7200, reason="PerDay", now=now)
            qt._state["gemini:g"]["date_utc"] = "1999-01-01"  # simulate the UTC midnight roll
            self.assertFalse(qt.is_available("gemini", "g", now=now + 3600))
            self.assertTrue(qt.is_available("gemini", "g", now=now + 7300))
            # Groq rolling TPD: short hint -> 15 min back-off; stale reported remainder stops blocking
            qt.mark_exhausted("groq", "openai/gpt-oss-120b", reset_seconds=36,
                              reason="tokens per day (TPD): Limit 200000, Used 196510", now=now)
            self.assertFalse(qt.is_available("groq", "openai/gpt-oss-120b", min_tokens=4000, now=now + 600))
            self.assertFalse(qt.is_available("groq", "openai/gpt-oss-120b", min_tokens=4000, now=now + 1000))
            self.assertTrue(qt.is_available("groq", "openai/gpt-oss-120b", min_tokens=4000, now=now + 1900))

    def test_usage_ledger_sums_resumed_invocations(self) -> None:
        from code.main import aggregate_usage_ledger

        with tempfile.TemporaryDirectory() as td:
            lp = Path(td) / "usage_ledger.jsonl"
            u = {"calls": 2, "input_tokens": 10, "output_tokens": 1, "total_tokens": 11,
                 "by_model": {"gemini:m": {"provider": "gemini", "model": "m", "calls": 2, "input_tokens": 10,
                                           "output_tokens": 1, "total_tokens": 11, "estimated_cost_usd": 0.0}}}
            lp.write_text("\n".join(json.dumps({"run_id": r, "usage": u}) for r in ("a", "b")) + "\n", encoding="utf-8")
            agg = aggregate_usage_ledger(lp)
            self.assertEqual((agg["invocations"], agg["calls"], agg["by_model"]["gemini:m"]["total_tokens"]), (2, 4, 22))

    def test_client_side_rpm_window(self) -> None:
        cli = LLMClient(config=LLMConfig(), backend=None, sleep_fn=lambda _s: None, quota_tracker=QuotaTracker())  # type: ignore[arg-type]
        waits = [cli.pacer.reserve_rpm_slot("gemini:x", 3) for _ in range(4)]
        self.assertEqual(waits[:3], [0.0, 0.0, 0.0])
        self.assertGreater(waits[3], 55.0)

    # --- Factual evaluator checks ----------------------------------------------------------------
    def _gold_row(self, case_id: str) -> dict[str, str]:
        with (REPO_ROOT / "dataset" / "sample_output.csv").open(encoding="utf-8", newline="") as f:
            return next(r for r in csv.DictReader(f) if r["case_id"] == case_id)

    def test_evaluator_catches_funnel_count_misattributed_to_delivery(self) -> None:
        row = self._gold_row("case_02")
        self.assertEqual(evaluate_case_row(self.engine, row)["verdict"], "PASS")
        row["rationale"] = "The 30 Chicago kit requests came from delivery_18 in scope_40, so that audience can be booked."
        v = evaluate_case_row(self.engine, row)
        self.assertEqual(v["verdict"], "FAIL")
        self.assertFalse(v["dimensions"]["evidence_grounding"])
        self.assertTrue(any("funnel count" in i for i in v["issues"]))

    def test_count_check_accepts_request_thresholds(self) -> None:
        from code.evaluation.main import audit_delivery_counts

        rat = "delivery_861 is still pending and has not reached the required 11 confirmed outcomes."
        self.assertEqual(audit_delivery_counts(self.engine, "case_87", rat), [])
        self.assertTrue(audit_delivery_counts(self.engine, "case_87", "delivery_861 logged 57 confirmed orders."))

    def test_evaluator_catches_gross_net_and_reversed_booking_order(self) -> None:
        row = self._gold_row("case_12")
        self.assertEqual(evaluate_case_row(self.engine, row)["verdict"], "PASS")
        row["rationale"] = "Book scope_46 first, then scope_101. ad_53 in scope_101 earns 6.39 net contribution per dollar."
        v = evaluate_case_row(self.engine, row)
        self.assertEqual(v["verdict"], "FAIL")
        self.assertFalse(v["dimensions"]["numerical_correctness"])
        self.assertTrue(any("reverses ranked allocation order" in i for i in v["issues"]))

    def test_evaluator_catches_wrong_cpa_and_test_cost(self) -> None:
        row = self._gold_row("case_02")
        row["rationale"] = "Fund ad_04 in scope_40 at a cost per request of $1.00."
        self.assertTrue(any("Incorrect cost-per-outcome" in i for i in evaluate_case_row(self.engine, row)["issues"]))
        self.assertEqual(expected_test_cost_from_question("reserve an experiment at $25 of media for each arm"), 50.0)
        row = self._gold_row("case_636")
        comps = json.loads(row["comparisons_json"])
        for c in comps:
            if c["status"] == "proposed":
                c["estimated_cost_usd"] = 25
        row["comparisons_json"] = json.dumps(comps)
        self.assertTrue(any("estimated_cost_usd" in i for i in evaluate_case_row(self.engine, row)["issues"]))

    def test_evaluator_requires_complete_decision_rule(self) -> None:
        row = self._gold_row("case_636")
        self.assertEqual(evaluate_case_row(self.engine, row)["verdict"], "PASS")
        comps = json.loads(row["comparisons_json"])
        for c in comps:
            if c["status"] == "proposed":
                c["decision_rule"] = "Compare performance of the verification sentence variant against baseline."
        row["comparisons_json"] = json.dumps(comps)
        v = evaluate_case_row(self.engine, row)
        self.assertFalse(v["dimensions"]["comparison_correctness"])
        self.assertEqual(sum("decision_rule" in i for i in v["issues"]), 2)

    def test_evaluator_flags_visual_claim_without_inspection_and_reallocation(self) -> None:
        row = self._gold_row("case_01")
        crecs = json.loads(row["creative_recommendations_json"])
        media_ad = next(a.ad_id for a in self.engine.ads_by_campaign["campaign_01"] if a.media_paths and a.ad_source == "campaign")
        crecs.append({"ad_variant_id": media_ad, "element": "opening", "proposed_change": "x", "reference": "0:02 frame shows a cup"})
        row["creative_recommendations_json"] = json.dumps(crecs)
        allocs = json.loads(row["allocations_json"])
        allocs[0]["allocation_usd"] = allocs[0]["allocation_usd"] - 5
        row["allocations_json"] = json.dumps(allocs)
        row["unallocated_budget_usd"] = str(float(row["unallocated_budget_usd"]) + 5)
        v = evaluate_case_row(self.engine, row, trace_data={"tool_calls": ["query_performance", "get_case_scopes"], "events": []})
        self.assertFalse(v["dimensions"]["creative_analysis_quality"])
        self.assertFalse(v["dimensions"]["allocation_correctness"])

    def test_evaluator_flags_rationale_that_contradicts_allocation(self) -> None:
        row = self._gold_row("case_12")
        allocs = json.loads(row["allocations_json"])
        funded, sid = allocs[0]["ad_variant_id"], allocs[0]["scope"]["scope_id"]
        base = row["rationale"]
        row["rationale"] = base + f" {funded} fails the placement sign-off and cannot be reserved."
        v = evaluate_case_row(self.engine, row)
        self.assertFalse(v["dimensions"]["allocation_correctness"])
        self.assertTrue(any("rejects funded" in i for i in v["issues"]))
        row["rationale"] = base + " Therefore, ad_999 can be reserved."
        self.assertTrue(any("does not fund" in i for i in evaluate_case_row(self.engine, row)["issues"]))
        # A cap explanation is not a contradiction
        row["rationale"] = base + f" We cannot fund more because {funded}@{sid} is capped."
        self.assertEqual(evaluate_case_row(self.engine, row)["verdict"], "PASS")

    # --- Creative compliance with signed ad-limit conditions ------------------------------------
    def _reqs(self, case_id: str) -> dict[str, dict[str, Any]]:
        from code.evaluation.main import creative_requirements

        return {r["ad_id"]: r for r in creative_requirements(self.engine, case_id)}

    def test_required_cta_and_copy_phrase_checked_against_recorded_ad(self) -> None:
        from code.evaluation.main import check_creative_compliance

        reqs = self._reqs("case_625")
        learn_more, book_now = check_creative_compliance(self.engine, reqs["ad_75"]), check_creative_compliance(self.engine, reqs["ad_76"])
        self.assertEqual(reqs["ad_76"]["cta"], "book now")
        self.assertFalse(learn_more["cta_ok"])
        self.assertTrue(book_now["cta_ok"])
        self.assertIs(learn_more["copy"][0][2], False)  # copy lacks the dealer invitation
        self.assertIs(book_now["copy"][0][2], True)  # copy contains it
        self.assertTrue(reqs["ad_76"]["visual"])  # artwork condition stays an inspection matter

    def test_false_claim_that_existing_copy_is_missing_is_rejected(self) -> None:
        from code.evaluation.main import false_absence_claims

        claim = "ad_76 fails to include the required participating-dealer invitation in the copy."
        self.assertTrue(false_absence_claims(self.engine, "case_625", claim))
        self.assertEqual(false_absence_claims(self.engine, "case_625", claim.replace("ad_76", "ad_75")), [])
        self.assertTrue(false_absence_claims(self.engine, "case_625", "ad_76 does not use Book Now."))

    def test_superseded_and_future_limits_do_not_define_requirements(self) -> None:
        ids = {r["limit_id"] for r in self._reqs("case_625").values()}
        self.assertEqual(ids, {"ad-limit_695", "ad-limit_692"})  # not the 04-20 drafts or the 04-25 caps

    def test_compliance_rules_reach_the_optimizer(self) -> None:
        req = self.engine.get_request("case_625")
        s = CaseToolSession(req, self.engine, self.ce)
        s.get_ad_limits()
        bad = s.optimize_budget({"exclusions": [{"ad_id": "ad_76", "scope_id": "scope_1375", "reason": "copy lacks the participating-dealer invitation"}]})
        self.assertIn("error", bad)
        ok = s.optimize_budget({"exclusions": [{"ad_id": "ad_75", "scope_id": "scope_1375", "reason": "CTA is Learn More, not Book Now"}]})
        self.assertEqual(ok["allocations"], [{"ad": "ad_76", "scope": "scope_1375", "usd": 128}])
        self.assertEqual(ok["unallocated_usd"], 27)

    def test_funded_noncompliant_ad_and_uninspected_artwork_are_flagged(self) -> None:
        from code.evaluation.main import audit_creative_compliance
        from code.optimizer import optimize_budget

        base = optimize_budget(self.engine, "case_625")  # rule-free baseline funds ad_75
        plan = CampaignPlanRecord(case_id="case_625", allocations=base.allocations, unallocated_budget_usd=base.unallocated_budget_usd,
                                  decision_metrics=[], creative_recommendations=[], comparisons=[], evidence_refs=[], rationale="Book it.")
        audit = audit_creative_compliance(self.engine, "case_625", plan, inspected_ads=set())
        self.assertTrue(any("CTA is 'Learn More'" in i for i in audit["allocation"]))
        self.assertTrue(any("never inspected" in i for i in audit["creative"]))

    def test_no_creative_requirement_means_no_compliance_issue(self) -> None:
        from code.evaluation.main import audit_creative_compliance

        for r in self._reqs("case_312").values():
            self.assertFalse(r["cta"] or r["copy_terms"] or r["no_media"] or r["visual"])
        from code.optimizer import optimize_budget

        base = optimize_budget(self.engine, "case_12")
        plan = CampaignPlanRecord(case_id="case_12", allocations=base.allocations, unallocated_budget_usd=base.unallocated_budget_usd,
                                  decision_metrics=[], creative_recommendations=[], comparisons=[], evidence_refs=[], rationale="Book it.")
        self.assertEqual(audit_creative_compliance(self.engine, "case_12", plan, inspected_ads=set()), {"allocation": [], "creative": []})
        self.assertEqual(evaluate_case_row(self.engine, self._gold_row("case_12"))["verdict"], "PASS")

    # --- Checkpoint & resume ---------------------------------------------------------------------
    def test_checkpoint_resume_and_quota_abort_keep_completed_work(self) -> None:
        gold = self._gold_row("case_02")

        def plan_for(cid: str) -> CampaignPlanRecord:
            return CampaignPlanRecord(
                case_id=cid, allocations=[], unallocated_budget_usd=self.engine.get_request(cid).budget_usd,
                decision_metrics=[], creative_recommendations=[], comparisons=[],
                evidence_refs=json.loads(gold["evidence_refs_json"]), rationale="r.",
            )

        class _Agent:
            def __init__(self, fail_on: set[str]) -> None:
                self.ran: list[str] = []
                self.fail_on = fail_on
                self.llm = LLMClient(config=LLMConfig(), backend=None, quota_tracker=QuotaTracker())  # type: ignore[arg-type]
                self.creative_engine = Phase31Tests.ce

            def run_case(self, cid: str) -> tuple[CampaignPlanRecord, dict[str, Any]]:
                self.ran.append(cid)
                if cid in self.fail_on:
                    raise BillingQuotaExhaustedError("daily quota", provider="gemini", model="m")
                return plan_for(cid), {"case_id": cid}

        with tempfile.TemporaryDirectory() as td:
            ids = ["case_02", "case_12", "case_04"]
            a1 = _Agent(fail_on={"case_12"})
            r1 = BatchRunner(a1, Path(td) / "cp", Path(td) / "tr", workers=1).run(ids, Path(td) / "o.csv")
            self.assertEqual(a1.ran, ["case_02", "case_12"])  # aborted on daily quota, case_04 not attempted
            self.assertEqual(r1["completed"], 1)
            a2 = _Agent(fail_on=set())
            r2 = BatchRunner(a2, Path(td) / "cp", Path(td) / "tr", workers=1).run(ids, Path(td) / "o.csv")
            self.assertEqual(a2.ran, ["case_12", "case_04"])  # case_02 resumed from checkpoint
            self.assertEqual(r2["resumed_from_checkpoint"], 1)
            with (Path(td) / "o.csv").open(encoding="utf-8") as f:
                self.assertEqual([r["case_id"] for r in csv.DictReader(f)], ids)


if __name__ == "__main__":
    unittest.main()
