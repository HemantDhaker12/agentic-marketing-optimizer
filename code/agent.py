"""LLM-driven multimodal tool-calling agent with rule verification and bounded self-correction."""

from __future__ import annotations

import json
import re
import time
from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .comparison_tools import analyze_completed_comparison, calculate_test_feasibility
from .creative_engine import CreativeEngine
from .data_engine import DataEngine, RequestRow
from .llm_client import LLMClient, sanitize_error_text
from .metric_engine import (
    calculate_case_metrics,
    compute_additional_failure_sensitivity,
    compute_max_tolerable_failures,
)
from .optimizer import optimize_budget
from .schemas import (
    BudgetOptimizationResult,
    CampaignPlanRecord,
    ComparisonRecord,
    CreativeRecommendationRecord,
    EvidenceRefRecord,
    MetricCalculationResult,
    StructuredBusinessRules,
    TestSpecRule,
)

AGENT_SYSTEM_PROMPT = """Marketing analytics & budget-allocation agent. `as_of`-filtered Evidence Packet + baseline (`BaseOpt`, `rules=None`) are provided.

Rules:
1. NEVER invent numbers, caps, dates, rules, or visual/audio details. Never fund peer ads, ineligible scopes (`IneligScopes`), pending/unavailable placements, or placements failing the secondary limit.
2. Do NOT call `calculate_metrics`/`optimize_budget` without rules — baseline is already in `BaseOpt`. Call them ONLY if `question`, `brief`, or `ad_limits` adds unapplied rules (contribution/incentive overrides, indivisible reservations, visual exclusions, preferred_scope_ids).
3. `ABTest` lines are completed comparisons already analyzed: add each as `status:"analyzed"` with its exact `arm_id`s (e.g. `arm_01`) as `arms`. Credit a single element only if isolated=True.
4. Call `inspect_creative`/`inspect_video_segment`/`compare_creatives` when visual, playback-window, copy, or creative-edit details matter. Never claim audio was analyzed.
5. Call `calculate_test_feasibility` when a future test with prices/fees/dates/capacity is proposed (`available_for_test_usd == unallocated_budget_usd`).
6. Facts: bind each delivery_id to the scope/ad shown with it in the packet; for net_value quote net (not gross) per $; give booking order exactly as in BaseOpt.
7. Batch all needed tool calls in one turn (or none), then output ONLY valid JSON, no markdown (`allocations` & `decision_metrics` are assembled automatically). Keys marked (opt) may be omitted:
{"creative_recommendations":[{"ad_variant_id":"ad_X|null","element":"...","proposed_change":"...","reference"(opt):"timestamp/detail/copy line","reason"(opt):"...","source_id"(opt):"..."}],"comparisons":[{"status":"analyzed|proposed","comparison_id":"ab-test_X, null if proposed","arms":["..."],"varied":["..."],"held_fixed":["..."],"finding":"required if analyzed","decision_rule":"required if proposed","estimated_cost_usd"(opt):0,"available_for_test_usd"(opt):0,"fits_budget"(opt):true,"fits_deadline"(opt):true}],"evidence_refs":[{"source_id":"exact record ID (delivery_/scope_/ad_/outcome-report_/...)","detail":"concise claim"}],"rationale":"Direct grounded answer with exact IDs, ranking/constraints, pending/counterfactuals.","unresolved_ambiguities":[]}"""


class AgentDraftOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    creative_recommendations: list[CreativeRecommendationRecord] = Field(default_factory=list)
    comparisons: list[ComparisonRecord] = Field(default_factory=list)
    evidence_refs: list[EvidenceRefRecord] = Field(default_factory=list)
    rationale: str = Field(min_length=1)
    unresolved_ambiguities: list[str] = Field(default_factory=list)


def _number_appears_in_text(val: float | int, corpus: str) -> bool:
    """Check whether a numeric rule parameter appears verbatim (as int, float, or 2-dec) in retrieved text."""
    fval = float(val)
    candidates = {str(val), f"{fval:g}", f"{fval:.2f}", f"{fval:.1f}"}
    if fval.is_integer():
        candidates.add(str(int(fval)))
    for c in candidates:
        if re.search(rf"(?<![0-9.]){re.escape(c)}(?![0-9.])", corpus):
            return True
    return False


def _date_appears_in_text(iso_date: str, corpus: str) -> bool:
    if iso_date in corpus:
        return True
    try:
        d = date.fromisoformat(iso_date)
    except ValueError:
        return False
    month_full = d.strftime("%B")
    month_abbr = d.strftime("%b")
    day_no_zero = str(d.day)
    patterns = [
        f"{month_full} {day_no_zero}",
        f"{month_full} {d.day:02d}",
        f"{month_abbr} {day_no_zero}",
        f"{month_abbr} {d.day:02d}",
    ]
    low = corpus.lower()
    return any(p.lower() in low for p in patterns)


class CaseToolSession:
    """Case-isolated, cutoff-locked execution context for the 12 agent tools."""

    def __init__(
        self,
        req: RequestRow,
        data_engine: DataEngine,
        creative_engine: CreativeEngine,
    ) -> None:
        self.req = req
        self.data_engine = data_engine
        self.creative_engine = creative_engine
        self.as_of = req.as_of

        # Evidence provenance & corpus collected strictly <= as_of
        self.valid_source_ids: set[str] = {req.case_id, req.campaign_id}
        self.retrieved_texts: list[str] = [
            req.question,
            req.as_of,
            req.decision_deadline,
            str(req.budget_usd),
        ]
        if req.outcome_value_usd is not None:
            self.retrieved_texts.append(str(req.outcome_value_usd))
        if req.incentive_cost_usd is not None:
            self.retrieved_texts.append(str(req.incentive_cost_usd))

        self.latest_metrics: MetricCalculationResult | None = None
        self.latest_optimization: BudgetOptimizationResult | None = None
        self.latest_rules: StructuredBusinessRules | None = None
        self.called_tools: list[str] = []
        self.inspected_ads: set[str] = set()
        self.ab_comparisons_available: list[str] = data_engine.get_ab_tests_for_case(req.case_id, req.as_of)

        # Pre-index valid campaign ad_ids for strict campaign isolation
        self.campaign_ad_ids: set[str] = {
            a.ad_id for a in data_engine.ads_by_campaign.get(req.campaign_id, [])
        }
        self.case_scope_ids: set[str] = {
            s.scope_id for s in data_engine.scopes_by_case.get(req.case_id, [])
        }

    def _corpus(self) -> str:
        return "\n".join(self.retrieved_texts)

    def _verify_rules_provenance(self, rules: StructuredBusinessRules | None) -> list[str]:
        if rules is None:
            return []
        corpus = self._corpus()
        errors: list[str] = []
        for term in rules.contribution_terms:
            if not _number_appears_in_text(term.contribution_usd, corpus):
                errors.append(
                    f"ContributionTermRule contribution_usd={term.contribution_usd} not found in retrieved <= as_of evidence."
                )
            if term.incentive_cost_usd is not None and not _number_appears_in_text(term.incentive_cost_usd, corpus):
                errors.append(
                    f"ContributionTermRule incentive_cost_usd={term.incentive_cost_usd} not found in retrieved evidence."
                )
        for res in rules.indivisible_reservations:
            if not _number_appears_in_text(res.quoted_budget_usd, corpus):
                errors.append(
                    f"IndivisibleReservationRule quoted_budget_usd={res.quoted_budget_usd} not found in retrieved evidence."
                )
            if res.contribution_per_outcome_usd is not None and not _number_appears_in_text(
                res.contribution_per_outcome_usd, corpus
            ):
                errors.append(
                    f"IndivisibleReservationRule contribution_per_outcome_usd={res.contribution_per_outcome_usd} not found in retrieved evidence."
                )
        if rules.test_spec is not None:
            errors.extend(self._verify_test_spec_provenance(rules.test_spec))
        # An exclusion may not rest on a claim that the ad lacks a CTA/copy element it actually has
        from .evaluation.main import false_absence_claims

        for ex in rules.exclusions:
            errors.extend(
                f"Exclusion of {ex.ad_id} rejected: {m}"
                for m in false_absence_claims(self.data_engine, self.req.case_id, ex.reason, ad_id=ex.ad_id)
            )
        return errors

    def _verify_test_spec_provenance(self, spec: TestSpecRule) -> list[str]:
        corpus = self._corpus()
        errors: list[str] = []
        numeric_fields = [
            ("media_per_arm_usd", spec.media_per_arm_usd),
            ("one_time_fee_usd", spec.one_time_fee_usd if spec.one_time_fee_usd > 0 else None),
            ("target_per_arm", spec.target_per_arm),
            ("daily_capacity_per_arm", spec.daily_capacity_per_arm),
            ("review_delay_days", spec.review_delay_days),
        ]
        for fname, val in numeric_fields:
            if val is not None and not _number_appears_in_text(val, corpus):
                errors.append(f"TestSpecRule.{fname}={val} not found in retrieved <= as_of evidence.")
        for dname, dval in [("start_date", spec.start_date), ("result_deadline", spec.result_deadline)]:
            if dval is not None and not _date_appears_in_text(dval, corpus):
                errors.append(f"TestSpecRule.{dname}={dval} not found in retrieved <= as_of evidence.")
        return errors

    # ------------------------------------------------------------------
    # 12 Native Tool Handlers
    # ------------------------------------------------------------------

    def get_campaign_brief(self) -> dict[str, Any]:
        self.called_tools.append("get_campaign_brief")
        res = self.data_engine.get_campaign_brief(self.req.campaign_id, self.as_of)
        self.valid_source_ids.update(res.provenance.source_ids)
        self.retrieved_texts.append(res.raw_markdown)
        # Compact packet: omit full raw_markdown duplication while preserving all brief fields
        d = res.model_dump(exclude={"raw_markdown"})
        return d

    def get_case_scopes(self, include_peer_scopes: bool = False) -> dict[str, Any]:
        self.called_tools.append("get_case_scopes")
        res = self.data_engine.get_case_scopes(
            self.req.case_id, self.as_of, include_peer_scopes=include_peer_scopes
        )
        self.valid_source_ids.update(res.provenance.source_ids)

        def _cs(s: Any) -> dict[str, Any]:
            return {
                "scope_id": s.scope_id,
                "region": s.region,
                "country": s.country,
                "audience": s.audience,
                "platform": s.platform,
                "channel": s.channel,
                "language": s.language,
                "eligible": s.eligible,
                "max_spend_usd": s.max_spend_usd,
            }

        out: dict[str, Any] = {
            "eligible": [_cs(s) for s in res.eligible_scopes],
            "ineligible": [_cs(s) for s in res.ineligible_scopes],
        }
        if res.peer_scopes:
            out["peer"] = [_cs(s) for s in res.peer_scopes]
        return out

    def query_performance(
        self, include_ineligible: bool = True, include_peer_ads: bool = False
    ) -> dict[str, Any]:
        self.called_tools.append("query_performance")
        res = self.data_engine.query_performance(
            self.req.case_id,
            as_of=self.as_of,
            include_ineligible=include_ineligible,
            include_peer_ads=include_peer_ads,
        )
        self.valid_source_ids.update(res.provenance.source_ids)
        for d in res.client_deliveries + res.peer_deliveries:
            if d.ad_copy:
                self.retrieved_texts.append(d.ad_copy)
            if d.measurement_definition:
                self.retrieved_texts.append(d.measurement_definition)

        def _compact_snap(s: Any) -> dict[str, Any]:
            d: dict[str, Any] = {
                "delivery_id": s.delivery_id,
                "scope_id": s.scope_id,
                "ad_id": s.ad_id,
                "date": s.delivery_date,
                "spend": s.spend_usd,
                "clicks": s.clicks,
                "out_id": s.outcome_report_id,
                "out": s.outcome_count,
                "out_st": s.outcome_status,
                "sec_id": s.secondary_report_id,
                "sec": f"{s.secondary_numerator}/{s.secondary_denominator}" if s.secondary_denominator is not None else None,
                "sec_st": s.secondary_status,
                "sec_win_d": s.secondary_window_days,
            }
            if s.outcome_settles_on:
                d["out_settles"] = s.outcome_settles_on
            if s.secondary_settles_on:
                d["sec_settles"] = s.secondary_settles_on
            if s.measurement_definition:
                d["m_def"] = s.measurement_definition
            if s.ad_copy:
                d["copy"] = s.ad_copy
            if s.cta:
                d["cta"] = s.cta
            if s.media_paths:
                d["has_media"] = len(s.media_paths)
            if s.funnel_events:
                d["funnel"] = [{k: f[k] for k in ("report_id", "event", "count") if k in f} for f in s.funnel_events]
            if s.video_segments:
                d["vsegs"] = [
                    {
                        "id": v["segment_report_id"],
                        "ms": [v["segment_start_ms"], v["segment_end_ms"]],
                        "starts": v["playbacks_at_start"],
                        "clicks": v["cta_clicks"],
                    }
                    for v in s.video_segments
                ]
            return {k: v for k, v in d.items() if v is not None}

        out: dict[str, Any] = {
            "deliveries": [_compact_snap(s) for s in res.client_deliveries],
            "ab_tests": self.ab_comparisons_available,
            "future_filtered": res.filtered_future_reports_count,
        }
        if res.peer_deliveries:
            out["peer_deliveries"] = [_compact_snap(s) for s in res.peer_deliveries]
        return out

    def get_ad_limits(self) -> dict[str, Any]:
        self.called_tools.append("get_ad_limits")
        res = self.data_engine.get_ad_limits(self.req.case_id, self.as_of)
        self.valid_source_ids.update(res.provenance.source_ids)
        for lim in res.limits:
            self.retrieved_texts.append(lim.reason)
            if lim.max_spend_usd is not None:
                self.retrieved_texts.append(str(lim.max_spend_usd))
        return {
            "limits": [l.model_dump(exclude_none=True) for l in res.limits],
            "future_filtered": res.filtered_future_count,
        }

    def calculate_metrics(self, rules: dict[str, Any] | None = None, _from_optimizer: bool = False) -> dict[str, Any]:
        self.called_tools.append("calculate_metrics")
        parsed_rules = StructuredBusinessRules.model_validate(rules) if rules else None
        errs = self._verify_rules_provenance(parsed_rules)
        if errs:
            return {"error": "Rule provenance verification failed", "details": errs}

        res = calculate_case_metrics(self.data_engine, self.req.case_id, as_of=self.as_of, rules=parsed_rules)
        compact_pairs: list[dict[str, Any]] = []
        for p in res.pair_details:
            num = p.get("secondary_numerator")
            den = p.get("secondary_denominator")
            entry: dict[str, Any] = {
                "ad": p["ad_variant_id"],
                "scope": p["scope_id"],
                "elig": p["eligible"],
                "spend": p["spend_usd"],
                "out": p["qualifying_outcomes"],
                "prim": p["primary_rounded"],
                "prim_st": p["primary_status"],
                "sec_pct": p["secondary_rate_rounded"],
                "sec_st": p["secondary_status"],
                "meets": p["meets_limit"],
            }
            if p.get("net_value_per_dollar_raw") is not None:
                entry["nv_per_usd"] = round(float(p["net_value_per_dollar_raw"]), 2)
            if p.get("cushion_pct") is not None:
                entry["cushion_pct"] = p["cushion_pct"]
            if num is not None and den is not None and den > 0:
                entry["max_tol_fail"] = compute_max_tolerable_failures(
                    den, self.req.secondary_operator, self.req.secondary_limit_pct
                )
                entry["plus1_fail"] = compute_additional_failure_sensitivity(
                    num,
                    den,
                    delta=1,
                    operator=self.req.secondary_operator,
                    limit_pct=self.req.secondary_limit_pct,
                )
            compact_pairs.append(entry)

        self.latest_metrics = res
        self.latest_rules = parsed_rules
        self.valid_source_ids.update(res.provenance.source_ids)
        out: dict[str, Any] = {"case_id": self.req.case_id, "pairs": compact_pairs}
        if parsed_rules is not None and not _from_optimizer:
            # Rules that change metrics must also drive the allocation (seen live: rules sent only here)
            opt = optimize_budget(self.data_engine, self.req.case_id, as_of=self.as_of, rules=parsed_rules)
            self.latest_optimization = opt
            self.valid_source_ids.update(opt.provenance.source_ids)
            out["allocations"] = [
                {"ad": a.ad_variant_id, "scope": a.scope.scope_id, "usd": a.allocation_usd} for a in opt.allocations
            ]
            out["unallocated_usd"] = opt.unallocated_budget_usd
        return out

    def inspect_creative(self, ad_id: str, focus_question: str | None = None) -> dict[str, Any]:
        self.called_tools.append("inspect_creative")
        if ad_id not in self.campaign_ad_ids:
            return {"error": f"ad_id {ad_id} does not belong to campaign {self.req.campaign_id}"}
        self.inspected_ads.add(ad_id)
        obs = self.creative_engine.inspect_creative(ad_id=ad_id, focus_question=focus_question)
        self.valid_source_ids.update(obs.source_ids)
        self.retrieved_texts.append(obs.visual_summary)
        if obs.ad_copy:
            self.retrieved_texts.append(obs.ad_copy)
        out: dict[str, Any] = {
            "ad_id": obs.ad_id,
            "type": obs.media_type,
            "summary": obs.visual_summary,
            "audio_analyzed": False,
            "cache_hit": obs.cache_hit,
        }
        if obs.product_count is not None:
            out["product_count"] = obs.product_count
        if obs.on_screen_text:
            out["on_screen_text"] = obs.on_screen_text
        if obs.offers_and_incentives:
            out["offers"] = obs.offers_and_incentives
        if obs.timeline_observations:
            out["timeline"] = [t.model_dump() for t in obs.timeline_observations]
        return out

    def inspect_video_segment(
        self,
        ad_id: str,
        segment_start_ms: int,
        segment_end_ms: int,
        delivery_id: str | None = None,
        focus_question: str | None = None,
    ) -> dict[str, Any]:
        self.called_tools.append("inspect_video_segment")
        if ad_id not in self.campaign_ad_ids:
            return {"error": f"ad_id {ad_id} does not belong to campaign {self.req.campaign_id}"}
        self.inspected_ads.add(ad_id)
        if delivery_id is not None:
            d = self.data_engine.deliveries.get(delivery_id)
            if d is None or d.delivery_date > self.as_of or d.scope_id not in self.case_scope_ids:
                return {"error": f"delivery_id {delivery_id} is outside case {self.req.case_id} or after {self.as_of}"}
        res = self.creative_engine.inspect_video_segment(
            ad_id=ad_id,
            segment_start_ms=segment_start_ms,
            segment_end_ms=segment_end_ms,
            delivery_id=delivery_id,
            as_of=self.as_of,
            focus_question=focus_question,
        )
        self.valid_source_ids.update(res.source_ids)
        self.retrieved_texts.append(res.visual_observation.visual_summary)
        return {
            "ad_id": res.ad_id,
            "window": res.window_label,
            "summary": res.visual_observation.visual_summary,
            "on_screen_text": res.visual_observation.on_screen_text,
            "timeline": [t.model_dump() for t in res.visual_observation.timeline_observations],
            "metrics": res.segment_metrics,
            "audio_analyzed": False,
        }

    def compare_creatives(
        self,
        ad_id_a: str,
        ad_id_b: str,
        delivery_id_a: str | None = None,
        delivery_id_b: str | None = None,
        focus_question: str | None = None,
    ) -> dict[str, Any]:
        self.called_tools.append("compare_creatives")
        if ad_id_a not in self.campaign_ad_ids or ad_id_b not in self.campaign_ad_ids:
            return {"error": f"Both ad_ids must belong to campaign {self.req.campaign_id}"}
        self.inspected_ads.update((ad_id_a, ad_id_b))
        for did in (delivery_id_a, delivery_id_b):
            if did is not None:
                d = self.data_engine.deliveries.get(did)
                if d is None or d.delivery_date > self.as_of or d.scope_id not in self.case_scope_ids:
                    return {"error": f"delivery_id {did} is outside case {self.req.case_id} or after {self.as_of}"}
        res = self.creative_engine.compare_creatives(
            ad_id_a=ad_id_a,
            ad_id_b=ad_id_b,
            delivery_id_a=delivery_id_a,
            delivery_id_b=delivery_id_b,
            as_of=self.as_of,
            focus_question=focus_question,
        )
        self.valid_source_ids.update(res.source_ids)
        self.retrieved_texts.append(res.visual_differences_summary)
        return {
            "ad_a": res.ad_a.ad_id,
            "ad_b": res.ad_b.ad_id,
            "a_window": res.ad_a.inspected_window_ms,
            "b_window": res.ad_b.inspected_window_ms,
            "a_summary": res.ad_a.visual_summary,
            "b_summary": res.ad_b.visual_summary,
            "a_text": res.ad_a.on_screen_text,
            "b_text": res.ad_b.on_screen_text,
            "diffs": res.structural_differences,
            "summary": res.visual_differences_summary,
        }

    def get_peer_ad_evidence(self) -> dict[str, Any]:
        self.called_tools.append("get_peer_ad_evidence")
        peers = self.data_engine.get_peer_ads(self.req.campaign_id, self.as_of)
        for p in peers:
            self.valid_source_ids.add(p["ad_id"])
            if p.get("ad_copy"):
                self.retrieved_texts.append(p["ad_copy"])
            for d in p.get("deliveries", []):
                self.valid_source_ids.add(d["delivery_id"])
                if d.get("scope"):
                    self.valid_source_ids.add(d["scope"]["scope_id"])
                for o in d.get("outcomes", []):
                    self.valid_source_ids.add(o["report_id"])
                    if o.get("measurement_definition"):
                        self.retrieved_texts.append(o["measurement_definition"])
                for s in d.get("secondary_reports", []):
                    self.valid_source_ids.add(s["report_id"])
        return {
            "campaign_id": self.req.campaign_id,
            "as_of": self.as_of,
            "peer_ads": peers,
            "policy_reminder": "Peer ads may inspire creative tests, never allocations. Benchmark only if audience, goal, offer/incentive, and measurement window are comparable.",
        }

    def analyze_completed_comparison(self, comparison_id: str) -> dict[str, Any]:
        self.called_tools.append("analyze_completed_comparison")
        if comparison_id not in self.ab_comparisons_available:
            return {
                "error": f"comparison_id {comparison_id} not available for case {self.req.case_id} by {self.as_of}"
            }
        res = analyze_completed_comparison(
            engine=self.data_engine,
            comparison_id=comparison_id,
            as_of=self.as_of,
            success_event=self.req.success_event,
            secondary_metric=self.req.secondary_metric,
            secondary_operator=self.req.secondary_operator,
            secondary_limit_pct=self.req.secondary_limit_pct,
            objective=self.req.objective,
            outcome_value_usd=self.req.outcome_value_usd,
            incentive_cost_usd=self.req.incentive_cost_usd or 0.0,
        )
        self.valid_source_ids.update(res.provenance.source_ids)
        for arm in res.arms:
            self.retrieved_texts.append(arm.changed_element)
            self.retrieved_texts.append(arm.held_fixed)
            self.retrieved_texts.append(arm.assignment_method)
        return {
            "comparison_id": res.comparison_id,
            "isolated": res.supports_isolated_attribution,
            "note": res.attribution_notes,
            "varied": res.varied,
            "held_fixed": res.held_fixed,
            "diff": {"prim_abs": res.primary_difference_abs, "prim_rel_pct": res.primary_relative_change_pct},
            "arms": [
                {
                    "arm_id": a.arm_id,
                    "ads": a.ad_ids,
                    "scopes": a.scope_ids,
                    "delivs": a.delivery_ids,
                    "spend": a.spend_usd,
                    "out": a.qualifying_outcomes,
                    "prim": a.primary_value,
                    "sec": f"{a.secondary_value}%({a.secondary_numerator}/{a.secondary_denominator})",
                    "meets": a.meets_secondary_limit,
                    "varied": a.changed_element,
                    "fixed": a.held_fixed,
                    "assign": a.assignment_method,
                }
                for a in res.arms
            ],
        }

    def calculate_test_feasibility(
        self,
        available_for_test_usd: float | None = None,
        spec: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.called_tools.append("calculate_test_feasibility")
        parsed_spec = TestSpecRule.model_validate(spec) if spec else None
        if parsed_spec:
            errs = self._verify_test_spec_provenance(parsed_spec)
            if errs:
                return {"error": "TestSpec provenance verification failed", "details": errs}

        avail = (
            float(available_for_test_usd)
            if available_for_test_usd is not None
            else (
                float(self.latest_optimization.unallocated_budget_usd)
                if self.latest_optimization is not None
                else float(self.req.budget_usd)
            )
        )
        res = calculate_test_feasibility(
            available_for_test_usd=avail,
            as_of=self.as_of,
            spec=parsed_spec,
        )
        return res.model_dump()

    def optimize_budget(self, rules: dict[str, Any] | None = None) -> dict[str, Any]:
        self.called_tools.append("optimize_budget")
        parsed_rules = StructuredBusinessRules.model_validate(rules) if rules else None
        errs = self._verify_rules_provenance(parsed_rules)
        if errs:
            return {"error": "Rule provenance verification failed", "details": errs}

        res = optimize_budget(self.data_engine, self.req.case_id, as_of=self.as_of, rules=parsed_rules)
        self.latest_optimization = res
        self.latest_rules = parsed_rules
        self.valid_source_ids.update(res.provenance.source_ids)
        out: dict[str, Any] = {
            "allocations": [
                {"ad": a.ad_variant_id, "scope": a.scope.scope_id, "usd": a.allocation_usd}
                for a in res.allocations
            ],
            "unallocated_usd": res.unallocated_budget_usd,
            "binding": res.binding_constraints,
            "rejected": res.rejected_candidates,
        }
        if parsed_rules is not None:
            # Keep decision_metrics consistent with the rules that drove the allocation
            pairs = self.calculate_metrics(rules=rules, _from_optimizer=True)
            out["pairs"] = [p for p in pairs.get("pairs", []) if p.get("elig")]
        return out

    def dispatch(self, name: str, arguments_json: str) -> str:
        try:
            args = json.loads(arguments_json or "{}")
        except json.JSONDecodeError as exc:
            return json.dumps({"error": f"Invalid JSON arguments: {exc}"})

        handlers: dict[str, Any] = {
            "get_campaign_brief": lambda: self.get_campaign_brief(),
            "get_case_scopes": lambda: self.get_case_scopes(**args),
            "query_performance": lambda: self.query_performance(**args),
            "get_ad_limits": lambda: self.get_ad_limits(),
            "calculate_metrics": lambda: self.calculate_metrics(**args),
            "inspect_creative": lambda: self.inspect_creative(**args),
            "inspect_video_segment": lambda: self.inspect_video_segment(**args),
            "compare_creatives": lambda: self.compare_creatives(**args),
            "get_peer_ad_evidence": lambda: self.get_peer_ad_evidence(),
            "analyze_completed_comparison": lambda: self.analyze_completed_comparison(**args),
            "calculate_test_feasibility": lambda: self.calculate_test_feasibility(**args),
            "optimize_budget": lambda: self.optimize_budget(**args),
        }
        if name not in handlers:
            return json.dumps({"error": f"Unknown tool: {name}"})
        if name in ("calculate_metrics", "optimize_budget") and not args.get("rules"):
            # Baseline is already in the packet; recomputing it would only add tokens
            self.called_tools.append(name)
            return json.dumps({"note": "No new rules given: baseline EligPairs/BaseOpt is unchanged."})
        try:
            result = handlers[name]()
            return json.dumps(result, ensure_ascii=False, separators=(",", ":"))
        except Exception as exc:
            return json.dumps({"error": f"{type(exc).__name__}: {sanitize_error_text(str(exc))}"})


def get_agent_tool_schemas() -> list[dict[str, Any]]:
    """Return ultra-compact native tool schemas to minimize per-turn input tokens."""
    rules_param = {
        "type": "object",
        "description": "{indivisible_mode?:bool, max_indivisible_selections?:int, indivisible_reservations?:[{ad_id,scope_id,quoted_budget_usd,contribution_per_outcome_usd?,incentive_cost_usd?,source_id?}], contribution_terms?:[{ad_id?,scope_id?,contribution_usd,incentive_cost_usd?,source_id?}], exclusions?:[{ad_id,scope_id?,reason,source_id?}], preferred_scope_ids?:[str]}",
    }
    spec_param = {
        "type": "object",
        "description": "{arms?:int, media_per_arm_usd?:float, one_time_fee_usd?:float, start_date?:YYYY-MM-DD, target_per_arm?:int, daily_capacity_per_arm?:int, review_delay_days?:int, result_deadline?:YYYY-MM-DD, source_ids?:[str]}",
    }
    return [
        {"type": "function", "function": {"name": "get_campaign_brief", "description": "Get brief.", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "get_case_scopes", "description": "Get scopes.", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "query_performance", "description": "Get deliveries/funnel <= as_of.", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "get_ad_limits", "description": "Get ad_limits <= as_of.", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "calculate_metrics", "description": "Recompute metrics with unapplied NL rules.", "parameters": {"type": "object", "properties": {"rules": rules_param}}}},
        {"type": "function", "function": {"name": "inspect_creative", "description": "Inspect ad media/copy.", "parameters": {"type": "object", "properties": {"ad_id": {"type": "string"}, "focus_question": {"type": "string"}}, "required": ["ad_id"]}}},
        {"type": "function", "function": {"name": "inspect_video_segment", "description": "Inspect video [start_ms,end_ms] + CTA rate.", "parameters": {"type": "object", "properties": {"ad_id": {"type": "string"}, "segment_start_ms": {"type": "integer"}, "segment_end_ms": {"type": "integer"}, "delivery_id": {"type": "string"}, "focus_question": {"type": "string"}}, "required": ["ad_id", "segment_start_ms", "segment_end_ms"]}}},
        {"type": "function", "function": {"name": "compare_creatives", "description": "Compare 2 ads/playback windows.", "parameters": {"type": "object", "properties": {"ad_id_a": {"type": "string"}, "ad_id_b": {"type": "string"}, "delivery_id_a": {"type": "string"}, "delivery_id_b": {"type": "string"}, "focus_question": {"type": "string"}}, "required": ["ad_id_a", "ad_id_b"]}}},
        {"type": "function", "function": {"name": "get_peer_ad_evidence", "description": "Get peer/competitor ads.", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "analyze_completed_comparison", "description": "Analyze A/B test <= as_of.", "parameters": {"type": "object", "properties": {"comparison_id": {"type": "string"}}, "required": ["comparison_id"]}}},
        {"type": "function", "function": {"name": "calculate_test_feasibility", "description": "Check proposed test cost & deadline fit.", "parameters": {"type": "object", "properties": {"available_for_test_usd": {"type": "number"}, "spec": spec_param}}}},
        {"type": "function", "function": {"name": "optimize_budget", "description": "Re-optimize budget with unapplied NL rules.", "parameters": {"type": "object", "properties": {"rules": rules_param}}}},
    ]


class CampaignAgent:
    """Native tool-calling marketing decision agent with bounded self-correction."""

    def __init__(
        self,
        data_engine: DataEngine,
        creative_engine: CreativeEngine,
        llm_client: LLMClient,
        max_tool_steps: int = 14,
        max_correction_attempts: int = 2,
    ) -> None:
        self.data_engine = data_engine
        self.creative_engine = creative_engine
        self.llm = llm_client
        self.max_tool_steps = max_tool_steps
        self.max_correction_attempts = max_correction_attempts
        self.tool_schemas = get_agent_tool_schemas()
        self._brief_cache: dict[str, str] = {}

    def select_model_tier(self, session: CaseToolSession) -> str:
        """Choose 'reasoning' vs 'fast' model tier based on request complexity."""
        req = session.req
        ql = req.question.lower()
        if req.objective != "cost_per_outcome":
            return "reasoning"
        if session.ab_comparisons_available:
            return "reasoning"
        if any(
            w in ql
            for w in (
                "propose",
                "test",
                "experiment",
                "video",
                "timestamp",
                "opening",
                "peer",
                "creative",
                "brief",
                "stress",
                "additional",
                "indivisible",
                "contribution",
            )
        ):
            return "reasoning"
        # Check if any delivery in this case has video_segment_metrics <= as_of
        for sid in session.case_scope_ids:
            for d in self.data_engine.deliveries_by_scope.get(sid, []):
                if d.delivery_date <= session.as_of and any(
                    v.reported_on <= session.as_of
                    for v in self.data_engine.video_segments_by_delivery.get(d.delivery_id, [])
                ):
                    return "reasoning"
        return "fast"

    def _repair_raw_draft(self, session: CaseToolSession, raw: dict[str, Any]) -> list[str]:
        """Fix purely mechanical slips in place so they never cost an LLM correction round.

        Only fields fully determined by recorded data are touched; judgement (findings, rationale,
        recommendations) is left to the model and to the validator.
        """
        notes: list[str] = []
        unalloc = (
            float(session.latest_optimization.unallocated_budget_usd)
            if session.latest_optimization is not None
            else None
        )
        # Normalise key spellings ("reference?" / "decision_rule (opt)") and drop keys the schema forbids
        for list_key, model in (
            ("comparisons", ComparisonRecord),
            ("creative_recommendations", CreativeRecommendationRecord),
            ("evidence_refs", EvidenceRefRecord),
        ):
            allowed = set(model.model_fields)
            for item in raw.get(list_key) or []:
                if not isinstance(item, dict):
                    continue
                for k in list(item):
                    norm = re.sub(r"[\s?]*(\(opt\))?$", "", k).strip()
                    if norm != k and norm in allowed and norm not in item:
                        item[norm] = item.pop(k)
                        notes.append(f"renamed key {k!r}")
                    elif norm not in allowed:
                        item.pop(k)
                        notes.append(f"dropped unknown {list_key} key {k!r}")
        for comp in raw.get("comparisons") or []:
            if not isinstance(comp, dict):
                continue
            for flag in ("fits_budget", "fits_deadline"):
                if isinstance(comp.get(flag), str):
                    comp[flag] = comp[flag].strip().lower() in ("true", "yes", "1")
                    notes.append(f"coerced {flag} to bool")
            if comp.get("status") == "proposed":
                if comp.get("comparison_id") is not None:
                    comp["comparison_id"] = None
                    notes.append("proposed comparison_id set to null")
                if comp.get("available_for_test_usd") is not None and unalloc is not None:
                    if abs(float(comp["available_for_test_usd"]) - unalloc) > 1e-6:
                        comp["available_for_test_usd"] = unalloc
                        notes.append(f"available_for_test_usd set to unallocated {unalloc}")
                if comp.get("estimated_cost_usd") is not None and comp.get("available_for_test_usd") is not None:
                    fits = float(comp["available_for_test_usd"]) + 1e-9 >= float(comp["estimated_cost_usd"])
                    if comp.get("fits_budget") is not fits:
                        comp["fits_budget"] = fits
                        notes.append(f"fits_budget recomputed to {fits}")
            elif comp.get("status") == "analyzed" and comp.get("comparison_id") in session.ab_comparisons_available:
                recorded = sorted(
                    {
                        r.arm_id
                        for r in self.data_engine.ab_rows_by_comparison.get(comp["comparison_id"], [])
                        if r.reported_on <= session.as_of
                    }
                )
                if sorted(comp.get("arms") or []) != recorded:
                    comp["arms"] = recorded
                    notes.append(f"{comp['comparison_id']} arms set to recorded {recorded}")
        refs = [r for r in raw.get("evidence_refs") or [] if isinstance(r, dict)]
        kept = [r for r in refs if r.get("source_id") in session.valid_source_ids]
        if kept and len(kept) < len(refs):
            dropped = [r.get("source_id") for r in refs if r not in kept]
            notes.append(f"dropped non-record evidence_refs {dropped}")
            raw["evidence_refs"] = kept
        return notes

    def _validate_candidate(
        self,
        session: CaseToolSession,
        draft: AgentDraftOutput,
    ) -> list[str]:
        errors: list[str] = []

        if session.latest_metrics is None:
            errors.append("You have not called `calculate_metrics` yet. Call it before finalizing.")
        if session.latest_optimization is None:
            errors.append("You have not called `optimize_budget` yet. Call it before finalizing.")
        if session.req.objective == "net_value" and session.req.outcome_value_usd is None and session.latest_rules is None:
            errors.append(
                "This net_value request has no outcome_value_usd, so BaseOpt cannot value outcomes. Call optimize_budget "
                "with rules.contribution_terms (or indivisible_reservations) exactly as stated in the question/brief/ad limits."
            )

        # Validate evidence_refs source_ids against valid retrieved IDs (blocks future leakage & hallucinated IDs)
        for ref in draft.evidence_refs:
            sid = ref.source_id
            if sid not in session.valid_source_ids:
                # Check if it's a future record
                is_future = False
                if sid in self.data_engine.outcome_by_id and self.data_engine.outcome_by_id[sid].reported_on > session.as_of:
                    is_future = True
                elif sid in self.data_engine.secondary_by_id and self.data_engine.secondary_by_id[sid].reported_on > session.as_of:
                    is_future = True
                elif sid in self.data_engine.limit_by_id:
                    lim = self.data_engine.limit_by_id[sid]
                    if lim.reported_on > session.as_of or lim.effective_on > session.as_of:
                        is_future = True
                if is_future:
                    errors.append(f"TEMPORAL LEAKAGE: evidence_ref source_id={sid} is after as_of={session.as_of}.")
                else:
                    errors.append(f"Unverified evidence_ref source_id={sid!r}; cite only IDs returned by your tools.")

        # Validate creative_recommendations ad_variant_id belongs to campaign (if not null)
        for crec in draft.creative_recommendations:
            if crec.ad_variant_id is not None and crec.ad_variant_id not in session.campaign_ad_ids:
                errors.append(f"creative_recommendation references unknown/out-of-campaign ad_variant_id={crec.ad_variant_id}")

        # Validate completed comparison citations & exact recorded arm IDs
        analyzed_ids = {c.comparison_id for c in draft.comparisons if c.status == "analyzed"}
        for comp in draft.comparisons:
            if comp.status == "analyzed":
                cid = comp.comparison_id
                if cid not in session.ab_comparisons_available:
                    errors.append(f"Analyzed comparison_id={cid} is not valid for this case by {session.as_of}.")
                else:
                    recorded_arms = sorted(
                        {
                            r.arm_id
                            for r in self.data_engine.ab_rows_by_comparison.get(cid, [])
                            if r.reported_on <= session.as_of
                        }
                    )
                    if sorted(comp.arms) != recorded_arms:
                        errors.append(
                            f"Analyzed comparison {cid} must use recorded arm IDs {recorded_arms}, got {comp.arms}."
                        )
            elif comp.status == "proposed" and session.latest_optimization is not None:
                if comp.available_for_test_usd is not None:
                    unalloc = float(session.latest_optimization.unallocated_budget_usd)
                    if abs(comp.available_for_test_usd - unalloc) > 1e-6:
                        errors.append(
                            f"Proposed test available_for_test_usd={comp.available_for_test_usd} must equal unallocated_budget_usd={unalloc}."
                        )

        if session.ab_comparisons_available:
            for ab_id in session.ab_comparisons_available:
                if ab_id not in analyzed_ids:
                    errors.append(
                        f"Completed A/B test {ab_id} exists by {session.as_of}; include its analyzed entry in `comparisons`."
                    )

        ql = session.req.question.lower()
        if any(w in ql for w in ("propose", "follow-up", "future test", "draft a controlled test", "sketch the two-arm", "specify a follow-up")):
            if not any(c.status == "proposed" for c in draft.comparisons):
                errors.append("The request asks to propose a follow-up/future test; include a `status: 'proposed'` entry in `comparisons`.")

        if not draft.evidence_refs:
            errors.append("`evidence_refs` must not be empty; cite the retrieved source_ids supporting your plan.")

        # Visual grounding (same rules the evaluator applies): inspect media before describing it
        from .evaluation.main import NEEDS_VISUAL_RE, _VISUAL_CLAIM_RE

        has_media = any(a.media_paths for a in self.data_engine.ads_by_campaign.get(session.req.campaign_id, []))
        if has_media and NEEDS_VISUAL_RE.search(ql) and not session.inspected_ads:
            errors.append(
                "The request depends on what viewers saw; call inspect_creative or inspect_video_segment on the relevant ad before answering."
            )
        for crec in draft.creative_recommendations:
            ad = self.data_engine.ads.get(crec.ad_variant_id or "")
            if ad is not None and ad.media_paths and crec.ad_variant_id not in session.inspected_ads:
                if _VISUAL_CLAIM_RE.search(f"{crec.reference or ''} {crec.reason or ''}"):
                    errors.append(
                        f"creative_recommendation for {crec.ad_variant_id} describes visuals that were not inspected; "
                        "inspect it first or cite only copy/metrics."
                    )

        # Validate final CampaignPlanRecord assembly if deterministic tools ran
        if session.latest_metrics is not None and session.latest_optimization is not None:
            try:
                candidate = CampaignPlanRecord(
                    case_id=session.req.case_id,
                    allocations=session.latest_optimization.allocations,
                    unallocated_budget_usd=session.latest_optimization.unallocated_budget_usd,
                    decision_metrics=session.latest_metrics.decision_metrics,
                    creative_recommendations=draft.creative_recommendations,
                    comparisons=draft.comparisons,
                    evidence_refs=draft.evidence_refs,
                    rationale=draft.rationale,
                )
            except ValidationError as exc:
                errors.append(f"Pydantic CampaignPlanRecord validation error: {exc}")
            else:
                # Ground-truth fact audit of the text (delivery/scope binding, gross vs net, leakage, audio claims)
                from .evaluation.main import audit_rationale_facts

                audit = audit_rationale_facts(self.data_engine, session.req.case_id, candidate)
                for cat in ("evidence", "numerical", "creative", "comparison", "rationale"):
                    errors.extend(f"FACT ERROR: {msg}" for msg in audit[cat])
                errors.extend(
                    f"ALLOCATION MISMATCH: {msg}. If the ad really fails a signed condition, call optimize_budget with "
                    "rules.exclusions=[{ad_id, scope_id}] so the allocation follows; otherwise correct the rationale."
                    for msg in audit["allocation"]
                )
                # Signed CTA/copy conditions are checked against the recorded ad; artwork needs an inspection
                from .evaluation.main import audit_creative_compliance

                compliance = audit_creative_compliance(
                    self.data_engine, session.req.case_id, candidate, session.inspected_ads
                )
                errors.extend(
                    f"COMPLIANCE: {msg}. Exclude it via optimize_budget rules.exclusions or fund a compliant ad."
                    for msg in compliance["allocation"]
                )
                errors.extend(f"COMPLIANCE: {msg}." for msg in compliance["creative"])

        return errors

    def _build_conservative_fallback(
        self,
        session: CaseToolSession,
        unresolved: list[str],
    ) -> CampaignPlanRecord:
        """Build a schema-valid conservative plan when bounded self-correction is exhausted."""
        metrics = session.latest_metrics or calculate_case_metrics(
            self.data_engine, session.req.case_id, as_of=session.as_of, rules=session.latest_rules
        )
        # If optimization never ran or rules remained unresolved, prefer $0 allocation over invalid spend
        if session.latest_optimization is not None and not any("Rule provenance" in u for u in unresolved):
            opt = session.latest_optimization
        else:
            opt = optimize_budget(self.data_engine, session.req.case_id, as_of=session.as_of)
            if unresolved:
                opt = BudgetOptimizationResult(
                    case_id=session.req.case_id,
                    objective=session.req.objective,  # type: ignore[arg-type]
                    budget_usd=session.req.budget_usd,
                    allocations=[],
                    unallocated_budget_usd=session.req.budget_usd,
                    provenance=opt.provenance,
                )

        refs = [
            EvidenceRefRecord(source_id=sid, detail="Retrieved valid evidence at cutoff.")
            for sid in sorted(session.valid_source_ids)[:8]
        ]
        # Completed A/B tests are reported from the deterministic analysis only (no model text)
        comparisons = []
        for ab_id in sorted(session.ab_comparisons_available):
            res = session.analyze_completed_comparison(ab_id)
            if "error" in res:
                continue
            arm_txt = "; ".join(
                f"{a['arm_id']} ({', '.join(a['ads'])}): spend ${a['spend']}, {a['out']} qualifying outcomes, "
                f"primary {a['prim']}, secondary {a['sec']}, meets limit={a['meets']}"
                for a in res["arms"]
            )
            comparisons.append(
                ComparisonRecord(
                    status="analyzed",
                    comparison_id=ab_id,
                    arms=[a["arm_id"] for a in res["arms"]],
                    varied=res["varied"],
                    held_fixed=res["held_fixed"],
                    finding=f"{arm_txt}. {res['note']}",
                )
            )
            refs.extend(EvidenceRefRecord(source_id=d, detail=f"Arm delivery for {ab_id}.") for a in res["arms"] for d in a["delivs"])
        # Unverified draft claims are not repeated in the output
        return CampaignPlanRecord(
            case_id=session.req.case_id,
            allocations=opt.allocations,
            unallocated_budget_usd=opt.unallocated_budget_usd,
            decision_metrics=metrics.decision_metrics,
            creative_recommendations=[],
            comparisons=comparisons,
            evidence_refs=refs,
            rationale=(
                "Conservative fallback plan: the drafted analysis could not be verified against the source records "
                "within the correction limit, so only deterministic tool outputs (metrics, allocation, completed "
                "comparison results) are reported."
            ),
        )

    def _compact_brief_line(self, req: RequestRow, brief_pkt: dict[str, Any]) -> str:
        cached = self._brief_cache.get(req.campaign_id)
        if cached is not None:
            return cached
        parts = [f"Brief({req.campaign_id}): {brief_pkt['title']}", f"qual={brief_pkt['qualifying_outcome_text']}"]
        if brief_pkt.get("testing_allowance_usd") is not None:
            parts.append(f"test_allow=${brief_pkt['testing_allowance_usd']}")
        if brief_pkt.get("decision_deadline_text"):
            parts.append(f"dl={brief_pkt['decision_deadline_text']}")
        line = " | ".join(parts)
        self._brief_cache[req.campaign_id] = line
        return line

    def _build_compact_evidence_packet(
        self,
        req: RequestRow,
        brief_pkt: dict[str, Any],
        scopes_pkt: dict[str, Any],
        perf_pkt: dict[str, Any],
        limits_pkt: dict[str, Any],
        base_metrics_pkt: dict[str, Any],
        base_opt_pkt: dict[str, Any],
        ab_pkts: list[dict[str, Any]] | None = None,
    ) -> str:
        """Build a deduplicated, token-tight as_of-filtered packet preserving all IDs and facts."""
        ab_pkts = ab_pkts or []
        ql = req.question.lower()
        need_funnel = any(k in ql for k in ("funnel", "click", "ctr", "start", "view", "install", "download", "impression"))

        lines: list[str] = [self._compact_brief_line(req, brief_pkt)]

        elig_ids = {s["scope_id"] for s in scopes_pkt["eligible"]}
        elig_parts = []
        for s in scopes_pkt["eligible"]:
            cap_s = f"/cap={s['max_spend_usd']}" if s.get("max_spend_usd") is not None else ""
            elig_parts.append(f"{s['scope_id']}({s.get('region') or s.get('country')}/{s.get('audience')}{cap_s})")
        lines.append("EligScopes: " + ("; ".join(elig_parts) or "none"))

        if scopes_pkt["ineligible"]:
            inelig_parts = [
                f"{s['scope_id']}({s.get('region') or s.get('country')}/{s.get('audience')})"
                for s in scopes_pkt["ineligible"]
            ]
            lines.append("IneligScopes: " + "; ".join(inelig_parts))

        deliv_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
        inelig_delivs: list[str] = []
        for d in perf_pkt["deliveries"]:
            if d["scope_id"] in elig_ids:
                deliv_by_pair.setdefault((d["ad_id"], d["scope_id"]), []).append(d)
            else:
                inelig_delivs.append(
                    f"{d['delivery_id']}@{d['scope_id']}/{d['ad_id']}(out={d.get('out')}[{d.get('out_id')}],sec={d.get('sec')}[{d.get('sec_id')}])"
                )

        # Ads lookup map deduplicated across deliveries
        ads_lines: list[str] = []
        seen_ads: set[str] = set()
        for p in base_metrics_pkt["pairs"]:
            if not p["elig"] or p["ad"] in seen_ads:
                continue
            seen_ads.add(p["ad"])
            ad_obj = self.data_engine.ads.get(p["ad"])
            mtype = self.creative_engine._media_type(ad_obj) if ad_obj else "text_only"
            copy_txt = (ad_obj.ad_copy or "") if ad_obj else ""
            cta_txt = (ad_obj.cta or "") if ad_obj else ""
            ads_lines.append(f"{p['ad']}[{mtype}]: copy={copy_txt!r} CTA={cta_txt!r}")
        if ads_lines:
            lines.append("Ads: " + " | ".join(ads_lines))

        # Eligible pairs compact lines
        lines.append("EligPairs:")
        for p in base_metrics_pkt["pairs"]:
            if not p["elig"]:
                continue
            ds = deliv_by_pair.get((p["ad"], p["scope"]), [])
            nv_s = f" nv/usd={p['nv_per_usd']}" if (req.objective == "net_value" and "nv_per_usd" in p) else ""
            cush_s = f",cush={p['cushion_pct']:+.2f}pp" if p.get("cushion_pct") is not None else ""
            mf_s = f",mf={p['max_tol_fail']}" if p.get("max_tol_fail") is not None else ""
            p1_s = ""
            if p.get("plus1_fail") and p["plus1_fail"].get("new_rate_pct") is not None:
                pf = p["plus1_fail"]
                p1_s = f",+1={pf['new_numerator']}/{pf['denominator']}({pf['new_rate_pct']}%/{pf['meets_limit']})"

            deliv_strs: list[str] = []
            for d in ds:
                d_bits = [f"{d['delivery_id']}(out={d.get('out_id')},sec={d.get('sec_id')}"]
                if p["prim_st"] != "confirmed" and d.get("out_settles"):
                    d_bits.append(f"out_set={d['out_settles']}")
                if p["sec_st"] != "confirmed" and d.get("sec_settles"):
                    d_bits.append(f"sec_set={d['sec_settles']}")
                if d.get("m_def"):
                    d_bits.append(f"def={d['m_def']}")
                if (need_funnel or p["prim_st"] != "confirmed") and d.get("funnel"):
                    f_compact = ",".join(f"{f['event']}:{f['count']}[{f['report_id']}]" for f in d["funnel"])
                    d_bits.append(f"funnel={{{f_compact}}}")
                if d.get("vsegs"):
                    v_compact = ",".join(
                        f"{v['id']}[{v['ms'][0]}-{v['ms'][1]}ms:{v['clicks']}/{v['starts']}]"
                        for v in d["vsegs"]
                    )
                    d_bits.append(f"vsegs=[{v_compact}]")
                deliv_strs.append(" ".join(d_bits) + ")")

            if nv_s and p.get("out") is not None and req.outcome_value_usd is not None:
                # Spell out gross vs net so the rationale never reports gross return as net contribution
                gross = p["out"] * (float(req.outcome_value_usd) - float(req.incentive_cost_usd or 0.0))
                nv_s = f" gross=${gross:g} net=${gross - float(p['spend']):g}{nv_s}"
            sec_raw = ds[0].get("sec") if len(ds) == 1 else None
            sec_frac = f"{sec_raw}," if sec_raw else ""
            lines.append(
                f"- {p['ad']}@{p['scope']}: $={p['spend']} out={p['out']} prim={p['prim']}({p['prim_st']}){nv_s} "
                f"sec={p['sec_pct']}%({sec_frac}{p['sec_st']},meets={p['meets']}{cush_s}{mf_s}{p1_s}) "
                f"delivs=[{';'.join(deliv_strs)}]"
            )

        if inelig_delivs:
            lines.append("IneligDelivs: " + "; ".join(inelig_delivs))
        for ab in ab_pkts:
            # Completed comparisons are mandatory evidence, so they are pre-analyzed (saves a tool round trip)
            arm_strs = [
                f"{a['arm_id']}(ads={','.join(a['ads'])} scopes={','.join(a['scopes'])} delivs={','.join(a['delivs'])} "
                f"$={a['spend']} out={a['out']} prim={a['prim']} sec={a['sec']} meets={a['meets']} "
                f"varied={a['varied']!r} fixed={a['fixed']!r} assign={a['assign']!r})"
                for a in ab.get("arms", [])
            ]
            lines.append(
                f"ABTest {ab.get('comparison_id')}: isolated={ab.get('isolated')} note={ab.get('note')!r} "
                f"varied={ab.get('varied')} held_fixed={ab.get('held_fixed')} "
                f"diff={json.dumps(ab.get('diff'), separators=(',', ':'))} arms=[{'; '.join(arm_strs)}]"
            )
        if limits_pkt["limits"]:
            lim_strs = [
                f"{l['limit_id']}:{l['ad_id']}@{l['scope_id']}(cap={l.get('max_spend_usd')},rem={l.get('remaining_capacity')},reason={l['reason']!r})"
                for l in limits_pkt["limits"]
            ]
            lines.append("AdLimits: " + "; ".join(lim_strs))
            from .evaluation.main import check_creative_compliance, creative_requirements

            comp_strs = []
            for r in creative_requirements(self.data_engine, req.case_id):
                chk = check_creative_compliance(self.data_engine, r)
                bits = []
                if r["cta"]:
                    bits.append(f"CTA '{r['cta']}' {'OK' if chk['cta_ok'] else 'FAIL'}")
                for desc, _t, present in chk["copy"]:
                    bits.append(f"copy '{desc}' {'present' if present else 'absent' if present is False else 'unclear'}")
                if chk["media_ok"] is not None:
                    bits.append(f"no-media {'OK' if chk['media_ok'] else 'FAIL'}")
                if r["visual"]:
                    bits.append("artwork: inspect media")
                if bits:
                    comp_strs.append(f"{r['ad_id']}@{r['scope_id']}[{r['limit_id']}]: " + ", ".join(bits))
            if comp_strs:
                lines.append("SignedChecks (recorded CTA/copy; artwork unverified): " + "; ".join(comp_strs))

        allocs_s = (
            ", ".join(
                f"{i}) {a['ad']}@{a['scope']}:${a['usd']}" for i, a in enumerate(base_opt_pkt["allocations"], 1)
            )
            or "none"
        )
        bind_s = ";".join(base_opt_pkt["binding"]) if base_opt_pkt.get("binding") else "none"
        lines.append(
            f"BaseOpt (booking order = rank order): [{allocs_s}] unalloc=${base_opt_pkt['unallocated_usd']} binding=[{bind_s}]"
        )
        return "\n".join(lines)

    def _select_active_tools(self, session: CaseToolSession, limits_pkt: dict[str, Any]) -> list[dict[str, Any]]:
        """Prune irrelevant tools for the current request while preserving dynamic tool selection."""
        req = session.req
        ql = req.question.lower()
        lim_text = " ".join(str(l.get("reason", "")) for l in limits_pkt.get("limits", [])).lower()
        combined = ql + " " + lim_text

        # Base retrieval and completed A/B analyses are pre-loaded into the evidence packet
        skip_tools = {
            "get_campaign_brief", "get_case_scopes", "query_performance", "get_ad_limits",
            "analyze_completed_comparison",
        }

        has_peer = any(a.ad_source == "peer" for a in self.data_engine.ads_by_campaign.get(req.campaign_id, []))
        peer_kw = any(
            k in combined
            for k in ("peer", "competitor", "benchmark", "creative", "idea", "new ad", "recommend", "test", "opening", "compare")
        )
        if not (has_peer and peer_kw):
            skip_tools.add("get_peer_ad_evidence")

        has_vseg = any(
            v.reported_on <= session.as_of
            for sid in session.case_scope_ids
            for d in self.data_engine.deliveries_by_scope.get(sid, [])
            if d.delivery_date <= session.as_of
            for v in self.data_engine.video_segments_by_delivery.get(d.delivery_id, [])
        )
        if not (has_vseg or any(k in combined for k in ("video", "segment", "timestamp", "playback", "opening", "clip"))):
            skip_tools.add("inspect_video_segment")

        non_text_ads = any(
            self.creative_engine._media_type(a) != "text_only"
            for a in self.data_engine.ads_by_campaign.get(req.campaign_id, [])
            if a.ad_source == "campaign"
        )
        creative_kw = any(
            k in combined
            for k in (
                "creative", "visual", "image", "photo", "carousel", "slide", "video",
                "opening", "scene", "shot", "copy", "cta", "offer", "headline", "product",
                "edit", "recommend", "propose", "test", "compare", "placement", "new ad",
                # keep in sync with the validator's visual-grounding keywords
                "timestamp", "playback", "screenshot", "portion played", "image shows", "viewers saw",
            )
        )
        if not (non_text_ads and (creative_kw or session.ab_comparisons_available or has_vseg)):
            skip_tools.add("inspect_creative")

        if not (session.ab_comparisons_available or any(k in combined for k in ("compare", "comparison", "versus", " vs ", "difference", "differ", "creative", "test"))):
            skip_tools.add("compare_creatives")

        if not any(k in combined for k in ("propose", "test", "experiment", "feasib", "setup", "fee", "allowance", "follow-up", "future", "arm", "deadline")):
            skip_tools.add("calculate_test_feasibility")

        return [t for t in self.tool_schemas if t["function"]["name"] not in skip_tools]

    def run_case(self, case_id: str) -> tuple[CampaignPlanRecord, dict[str, Any]]:
        """Execute the full tool-calling + self-correction pipeline for one case_id."""
        t0 = time.perf_counter()
        req = self.data_engine.get_request(case_id)
        session = CaseToolSession(req, self.data_engine, self.creative_engine)

        # Pre-load compact as_of-filtered base evidence packet
        brief_pkt = session.get_campaign_brief()
        scopes_pkt = session.get_case_scopes()
        perf_pkt = session.query_performance()
        limits_pkt = session.get_ad_limits()
        base_metrics_pkt = session.calculate_metrics()
        base_opt_pkt = session.optimize_budget()
        ab_pkts = [session.analyze_completed_comparison(cid) for cid in session.ab_comparisons_available]

        base_packet = self._build_compact_evidence_packet(
            req=req,
            brief_pkt=brief_pkt,
            scopes_pkt=scopes_pkt,
            perf_pkt=perf_pkt,
            limits_pkt=limits_pkt,
            base_metrics_pkt=base_metrics_pkt,
            base_opt_pkt=base_opt_pkt,
            ab_pkts=ab_pkts,
        )

        user_msg = (
            f"Case: {req.case_id} | Campaign: {req.campaign_id} | as_of: {req.as_of} | deadline: {req.decision_deadline} | "
            f"budget: ${req.budget_usd} | obj: {req.objective} | event: {req.success_event} | "
            f"val: {req.outcome_value_usd} | inc: {req.incentive_cost_usd} | "
            f"sec: {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%\n"
            f"Question: {req.question}\n"
            f"{base_packet}"
        )
        if req.objective == "net_value" and req.outcome_value_usd is None:
            user_msg += (
                "\nNOTE: val=None, so BaseOpt cannot value outcomes. Apply the stated per-ad contribution terms "
                "(or reservations) via optimize_budget(rules); rank by its net per $ result, not by per-unit value."
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

        trace_events: list[dict[str, Any]] = []
        models_used: list[str] = []
        llm_calls = 0
        total_in_tok = 0
        total_out_tok = 0
        total_cost = 0.0
        corrections_used = 0
        draft: AgentDraftOutput | None = None
        last_validation_errors: list[str] = []
        pending_draft_idx: int | None = None

        model_tier = self.select_model_tier(session)
        active_tools = self._select_active_tools(session, limits_pkt)

        for step in range(self.max_tool_steps):
            resp = self.llm.chat(
                messages=messages,
                tools=active_tools or None,
                response_format=None,
                tier=model_tier,  # type: ignore[arg-type]
                # 950 truncated complex final JSON (A/B + proposed test + creative recs) in live runs
                max_tokens=2048,
                trace_tag=f"{case_id}_step_{step}",
            )
            llm_calls += 1
            total_in_tok += resp.input_tokens
            total_out_tok += resp.output_tokens
            total_cost += resp.estimated_cost_usd
            tag_m = f"{resp.provider}:{resp.model}"
            if tag_m not in models_used:
                models_used.append(tag_m)

            if resp.tool_calls:
                messages.append(resp.raw_message)
                pending_draft_idx = None
                for tc in resp.tool_calls:
                    result_json = session.dispatch(tc.name, tc.arguments_json)
                    trace_events.append(
                        {
                            "step": step,
                            "type": "tool_call",
                            "tool": tc.name,
                            "args": json.loads(tc.arguments_json or "{}"),
                            "result_preview": result_json[:400],
                        }
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": tc.name,
                            "content": result_json,
                        }
                    )
                continue

            # Replace any prior failed JSON draft + error prompt so history stays compact
            if pending_draft_idx is not None:
                del messages[pending_draft_idx:]
                pending_draft_idx = None

            # No tool calls -> parse final JSON draft and run bounded self-correction checks
            raw_text = (resp.content or "").strip()
            # Strip accidental markdown code fence if model added one
            if raw_text.startswith("```"):
                raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.DOTALL).strip()

            repairs: list[str] = []
            try:
                # strict=False: models sometimes emit raw newlines inside JSON strings
                parsed_json = json.loads(raw_text, strict=False)
                if isinstance(parsed_json, dict):
                    repairs = self._repair_raw_draft(session, parsed_json)
                draft = AgentDraftOutput.model_validate(parsed_json)
                last_validation_errors = self._validate_candidate(session, draft)
            except Exception as exc:
                draft = None
                last_validation_errors = [f"Output JSON parse/schema error: {sanitize_error_text(str(exc))}"]

            trace_events.append(
                {
                    "step": step,
                    "type": "validation",
                    "ok": len(last_validation_errors) == 0,
                    "deterministic_repairs": repairs,
                    "errors": last_validation_errors,
                }
            )

            if not last_validation_errors and draft is not None:
                assert session.latest_optimization is not None and session.latest_metrics is not None
                plan = CampaignPlanRecord(
                    case_id=req.case_id,
                    allocations=session.latest_optimization.allocations,
                    unallocated_budget_usd=session.latest_optimization.unallocated_budget_usd,
                    decision_metrics=session.latest_metrics.decision_metrics,
                    creative_recommendations=draft.creative_recommendations,
                    comparisons=draft.comparisons,
                    evidence_refs=draft.evidence_refs,
                    rationale=draft.rationale,
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return plan, {
                    "case_id": case_id,
                    "as_of": req.as_of,
                    "status": "ok",
                    "models_used": models_used,
                    "steps": step + 1,
                    "corrections_used": corrections_used,
                    "llm_calls": llm_calls,
                    "tool_calls": session.called_tools,
                    "input_tokens": total_in_tok,
                    "output_tokens": total_out_tok,
                    "estimated_cost_usd": round(total_cost, 6),
                    "latency_ms": elapsed_ms,
                    "events": trace_events,
                }

            if corrections_used >= self.max_correction_attempts:
                break

            corrections_used += 1
            pending_draft_idx = len(messages)
            messages.append(resp.raw_message)
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Fix ONLY these errors (call any missing tools or return corrected JSON):\n- "
                        + "\n- ".join(last_validation_errors)
                    ),
                }
            )

        # Conservative fallback if max steps or correction limit hit
        fallback_plan = self._build_conservative_fallback(session, last_validation_errors)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return fallback_plan, {
            "case_id": case_id,
            "as_of": req.as_of,
            "status": "conservative_fallback",
            "models_used": models_used,
            "steps": len(trace_events),
            "corrections_used": corrections_used,
            "llm_calls": llm_calls,
            "tool_calls": session.called_tools,
            "input_tokens": total_in_tok,
            "output_tokens": total_out_tok,
            "estimated_cost_usd": round(total_cost, 6),
            "latency_ms": elapsed_ms,
            "unresolved_errors": last_validation_errors,
            "events": trace_events,
        }

