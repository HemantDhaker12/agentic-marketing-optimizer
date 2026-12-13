"""Typed tool interfaces ready for direct invocation and Phase 3 LLM function calling."""

from __future__ import annotations

from typing import Any

from .comparison_tools import analyze_completed_comparison as _analyze_completed_comparison
from .comparison_tools import calculate_test_feasibility as _calculate_test_feasibility
from .data_engine import DataEngine
from .metric_engine import calculate_case_metrics as _calculate_case_metrics
from .optimizer import optimize_budget as _optimize_budget
from .schemas import (
    AdLimitsResult,
    BriefResult,
    BudgetOptimizationResult,
    CaseScopesResult,
    CompletedComparisonResult,
    MetricCalculationResult,
    PerformanceQueryResult,
    StructuredBusinessRules,
    TestFeasibilityResult,
    TestSpecRule,
)


class CampaignToolkit:
    """Stateful wrapper binding a DataEngine to the 8 typed analytical tools."""

    def __init__(self, engine: DataEngine) -> None:
        self.engine = engine

    def get_campaign_brief(self, campaign_id: str, as_of: str) -> BriefResult:
        return self.engine.get_campaign_brief(campaign_id=campaign_id, as_of=as_of)

    def get_case_scopes(
        self,
        case_id: str,
        as_of: str,
        include_peer_scopes: bool = False,
    ) -> CaseScopesResult:
        return self.engine.get_case_scopes(
            case_id=case_id,
            as_of=as_of,
            include_peer_scopes=include_peer_scopes,
        )

    def query_performance(
        self,
        case_id: str,
        as_of: str | None = None,
        success_event: str | None = None,
        secondary_metric: str | None = None,
        include_ineligible: bool = True,
        include_peer_ads: bool = False,
    ) -> PerformanceQueryResult:
        return self.engine.query_performance(
            case_id=case_id,
            as_of=as_of,
            success_event=success_event,
            secondary_metric=secondary_metric,
            include_ineligible=include_ineligible,
            include_peer_ads=include_peer_ads,
        )

    def get_ad_limits(self, case_id: str, as_of: str) -> AdLimitsResult:
        return self.engine.get_ad_limits(case_id=case_id, as_of=as_of)

    def calculate_metrics(
        self,
        case_id: str,
        as_of: str | None = None,
        rules: StructuredBusinessRules | None = None,
    ) -> MetricCalculationResult:
        return _calculate_case_metrics(
            engine=self.engine,
            case_id=case_id,
            as_of=as_of,
            rules=rules,
        )

    def analyze_completed_comparison(
        self,
        comparison_id: str,
        as_of: str,
        success_event: str,
        secondary_metric: str,
        secondary_operator: str,
        secondary_limit_pct: float,
        objective: str = "cost_per_outcome",
        outcome_value_usd: float | None = None,
        incentive_cost_usd: float = 0.0,
    ) -> CompletedComparisonResult:
        return _analyze_completed_comparison(
            engine=self.engine,
            comparison_id=comparison_id,
            as_of=as_of,
            success_event=success_event,
            secondary_metric=secondary_metric,
            secondary_operator=secondary_operator,
            secondary_limit_pct=secondary_limit_pct,
            objective=objective,
            outcome_value_usd=outcome_value_usd,
            incentive_cost_usd=incentive_cost_usd,
        )

    def calculate_test_feasibility(
        self,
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
        return _calculate_test_feasibility(
            available_for_test_usd=available_for_test_usd,
            as_of=as_of,
            spec=spec,
            arms=arms,
            media_per_arm_usd=media_per_arm_usd,
            one_time_fee_usd=one_time_fee_usd,
            start_date=start_date,
            target_per_arm=target_per_arm,
            daily_capacity_per_arm=daily_capacity_per_arm,
            review_delay_days=review_delay_days,
            result_deadline=result_deadline,
            source_ids=source_ids,
        )

    def optimize_budget(
        self,
        case_id: str,
        as_of: str | None = None,
        rules: StructuredBusinessRules | None = None,
    ) -> BudgetOptimizationResult:
        return _optimize_budget(
            engine=self.engine,
            case_id=case_id,
            as_of=as_of,
            rules=rules,
        )


def get_openai_tool_schemas() -> list[dict[str, Any]]:
    """Return JSON-Schema function definitions for native OpenAI/LLM tool calling in Phase 3."""
    return [
        {
            "type": "function",
            "function": {
                "name": "get_campaign_brief",
                "description": "Retrieve the campaign brief markdown summary, qualifying outcome definition, total budget, and deadline.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "campaign_id": {"type": "string"},
                        "as_of": {"type": "string", "description": "ISO date cutoff YYYY-MM-DD"},
                    },
                    "required": ["campaign_id", "as_of"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_case_scopes",
                "description": "Retrieve eligible, ineligible, and optional peer scopes for a case.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "case_id": {"type": "string"},
                        "as_of": {"type": "string"},
                        "include_peer_scopes": {"type": "boolean", "default": False},
                    },
                    "required": ["case_id", "as_of"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "query_performance",
                "description": "Query delivery, outcome, secondary, funnel, and video segment snapshots visible on or before as_of.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "case_id": {"type": "string"},
                        "as_of": {"type": "string"},
                        "include_ineligible": {"type": "boolean", "default": True},
                        "include_peer_ads": {"type": "boolean", "default": False},
                    },
                    "required": ["case_id"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_ad_limits",
                "description": "Retrieve the latest ad_limits effective and reported on or before as_of.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "case_id": {"type": "string"},
                        "as_of": {"type": "string"},
                    },
                    "required": ["case_id", "as_of"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "calculate_metrics",
                "description": "Deterministically calculate primary and secondary metrics, limit compliance, and cushions per eligible (ad_id, scope_id).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "case_id": {"type": "string"},
                        "as_of": {"type": "string"},
                        "rules": StructuredBusinessRules.model_json_schema(),
                    },
                    "required": ["case_id"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "analyze_completed_comparison",
                "description": "Analyze a completed A/B test visible by as_of, pooling multi-delivery arms and assessing isolated attribution.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "comparison_id": {"type": "string"},
                        "as_of": {"type": "string"},
                        "success_event": {"type": "string"},
                        "secondary_metric": {"type": "string"},
                        "secondary_operator": {"type": "string", "enum": ["<=", ">="]},
                        "secondary_limit_pct": {"type": "number"},
                        "objective": {
                            "type": "string",
                            "enum": ["cost_per_outcome", "net_value", "max_confirmed_outcomes"],
                        },
                        "outcome_value_usd": {"type": ["number", "null"]},
                        "incentive_cost_usd": {"type": "number", "default": 0.0},
                    },
                    "required": [
                        "comparison_id",
                        "as_of",
                        "success_event",
                        "secondary_metric",
                        "secondary_operator",
                        "secondary_limit_pct",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "calculate_test_feasibility",
                "description": "Check whether a proposed A/B test fits the unallocated rollout budget and result deadline.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "available_for_test_usd": {"type": "number"},
                        "as_of": {"type": "string"},
                        "spec": TestSpecRule.model_json_schema(),
                    },
                    "required": ["available_for_test_usd", "as_of"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "optimize_budget",
                "description": "Solve objective-specific constrained budget allocation over eligible, compliant candidates.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "case_id": {"type": "string"},
                        "as_of": {"type": "string"},
                        "rules": StructuredBusinessRules.model_json_schema(),
                    },
                    "required": ["case_id"],
                    "additionalProperties": False,
                },
            },
        },
    ]

