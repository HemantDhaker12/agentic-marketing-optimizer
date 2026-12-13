"""Pydantic schemas for official output contract, typed business rules, and tool responses."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

OUTPUT_COLUMNS: list[str] = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
SecondaryOperator = Literal["<=", ">="]
ObjectiveType = Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"]


# ---------------------------------------------------------------------------
# Official output.csv row models (aligned with dataset/output_json.md)
# ---------------------------------------------------------------------------


class ScopeRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scope_id: str


class AllocationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float = Field(ge=0)


class PrimaryMetricRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: ObjectiveType | str
    value: float | int | None
    unit: Literal["USD", "count"] | str
    status: MetricStatus


class SecondaryMetricRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    value: float | None
    unit: Literal["percent"] | str
    status: MetricStatus
    operator: SecondaryOperator
    limit: float
    meets_limit: bool | None
    numerator: int | None = None
    denominator: int | None = None


class DecisionMetricRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ad_variant_id: str
    scope: ScopeRef
    spend_usd: float | None = None
    qualifying_outcomes: int | None = None
    primary: PrimaryMetricRecord
    secondary: SecondaryMetricRecord

    def to_output_dict(self, include_counts: bool = True) -> dict[str, Any]:
        d: dict[str, Any] = {
            "ad_variant_id": self.ad_variant_id,
            "scope": {"scope_id": self.scope.scope_id},
        }
        if include_counts and self.spend_usd is not None:
            d["spend_usd"] = self.spend_usd
        if include_counts and self.qualifying_outcomes is not None:
            d["qualifying_outcomes"] = self.qualifying_outcomes
        d["primary"] = self.primary.model_dump()
        sec_dump = self.secondary.model_dump(exclude_none=False)
        if self.secondary.numerator is None:
            sec_dump.pop("numerator", None)
        if self.secondary.denominator is None:
            sec_dump.pop("denominator", None)
        d["secondary"] = sec_dump
        return d


class CreativeRecommendationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ad_variant_id: str | None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None

    def to_output_dict(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True) | {"ad_variant_id": self.ad_variant_id}


class ComparisonRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["analyzed", "proposed"]
    comparison_id: str | None = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | None = None
    available_for_test_usd: float | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None

    @model_validator(mode="after")
    def _validate_by_status(self) -> "ComparisonRecord":
        if self.status == "analyzed":
            if not self.comparison_id:
                raise ValueError("analyzed comparison must include comparison_id")
            if not self.finding:
                raise ValueError("analyzed comparison must include finding")
        else:
            if self.comparison_id is not None:
                raise ValueError("proposed comparison must set comparison_id to None")
            if not self.decision_rule:
                raise ValueError("proposed comparison must include decision_rule")
        return self

    def to_output_dict(self) -> dict[str, Any]:
        base = {
            "status": self.status,
            "comparison_id": self.comparison_id,
            "arms": self.arms,
            "varied": self.varied,
            "held_fixed": self.held_fixed,
        }
        optional = self.model_dump(
            exclude={"status", "comparison_id", "arms", "varied", "held_fixed"},
            exclude_none=True,
        )
        return base | optional


class EvidenceRefRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_id: str
    detail: str


class CampaignPlanRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str
    allocations: list[AllocationRecord] = Field(default_factory=list)
    unallocated_budget_usd: float | int
    decision_metrics: list[DecisionMetricRecord] = Field(default_factory=list)
    creative_recommendations: list[CreativeRecommendationRecord] = Field(default_factory=list)
    comparisons: list[ComparisonRecord] = Field(default_factory=list)
    evidence_refs: list[EvidenceRefRecord] = Field(default_factory=list)
    rationale: str

    def to_csv_row(self, include_metric_counts: bool = True) -> dict[str, Any]:
        """Serialize into an exact output.csv row dict with compact single-line JSON."""
        return {
            "case_id": self.case_id,
            "allocations_json": json.dumps(
                [a.model_dump() for a in self.allocations], separators=(",", ":"), ensure_ascii=False
            ),
            "unallocated_budget_usd": _format_number(self.unallocated_budget_usd),
            "decision_metrics_json": json.dumps(
                [m.to_output_dict(include_counts=include_metric_counts) for m in self.decision_metrics],
                separators=(",", ":"),
                ensure_ascii=False,
            ),
            "creative_recommendations_json": json.dumps(
                [c.to_output_dict() for c in self.creative_recommendations],
                separators=(",", ":"),
                ensure_ascii=False,
            ),
            "comparisons_json": json.dumps(
                [c.to_output_dict() for c in self.comparisons],
                separators=(",", ":"),
                ensure_ascii=False,
            ),
            "evidence_refs_json": json.dumps(
                [e.model_dump() for e in self.evidence_refs], separators=(",", ":"), ensure_ascii=False
            ),
            # Single-line cell: collapse any line breaks/whitespace runs the model emitted
            "rationale": " ".join(self.rationale.split()),
        }


def _format_number(val: float | int) -> float | int:
    if isinstance(val, int):
        return val
    rounded = round(float(val), 2)
    if rounded.is_integer():
        return int(rounded)
    return rounded


# ---------------------------------------------------------------------------
# Typed structured business rules (populated by LLM in Phase 3, never regex)
# ---------------------------------------------------------------------------


class ContributionTermRule(BaseModel):
    """Per-ad or global contribution/incentive override from signed terms."""

    model_config = ConfigDict(extra="forbid")
    ad_id: str | None = None
    scope_id: str | None = None
    contribution_usd: float = Field(ge=0)
    incentive_cost_usd: float | None = Field(default=None, ge=0)
    source_id: str | None = None


class IndivisibleReservationRule(BaseModel):
    """Defines a full-budget, indivisible booking block option."""

    model_config = ConfigDict(extra="forbid")
    ad_id: str
    scope_id: str
    quoted_budget_usd: float = Field(gt=0)
    contribution_per_outcome_usd: float | None = None
    incentive_cost_usd: float | None = None
    source_id: str | None = None


class AdExclusionRule(BaseModel):
    """Explicit exclusion of an (ad_id, scope_id) pair based on creative/policy check."""

    model_config = ConfigDict(extra="forbid")
    ad_id: str
    scope_id: str | None = None
    reason: str
    source_id: str | None = None


class TestSpecRule(BaseModel):
    """Structured A/B test feasibility parameters extracted from evidence."""

    model_config = ConfigDict(extra="forbid")
    arms: int = Field(default=2, ge=2)
    media_per_arm_usd: float | None = Field(default=None, ge=0)
    one_time_fee_usd: float = Field(default=0.0, ge=0)
    start_date: str | None = None
    target_per_arm: int | None = Field(default=None, gt=0)
    daily_capacity_per_arm: int | None = Field(default=None, gt=0)
    review_delay_days: int | None = Field(default=None, ge=0)
    result_deadline: str | None = None
    source_ids: list[str] = Field(default_factory=list)


class StructuredBusinessRules(BaseModel):
    """Typed rules container passed into optimizer / feasibility tools."""

    model_config = ConfigDict(extra="forbid")
    indivisible_mode: bool = False
    max_indivisible_selections: int = Field(default=1, ge=1)
    indivisible_reservations: list[IndivisibleReservationRule] = Field(default_factory=list)
    contribution_terms: list[ContributionTermRule] = Field(default_factory=list)
    exclusions: list[AdExclusionRule] = Field(default_factory=list)
    preferred_scope_ids: list[str] = Field(default_factory=list)
    require_positive_net_value: bool = True
    test_spec: TestSpecRule | None = None


# ---------------------------------------------------------------------------
# Typed tool response models (native function-calling ready)
# ---------------------------------------------------------------------------


class ToolProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")
    as_of: str
    source_ids: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class BriefResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    campaign_id: str
    brief_path: str
    title: str
    summary: str
    primary_metric_text: str
    qualifying_outcome_text: str
    total_budget_usd: float | None = None
    testing_allowance_usd: float | None = None
    decision_deadline_text: str = ""
    raw_markdown: str
    provenance: ToolProvenance


class ScopeInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scope_id: str
    case_id: str | None
    country: str
    region: str | None
    audience: str
    platform: str
    channel: str
    device: str | None
    os: str | None
    language: str | None
    age_band: str | None
    eligible: int | None
    max_spend_usd: float | None


class CaseScopesResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str
    eligible_scopes: list[ScopeInfo]
    ineligible_scopes: list[ScopeInfo]
    peer_scopes: list[ScopeInfo] = Field(default_factory=list)
    provenance: ToolProvenance


class AdLimitSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: float | None
    remaining_capacity: int | None
    effective_on: str
    reported_on: str
    reason: str


class AdLimitsResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str
    limits: list[AdLimitSnapshot]
    filtered_future_count: int = 0
    provenance: ToolProvenance


class DeliveryPerformanceSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")
    delivery_id: str
    scope_id: str
    ad_id: str
    ad_source: Literal["campaign", "peer"]
    brand: str
    ad_copy: str | None
    cta: str | None
    media_paths: list[str]
    delivery_date: str
    impressions: int
    clicks: int
    interactions: int | None
    video_starts: int | None
    spend_usd: float
    outcome_report_id: str | None = None
    outcome_event: str | None = None
    outcome_count: int | None = None
    outcome_status: MetricStatus
    outcome_reported_on: str | None = None
    outcome_settles_on: str | None = None
    measurement_definition: str | None = None
    funnel_events: list[dict[str, Any]] = Field(default_factory=list)
    secondary_report_id: str | None = None
    secondary_metric: str | None = None
    secondary_numerator: int | None = None
    secondary_denominator: int | None = None
    secondary_window_days: int | None = None
    secondary_status: MetricStatus
    secondary_reported_on: str | None = None
    secondary_settles_on: str | None = None
    video_segments: list[dict[str, Any]] = Field(default_factory=list)


class PerformanceQueryResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str
    client_deliveries: list[DeliveryPerformanceSnapshot]
    peer_deliveries: list[DeliveryPerformanceSnapshot] = Field(default_factory=list)
    filtered_future_reports_count: int = 0
    provenance: ToolProvenance


class MetricCalculationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str
    decision_metrics: list[DecisionMetricRecord]
    pair_details: list[dict[str, Any]] = Field(default_factory=list)
    provenance: ToolProvenance


class ArmMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")
    arm_id: str
    delivery_ids: list[str]
    ad_ids: list[str]
    scope_ids: list[str]
    spend_usd: float
    qualifying_outcomes: int | None
    outcome_status: MetricStatus
    primary_value: float | int | None
    primary_unit: str
    secondary_numerator: int | None
    secondary_denominator: int | None
    secondary_value: float | None
    secondary_status: MetricStatus
    meets_secondary_limit: bool | None
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str


class CompletedComparisonResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    comparison_id: str
    arms: list[ArmMetrics]
    varied: list[str]
    held_fixed: list[str]
    supports_isolated_attribution: bool | None
    attribution_notes: str
    primary_difference_abs: float | None = None
    primary_relative_change_pct: float | None = None
    provenance: ToolProvenance


class TestFeasibilityResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    arms: int
    media_per_arm_usd: float | None
    one_time_fee_usd: float
    estimated_cost_usd: float | None
    available_for_test_usd: float
    fits_budget: bool | None
    budget_balance_after_test_usd: float | None
    start_date: str | None
    delivery_days: int | None
    review_delay_days: int | None
    expected_result_date: str | None
    result_deadline: str | None
    fits_deadline: bool | None
    missing_parameters: list[str] = Field(default_factory=list)
    provenance: ToolProvenance


class BudgetOptimizationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    case_id: str
    objective: ObjectiveType
    budget_usd: float
    allocations: list[AllocationRecord]
    unallocated_budget_usd: float | int
    rejected_candidates: list[dict[str, Any]] = Field(default_factory=list)
    binding_constraints: list[str] = Field(default_factory=list)
    provenance: ToolProvenance
