"""Deterministic Data & Evidence Engine with strict as_of temporal isolation."""

from __future__ import annotations

import csv
import glob
import os
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .schemas import (
    AdLimitSnapshot,
    AdLimitsResult,
    BriefResult,
    CaseScopesResult,
    DeliveryPerformanceSnapshot,
    MetricStatus,
    PerformanceQueryResult,
    ScopeInfo,
    ToolProvenance,
)


@dataclass(frozen=True)
class RequestRow:
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float
    objective: str
    success_event: str
    outcome_value_usd: float | None
    incentive_cost_usd: float | None
    secondary_metric: str
    secondary_operator: str
    secondary_limit_pct: float


@dataclass(frozen=True)
class AdRow:
    ad_id: str
    campaign_id: str
    ad_copy: str | None
    cta: str | None
    media_paths: tuple[str, ...]
    ad_source: Literal["campaign", "peer"]
    brand: str


@dataclass(frozen=True)
class DeliveryRow:
    delivery_id: str
    scope_id: str
    delivery_date: str
    impressions: int
    clicks: int
    interactions: int | None
    video_starts: int | None
    spend_usd: float
    ad_id: str


@dataclass(frozen=True)
class OutcomeReportRow:
    report_id: str
    delivery_id: str
    event: str
    stage: Literal["funnel", "outcome"]
    count: int | None
    reported_on: str
    settles_on: str | None
    measurement_definition: str | None


@dataclass(frozen=True)
class SecondaryReportRow:
    report_id: str
    delivery_id: str
    metric: str
    numerator: int | None
    denominator: int | None
    window_days: int
    reported_on: str
    settles_on: str | None


@dataclass(frozen=True)
class AbTestRow:
    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str


@dataclass(frozen=True)
class VideoSegmentRow:
    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: int | None
    reported_on: str


def _parse_optional_float(val: str | None) -> float | None:
    if val is None or val.strip() == "":
        return None
    return float(val)


def _split_media_paths(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(p.strip() for p in raw.splitlines() if p.strip())


def _parse_brief_markdown(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    title = ""
    campaign_id = ""
    summary_lines: list[str] = []
    primary_metric_text = ""
    qualifying_outcome_text = ""
    total_budget_usd: float | None = None
    testing_allowance_usd: float | None = None
    decision_deadline_text = ""

    section = ""
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("# ") and not title:
            title = stripped[2:].strip()
            continue
        if stripped.startswith("## "):
            section = stripped[3:].strip().lower()
            continue
        m_cid = re.search(r"\*\*Campaign ID\*\*\s*`([^`]+)`", stripped)
        if m_cid:
            campaign_id = m_cid.group(1)
            continue
        if section == "what the campaign is about":
            summary_lines.append(stripped)
        elif section == "success criteria":
            if "**Primary metric**" in stripped:
                primary_metric_text = stripped.split("**Primary metric**", 1)[1].strip()
            elif "**Qualifying outcome**" in stripped:
                qualifying_outcome_text = stripped.split("**Qualifying outcome**", 1)[1].strip()
        elif section == "budget":
            if "**Total budget**" in stripped:
                m_b = re.search(r"USD\s*([0-9]+(?:\.[0-9]+)?)", stripped)
                if m_b:
                    total_budget_usd = float(m_b.group(1))
            elif "**Testing allowance**" in stripped:
                m_t = re.search(r"USD\s*([0-9]+(?:\.[0-9]+)?)", stripped)
                if m_t:
                    testing_allowance_usd = float(m_t.group(1))
            elif "**Decision deadline**" in stripped:
                decision_deadline_text = stripped.split("**Decision deadline**", 1)[1].strip()

    return {
        "campaign_id": campaign_id,
        "brief_path": str(path).replace("\\", "/"),
        "title": title,
        "summary": " ".join(summary_lines),
        "primary_metric_text": primary_metric_text,
        "qualifying_outcome_text": qualifying_outcome_text,
        "total_budget_usd": total_budget_usd,
        "testing_allowance_usd": testing_allowance_usd,
        "decision_deadline_text": decision_deadline_text,
        "raw_markdown": raw,
    }


class DataEngine:
    """Indexed, read-only evidence engine enforcing strict as_of cutoffs."""

    def __init__(self, dataset_dir: str | Path = "dataset") -> None:
        self.dataset_dir = Path(dataset_dir)
        self.scored_requests: dict[str, RequestRow] = {}
        self.sample_requests: dict[str, RequestRow] = {}
        self.all_requests: dict[str, RequestRow] = {}

        self.briefs: dict[str, dict[str, Any]] = {}
        self.ads: dict[str, AdRow] = {}
        self.ads_by_campaign: dict[str, list[AdRow]] = defaultdict(list)

        self.scopes: dict[str, ScopeInfo] = {}
        self.scopes_by_case: dict[str, list[ScopeInfo]] = defaultdict(list)
        self.peer_scopes: list[ScopeInfo] = []

        self.deliveries: dict[str, DeliveryRow] = {}
        self.deliveries_by_scope: dict[str, list[DeliveryRow]] = defaultdict(list)
        self.deliveries_by_ad: dict[str, list[DeliveryRow]] = defaultdict(list)

        self.outcomes_by_delivery: dict[str, list[OutcomeReportRow]] = defaultdict(list)
        self.outcome_by_id: dict[str, OutcomeReportRow] = {}

        self.secondaries_by_delivery: dict[str, list[SecondaryReportRow]] = defaultdict(list)
        self.secondary_by_id: dict[str, SecondaryReportRow] = {}

        self.limits_by_scope_ad: dict[tuple[str, str], list[AdLimitSnapshot]] = defaultdict(list)
        self.limits_by_scope: dict[str, list[AdLimitSnapshot]] = defaultdict(list)
        self.limit_by_id: dict[str, AdLimitSnapshot] = {}

        self.ab_rows_by_comparison: dict[str, list[AbTestRow]] = defaultdict(list)
        self.ab_rows_by_delivery: dict[str, list[AbTestRow]] = defaultdict(list)

        self.video_segments_by_delivery: dict[str, list[VideoSegmentRow]] = defaultdict(list)

        self._load_all()

    def _load_csv_requests(self, filename: str) -> dict[str, RequestRow]:
        out: dict[str, RequestRow] = {}
        path = self.dataset_dir / filename
        if not path.exists():
            return out
        with path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                req = RequestRow(
                    case_id=row["case_id"],
                    campaign_id=row["campaign_id"],
                    question=row["question"],
                    as_of=row["as_of"],
                    decision_deadline=row["decision_deadline"],
                    budget_usd=float(row["budget_usd"]),
                    objective=row["objective"],
                    success_event=row["success_event"],
                    outcome_value_usd=_parse_optional_float(row.get("outcome_value_usd")),
                    incentive_cost_usd=_parse_optional_float(row.get("incentive_cost_usd")),
                    secondary_metric=row["secondary_metric"],
                    secondary_operator=row["secondary_operator"],
                    secondary_limit_pct=float(row["secondary_limit_pct"]),
                )
                out[req.case_id] = req
        return out

    def _connect_ro(self, db_name: str) -> sqlite3.Connection:
        db_path = (self.dataset_dir / db_name).resolve()
        return sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)

    def _load_all(self) -> None:
        self.scored_requests = self._load_csv_requests("marketing_requests.csv")
        self.sample_requests = self._load_csv_requests("sample_marketing_requests.csv")
        self.all_requests = {**self.scored_requests, **self.sample_requests}

        for bpath_str in sorted(glob.glob(str(self.dataset_dir / "campaign_briefs" / "*.md"))):
            parsed = _parse_brief_markdown(Path(bpath_str))
            if parsed["campaign_id"]:
                self.briefs[parsed["campaign_id"]] = parsed

        with self._connect_ro("ads.sqlite") as conn:
            for row in conn.execute(
                "SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand FROM ads"
            ):
                ad = AdRow(
                    ad_id=row[0],
                    campaign_id=row[1],
                    ad_copy=row[2],
                    cta=row[3],
                    media_paths=_split_media_paths(row[4]),
                    ad_source=row[5],
                    brand=row[6],
                )
                self.ads[ad.ad_id] = ad
                self.ads_by_campaign[ad.campaign_id].append(ad)

        with self._connect_ro("case_scopes.sqlite") as conn:
            for row in conn.execute(
                """
                SELECT scope_id, case_id, country, region, audience, platform, channel,
                       device, os, language, age_band, eligible, max_spend_usd
                FROM case_scopes
                """
            ):
                sc = ScopeInfo(
                    scope_id=row[0],
                    case_id=row[1],
                    country=row[2],
                    region=row[3],
                    audience=row[4],
                    platform=row[5],
                    channel=row[6],
                    device=row[7],
                    os=row[8],
                    language=row[9],
                    age_band=row[10],
                    eligible=row[11],
                    max_spend_usd=row[12],
                )
                self.scopes[sc.scope_id] = sc
                if sc.case_id is not None:
                    self.scopes_by_case[sc.case_id].append(sc)
                else:
                    self.peer_scopes.append(sc)

        with self._connect_ro("delivery_report.sqlite") as conn:
            for row in conn.execute(
                """
                SELECT delivery_id, scope_id, delivery_date, impressions, clicks,
                       interactions, video_starts, spend_usd, ad_id
                FROM delivery_report
                """
            ):
                d = DeliveryRow(
                    delivery_id=row[0],
                    scope_id=row[1],
                    delivery_date=row[2],
                    impressions=row[3],
                    clicks=row[4],
                    interactions=row[5],
                    video_starts=row[6],
                    spend_usd=float(row[7]),
                    ad_id=row[8],
                )
                self.deliveries[d.delivery_id] = d
                self.deliveries_by_scope[d.scope_id].append(d)
                self.deliveries_by_ad[d.ad_id].append(d)

        with self._connect_ro("outcome_reports.sqlite") as conn:
            for row in conn.execute(
                """
                SELECT report_id, delivery_id, event, stage, count, reported_on,
                       settles_on, measurement_definition
                FROM outcome_reports
                """
            ):
                o = OutcomeReportRow(
                    report_id=row[0],
                    delivery_id=row[1],
                    event=row[2],
                    stage=row[3],
                    count=row[4],
                    reported_on=row[5],
                    settles_on=row[6],
                    measurement_definition=row[7],
                )
                self.outcome_by_id[o.report_id] = o
                self.outcomes_by_delivery[o.delivery_id].append(o)

        with self._connect_ro("secondary_reports.sqlite") as conn:
            for row in conn.execute(
                """
                SELECT report_id, delivery_id, metric, numerator, denominator,
                       window_days, reported_on, settles_on
                FROM secondary_reports
                """
            ):
                s = SecondaryReportRow(
                    report_id=row[0],
                    delivery_id=row[1],
                    metric=row[2],
                    numerator=row[3],
                    denominator=row[4],
                    window_days=row[5],
                    reported_on=row[6],
                    settles_on=row[7],
                )
                self.secondary_by_id[s.report_id] = s
                self.secondaries_by_delivery[s.delivery_id].append(s)

        with self._connect_ro("ad_limits.sqlite") as conn:
            for row in conn.execute(
                """
                SELECT limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity,
                       effective_on, reported_on, reason
                FROM ad_limits
                """
            ):
                lim = AdLimitSnapshot(
                    limit_id=row[0],
                    scope_id=row[1],
                    ad_id=row[2],
                    max_spend_usd=float(row[3]) if row[3] is not None else None,
                    remaining_capacity=row[4],
                    effective_on=row[5],
                    reported_on=row[6],
                    reason=row[7],
                )
                self.limit_by_id[lim.limit_id] = lim
                self.limits_by_scope_ad[(lim.scope_id, lim.ad_id)].append(lim)
                self.limits_by_scope[lim.scope_id].append(lim)

        with self._connect_ro("ab_tests.sqlite") as conn:
            for row in conn.execute(
                """
                SELECT comparison_id, arm_id, delivery_id, assignment_method,
                       changed_element, held_fixed, reported_on
                FROM ab_tests
                """
            ):
                ab = AbTestRow(
                    comparison_id=row[0],
                    arm_id=row[1],
                    delivery_id=row[2],
                    assignment_method=row[3],
                    changed_element=row[4],
                    held_fixed=row[5],
                    reported_on=row[6],
                )
                self.ab_rows_by_comparison[ab.comparison_id].append(ab)
                self.ab_rows_by_delivery[ab.delivery_id].append(ab)

        with self._connect_ro("video_segment_metrics.sqlite") as conn:
            for row in conn.execute(
                """
                SELECT segment_report_id, delivery_id, segment_start_ms, segment_end_ms,
                       playbacks_at_start, playbacks_at_end, cta_clicks, reported_on
                FROM video_segment_metrics
                """
            ):
                vs = VideoSegmentRow(
                    segment_report_id=row[0],
                    delivery_id=row[1],
                    segment_start_ms=row[2],
                    segment_end_ms=row[3],
                    playbacks_at_start=row[4],
                    playbacks_at_end=row[5],
                    cta_clicks=row[6],
                    reported_on=row[7],
                )
                self.video_segments_by_delivery[vs.delivery_id].append(vs)

    # ------------------------------------------------------------------
    # Request & Brief Accessors
    # ------------------------------------------------------------------

    def get_request(self, case_id: str) -> RequestRow:
        if case_id not in self.all_requests:
            raise KeyError(f"Unknown case_id: {case_id}")
        return self.all_requests[case_id]

    def get_campaign_brief(self, campaign_id: str, as_of: str) -> BriefResult:
        if campaign_id not in self.briefs:
            raise KeyError(f"Unknown campaign_id: {campaign_id}")
        b = self.briefs[campaign_id]
        return BriefResult(
            campaign_id=campaign_id,
            brief_path=b["brief_path"],
            title=b["title"],
            summary=b["summary"],
            primary_metric_text=b["primary_metric_text"],
            qualifying_outcome_text=b["qualifying_outcome_text"],
            total_budget_usd=b["total_budget_usd"],
            testing_allowance_usd=b["testing_allowance_usd"],
            decision_deadline_text=b["decision_deadline_text"],
            raw_markdown=b["raw_markdown"],
            provenance=ToolProvenance(
                as_of=as_of,
                source_ids=[campaign_id, os.path.basename(b["brief_path"])],
            ),
        )

    # ------------------------------------------------------------------
    # Scope & Limit Retrieval
    # ------------------------------------------------------------------

    def get_case_scopes(
        self,
        case_id: str,
        as_of: str,
        include_peer_scopes: bool = False,
        campaign_id: str | None = None,
    ) -> CaseScopesResult:
        scopes = self.scopes_by_case.get(case_id, [])
        eligible = sorted([s for s in scopes if s.eligible == 1], key=lambda s: s.scope_id)
        ineligible = sorted([s for s in scopes if s.eligible != 1], key=lambda s: s.scope_id)
        source_ids = [case_id] + [s.scope_id for s in eligible + ineligible]

        peer_scopes_out: list[ScopeInfo] = []
        if include_peer_scopes:
            cid = campaign_id or (self.all_requests[case_id].campaign_id if case_id in self.all_requests else None)
            if cid:
                peer_ad_ids = {a.ad_id for a in self.ads_by_campaign.get(cid, []) if a.ad_source == "peer"}
                seen_scope_ids: set[str] = set()
                for aid in sorted(peer_ad_ids):
                    for d in self.deliveries_by_ad.get(aid, []):
                        if d.delivery_date <= as_of and d.scope_id not in seen_scope_ids:
                            sc = self.scopes.get(d.scope_id)
                            if sc and sc.case_id is None:
                                seen_scope_ids.add(sc.scope_id)
                                peer_scopes_out.append(sc)
                                source_ids.append(sc.scope_id)

        return CaseScopesResult(
            case_id=case_id,
            eligible_scopes=eligible,
            ineligible_scopes=ineligible,
            peer_scopes=peer_scopes_out,
            provenance=ToolProvenance(as_of=as_of, source_ids=source_ids),
        )

    def get_ad_limits(self, case_id: str, as_of: str) -> AdLimitsResult:
        scopes = self.scopes_by_case.get(case_id, [])
        latest_limits: list[AdLimitSnapshot] = []
        filtered_future = 0
        source_ids: list[str] = []

        for sc in sorted(scopes, key=lambda s: s.scope_id):
            by_ad: dict[str, list[AdLimitSnapshot]] = defaultdict(list)
            for lim in self.limits_by_scope.get(sc.scope_id, []):
                if lim.reported_on <= as_of and lim.effective_on <= as_of:
                    by_ad[lim.ad_id].append(lim)
                else:
                    filtered_future += 1
            for ad_id in sorted(by_ad):
                latest = max(by_ad[ad_id], key=lambda x: (x.effective_on, x.reported_on, x.limit_id))
                latest_limits.append(latest)
                source_ids.append(latest.limit_id)

        return AdLimitsResult(
            case_id=case_id,
            limits=latest_limits,
            filtered_future_count=filtered_future,
            provenance=ToolProvenance(
                as_of=as_of,
                source_ids=source_ids,
                notes=[
                    f"Filtered {filtered_future} future ad_limits records where effective_on or reported_on > {as_of}."
                ]
                if filtered_future
                else [],
            ),
        )

    # ------------------------------------------------------------------
    # Performance & Snapshot Retrieval (Strict as_of Cutoff)
    # ------------------------------------------------------------------

    def _build_delivery_snapshot(
        self,
        d: DeliveryRow,
        as_of: str,
        success_event: str,
        secondary_metric: str,
    ) -> tuple[DeliveryPerformanceSnapshot, int, list[str]]:
        ad = self.ads[d.ad_id]
        filtered_future = 0
        srcs: list[str] = [d.delivery_id, d.ad_id]

        # Outcome reports (strict reported_on <= as_of; take latest snapshot per event)
        valid_outcomes: dict[str, list[OutcomeReportRow]] = defaultdict(list)
        for o in self.outcomes_by_delivery.get(d.delivery_id, []):
            if o.reported_on <= as_of:
                valid_outcomes[o.event].append(o)
            else:
                filtered_future += 1

        funnel_events: list[dict[str, Any]] = []
        for ev, rows in sorted(valid_outcomes.items()):
            latest_ev = max(rows, key=lambda x: (x.reported_on, x.report_id))
            if latest_ev.stage == "funnel" or ev != success_event:
                funnel_events.append(
                    {
                        "report_id": latest_ev.report_id,
                        "event": latest_ev.event,
                        "stage": latest_ev.stage,
                        "count": latest_ev.count,
                        "reported_on": latest_ev.reported_on,
                        "measurement_definition": latest_ev.measurement_definition,
                    }
                )

        outcome_report_id: str | None = None
        outcome_count: int | None = None
        outcome_reported_on: str | None = None
        outcome_settles_on: str | None = None
        measurement_definition: str | None = None
        outcome_status: MetricStatus = "unavailable"

        if success_event in valid_outcomes:
            latest_out = max(valid_outcomes[success_event], key=lambda x: (x.reported_on, x.report_id))
            outcome_report_id = latest_out.report_id
            outcome_count = latest_out.count
            outcome_reported_on = latest_out.reported_on
            outcome_settles_on = latest_out.settles_on
            measurement_definition = latest_out.measurement_definition
            srcs.append(latest_out.report_id)
            if latest_out.count is None or (latest_out.settles_on is not None and latest_out.settles_on > as_of):
                outcome_status = "pending"
            else:
                outcome_status = "confirmed"

        # Secondary reports (strict reported_on <= as_of; take latest snapshot for secondary_metric)
        valid_secs: list[SecondaryReportRow] = []
        for s in self.secondaries_by_delivery.get(d.delivery_id, []):
            if s.reported_on <= as_of:
                if s.metric == secondary_metric:
                    valid_secs.append(s)
            else:
                filtered_future += 1

        sec_report_id: str | None = None
        sec_num: int | None = None
        sec_den: int | None = None
        sec_win: int | None = None
        sec_rep_on: str | None = None
        sec_set_on: str | None = None
        sec_status: MetricStatus = "unavailable"

        if valid_secs:
            latest_sec = max(valid_secs, key=lambda x: (x.reported_on, x.report_id))
            sec_report_id = latest_sec.report_id
            sec_num = latest_sec.numerator
            sec_den = latest_sec.denominator
            sec_win = latest_sec.window_days
            sec_rep_on = latest_sec.reported_on
            sec_set_on = latest_sec.settles_on
            srcs.append(latest_sec.report_id)
            if latest_sec.numerator is None or (latest_sec.settles_on is not None and latest_sec.settles_on > as_of):
                sec_status = "pending"
            elif latest_sec.denominator is None or latest_sec.denominator == 0:
                sec_status = "unavailable"
            else:
                sec_status = "confirmed"

        # Video segment metrics (strict reported_on <= as_of)
        vsegs: list[dict[str, Any]] = []
        for vs in sorted(
            self.video_segments_by_delivery.get(d.delivery_id, []),
            key=lambda x: (x.segment_start_ms, x.segment_end_ms),
        ):
            if vs.reported_on <= as_of:
                vsegs.append(
                    {
                        "segment_report_id": vs.segment_report_id,
                        "segment_start_ms": vs.segment_start_ms,
                        "segment_end_ms": vs.segment_end_ms,
                        "playbacks_at_start": vs.playbacks_at_start,
                        "playbacks_at_end": vs.playbacks_at_end,
                        "cta_clicks": vs.cta_clicks,
                        "reported_on": vs.reported_on,
                    }
                )
                srcs.append(vs.segment_report_id)
            else:
                filtered_future += 1

        snap = DeliveryPerformanceSnapshot(
            delivery_id=d.delivery_id,
            scope_id=d.scope_id,
            ad_id=d.ad_id,
            ad_source=ad.ad_source,
            brand=ad.brand,
            ad_copy=ad.ad_copy,
            cta=ad.cta,
            media_paths=list(ad.media_paths),
            delivery_date=d.delivery_date,
            impressions=d.impressions,
            clicks=d.clicks,
            interactions=d.interactions,
            video_starts=d.video_starts,
            spend_usd=d.spend_usd,
            outcome_report_id=outcome_report_id,
            outcome_event=success_event if outcome_report_id else None,
            outcome_count=outcome_count,
            outcome_status=outcome_status,
            outcome_reported_on=outcome_reported_on,
            outcome_settles_on=outcome_settles_on,
            measurement_definition=measurement_definition,
            funnel_events=funnel_events,
            secondary_report_id=sec_report_id,
            secondary_metric=secondary_metric if sec_report_id else None,
            secondary_numerator=sec_num,
            secondary_denominator=sec_den,
            secondary_window_days=sec_win,
            secondary_status=sec_status,
            secondary_reported_on=sec_rep_on,
            secondary_settles_on=sec_set_on,
            video_segments=vsegs,
        )
        return snap, filtered_future, srcs

    def query_performance(
        self,
        case_id: str,
        as_of: str | None = None,
        success_event: str | None = None,
        secondary_metric: str | None = None,
        include_ineligible: bool = True,
        include_peer_ads: bool = False,
    ) -> PerformanceQueryResult:
        req = self.get_request(case_id)
        cutoff = as_of or req.as_of
        ev = success_event or req.success_event
        sm = secondary_metric or req.secondary_metric

        scopes = sorted(self.scopes_by_case.get(case_id, []), key=lambda s: s.scope_id)
        if not include_ineligible:
            scopes = [s for s in scopes if s.eligible == 1]

        client_snaps: list[DeliveryPerformanceSnapshot] = []
        peer_snaps: list[DeliveryPerformanceSnapshot] = []
        filtered_future = 0
        source_ids: list[str] = [case_id]

        for sc in scopes:
            for d in sorted(self.deliveries_by_scope.get(sc.scope_id, []), key=lambda x: x.delivery_id):
                if d.delivery_date > cutoff:
                    filtered_future += 1
                    continue
                ad = self.ads[d.ad_id]
                if ad.ad_source == "peer":
                    continue
                snap, ff, srcs = self._build_delivery_snapshot(d, cutoff, ev, sm)
                filtered_future += ff
                client_snaps.append(snap)
                source_ids.extend(srcs)

        if include_peer_ads:
            peer_ads = [a for a in self.ads_by_campaign.get(req.campaign_id, []) if a.ad_source == "peer"]
            for ad in sorted(peer_ads, key=lambda a: a.ad_id):
                for d in sorted(self.deliveries_by_ad.get(ad.ad_id, []), key=lambda x: x.delivery_id):
                    if d.delivery_date > cutoff:
                        filtered_future += 1
                        continue
                    snap, ff, srcs = self._build_delivery_snapshot(d, cutoff, ev, sm)
                    filtered_future += ff
                    peer_snaps.append(snap)
                    source_ids.extend(srcs)

        # Deduplicate provenance IDs preserving order
        dedup_sources = list(dict.fromkeys(source_ids))
        return PerformanceQueryResult(
            case_id=case_id,
            client_deliveries=client_snaps,
            peer_deliveries=peer_snaps,
            filtered_future_reports_count=filtered_future,
            provenance=ToolProvenance(
                as_of=cutoff,
                source_ids=dedup_sources,
                notes=[
                    f"Filtered {filtered_future} future records (> {cutoff})."
                ]
                if filtered_future
                else [],
            ),
        )

    def get_peer_ads(self, campaign_id: str, as_of: str) -> list[dict[str, Any]]:
        """Retrieve all peer creative metadata and any peer deliveries visible by as_of."""
        result: list[dict[str, Any]] = []
        for ad in sorted(self.ads_by_campaign.get(campaign_id, []), key=lambda a: a.ad_id):
            if ad.ad_source != "peer":
                continue
            delivs = [
                d for d in self.deliveries_by_ad.get(ad.ad_id, []) if d.delivery_date <= as_of
            ]
            deliv_entries = []
            for d in delivs:
                sc = self.scopes.get(d.scope_id)
                outs = []
                by_ev: dict[str, list[OutcomeReportRow]] = defaultdict(list)
                for o in self.outcomes_by_delivery.get(d.delivery_id, []):
                    if o.reported_on <= as_of:
                        by_ev[o.event].append(o)
                for ev, rows in sorted(by_ev.items()):
                    latest = max(rows, key=lambda x: (x.reported_on, x.report_id))
                    outs.append(
                        {
                            "report_id": latest.report_id,
                            "event": latest.event,
                            "stage": latest.stage,
                            "count": latest.count,
                            "reported_on": latest.reported_on,
                            "measurement_definition": latest.measurement_definition,
                        }
                    )
                secs = []
                by_m: dict[str, list[SecondaryReportRow]] = defaultdict(list)
                for s in self.secondaries_by_delivery.get(d.delivery_id, []):
                    if s.reported_on <= as_of:
                        by_m[s.metric].append(s)
                for m, rows in sorted(by_m.items()):
                    latest = max(rows, key=lambda x: (x.reported_on, x.report_id))
                    secs.append(
                        {
                            "report_id": latest.report_id,
                            "metric": latest.metric,
                            "numerator": latest.numerator,
                            "denominator": latest.denominator,
                            "window_days": latest.window_days,
                            "reported_on": latest.reported_on,
                        }
                    )
                deliv_entries.append(
                    {
                        "delivery_id": d.delivery_id,
                        "scope": sc.model_dump() if sc else None,
                        "delivery_date": d.delivery_date,
                        "spend_usd": d.spend_usd,
                        "impressions": d.impressions,
                        "clicks": d.clicks,
                        "outcomes": outs,
                        "secondary_reports": secs,
                    }
                )
            result.append(
                {
                    "ad_id": ad.ad_id,
                    "brand": ad.brand,
                    "ad_copy": ad.ad_copy,
                    "cta": ad.cta,
                    "media_paths": list(ad.media_paths),
                    "deliveries": deliv_entries,
                }
            )
        return result

    def get_ab_tests_for_case(self, case_id: str, as_of: str) -> list[str]:
        """Return comparison_ids whose deliveries fall in case_id and reported_on <= as_of."""
        scope_ids = {s.scope_id for s in self.scopes_by_case.get(case_id, [])}
        comp_ids: set[str] = set()
        for sid in scope_ids:
            for d in self.deliveries_by_scope.get(sid, []):
                if d.delivery_date > as_of:
                    continue
                for ab in self.ab_rows_by_delivery.get(d.delivery_id, []):
                    if ab.reported_on <= as_of:
                        comp_ids.add(ab.comparison_id)
        return sorted(comp_ids)

