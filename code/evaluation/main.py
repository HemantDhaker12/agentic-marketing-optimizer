"""Independent deterministic evaluator (+ optional lightweight LLM semantic judge) for Orchestrate CSVs and traces."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from code.comparison_tools import analyze_completed_comparison
from code.data_engine import DataEngine
from code.metric_engine import calculate_case_metrics, compute_net_contribution_per_dollar, round_output
from code.optimizer import optimize_budget
from code.schemas import OUTPUT_COLUMNS, CampaignPlanRecord


def _collect_valid_case_source_ids(engine: DataEngine, case_id: str) -> set[str]:
    req = engine.get_request(case_id)
    as_of = req.as_of
    valid: set[str] = {case_id, req.campaign_id}
    if req.campaign_id in engine.briefs:
        valid.add(Path(engine.briefs[req.campaign_id]["brief_path"]).name)

    scopes_res = engine.get_case_scopes(case_id, as_of=as_of, include_peer_scopes=True)
    valid.update(scopes_res.provenance.source_ids)

    perf_res = engine.query_performance(case_id, as_of=as_of, include_ineligible=True, include_peer_ads=True)
    valid.update(perf_res.provenance.source_ids)

    lims_res = engine.get_ad_limits(case_id, as_of=as_of)
    valid.update(lims_res.provenance.source_ids)

    for comp_id in engine.get_ab_tests_for_case(case_id, as_of):
        valid.add(comp_id)

    for ad in engine.ads_by_campaign.get(req.campaign_id, []):
        valid.add(ad.ad_id)
        for mp in ad.media_paths:
            valid.add(mp)

    for peer in engine.get_peer_ads(req.campaign_id, as_of):
        valid.add(peer["ad_id"])
        for d in peer.get("deliveries", []):
            valid.add(d["delivery_id"])
            if d.get("scope"):
                valid.add(d["scope"]["scope_id"])
            for o in d.get("outcomes", []):
                valid.add(o["report_id"])
            for s in d.get("secondary_reports", []):
                valid.add(s["report_id"])
    return valid


def _is_future_source_id(engine: DataEngine, source_id: str, as_of: str) -> bool:
    if source_id in engine.outcome_by_id and engine.outcome_by_id[source_id].reported_on > as_of:
        return True
    if source_id in engine.secondary_by_id and engine.secondary_by_id[source_id].reported_on > as_of:
        return True
    if source_id in engine.limit_by_id:
        lim = engine.limit_by_id[source_id]
        if lim.reported_on > as_of or lim.effective_on > as_of:
            return True
    if source_id in engine.deliveries and engine.deliveries[source_id].delivery_date > as_of:
        return True
    return False


_ID_TOKEN_RE = re.compile(
    r"\b(delivery_\d+|scope_\d+|ad_\d+|ab-test_\d+|ad-limit_\d+|video-segment_\d+|outcome-report_\d+|secondary-report_\d+|campaign_\d+|case_\d+)\b"
)
_AUDIO_CLAIM_RE = re.compile(
    r"\b(voiceover|voice-over|narrator|spoken\s+(?:words?|audio|tagline|script)|audio\s+(?:says|states|mentions|track|claims)|background\s+music|soundtrack|jingle|heard\s+saying)\b",
    re.IGNORECASE,
)
_CAUSAL_ISOLATION_RE = re.compile(
    r"\b(isolates?|isolated\s+(?:effect|impact|driver)|proves?\s+(?:that|the)\b|solely\s+(?:caused|drove)|alone\s+(?:caused|drove)|single\s+variable\s+changed)\b",
    re.IGNORECASE,
)


_CPA_CLAIM_RE = re.compile(
    r"(?:\bCPA\b|cost[- ]per[- ][a-z\- ]{2,30}?|\bper (?:outcome|order|download|signup|sign-up|install|request|"
    r"conversion|claim|lead|basket|pickup|drive|completion|activation|booking|unit|estimate|publish|account))"
    r"[^$.;]{0,25}\$\s?(\d+(?:,\d{3})*(?:\.\d+)?)",
    re.IGNORECASE,
)
_PER_DOLLAR_RE = re.compile(
    r"\$?(\d+(?:\.\d+)?)\s*(?:net\s+)?(?:contribution\s+)?(?:per|/)\s*(?:observed\s+)?(?:ad\s+)?(?:dollar|\$\s?1\b|\$(?!\d))",
    re.IGNORECASE,
)
_AGGREGATE_RE = re.compile(r"\b(combined|blended|overall|average|total|aggregate|pooled|together)\b", re.IGNORECASE)
_ORDER_WORDS_RE = re.compile(r"\b(first|then|next|before|after that|followed by|order|priority|second|third)\b", re.IGNORECASE)
_PER_ARM_PRICE_RE = re.compile(
    r"\$(\d+(?:\.\d+)?)\s*(?:of\s+media\s+|media\s+)?(?:for\s+each|per|each|an?)\s+arm\b", re.IGNORECASE
)
_FEE_RE = re.compile(
    r"\$(\d+(?:\.\d+)?)\s*(?:one[- ]time\s+|setup\s+|set-up\s+|fixed\s+|production\s+|creative\s+)+(?:fee|cost|charge)"
    r"|(?:one[- ]time|setup|set-up|fixed|production)\s+(?:fee|cost|charge)\s+(?:of\s+)?\$(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def _region_pair_map(engine: DataEngine, case_id: str, plan: CampaignPlanRecord | None) -> dict[str, tuple[str, str]]:
    """Map lower-cased region names to the funded pair when exactly one funded pair sits in that region."""
    if plan is None:
        return {}
    req = engine.get_request(case_id)
    sc = engine.get_case_scopes(case_id, as_of=req.as_of)
    region_of = {s.scope_id: (s.region or "").strip() for s in sc.eligible_scopes + sc.ineligible_scopes}
    by_region: dict[str, list[tuple[str, str]]] = {}
    for a in plan.allocations:
        reg = region_of.get(a.scope.scope_id, "")
        if reg:
            by_region.setdefault(reg.lower(), []).append((a.ad_variant_id, a.scope.scope_id))
    return {reg: pairs[0] for reg, pairs in by_region.items() if len(set(pairs)) == 1}


def _sentence_pairs(
    engine: DataEngine,
    sent: str,
    pair_keys: set[tuple[str, str]],
    region_pairs: dict[str, tuple[str, str]] | None = None,
) -> set[tuple[str, str]]:
    """Return the (ad_id, scope_id) pairs a sentence unambiguously talks about."""
    found: set[tuple[str, str]] = set()
    low = sent.lower()
    for reg, pair in (region_pairs or {}).items():
        if re.search(rf"\b{re.escape(reg)}\b", low) and pair in pair_keys:
            found.add(pair)
    ads = set(re.findall(r"\bad_\d+\b", sent))
    scopes = set(re.findall(r"\bscope_\d+\b", sent))
    for a in ads:
        for s in scopes:
            if (a, s) in pair_keys:
                found.add((a, s))
    for did in set(re.findall(r"\bdelivery_\d+\b", sent)):
        d = engine.deliveries.get(did)
        if d is not None and (d.ad_id, d.scope_id) in pair_keys:
            found.add((d.ad_id, d.scope_id))
    return found


def _close(claimed: float, actual: float) -> bool:
    return abs(claimed - actual) <= max(0.011, abs(actual) * 0.005)


def audit_financial_claims(
    engine: DataEngine, case_id: str, rationale: str, plan: CampaignPlanRecord | None = None
) -> list[str]:
    """Check pair-bound CPA and net-per-dollar figures in the rationale against recomputed metrics."""
    req = engine.get_request(case_id)
    mres = calculate_case_metrics(engine, case_id, as_of=req.as_of)
    by_pair = {(p["ad_variant_id"], p["scope_id"]): p for p in mres.pair_details}
    region_pairs = _region_pair_map(engine, case_id, plan)
    issues: list[str] = []
    for sent in [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", rationale) if s.strip()]:
        pairs = _sentence_pairs(engine, sent, set(by_pair), region_pairs)
        if len(pairs) != 1 or _AGGREGATE_RE.search(sent):
            continue
        pair = next(iter(pairs))
        p = by_pair[pair]
        if req.objective == "cost_per_outcome" and p.get("primary_rounded") is not None:
            for m in _CPA_CLAIM_RE.finditer(sent):
                claimed = float(m.group(1).replace(",", ""))
                if not _close(claimed, float(p["primary_rounded"])) and not _close(claimed, float(p["spend_usd"])):
                    issues.append(
                        f"Incorrect cost-per-outcome for {pair[0]}/{pair[1]}: rationale says ${claimed:g}, "
                        f"recomputed ${p['primary_rounded']}"
                    )
        if req.objective == "net_value" and p.get("net_value_per_dollar_raw") is not None:
            for m in _PER_DOLLAR_RE.finditer(sent):
                claimed = float(m.group(1))
                actual = round(float(p["net_value_per_dollar_raw"]), 2)
                if not _close(claimed, actual):
                    issues.append(
                        f"Incorrect net contribution per dollar for {pair[0]}/{pair[1]}: rationale says {claimed:g}, "
                        f"recomputed {actual}"
                    )
    return issues


_COUNT_CLAIM_RE = re.compile(
    r"\b(\d{1,6})\s+(?:[A-Za-z\-]+\s+){0,3}?(requests?|orders?|downloads?|sign-?ups?|installs?|outcomes?|claims?|"
    r"leads?|baskets?|pickups?|drives?|completions?|activations?|bookings?|units?|estimates?|publishes?|accounts?|"
    r"conversions?|returns?|cancellations?|rejections?|uninstalls?|misroutes?|failures?)\b",
    re.IGNORECASE,
)
_PRIMARY_DIRECTION_RE = re.compile(
    r"\b(lower\w*|cheaper|less|falls?|fall|reduc\w*|beats?|improv\w*|higher|more|increas\w*|exceeds?|drops?|"
    r"outperform\w*|wins?|better|worse|rises?|under|below|above|over|smaller|greater|cuts?|undercuts?)\b|[<>≤≥]",
    re.IGNORECASE,
)
# Visual descriptors only: "shows"/"show" appear in non-visual text ("report shows", "no-show rate")
_VISUAL_CLAIM_RE = re.compile(
    r"\b\d{1,2}:\d{2}\b|\b(frames?|slides?|on-screen|onscreen|visible|depicts?|depicted|scene|close-?up|"
    r"background|foreground|overlay|pictured|image of|(?:opening|first|final|closing) shot|end card)\b",
    re.IGNORECASE,
)
# Requests whose answer depends on what viewers saw (word boundaries: "reopening" is not an "opening")
NEEDS_VISUAL_RE = re.compile(
    r"\b(opening|video segment|playback|which portion played|portion viewers saw|timestamp|screenshot|image shows|carousel)\b",
    re.IGNORECASE,
)
_THRESHOLD_WORDS_RE = re.compile(
    r"\b(requir\w*|at least|minimum|threshold|floor|reach\w*|needs?|target|fewer than|below the|short of)\b", re.IGNORECASE
)
_FUNNEL_WORDS_RE = re.compile(r"\b(start(?:s|ed)?|click(?:s|ed)?|initiat\w*|began|begun|funnel|impressions?|views?|playbacks?)\b", re.IGNORECASE)


def audit_delivery_counts(engine: DataEngine, case_id: str, rationale: str) -> list[str]:
    """Counts bound to a single delivery must match that delivery's recorded (<= as_of) counts."""
    req = engine.get_request(case_id)
    perf = engine.query_performance(case_id, as_of=req.as_of, include_ineligible=True, include_peer_ads=True)
    counts: dict[str, tuple[set[int], set[int]]] = {}
    for s in perf.client_deliveries + perf.peer_deliveries:
        settled = {int(v) for v in (s.outcome_count, s.secondary_numerator, s.secondary_denominator) if v is not None}
        funnel = {int(f["count"]) for f in (s.funnel_events or []) if f.get("count") is not None}
        counts[s.delivery_id] = (settled, funnel)
    # Thresholds quoted from the request ("require at least 11 confirmed outcomes") are not delivery counts
    request_numbers = {int(n) for n in re.findall(r"\b\d{1,6}\b", req.question)}
    issues: list[str] = []
    for sent in [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", rationale) if s.strip()]:
        dids = set(re.findall(r"\bdelivery_\d+\b", sent))
        if len(dids) != 1 or _AGGREGATE_RE.search(sent):
            continue
        did = next(iter(dids))
        if did not in counts:
            continue
        settled, funnel = counts[did]
        allowed = settled | (funnel if _FUNNEL_WORDS_RE.search(sent) else set())
        if _THRESHOLD_WORDS_RE.search(sent):
            allowed |= request_numbers
        for m in _COUNT_CLAIM_RE.finditer(sent):
            n = int(m.group(1))
            if n not in allowed:
                hint = " (that is a funnel count, not a settled outcome)" if n in funnel else ""
                issues.append(f"Count claim '{m.group(0)}' does not match {did}'s recorded counts{hint}")
    return issues


def audit_booking_order(
    rationale: str, plan: CampaignPlanRecord, region_pairs: dict[str, tuple[str, str]] | None = None
) -> list[str]:
    """Flag rationales whose stated booking/reservation order reverses the ranked allocation order."""
    allocs = [(a.ad_variant_id, a.scope.scope_id) for a in plan.allocations if a.allocation_usd > 0]
    if len(allocs) < 2:
        return []
    region_of_pair = {pair: reg for reg, pair in (region_pairs or {}).items()}
    ad_counts = Counter(a for a, _ in allocs)
    scope_counts = Counter(s for _, s in allocs)
    positions: dict[tuple[str, str], int] = {}
    offset = 0
    for sent in re.split(r"(?<=[.!?])\s+|\n+", rationale):
        if _ORDER_WORDS_RE.search(sent):
            for pair in allocs:
                if pair in positions:
                    continue
                ad, sc = pair
                hits = []
                if ad in sent and sc in sent:
                    hits = [sent.find(sc), sent.find(ad)]
                elif scope_counts[sc] == 1 and re.search(rf"\b{sc}\b", sent):
                    hits = [sent.find(sc)]
                elif ad_counts[ad] == 1 and re.search(rf"\b{ad}\b", sent):
                    hits = [sent.find(ad)]
                elif pair in region_of_pair and re.search(rf"\b{re.escape(region_of_pair[pair])}\b", sent.lower()):
                    hits = [sent.lower().find(region_of_pair[pair])]
                if hits:
                    positions[pair] = offset + min(hits)
        offset += len(sent) + 1
    mentioned = [p for p in allocs if p in positions]
    for i in range(len(mentioned)):
        for j in range(i + 1, len(mentioned)):
            if positions[mentioned[i]] > positions[mentioned[j]]:
                return [
                    f"Booking order in rationale reverses ranked allocation order: {mentioned[j][0]}@{mentioned[j][1]} "
                    f"is stated before {mentioned[i][0]}@{mentioned[i][1]}"
                ]
    return []


def expected_test_cost_from_question(question: str, arms: int = 2) -> float | None:
    """Cost of a proposed test when the request states per-arm media prices (plus any one-time fee)."""
    m_arm = _PER_ARM_PRICE_RE.search(question)
    if not m_arm:
        return None
    fee = 0.0
    for m in _FEE_RE.finditer(question):
        fee += float(m.group(1) or m.group(2))
    return float(m_arm.group(1)) * arms + fee


def _video_duration_ms(engine: DataEngine, ad_id: str) -> int | None:
    ad = engine.ads.get(ad_id)
    if not ad or not ad.media_paths or not ad.media_paths[0].lower().endswith(".mp4"):
        return None
    vp = engine.dataset_dir / ad.media_paths[0]
    if not vp.exists():
        return None
    cap = cv2.VideoCapture(str(vp))
    if not cap.isOpened():
        return None
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return int(round((frames / fps) * 1000.0)) if frames > 0 and fps > 0 else None
    finally:
        cap.release()


_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\n+|,?\s+\b(?:whereas|while|but)\b\s+", re.I)
_AD_ID_RE = re.compile(r"\bad_\d+\b")
_SCOPE_ID_RE = re.compile(r"\bscope_\d+\b")
_EXCLUDED_AD_RE = re.compile(
    r"\b(?:violat(?:es|ed|ing|e)|fails? (?:the|this|its)\b|failed (?:the|this|its)\b|"
    r"cannot (?:go live|be (?:reserved|booked|funded|used))|"
    r"(?:is|are|was) (?:excluded|ineligible|not eligible|non-?compliant|disqualified)\b|lacks? the required|"
    r"(?:does not|doesn't|do not) (?:meet|satisfy|show|display|carry|include) (?:the|this|these|its|any)\b|"
    r"fails? to (?:meet|satisfy|show|display|include)\b|should not be (?:funded|booked|reserved))",
    re.I,
)
_CHOSEN_AD_RE = re.compile(
    r"\b(?:can be (?:reserved|booked|funded|allocated to)|should be (?:reserved|booked|funded|allocated to)|"
    r"is the (?:only )?(?:eligible|compliant|qualifying|reservable)\b|is the only (?:version|ad|unit|option) that|"
    r"is the optimal (?:reservation|placement|choice)|we fund|(?:budget|spend) should be allocated to)",
    re.I,
)


def audit_allocation_consistency(rationale: str, plan: CampaignPlanRecord) -> list[str]:
    """Flag rationales that reject a funded ad, or name a different ad as the one to book, without the allocation following."""
    funded = [(a.ad_variant_id, a.scope.scope_id) for a in plan.allocations if a.allocation_usd > 0]
    funded_ads = {a for a, _ in funded}
    issues: list[str] = []
    for clause in _CLAUSE_SPLIT_RE.split(rationale):
        ads = set(_AD_ID_RE.findall(clause))
        if len(ads) != 1 or re.search(r"\bcapped\b", clause, re.I):
            continue
        (ad,) = ads
        scopes = set(_SCOPE_ID_RE.findall(clause))
        is_funded = (ad, next(iter(scopes))) in funded if len(scopes) == 1 else ad in funded_ads
        snippet = clause.strip()[:160]
        if is_funded and _EXCLUDED_AD_RE.search(clause):
            issues.append(f"Rationale rejects funded {ad} ('{snippet}') but the allocation still funds it")
        elif ad not in funded_ads and _CHOSEN_AD_RE.search(clause) and not re.search(r"\bnot\b", clause, re.I):
            issues.append(f"Rationale selects {ad} ('{snippet}') but the allocation does not fund it")
    return issues


# --- Creative compliance with signed ad-limit conditions -------------------------------------------------
# Only CTA labels, copy wording and attached media are checked deterministically; artwork conditions need
# an actual inspection of the media and are never marked compliant here.
_REQ_VERB_RE = re.compile(r"\b(uses?|requires?|keep|with|needs?|must use)\b", re.I)
_VISUAL_REQ_RE = re.compile(
    r"\b(artwork|image|picture|photo|render|visible|visibly|show|shows|shown|screen|shot|footage|frame|opening|"
    r"played|playback|served window|cover|legible|readable|title card|still|cutout|video)\b",
    re.I,
)
_GENERIC_COPY_NOUNS = {"message", "invitation", "action", "line", "promise", "proposition", "cue", "low", "commitment"}
_NEG_CLAIM_RE = re.compile(
    r"\b(lacks?|lacking|missing|without|omits?|fails? to (?:include|use|show|mention|carry|keep)|"
    r"(?:does not|doesn't|do not) (?:include|use|have|contain|mention|carry|keep))\b",
    re.I,
)


def _norm(text: str | None) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", (text or "").lower())).strip()


def _stem_in(term: str, text: str) -> bool:
    return re.search(rf"\b{re.escape(term[:5])}", text) is not None


def creative_requirements(engine: DataEngine, case_id: str) -> list[dict[str, Any]]:
    """Requirements stated in the ad limits in force at the request's as_of (superseded/future limits excluded)."""
    req = engine.get_request(case_id)
    vocab = sorted({_norm(a.cta) for a in engine.ads.values() if a.cta and len(_norm(a.cta)) >= 4}, key=len, reverse=True)
    out: list[dict[str, Any]] = []
    for lim in engine.get_ad_limits(case_id, req.as_of).limits:
        reason = lim.reason or ""
        ctas: set[str] = set()
        copy_terms: list[tuple[str, list[str]]] = []
        for sent in re.split(r"(?<=[.!?])\s+", reason):
            ns = _norm(sent)
            if _REQ_VERB_RE.search(sent):
                ctas.update(c for c in vocab if re.search(rf"\b{re.escape(c)}\b", ns))
            for m in re.finditer(r"\bkeep the ([a-z][a-z\- ]+?)(?=\s+and\b|[.,;]|$)", sent, re.I):
                desc = m.group(1)
                if _VISUAL_REQ_RE.search(desc) or any(c in _norm(desc) for c in vocab):
                    continue
                terms = [w for w in _norm(desc).split() if w not in _GENERIC_COPY_NOUNS and len(w) >= 3]
                if terms:
                    copy_terms.append((desc, terms))
            for m in re.finditer(r"\bshow the ([a-z][a-z\- ]+?) in (?:the )?(?:body )?copy\b", sent, re.I):
                terms = [w for w in _norm(m.group(1)).split() if w not in _GENERIC_COPY_NOUNS and len(w) >= 3]
                if terms:
                    copy_terms.append((m.group(1), terms))
        out.append(
            {
                "limit_id": lim.limit_id,
                "ad_id": lim.ad_id,
                "scope_id": lim.scope_id,
                "cta": next(iter(ctas)) if len(ctas) == 1 else None,
                "copy_terms": copy_terms,
                "no_media": bool(re.search(r"\bno attached (?:image|media)|caption-only", reason, re.I)),
                "visual": bool(_VISUAL_REQ_RE.search(reason)),
            }
        )
    return out


def check_creative_compliance(engine: DataEngine, req_entry: dict[str, Any]) -> dict[str, Any]:
    """Objective checks of one ad against its limit's requirements: True/False, or None when not decidable."""
    ad = engine.ads.get(req_entry["ad_id"])
    copy_n = _norm(ad.ad_copy if ad else "")
    res: dict[str, Any] = {"cta_ok": None, "copy": [], "media_ok": None}
    if ad is None:
        return res
    if req_entry["cta"]:
        res["cta_ok"] = _norm(ad.cta) == req_entry["cta"]
    for desc, terms in req_entry["copy_terms"]:
        hits = sum(_stem_in(t, copy_n) for t in terms)
        res["copy"].append((desc, terms, True if hits == len(terms) else False if hits == 0 else None))
    if req_entry["no_media"]:
        res["media_ok"] = not ad.media_paths
    return res


def false_absence_claims(engine: DataEngine, case_id: str, text: str, ad_id: str | None = None) -> list[str]:
    """Statements that an ad lacks a required CTA/copy element its own recorded CTA/copy actually contains."""
    reqs = creative_requirements(engine, case_id)
    issues: list[str] = []
    sentences = [text] if ad_id else re.split(r"(?<=[.!?;])\s+", text)
    for sent in sentences:
        if not _NEG_CLAIM_RE.search(sent):
            continue
        ads = {ad_id} if ad_id else set(_AD_ID_RE.findall(sent))
        if len(ads) != 1:
            continue
        (aid,) = ads
        ns = _norm(sent)
        for r in (r for r in reqs if r["ad_id"] == aid):
            chk = check_creative_compliance(engine, r)
            if chk["cta_ok"] and re.search(rf"\b{re.escape(r['cta'])}\b", ns):
                issues.append(f"Claim that {aid} lacks the required '{r['cta']}' CTA is false: its recorded CTA matches ({r['limit_id']})")
            for desc, terms, present in chk["copy"]:
                if present and all(_stem_in(t, ns) for t in terms):
                    issues.append(
                        f"Claim that {aid} lacks '{desc}' is false: its recorded copy contains it ({r['limit_id']})"
                    )
    return list(dict.fromkeys(issues))


def audit_creative_compliance(
    engine: DataEngine, case_id: str, plan: CampaignPlanRecord, inspected_ads: set[str] | None = None
) -> dict[str, list[str]]:
    """Funded pairs must meet objective limit conditions; artwork conditions require an inspection (when known)."""
    funded = {(a.ad_variant_id, a.scope.scope_id) for a in plan.allocations if a.allocation_usd > 0}
    alloc_issues: list[str] = []
    cre_issues: list[str] = []
    for r in creative_requirements(engine, case_id):
        if (r["ad_id"], r["scope_id"]) not in funded:
            continue
        chk = check_creative_compliance(engine, r)
        ad = engine.ads[r["ad_id"]]
        if chk["cta_ok"] is False:
            alloc_issues.append(
                f"Funded {r['ad_id']}@{r['scope_id']} breaks {r['limit_id']}: CTA is '{ad.cta}' but the signed condition requires '{r['cta']}'"
            )
        for desc, _terms, present in chk["copy"]:
            if present is False:
                alloc_issues.append(f"Funded {r['ad_id']}@{r['scope_id']} breaks {r['limit_id']}: its copy lacks the required '{desc}'")
        if chk["media_ok"] is False:
            alloc_issues.append(f"Funded {r['ad_id']}@{r['scope_id']} breaks {r['limit_id']}: caption-only placement but the ad has attached media")
        if inspected_ads is not None and r["visual"] and ad.media_paths and r["ad_id"] not in inspected_ads:
            cre_issues.append(
                f"Funded {r['ad_id']} has an artwork condition in {r['limit_id']} but its media was never inspected"
            )
    cre_issues.extend(false_absence_claims(engine, case_id, plan.rationale))
    return {"allocation": alloc_issues, "creative": cre_issues}


def audit_rationale_facts(
    engine: DataEngine,
    case_id: str,
    plan: CampaignPlanRecord,
    valid_sources: set[str] | None = None,
) -> dict[str, list[str]]:
    """Deterministically verify factual claims in rationale, creative_recommendations, and comparisons."""
    req = engine.get_request(case_id)
    as_of = req.as_of
    if valid_sources is None:
        valid_sources = _collect_valid_case_source_ids(engine, case_id)

    ev_issues: list[str] = []
    num_issues: list[str] = []
    alloc_issues: list[str] = []
    cre_issues: list[str] = []
    comp_issues: list[str] = []
    rat_issues: list[str] = []

    rationale = plan.rationale.strip()
    if not rationale:
        rat_issues.append("rationale is empty")
        return {
            "evidence": ev_issues, "numerical": num_issues, "allocation": alloc_issues,
            "creative": cre_issues, "comparison": comp_issues, "rationale": rat_issues,
        }

    # Detect incomplete / truncated rationale ending mid-sentence (len > 40 without terminal punctuation)
    if len(rationale) > 40 and not re.search(r"[.!?\"'\)\]]$", rationale):
        rat_issues.append(f"Rationale appears truncated/incomplete (ends with {rationale[-25:]!r})")

    # Build ground-truth lookup for deliveries & scopes in this case
    scopes_res = engine.get_case_scopes(case_id, as_of=as_of)
    all_case_scopes = {s.scope_id: s for s in scopes_res.eligible_scopes + scopes_res.ineligible_scopes}
    elig_scope_ids = {s.scope_id for s in scopes_res.eligible_scopes}
    case_regions_lower: dict[str, set[str]] = {}
    for sid, sc in all_case_scopes.items():
        if sc.region:
            case_regions_lower.setdefault(sc.region.lower(), set()).add(sid)

    # Check ID tokens cited inside rationale (temporal leakage & out-of-case IDs)
    for tok in set(_ID_TOKEN_RE.findall(rationale)):
        if _is_future_source_id(engine, tok, as_of):
            ev_issues.append(f"Temporal leakage in rationale: {tok} is after as_of={as_of}")
        elif tok not in valid_sources:
            ev_issues.append(f"Invalid/out-of-case ID in rationale: {tok}")

    # Sentence-level entity binding checks (delivery <-> scope <-> ad <-> region <-> eligibility)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", rationale) if s.strip()]
    for sent in sentences:
        d_ids = list(dict.fromkeys(re.findall(r"\bdelivery_\d+\b", sent)))
        s_ids = list(dict.fromkeys(re.findall(r"\bscope_\d+\b", sent)))
        a_ids = list(dict.fromkeys(re.findall(r"\bad_\d+\b", sent)))

        # Single delivery paired with single scope / ad in same sentence must match true DB link
        if len(d_ids) == 1:
            did = d_ids[0]
            d_obj = engine.deliveries.get(did)
            if d_obj is not None:
                if len(s_ids) == 1 and d_obj.scope_id != s_ids[0]:
                    ev_issues.append(
                        f"Incorrect delivery-scope claim in rationale: {did} belongs to {d_obj.scope_id}, not {s_ids[0]}"
                    )
                if len(a_ids) == 1 and d_obj.ad_id != a_ids[0]:
                    ev_issues.append(
                        f"Incorrect delivery-ad claim in rationale: {did} ran {d_obj.ad_id}, not {a_ids[0]}"
                    )
                if "is eligible" in sent.lower() and d_obj.scope_id not in elig_scope_ids:
                    ev_issues.append(
                        f"Claim treats ineligible delivery {did} ({d_obj.scope_id}) as eligible"
                    )

        # Ineligible scope falsely described as eligible
        if len(s_ids) == 1 and s_ids[0] in all_case_scopes and s_ids[0] not in elig_scope_ids:
            if re.search(rf"\b{s_ids[0]}\b[^.]*\bis eligible\b", sent, re.IGNORECASE):
                ev_issues.append(f"Claim treats ineligible {s_ids[0]} as eligible")

        # Parenthetical region <-> scope mismatch e.g. "Chicago (scope_40)" or "scope_40 (Chicago)"
        for m_rs in re.finditer(r"\b([A-Za-z][A-Za-z ]{2,20})\s*\((scope_\d+)\)|\b(scope_\d+)\s*\(([A-Za-z][A-Za-z ]{2,20})\)", sent):
            reg_txt = (m_rs.group(1) or m_rs.group(4) or "").strip().lower()
            sc_tok = m_rs.group(2) or m_rs.group(3)
            sc_obj = all_case_scopes.get(sc_tok or "")
            if sc_obj and reg_txt in case_regions_lower:
                actual_reg = (sc_obj.region or "").lower()
                if actual_reg and reg_txt != actual_reg:
                    ev_issues.append(f"Region-scope mismatch in rationale: {sc_tok} is {sc_obj.region}, not {reg_txt.title()}")

    # Gross vs Net contribution confusion on net_value requests
    if req.objective == "net_value" and req.outcome_value_usd is not None:
        mres = calculate_case_metrics(engine, case_id, as_of=as_of)
        val = float(req.outcome_value_usd)
        inc = float(req.incentive_cost_usd or 0.0)
        net_unit = val - inc
        gross_rates_no_spend: list[tuple[str, float, float]] = []
        for p in mres.pair_details:
            if not p["eligible"] or p["primary_status"] != "confirmed" or not p["spend_usd"]:
                continue
            out = p["qualifying_outcomes"] or 0
            spend = float(p["spend_usd"])
            # Gross per dollar (forgetting to subtract ad spend) = (outcomes * net_unit) / spend
            gross_no_spend = round((out * net_unit) / spend, 2)
            true_net_per_usd = round((out * net_unit - spend) / spend, 2)
            if abs(gross_no_spend - true_net_per_usd) >= 0.5:
                gross_rates_no_spend.append((f"{p['ad_variant_id']}/{p['scope_id']}", gross_no_spend, true_net_per_usd))

        low_rat = rationale.lower()
        # Catch formula omitting "- spend" or labeling gross_no_spend as "net contribution per dollar"
        if gross_rates_no_spend and ("net contribution" in low_rat or "net value per dollar" in low_rat or "net_value" in low_rat):
            bad_hits = []
            for label, g_rate, t_rate in gross_rates_no_spend:
                g_str = f"{g_rate:.2f}"
                t_str = f"{t_rate:.2f}"
                if g_str in rationale and t_str not in rationale:
                    bad_hits.append(f"{label}: cited {g_str} instead of net {t_str}/dollar")
            if bad_hits:
                num_issues.append("Gross vs net contribution confusion: " + "; ".join(bad_hits))
                rat_issues.append("Financial explanation confused gross return/dollar with net contribution/dollar")

    # Pair-bound financial figures, booking order, and proposed-test cost
    for msg in audit_financial_claims(engine, case_id, rationale, plan):
        num_issues.append(msg)
    ev_issues.extend(audit_delivery_counts(engine, case_id, rationale))
    rat_issues.extend(audit_booking_order(rationale, plan, _region_pair_map(engine, case_id, plan)))
    alloc_issues.extend(audit_allocation_consistency(rationale, plan))
    # A proposed test must say which result changes the plan: primary direction AND the secondary limit
    limit_pat = re.compile(rf"(?<![\d.]){re.escape(f'{float(req.secondary_limit_pct):g}')}(?:\.0+)?\s*%")
    for comp in plan.comparisons:
        if comp.status != "proposed":
            continue
        rule = comp.decision_rule or ""
        if not limit_pat.search(rule):
            comp_issues.append(
                f"Proposed test decision_rule does not state the secondary limit ({req.secondary_operator} {req.secondary_limit_pct:g}%)"
            )
        if not _PRIMARY_DIRECTION_RE.search(rule):
            comp_issues.append(
                "Proposed test decision_rule does not state which primary-metric result would change the plan "
                "(write e.g. 'Switch to B if its cost per <outcome> is lower than A's and <secondary> stays <= <limit>%')"
            )
    exp_cost = expected_test_cost_from_question(req.question)
    if exp_cost is not None:
        for comp in plan.comparisons:
            if comp.status != "proposed" or comp.estimated_cost_usd is None:
                continue
            n_arms = max(2, len(comp.arms))
            exp_n = expected_test_cost_from_question(req.question, arms=n_arms) or exp_cost
            if not _close(float(comp.estimated_cost_usd), exp_n):
                num_issues.append(
                    f"Proposed test estimated_cost_usd={comp.estimated_cost_usd:g} != {n_arms} arms x stated price + fees = {exp_n:g}"
                )

    # Unsupported audio claims & out-of-range video timestamps
    all_ad_copy = " ".join((a.ad_copy or "") for a in engine.ads_by_campaign.get(req.campaign_id, [])).lower()
    if _AUDIO_CLAIM_RE.search(rationale) and not _AUDIO_CLAIM_RE.search(all_ad_copy):
        cre_issues.append("Unsupported audio/voiceover claim in rationale (audio was not analyzed)")
    for crec in plan.creative_recommendations:
        crec_txt = f"{crec.element} {crec.proposed_change} {crec.reason or ''} {crec.reference or ''}"
        if _AUDIO_CLAIM_RE.search(crec_txt) and not _AUDIO_CLAIM_RE.search(all_ad_copy):
            cre_issues.append(f"Unsupported audio claim in creative_recommendation for {crec.ad_variant_id}")
        if crec.ad_variant_id and crec.reference:
            dur_ms = _video_duration_ms(engine, crec.ad_variant_id)
            if dur_ms is not None:
                for mm, ss in re.findall(r"\b(\d{1,2}):(\d{2})(?:\.\d+)?\b", crec.reference):
                    ts_ms = (int(mm) * 60 + int(ss)) * 1000
                    if ts_ms > dur_ms + 500:
                        cre_issues.append(
                            f"Out-of-range video timestamp {mm}:{ss} for {crec.ad_variant_id} (duration {dur_ms}ms)"
                        )

    # Completed A/B test attribution claims
    for comp in plan.comparisons:
        if comp.status == "analyzed" and comp.comparison_id:
            try:
                ab_res = analyze_completed_comparison(
                    engine=engine,
                    comparison_id=comp.comparison_id,
                    as_of=as_of,
                    success_event=req.success_event,
                    secondary_metric=req.secondary_metric,
                    secondary_operator=req.secondary_operator,
                    secondary_limit_pct=req.secondary_limit_pct,
                    objective=req.objective,
                    outcome_value_usd=req.outcome_value_usd,
                    incentive_cost_usd=req.incentive_cost_usd or 0.0,
                )
            except Exception:
                continue
            text_to_check = f"{comp.finding or ''} {rationale}"
            if not ab_res.supports_isolated_attribution and _CAUSAL_ISOLATION_RE.search(text_to_check):
                if "confound" not in text_to_check.lower() and "multiple" not in text_to_check.lower():
                    comp_issues.append(
                        f"Unsupported causal isolation claim for confounded comparison {comp.comparison_id}"
                    )

    return {
        "evidence": ev_issues,
        "numerical": num_issues,
        "allocation": alloc_issues,
        "creative": cre_issues,
        "comparison": comp_issues,
        "rationale": rat_issues,
    }


def evaluate_case_row(
    engine: DataEngine,
    row: dict[str, str],
    trace_data: dict[str, Any] | None = None,
    llm_judge: Any | None = None,
    reference_allocs: list[tuple[str, str, float]] | None = None,
) -> dict[str, Any]:
    """Independently evaluate one CSV row across 7 explicit dimensions."""
    cid = row["case_id"]
    req = engine.get_request(cid)
    as_of = req.as_of

    num_issues: list[str] = []
    alloc_issues: list[str] = []
    constraint_issues: list[str] = []
    evidence_issues: list[str] = []
    creative_issues: list[str] = []
    comparison_issues: list[str] = []
    rationale_issues: list[str] = []
    warnings: list[str] = []

    # 1. Parse JSON fields and validate Pydantic model
    try:
        allocs_raw = json.loads(row["allocations_json"])
        dmetrics_raw = json.loads(row["decision_metrics_json"])
        crecs_raw = json.loads(row["creative_recommendations_json"])
        comps_raw = json.loads(row["comparisons_json"])
        erefs_raw = json.loads(row["evidence_refs_json"])
        unalloc = float(row["unallocated_budget_usd"])
        plan = CampaignPlanRecord(
            case_id=cid,
            allocations=allocs_raw,
            unallocated_budget_usd=unalloc,
            decision_metrics=dmetrics_raw,
            creative_recommendations=crecs_raw,
            comparisons=comps_raw,
            evidence_refs=erefs_raw,
            rationale=row["rationale"],
        )
    except Exception as exc:
        dims = {
            "numerical_correctness": False,
            "allocation_correctness": False,
            "constraint_compliance": False,
            "evidence_grounding": False,
            "creative_analysis_quality": False,
            "comparison_correctness": False,
            "rationale_completeness": False,
        }
        return {
            "case_id": cid,
            "verdict": "FAIL",
            "evidence_ok": False,
            "reasoning_ok": False,
            "decision_ok": False,
            "dimensions": dims,
            "issues": [f"Schema/JSON parse failure: {exc}"],
            "warnings": [],
        }

    # 2. Evidence & temporal validity checks
    valid_sources = _collect_valid_case_source_ids(engine, cid)
    if not plan.evidence_refs:
        evidence_issues.append("evidence_refs_json is empty")
    for ref in plan.evidence_refs:
        if _is_future_source_id(engine, ref.source_id, as_of):
            evidence_issues.append(f"Temporal leakage: cited {ref.source_id} after as_of={as_of}")
        elif ref.source_id not in valid_sources:
            evidence_issues.append(f"Unknown or out-of-scope source_id={ref.source_id}")

    if trace_data is not None:
        called = set(trace_data.get("tool_calls", []))
        if not {"query_performance", "get_case_scopes"}.issubset(called):
            warnings.append("Trace missing core retrieval tool call (query_performance/get_case_scopes)")

    # 3. Independent deterministic metric verification
    # Recompute independently; when the trace shows NL rules (e.g. signed contribution terms), recompute under them
    from code.schemas import StructuredBusinessRules

    metric_rules = None
    for ev in (trace_data or {}).get("events", []):
        if ev.get("type") == "tool_call" and ev.get("tool") in ("optimize_budget", "calculate_metrics"):
            if (ev.get("args") or {}).get("rules"):
                try:
                    metric_rules = StructuredBusinessRules.model_validate(ev["args"]["rules"])
                except Exception:
                    pass
    indep_metrics = calculate_case_metrics(engine, cid, as_of=as_of, rules=metric_rules)
    indep_map = {(m.ad_variant_id, m.scope.scope_id): m for m in indep_metrics.decision_metrics}
    reported_map = {(m.ad_variant_id, m.scope.scope_id): m for m in plan.decision_metrics}

    for pair, im in indep_map.items():
        rm = reported_map.get(pair)
        if rm is None:
            num_issues.append(f"Missing decision_metric entry for eligible pair {pair}")
            continue
        if rm.primary.status != im.primary.status:
            num_issues.append(f"{pair} primary status {rm.primary.status} != {im.primary.status}")
        if rm.secondary.status != im.secondary.status or rm.secondary.meets_limit != im.secondary.meets_limit:
            num_issues.append(
                f"{pair} secondary ({rm.secondary.status}, {rm.secondary.meets_limit}) != ({im.secondary.status}, {im.secondary.meets_limit})"
            )
        if rm.secondary.value != im.secondary.value:
            num_issues.append(f"{pair} secondary value {rm.secondary.value} != {im.secondary.value}")
        if req.objective != "net_value" and rm.primary.value != im.primary.value:
            num_issues.append(f"{pair} primary value {rm.primary.value} != {im.primary.value}")

    # 4. Comparisons & test budget/deadline verification
    valid_ab = set(engine.get_ab_tests_for_case(cid, as_of))
    analyzed_ids = set()
    for comp in plan.comparisons:
        if comp.status == "analyzed":
            if comp.comparison_id not in valid_ab:
                comparison_issues.append(f"Analyzed comparison_id={comp.comparison_id} not valid at {as_of}")
            else:
                analyzed_ids.add(comp.comparison_id)
                recorded_arms = sorted(
                    {
                        r.arm_id
                        for r in engine.ab_rows_by_comparison.get(comp.comparison_id, [])
                        if r.reported_on <= as_of
                    }
                )
                if sorted(comp.arms) != recorded_arms:
                    comparison_issues.append(f"{comp.comparison_id} arms {comp.arms} != {recorded_arms}")
        else:
            if comp.available_for_test_usd is not None and abs(comp.available_for_test_usd - unalloc) > 1e-6:
                num_issues.append(
                    f"Proposed test available_for_test_usd={comp.available_for_test_usd} != unallocated={unalloc}"
                )
            if (
                comp.estimated_cost_usd is not None
                and comp.available_for_test_usd is not None
                and comp.fits_budget is not None
            ):
                expected_fit = comp.available_for_test_usd + 1e-9 >= comp.estimated_cost_usd
                if comp.fits_budget != expected_fit:
                    num_issues.append(f"Proposed test fits_budget={comp.fits_budget} != {expected_fit}")

    for ab_id in valid_ab:
        if ab_id not in analyzed_ids:
            comparison_issues.append(
                f"Missing required completed A/B test {ab_id} (available by {as_of}) in comparisons_json"
            )

    ql = req.question.lower()
    if any(w in ql for w in ("propose", "follow-up", "future test", "draft a controlled test", "sketch the two-arm", "specify a follow-up")):
        if not any(c.status == "proposed" for c in plan.comparisons):
            comparison_issues.append("Request asks to propose a test, but no status='proposed' comparison was returned")

    # 5. Creative inspection & recommendations validation
    camp_ads = {a.ad_id for a in engine.ads_by_campaign.get(req.campaign_id, [])}
    for crec in plan.creative_recommendations:
        if crec.ad_variant_id is not None and crec.ad_variant_id not in camp_ads:
            creative_issues.append(f"creative_recommendation ad_variant_id={crec.ad_variant_id} not in {req.campaign_id}")
        if crec.source_id is not None and _is_future_source_id(engine, crec.source_id, as_of):
            evidence_issues.append(f"creative_recommendation cites future source_id={crec.source_id}")

    if trace_data is None:
        compliance = audit_creative_compliance(engine, cid, plan)
        alloc_issues.extend(compliance["allocation"])
        creative_issues.extend(compliance["creative"])
    else:
        called = set(trace_data.get("tool_calls", []))
        needs_vis = bool(NEEDS_VISUAL_RE.search(ql))
        if needs_vis and not (called & {"inspect_creative", "inspect_video_segment", "compare_creatives"}):
            creative_issues.append("Question requires visual/video-segment inspection, but no vision inspection tool was called")

        # Visual claims are only grounded for ads whose media the agent actually inspected
        inspected: set[str] = set()
        for ev in trace_data.get("events", []):
            if ev.get("type") == "tool_call" and ev.get("tool") in ("inspect_creative", "inspect_video_segment", "compare_creatives"):
                args = ev.get("args") or {}
                inspected.update(str(args[k]) for k in ("ad_id", "ad_id_a", "ad_id_b") if args.get(k))
        compliance = audit_creative_compliance(engine, cid, plan, inspected)
        alloc_issues.extend(compliance["allocation"])
        creative_issues.extend(compliance["creative"])
        for ev in trace_data.get("events", []):
            if ev.get("type") == "tool_call" and ev.get("tool") in ("optimize_budget", "calculate_metrics"):
                for ex in ((ev.get("args") or {}).get("rules") or {}).get("exclusions") or []:
                    if isinstance(ex, dict) and ex.get("ad_id"):
                        alloc_issues.extend(
                            f"Unsupported exclusion: {m}"
                            for m in false_absence_claims(engine, cid, str(ex.get("reason", "")), ad_id=str(ex["ad_id"]))
                        )
        for crec in plan.creative_recommendations:
            ad = engine.ads.get(crec.ad_variant_id or "")
            if ad is None or not ad.media_paths or crec.ad_variant_id in inspected:
                continue
            txt = f"{crec.reference or ''} {crec.reason or ''}"
            if _VISUAL_CLAIM_RE.search(txt):
                creative_issues.append(
                    f"Unsupported visual observation for {crec.ad_variant_id}: media was never inspected in the trace"
                )
        for ad_id in set(re.findall(r"\bad_\d+\b", plan.rationale)):
            ad = engine.ads.get(ad_id)
            if ad is None or not ad.media_paths or ad_id in inspected:
                continue
            for sent in re.split(r"(?<=[.!?])\s+", plan.rationale):
                if ad_id in sent and re.search(r"\b\d{1,2}:\d{2}\b", sent):
                    creative_issues.append(f"Rationale cites a timestamp in {ad_id} whose video was never inspected")
                    break

    # 6. Decision, budget reconciliation & constraint compliance checks
    alloc_sum = sum(a.allocation_usd for a in plan.allocations)
    if abs((alloc_sum + unalloc) - req.budget_usd) > 1e-6:
        alloc_issues.append(
            f"Budget mismatch: alloc({alloc_sum}) + unalloc({unalloc}) != budget({req.budget_usd})"
        )

    # Independent re-optimization: without NL rules applied in the trace, the plan must match the baseline
    rules_applied = trace_data is not None and any(
        ev.get("type") == "tool_call"
        and ev.get("tool") in ("optimize_budget", "calculate_metrics")
        and (ev.get("args") or {}).get("rules")
        for ev in trace_data.get("events", [])
    )
    plan_allocs = sorted((a.ad_variant_id, a.scope.scope_id, round(a.allocation_usd, 2)) for a in plan.allocations)
    if not rules_applied:
        base = optimize_budget(engine, cid, as_of=as_of)
        base_allocs = sorted((a.ad_variant_id, a.scope.scope_id, round(a.allocation_usd, 2)) for a in base.allocations)
        if plan_allocs != base_allocs:
            alloc_issues.append(f"Allocations {plan_allocs} differ from independent re-optimization {base_allocs}")
    else:
        # Independently re-run the optimizer with the exact rules recorded in the trace
        from code.schemas import StructuredBusinessRules

        traced_rules = [
            (ev.get("args") or {}).get("rules")
            for ev in (trace_data or {}).get("events", [])
            if ev.get("type") == "tool_call"
            and ev.get("tool") in ("optimize_budget", "calculate_metrics")
            and (ev.get("args") or {}).get("rules")
        ]
        try:
            rerun = optimize_budget(engine, cid, as_of=as_of, rules=StructuredBusinessRules.model_validate(traced_rules[-1]))
            rerun_allocs = sorted((a.ad_variant_id, a.scope.scope_id, round(a.allocation_usd, 2)) for a in rerun.allocations)
            if plan_allocs != rerun_allocs:
                alloc_issues.append(f"Allocations {plan_allocs} differ from re-optimization with traced rules {rerun_allocs}")
        except Exception:
            warnings.append("NL rules applied via optimize_budget could not be re-validated; constraints checked only")
    if req.objective == "net_value" and req.outcome_value_usd is None and not rules_applied and req.budget_usd > 0:
        alloc_issues.append("net_value request without outcome_value_usd was decided without applying the stated contribution terms")
    if reference_allocs is not None and plan_allocs != reference_allocs:
        alloc_issues.append(f"Allocations {plan_allocs} differ from worked sample plan {reference_allocs}")

    scopes_res = engine.get_case_scopes(cid, as_of=as_of)
    elig_map = {s.scope_id: s for s in scopes_res.eligible_scopes}
    lims_res = engine.get_ad_limits(cid, as_of=as_of)
    lim_map = {(l.scope_id, l.ad_id): l for l in lims_res.limits}
    scope_spend: dict[str, float] = {}

    for a in plan.allocations:
        sid = a.scope.scope_id
        aid = a.ad_variant_id
        amt = a.allocation_usd
        scope_spend[sid] = scope_spend.get(sid, 0.0) + amt

        if sid not in elig_map:
            constraint_issues.append(f"Allocated ${amt} to ineligible/unknown scope {sid}")
        ad_obj = engine.ads.get(aid)
        if ad_obj is None or ad_obj.ad_source != "campaign" or ad_obj.campaign_id != req.campaign_id:
            constraint_issues.append(f"Allocated ${amt} to invalid/peer ad {aid}")

        rm = reported_map.get((aid, sid))
        if rm is None:
            constraint_issues.append(f"Allocated to ({aid}, {sid}) with no decision_metrics entry")
        elif rm.secondary.meets_limit is not True:
            constraint_issues.append(
                f"Allocated to ({aid}, {sid}) with meets_limit={rm.secondary.meets_limit}"
            )

        lim = lim_map.get((sid, aid))
        if lim is not None:
            if lim.remaining_capacity == 0 and amt > 0:
                constraint_issues.append(f"Allocated ${amt} to ({aid}, {sid}) with remaining_capacity=0 ({lim.limit_id})")
            if lim.max_spend_usd is not None and amt > lim.max_spend_usd + 1e-6:
                constraint_issues.append(f"Allocated ${amt} > ad_limit ${lim.max_spend_usd} for ({aid}, {sid})")

    for sid, spent in scope_spend.items():
        sc = elig_map.get(sid)
        if sc and sc.max_spend_usd is not None and spent > sc.max_spend_usd + 1e-6:
            constraint_issues.append(f"Scope {sid} total ${spent} > scope max_spend_usd ${sc.max_spend_usd}")

    # 7. Deterministic factual audit of rationale & text claims
    fact_audit = audit_rationale_facts(engine, cid, plan, valid_sources=valid_sources)
    evidence_issues.extend(fact_audit["evidence"])
    num_issues.extend(fact_audit["numerical"])
    alloc_issues.extend(fact_audit["allocation"])
    creative_issues.extend(fact_audit["creative"])
    comparison_issues.extend(fact_audit["comparison"])
    rationale_issues.extend(fact_audit["rationale"])

    # Optional lightweight LLM semantic judge (runs only when explicitly provided and deterministic checks passed)
    all_det_issues = (
        evidence_issues + num_issues + alloc_issues + constraint_issues + creative_issues + comparison_issues + rationale_issues
    )
    if llm_judge is not None and not all_det_issues:
        try:
            judge_res = llm_judge(req=req, plan=plan)
            if isinstance(judge_res, dict) and not judge_res.get("ok", True):
                rationale_issues.append(f"Semantic judge flag: {judge_res.get('reason', 'incomplete answer')}")
        except Exception as exc:
            warnings.append(f"Semantic judge skipped: {exc}")

    dimensions = {
        "numerical_correctness": len(num_issues) == 0,
        "allocation_correctness": len(alloc_issues) == 0,
        "constraint_compliance": len(constraint_issues) == 0,
        "evidence_grounding": len(evidence_issues) == 0,
        "creative_analysis_quality": len(creative_issues) == 0,
        "comparison_correctness": len(comparison_issues) == 0,
        "rationale_completeness": len(rationale_issues) == 0,
    }
    all_issues = (
        evidence_issues + num_issues + alloc_issues + constraint_issues + creative_issues + comparison_issues + rationale_issues
    )
    evidence_ok = dimensions["evidence_grounding"]
    reasoning_ok = (
        dimensions["numerical_correctness"]
        and dimensions["creative_analysis_quality"]
        and dimensions["comparison_correctness"]
        and dimensions["rationale_completeness"]
    )
    decision_ok = dimensions["allocation_correctness"] and dimensions["constraint_compliance"]
    verdict = "FAIL" if all_issues else ("WARN" if warnings else "PASS")
    return {
        "case_id": cid,
        "verdict": verdict,
        "evidence_ok": evidence_ok,
        "reasoning_ok": reasoning_ok,
        "decision_ok": decision_ok,
        "dimensions": dimensions,
        "issues": all_issues,
        "warnings": warnings,
    }


_BASE_TOOLS = {"get_campaign_brief", "get_case_scopes", "query_performance", "get_ad_limits", "calculate_metrics", "optimize_budget"}


def summarize_trace_steps(trace: dict[str, Any] | None) -> str:
    """One-line account of what the agent did: retrieval, model tool calls, corrections, outcome."""
    if not trace:
        return "no trace"
    tools = [ev.get("tool") for ev in trace.get("events", []) if ev.get("type") == "tool_call"]
    rule_calls = sum(
        1 for ev in trace.get("events", [])
        if ev.get("type") == "tool_call" and ev.get("tool") in ("optimize_budget", "calculate_metrics") and (ev.get("args") or {}).get("rules")
    )
    extra = Counter(t for t in tools if t not in _BASE_TOOLS)
    parts = [
        "retrieved brief/scopes/as-of deliveries/limits; baseline metrics+allocation"
        + ("; A/B pre-analyzed" if "analyze_completed_comparison" in trace.get("tool_calls", []) else ""),
        "model: " + ",".join(m.split(":", 1)[-1] for m in trace.get("models_used", [])),
        f"{trace.get('llm_calls', '?')} LLM call(s)",
    ]
    if extra:
        parts.append("tools: " + ", ".join(f"{k}x{n}" if n > 1 else k for k, n in extra.items()))
    if rule_calls:
        parts.append(f"re-optimized with extracted rules x{rule_calls}")
    if trace.get("corrections_used"):
        parts.append(f"{trace['corrections_used']} targeted correction(s)")
    parts.append(f"status={trace.get('status')}")
    return "; ".join(parts)


def make_llm_judge(client: Any) -> Any:
    """Lightweight semantic check (one fast-tier call): does the plan answer every part of the request?

    Used only for completeness, which code cannot verify; all factual checks stay deterministic.
    """

    def judge(req: Any, plan: CampaignPlanRecord) -> dict[str, Any]:
        comps = "; ".join(f"{c.status}:{c.finding or c.decision_rule or ''}" for c in plan.comparisons)[:600]
        crecs = "; ".join(f"{c.element}:{c.proposed_change}" for c in plan.creative_recommendations)[:400]
        resp = client.chat(
            messages=[
                {
                    "role": "system",
                    "content": 'Grade answer completeness only. Return JSON {"ok": bool, "reason": "<=20 words"}. '
                    "ok=false only if a part of the request is not addressed at all.",
                },
                {
                    "role": "user",
                    "content": f"Request: {req.question}\nRationale: {plan.rationale}\nComparisons: {comps}\nCreative: {crecs}",
                },
            ],
            response_format={"type": "json_object"},
            tier="fast",
            max_tokens=120,
            trace_tag=f"judge_{req.case_id}",
        )
        return json.loads(resp.content or "{}")

    return judge


def _row_allocs(row: dict[str, str]) -> list[tuple[str, str, float]]:
    return sorted(
        (a["ad_variant_id"], a["scope"]["scope_id"], round(float(a["allocation_usd"]), 2))
        for a in json.loads(row["allocations_json"])
    )


def evaluate_csv(
    csv_path: Path,
    dataset_dir: Path = Path("dataset"),
    mode: str = "sample",
    trace_dir: Path | None = None,
    report_out: Path | None = None,
    llm_judge: Any | None = None,
) -> dict[str, Any]:
    engine = DataEngine(dataset_dir)
    expected_ids = (
        list(engine.sample_requests.keys()) if mode == "sample" else list(engine.scored_requests.keys())
    )
    # Worked sample plans are an evaluation-time reference only (never read at inference time)
    reference: dict[str, list[tuple[str, str, float]]] = {}
    ref_path = dataset_dir / "sample_output.csv"
    if mode == "sample" and ref_path.exists() and csv_path.resolve() != ref_path.resolve():
        with ref_path.open("r", encoding="utf-8", newline="") as f:
            reference = {r["case_id"]: _row_allocs(r) for r in csv.DictReader(f)}

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        header = list(reader.fieldnames or [])
        rows = list(reader)

    schema_errors: list[str] = []
    if header != OUTPUT_COLUMNS:
        schema_errors.append(f"Header mismatch: {header} != {OUTPUT_COLUMNS}")

    row_map: dict[str, dict[str, str]] = {}
    for r in rows:
        cid = r["case_id"]
        if cid in row_map:
            schema_errors.append(f"Duplicate case_id: {cid}")
        row_map[cid] = r

    missing_ids = [cid for cid in expected_ids if cid not in row_map]
    extra_ids = [cid for cid in row_map if cid not in set(expected_ids)]
    if missing_ids:
        schema_errors.append(f"Missing {len(missing_ids)} case_ids (e.g. {missing_ids[:5]})")
    if extra_ids:
        schema_errors.append(f"Unexpected {len(extra_ids)} case_ids (e.g. {extra_ids[:5]})")

    verdicts: list[dict[str, Any]] = []
    counts = Counter()

    for cid in expected_ids:
        if cid not in row_map:
            counts["FAIL"] += 1
            verdicts.append(
                {
                    "case_id": cid,
                    "verdict": "FAIL",
                    "evidence_ok": False,
                    "reasoning_ok": False,
                    "decision_ok": False,
                    "issues": ["Missing row in output CSV"],
                    "warnings": [],
                }
            )
            continue
        trace_data = None
        if trace_dir is not None:
            tp = trace_dir / f"{cid}.json"
            if tp.exists():
                try:
                    trace_data = json.loads(tp.read_text(encoding="utf-8"))
                except Exception:
                    trace_data = None
        v = evaluate_case_row(
            engine, row_map[cid], trace_data=trace_data, llm_judge=llm_judge, reference_allocs=reference.get(cid)
        )
        v["steps"] = summarize_trace_steps(trace_data)
        counts[v["verdict"]] += 1
        verdicts.append(v)

    if report_out is not None:
        lines = [
            "# Independent Evaluation Report",
            "",
            f"- **Evaluated CSV:** `{csv_path}`",
            f"- **Mode:** `{mode}` ({len(expected_ids)} expected requests, {len(rows)} CSV rows)",
            f"- **Header & Coverage Errors:** {len(schema_errors)}",
            f"- **Verdicts:** PASS={counts['PASS']}, WARN={counts['WARN']}, FAIL={counts['FAIL']}",
            "",
        ]
        if schema_errors:
            lines.append("## CSV Contract Errors")
            for se in schema_errors:
                lines.append(f"- {se}")
            lines.append("")
        lines.extend(
            [
                "## Per-Case Verdicts",
                "",
                "Dimensions: Num = numerical correctness, Alloc = allocation correctness, Cons = constraint compliance, "
                "Evid = evidence grounding, Crea = creative analysis, Comp = comparison correctness, Rat = rationale completeness. "
                "Any material factual error makes the verdict FAIL.",
                "",
                "| case_id | Verdict | Num | Alloc | Cons | Evid | Crea | Comp | Rat | Agent steps (from trace) | Reason |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        dim_keys = (
            "numerical_correctness", "allocation_correctness", "constraint_compliance", "evidence_grounding",
            "creative_analysis_quality", "comparison_correctness", "rationale_completeness",
        )
        for v in verdicts:
            notes = "; ".join(v["issues"] + v["warnings"]) or "All checks passed."
            notes = notes.replace("|", "\\|")
            dims = v.get("dimensions", {})
            dim_cells = " | ".join("OK" if dims.get(k) else "FAIL" for k in dim_keys)
            steps = (v.get("steps") or "no trace").replace("|", "\\|")
            lines.append(f"| `{v['case_id']}` | **{v['verdict']}** | {dim_cells} | {steps} | {notes} |")
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    return {
        "schema_errors": schema_errors,
        "counts": dict(counts),
        "total_expected": len(expected_ids),
        "verdicts": verdicts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Independent evaluator for Orchestrate output CSVs.")
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--mode", choices=["sample", "scored"], default="sample")
    parser.add_argument("--trace-dir", type=Path, default=None)
    parser.add_argument("--report-out", type=Path, default=None)
    parser.add_argument(
        "--llm-judge", action="store_true", help="Add one fast-tier completeness check per deterministically clean case."
    )
    args = parser.parse_args()

    judge = None
    if args.llm_judge:
        from code.llm_client import LLMClient

        judge = make_llm_judge(LLMClient())
    res = evaluate_csv(
        csv_path=args.csv,
        dataset_dir=args.dataset_dir,
        mode=args.mode,
        trace_dir=args.trace_dir,
        report_out=args.report_out,
        llm_judge=judge,
    )
    print(
        json.dumps(
            {
                "schema_errors": res["schema_errors"],
                "counts": res["counts"],
                "total_expected": res["total_expected"],
            },
            indent=2,
        )
    )
    return 1 if (res["schema_errors"] or res["counts"].get("FAIL", 0) > 0) else 0


if __name__ == "__main__":
    raise SystemExit(main())

