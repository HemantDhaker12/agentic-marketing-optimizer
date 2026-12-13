"""Generate a self-contained, 100% synthetic demonstration dataset matching the agent schema."""

from __future__ import annotations

import csv
import shutil
import sqlite3
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "demo_dataset"


def _make_jpg(path: Path, bg: tuple[int, int, int], title: str, subtitle: str, cta: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (640, 360), color=bg)
    draw = ImageDraw.Draw(im)
    draw.rectangle([30, 30, 610, 330], outline=(245, 245, 245), width=3)
    draw.text((55, 70), title, fill=(255, 255, 255))
    draw.text((55, 135), subtitle, fill=(230, 240, 255))
    draw.rectangle([55, 230, 250, 285], fill=(250, 195, 45))
    draw.text((75, 248), cta, fill=(20, 20, 20))
    im.save(path, format="JPEG", quality=88)


def _make_mp4(path: Path, duration_sec: float = 4.0, fps: int = 10) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 480, 270
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (w, h))
    total_frames = int(duration_sec * fps)
    try:
        for i in range(total_frames):
            sec = i / float(fps)
            if sec < 1.5:
                bg = (45, 75, 120)
                label = "APEX BREW COLD FOAM"
            elif sec < 3.0:
                bg = (35, 105, 85)
                label = "ORDER AHEAD IN APP"
            else:
                bg = (140, 80, 35)
                label = "TAP INSTALL NOW"
            frame = np.full((h, w, 3), bg, dtype=np.uint8)
            cv2.putText(frame, label, (40, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(frame)
    finally:
        writer.release()


def build_demo_dataset(dest: Path = OUT_DIR) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "campaign_briefs").mkdir(parents=True, exist_ok=True)
    (dest / "media").mkdir(parents=True, exist_ok=True)

    # 1. Synthetic media assets
    _make_jpg(
        dest / "media" / "apex_promo.jpg",
        bg=(40, 65, 95),
        title="APEX BREW MOBILE ORDER",
        subtitle="Skip the morning queue",
        cta="Order Now",
    )
    _make_mp4(dest / "media" / "apex_video.mp4", duration_sec=4.0, fps=10)
    _make_jpg(
        dest / "media" / "northstar_card.jpg",
        bg=(25, 55, 85),
        title="NORTHSTAR CLOUD PRO",
        subtitle="14-day team workspace trial",
        cta="Start Trial",
    )
    _make_jpg(
        dest / "media" / "apex_gift_1.jpg",
        bg=(95, 50, 45),
        title="APEX GIFT CARDS",
        subtitle="Instant digital coffee gifts",
        cta="Send Gift",
    )
    _make_jpg(
        dest / "media" / "apex_gift_2.jpg",
        bg=(65, 85, 55),
        title="BONUS $5 REWARD",
        subtitle="On digital cards $25+",
        cta="Send Gift",
    )

    # 2. Campaign briefs
    (dest / "campaign_briefs" / "campaign_901.md").write_text(
        "# Apex Brew Cold Foam Launch\n\n"
        "- **Campaign ID** `campaign_901`\n\n"
        "## What the campaign is about\n"
        "Mobile app order-ahead launch for Apex Brew seasonal cold foam drinks.\n\n"
        "## Success criteria\n"
        "- **Primary metric** Cost per confirmed mobile order (USD).\n"
        "- **Qualifying outcome** Confirmed paid mobile order (`confirmed_order`).\n\n"
        "## Budget\n"
        "- **Total budget** USD 180.00\n"
        "- **Testing allowance** USD 50.00\n"
        "- **Decision deadline** 2026-06-25\n",
        encoding="utf-8",
    )
    (dest / "campaign_briefs" / "campaign_902.md").write_text(
        "# Northstar Cloud Pro Trial\n\n"
        "- **Campaign ID** `campaign_902`\n\n"
        "## What the campaign is about\n"
        "B2B SaaS campaign driving activated Pro team trials.\n\n"
        "## Success criteria\n"
        "- **Primary metric** Net contribution (USD) after incentive and media spend.\n"
        "- **Qualifying outcome** Activated team trial (`activated_trial`).\n\n"
        "## Budget\n"
        "- **Total budget** USD 150.00\n"
        "- **Testing allowance** USD 40.00\n"
        "- **Decision deadline** 2026-07-15\n",
        encoding="utf-8",
    )

    # 3. Requests CSVs
    req_cols = [
        "case_id", "campaign_id", "question", "as_of", "decision_deadline", "budget_usd",
        "objective", "success_event", "outcome_value_usd", "incentive_cost_usd",
        "secondary_metric", "secondary_operator", "secondary_limit_pct",
    ]
    sample_rows = [
        {
            "case_id": "case_901",
            "campaign_id": "campaign_901",
            "question": (
                "How should we allocate the $180 budget across eligible placements while keeping 7-day uninstall_rate <= 10%? "
                "Explain the completed North region A/B test, inspect the 00:00-00:03 opening video segment of ad_902, "
                "and propose a follow-up test ($30 media per arm plus $10 setup fee, 2 arms, start 2026-06-08, target 20/arm, "
                "daily capacity 10/arm, 2-day review, needed by 2026-06-20)."
            ),
            "as_of": "2026-06-05",
            "decision_deadline": "2026-06-20",
            "budget_usd": "180",
            "objective": "cost_per_outcome",
            "success_event": "confirmed_order",
            "outcome_value_usd": "",
            "incentive_cost_usd": "",
            "secondary_metric": "uninstall_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": "10",
        },
        {
            "case_id": "case_902",
            "campaign_id": "campaign_902",
            "question": (
                "Maximize net contribution from the $150 budget assuming $30 value per activated_trial and $5 incentive cost "
                "while keeping churn_rate <= 15%. Summarize pooled historical deliveries and explain why pending or ineligible scopes are excluded."
            ),
            "as_of": "2026-07-05",
            "decision_deadline": "2026-07-15",
            "budget_usd": "150",
            "objective": "net_value",
            "success_event": "activated_trial",
            "outcome_value_usd": "30",
            "incentive_cost_usd": "5",
            "secondary_metric": "churn_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": "15",
        },
        {
            "case_id": "case_903",
            "campaign_id": "campaign_901",
            "question": (
                "Maximize confirmed orders from a $100 budget while keeping refund_rate <= 10%. "
                "Inspect the carousel creative ad_905 and note whether any ad cap constrains spend."
            ),
            "as_of": "2026-06-10",
            "decision_deadline": "2026-06-25",
            "budget_usd": "100",
            "objective": "max_confirmed_outcomes",
            "success_event": "confirmed_order",
            "outcome_value_usd": "",
            "incentive_cost_usd": "",
            "secondary_metric": "refund_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": "10",
        },
    ]

    for fname in ("sample_marketing_requests.csv", "marketing_requests.csv"):
        with (dest / fname).open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=req_cols, lineterminator="\n")
            w.writeheader()
            w.writerows(sample_rows)

    with (dest / "output.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow([
            "case_id", "allocations_json", "unallocated_budget_usd", "decision_metrics_json",
            "creative_recommendations_json", "comparisons_json", "evidence_refs_json", "rationale",
        ])

    # 4. SQLite tables (using schema-aligned 900-series synthetic IDs)
    with sqlite3.connect(dest / "ads.sqlite") as conn:
        conn.execute(
            "CREATE TABLE ads (ad_id TEXT PRIMARY KEY, campaign_id TEXT, ad_copy TEXT, cta TEXT, media_path TEXT, ad_source TEXT, brand TEXT)"
        )
        conn.executemany(
            "INSERT INTO ads VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("ad_901", "campaign_901", "Order Apex Brew ahead and skip the line.", "Order Now", "media/apex_promo.jpg", "campaign", "Apex Brew"),
                ("ad_902", "campaign_901", "Order Apex Brew ahead and skip the line.", "Order Now", "media/apex_video.mp4", "campaign", "Apex Brew"),
                ("ad_903", "campaign_902", "Launch your team workspace in minutes.", "Start Trial", "media/northstar_card.jpg", "campaign", "Northstar Cloud"),
                ("ad_904", "campaign_902", "Zero-setup team analytics trial.", "Start Trial", "", "campaign", "Northstar Cloud"),
                ("ad_905", "campaign_901", "Send Apex Brew digital gift cards with a $5 bonus.", "Send Gift", "media/apex_gift_1.jpg\nmedia/apex_gift_2.jpg", "campaign", "Apex Brew"),
                ("ad_999", "campaign_902", "Competitor free dashboard tier.", "Learn More", "", "peer", "RivalCloud"),
            ],
        )

    with sqlite3.connect(dest / "case_scopes.sqlite") as conn:
        conn.execute(
            "CREATE TABLE case_scopes (scope_id TEXT PRIMARY KEY, case_id TEXT, country TEXT, region TEXT, audience TEXT, platform TEXT, channel TEXT, device TEXT, os TEXT, language TEXT, age_band TEXT, eligible INTEGER, max_spend_usd REAL)"
        )
        conn.executemany(
            "INSERT INTO case_scopes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("scope_901", "case_901", "US", "North", "Commuters", "Mobile", "Social", "Phone", "iOS", "en", "25-44", 1, 110.0),
                ("scope_902", "case_901", "US", "East", "Students", "Mobile", "Social", "Phone", "Android", "en", "18-34", 1, 110.0),
                ("scope_903", "case_901", "US", "South", "General", "Mobile", "Social", "Phone", "iOS", "en", "25-54", 0, None),
                ("scope_904", "case_902", "US", "West", "TechLeads", "Web", "Search", "Desktop", "Web", "en", "25-54", 1, 90.0),
                ("scope_905", "case_902", "US", "Midwest", "OpsTeams", "Web", "Search", "Desktop", "Web", "en", "25-54", 1, 80.0),
                ("scope_906", "case_902", "UK", "London", "General", "Web", "Display", "Desktop", "Web", "en", "25-54", 0, None),
                ("scope_907", "case_903", "US", "East", "GiftBuyers", "Mobile", "Social", "Phone", "iOS", "en", "25-44", 1, 100.0),
                ("scope_999", None, "US", "National", "SaaS", "Web", "Search", "Desktop", "Web", "en", "25-54", 1, None),
            ],
        )

    with sqlite3.connect(dest / "delivery_report.sqlite") as conn:
        conn.execute(
            "CREATE TABLE delivery_report (delivery_id TEXT PRIMARY KEY, scope_id TEXT, delivery_date TEXT, impressions INTEGER, clicks INTEGER, interactions INTEGER, video_starts INTEGER, spend_usd REAL, ad_id TEXT)"
        )
        conn.executemany(
            "INSERT INTO delivery_report VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("delivery_901", "scope_901", "2026-06-01", 4000, 180, 45, 2200, 72.0, "ad_902"),
                ("delivery_902", "scope_901", "2026-06-01", 3800, 140, 30, 0, 72.0, "ad_901"),
                ("delivery_903", "scope_902", "2026-06-02", 4200, 195, 50, 2400, 72.0, "ad_902"),
                ("delivery_904", "scope_902", "2026-06-02", 3500, 130, 25, 0, 72.0, "ad_901"),
                ("delivery_905", "scope_903", "2026-06-02", 5000, 250, 60, 0, 80.0, "ad_901"),
                ("delivery_906", "scope_904", "2026-06-28", 2500, 110, 20, 0, 30.0, "ad_903"),
                ("delivery_907", "scope_904", "2026-06-30", 2600, 120, 22, 0, 30.0, "ad_903"),
                ("delivery_908", "scope_905", "2026-07-01", 3000, 140, 28, 0, 50.0, "ad_903"),
                ("delivery_909", "scope_905", "2026-07-03", 2800, 135, 24, 0, 50.0, "ad_904"),
                ("delivery_910", "scope_906", "2026-07-01", 3100, 150, 30, 0, 60.0, "ad_903"),
                ("delivery_911", "scope_907", "2026-06-07", 3600, 165, 40, 0, 60.0, "ad_905"),
                ("delivery_999", "scope_999", "2026-06-25", 6000, 300, 70, 0, 90.0, "ad_999"),
            ],
        )

    with sqlite3.connect(dest / "outcome_reports.sqlite") as conn:
        conn.execute(
            "CREATE TABLE outcome_reports (report_id TEXT PRIMARY KEY, delivery_id TEXT, event TEXT, stage TEXT, count INTEGER, reported_on TEXT, settles_on TEXT, measurement_definition TEXT)"
        )
        conn.executemany(
            "INSERT INTO outcome_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("outcome-report_901", "delivery_901", "confirmed_order", "outcome", 12, "2026-06-04", None, "Paid mobile pickup order"),
                ("outcome-report_902", "delivery_902", "confirmed_order", "outcome", 8, "2026-06-04", None, "Paid mobile pickup order"),
                ("outcome-report_903", "delivery_903", "confirmed_order", "outcome", 12, "2026-06-04", None, "Paid mobile pickup order"),
                ("outcome-report_904", "delivery_904", "confirmed_order", "outcome", None, "2026-06-04", "2026-06-09", "Paid mobile pickup order"),
                ("outcome-report_905", "delivery_905", "confirmed_order", "outcome", 16, "2026-06-04", None, "Paid mobile pickup order"),
                ("outcome-report_998", "delivery_904", "confirmed_order", "outcome", 25, "2026-06-09", None, "Future revision"),
                ("outcome-report_906", "delivery_906", "activated_trial", "outcome", 8, "2026-06-29", None, "Team trial activated"),
                ("outcome-report_916", "delivery_906", "activated_trial", "outcome", 6, "2026-07-02", None, "Team trial activated"),
                ("outcome-report_907", "delivery_907", "activated_trial", "outcome", 6, "2026-07-02", None, "Team trial activated"),
                ("outcome-report_908", "delivery_908", "activated_trial", "outcome", 5, "2026-07-03", None, "Team trial activated"),
                ("outcome-report_909", "delivery_909", "activated_trial", "outcome", 9, "2026-07-04", None, "Team trial activated"),
                ("outcome-report_910", "delivery_910", "activated_trial", "outcome", 15, "2026-07-03", None, "Team trial activated"),
                ("outcome-report_911", "delivery_911", "confirmed_order", "outcome", 15, "2026-06-09", None, "Confirmed gift card order"),
                ("outcome-report_999", "delivery_999", "outbound_click", "funnel", 180, "2026-06-27", None, "Outbound click"),
            ],
        )

    with sqlite3.connect(dest / "secondary_reports.sqlite") as conn:
        conn.execute(
            "CREATE TABLE secondary_reports (report_id TEXT PRIMARY KEY, delivery_id TEXT, metric TEXT, numerator INTEGER, denominator INTEGER, window_days INTEGER, reported_on TEXT, settles_on TEXT)"
        )
        conn.executemany(
            "INSERT INTO secondary_reports VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("secondary-report_901", "delivery_901", "uninstall_rate", 3, 25, 7, "2026-06-04", None),
                ("secondary-report_902", "delivery_902", "uninstall_rate", 1, 25, 7, "2026-06-04", None),
                ("secondary-report_903", "delivery_903", "uninstall_rate", 2, 25, 7, "2026-06-04", None),
                ("secondary-report_904", "delivery_904", "uninstall_rate", None, 25, 7, "2026-06-04", "2026-06-09"),
                ("secondary-report_905", "delivery_905", "uninstall_rate", 1, 25, 7, "2026-06-04", None),
                ("secondary-report_906", "delivery_906", "churn_rate", 1, 15, 7, "2026-07-02", None),
                ("secondary-report_907", "delivery_907", "churn_rate", 2, 15, 7, "2026-07-02", None),
                ("secondary-report_908", "delivery_908", "churn_rate", 2, 20, 7, "2026-07-04", None),
                ("secondary-report_909", "delivery_909", "churn_rate", None, 18, 7, "2026-07-04", "2026-07-10"),
                ("secondary-report_910", "delivery_910", "churn_rate", 1, 20, 7, "2026-07-03", None),
                ("secondary-report_911", "delivery_911", "refund_rate", 2, 20, 7, "2026-06-09", None),
            ],
        )

    with sqlite3.connect(dest / "ad_limits.sqlite") as conn:
        conn.execute(
            "CREATE TABLE ad_limits (limit_id TEXT PRIMARY KEY, scope_id TEXT, ad_id TEXT, max_spend_usd REAL, remaining_capacity INTEGER, effective_on TEXT, reported_on TEXT, reason TEXT)"
        )
        conn.executemany(
            "INSERT INTO ad_limits VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("ad-limit_901", "scope_901", "ad_901", 55.0, None, "2026-06-04", "2026-06-04", "Inventory fulfillment cap on North static placement."),
                ("ad-limit_998", "scope_902", "ad_902", 40.0, None, "2026-06-08", "2026-06-08", "Scheduled post-cutoff cap."),
                ("ad-limit_902", "scope_907", "ad_905", 65.0, None, "2026-06-08", "2026-06-08", "Regional gift card inventory limit."),
            ],
        )

    with sqlite3.connect(dest / "ab_tests.sqlite") as conn:
        conn.execute(
            "CREATE TABLE ab_tests (comparison_id TEXT, arm_id TEXT, delivery_id TEXT, assignment_method TEXT, changed_element TEXT, held_fixed TEXT, reported_on TEXT)"
        )
        conn.executemany(
            "INSERT INTO ab_tests VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("ab-test_901", "arm_01", "delivery_901", "randomized_50_50", "video format", "copy, CTA, North audience", "2026-06-04"),
                ("ab-test_901", "arm_02", "delivery_902", "randomized_50_50", "static image format", "copy, CTA, North audience", "2026-06-04"),
            ],
        )

    with sqlite3.connect(dest / "video_segment_metrics.sqlite") as conn:
        conn.execute(
            "CREATE TABLE video_segment_metrics (segment_report_id TEXT PRIMARY KEY, delivery_id TEXT, segment_start_ms INTEGER, segment_end_ms INTEGER, playbacks_at_start INTEGER, playbacks_at_end INTEGER, cta_clicks INTEGER, reported_on TEXT)"
        )
        conn.executemany(
            "INSERT INTO video_segment_metrics VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                ("video-segment_901", "delivery_901", 0, 3000, 2200, 1450, 88, "2026-06-04"),
                ("video-segment_902", "delivery_903", 0, 3000, 2400, 1680, 120, "2026-06-04"),
            ],
        )


if __name__ == "__main__":
    build_demo_dataset()
    print(f"Generated synthetic demo dataset at {OUT_DIR}")
