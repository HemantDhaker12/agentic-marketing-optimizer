"""Phase 2 Development Evaluator against all 37 sample requests & worked outputs."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from code.comparison_tools import analyze_completed_comparison
from code.data_engine import DataEngine
from code.metric_engine import calculate_case_metrics
from code.optimizer import optimize_budget


def _alloc_map(allocs: list[dict[str, Any]]) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for a in allocs:
        key = (a["ad_variant_id"], a["scope"]["scope_id"])
        out[key] = out.get(key, 0.0) + float(a["allocation_usd"])
    return out


def _metric_map(metrics: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    return {(m["ad_variant_id"], m["scope"]["scope_id"]): m for m in metrics}


def run_dev_eval(dataset_dir: str | Path = "dataset") -> dict[str, Any]:
    engine = DataEngine(dataset_dir)
    sample_out_path = Path(dataset_dir) / "sample_output.csv"
    with sample_out_path.open("r", encoding="utf-8", newline="") as f:
        expected_rows = {r["case_id"]: r for r in csv.DictReader(f)}

    results: list[dict[str, Any]] = []
    summary = Counter()

    for cid, exp in expected_rows.items():
        req = engine.get_request(cid)
        scopes_res = engine.get_case_scopes(cid, as_of=req.as_of)
        perf_res = engine.query_performance(cid, as_of=req.as_of)
        lims_res = engine.get_ad_limits(cid, as_of=req.as_of)
        metrics_res = calculate_case_metrics(engine, cid, as_of=req.as_of)
        opt_res = optimize_budget(engine, cid, as_of=req.as_of)

        # 1. Allocations & Unallocated budget comparison
        exp_allocs = _alloc_map(json.loads(exp["allocations_json"]))
        got_allocs = _alloc_map([a.model_dump() for a in opt_res.allocations])
        exp_unalloc = float(exp["unallocated_budget_usd"])
        got_unalloc = float(opt_res.unallocated_budget_usd)

        alloc_exact = exp_allocs == got_allocs and abs(exp_unalloc - got_unalloc) < 1e-6

        # 2. Decision metrics comparison (primary, secondary, statuses, counts)
        exp_m = _metric_map(json.loads(exp["decision_metrics_json"]))
        got_m = _metric_map([m.to_output_dict() for m in metrics_res.decision_metrics])

        metric_pair_coverage_exact = set(exp_m.keys()) == set(got_m.keys())
        prim_mismatches: list[str] = []
        sec_mismatches: list[str] = []
        status_mismatches: list[str] = []

        for pair, em in exp_m.items():
            gm = got_m.get(pair)
            if gm is None:
                prim_mismatches.append(f"missing {pair}")
                continue
            if em["primary"]["status"] != gm["primary"]["status"]:
                status_mismatches.append(f"{pair} primary status {gm['primary']['status']} != {em['primary']['status']}")
            if em["secondary"]["status"] != gm["secondary"]["status"]:
                status_mismatches.append(f"{pair} secondary status {gm['secondary']['status']} != {em['secondary']['status']}")
            if em["primary"]["value"] != gm["primary"]["value"]:
                prim_mismatches.append(f"{pair} prim {gm['primary']['value']} != {em['primary']['value']}")
            if "spend_usd" in em and em["spend_usd"] != gm.get("spend_usd"):
                prim_mismatches.append(f"{pair} spend {gm.get('spend_usd')} != {em['spend_usd']}")
            if "qualifying_outcomes" in em and em["qualifying_outcomes"] != gm.get("qualifying_outcomes"):
                prim_mismatches.append(f"{pair} outcomes {gm.get('qualifying_outcomes')} != {em['qualifying_outcomes']}")
            if em["secondary"]["value"] != gm["secondary"]["value"] or em["secondary"]["meets_limit"] != gm["secondary"]["meets_limit"]:
                sec_mismatches.append(
                    f"{pair} sec ({gm['secondary']['value']}, {gm['secondary']['meets_limit']}) != ({em['secondary']['value']}, {em['secondary']['meets_limit']})"
                )

        # 3. Constraint compliance & temporal correctness checks
        eligible_ids = {s.scope_id for s in scopes_res.eligible_scopes}
        alloc_eligible_ok = all(sc_id in eligible_ids for (_, sc_id) in got_allocs)
        alloc_budget_ok = abs((sum(got_allocs.values()) + got_unalloc) - req.budget_usd) < 1e-6

        # Check scope caps and ad limits
        scope_totals: dict[str, float] = {}
        for (_, sc_id), amt in got_allocs.items():
            scope_totals[sc_id] = scope_totals.get(sc_id, 0.0) + amt
        cap_ok = True
        for sc in scopes_res.eligible_scopes:
            if sc.max_spend_usd is not None and scope_totals.get(sc.scope_id, 0.0) > sc.max_spend_usd + 1e-6:
                cap_ok = False
        lim_map = {(l.scope_id, l.ad_id): l for l in lims_res.limits}
        for (ad_id, sc_id), amt in got_allocs.items():
            lim = lim_map.get((sc_id, ad_id))
            if lim and lim.max_spend_usd is not None and amt > lim.max_spend_usd + 1e-6:
                cap_ok = False

        # 4. Completed A/B arm calculations if present in sample_output
        exp_comps = [c for c in json.loads(exp["comparisons_json"]) if c.get("status") == "analyzed"]
        ab_ok = True
        ab_notes: list[str] = []
        for ec in exp_comps:
            comp_id = ec["comparison_id"]
            ab_res = analyze_completed_comparison(
                engine=engine,
                comparison_id=comp_id,
                as_of=req.as_of,
                success_event=req.success_event,
                secondary_metric=req.secondary_metric,
                secondary_operator=req.secondary_operator,
                secondary_limit_pct=req.secondary_limit_pct,
                objective=req.objective,
                outcome_value_usd=req.outcome_value_usd,
                incentive_cost_usd=req.incentive_cost_usd or 0.0,
            )
            got_arms = [a.arm_id for a in ab_res.arms]
            if sorted(ec["arms"]) != sorted(got_arms):
                ab_ok = False
                ab_notes.append(f"{comp_id}: arm ids {got_arms} != {ec['arms']}")
            else:
                ab_notes.append(
                    f"{comp_id}: " + ", ".join(
                        f"{a.arm_id}(prim={a.primary_value}, sec={a.secondary_value}%, meets={a.meets_secondary_limit})"
                        for a in ab_res.arms
                    )
                )

        metrics_exact = metric_pair_coverage_exact and not prim_mismatches and not sec_mismatches and not status_mismatches

        summary["total"] += 1
        if alloc_exact:
            summary["alloc_exact"] += 1
        if metrics_exact:
            summary["metrics_exact"] += 1
        if not prim_mismatches:
            summary["primary_exact"] += 1
        if not sec_mismatches:
            summary["secondary_exact"] += 1
        if not status_mismatches:
            summary["status_exact"] += 1
        if alloc_eligible_ok and alloc_budget_ok and cap_ok:
            summary["constraints_ok"] += 1
        if ab_ok:
            summary["ab_ok"] += 1

        results.append(
            {
                "case_id": cid,
                "objective": req.objective,
                "alloc_exact": alloc_exact,
                "exp_allocs": exp_allocs,
                "got_allocs": got_allocs,
                "exp_unalloc": exp_unalloc,
                "got_unalloc": got_unalloc,
                "metrics_exact": metrics_exact,
                "pair_coverage_exact": metric_pair_coverage_exact,
                "exp_pairs_cnt": len(exp_m),
                "got_pairs_cnt": len(got_m),
                "prim_mismatches": prim_mismatches,
                "sec_mismatches": sec_mismatches,
                "status_mismatches": status_mismatches,
                "constraints_ok": alloc_eligible_ok and alloc_budget_ok and cap_ok,
                "future_filtered": perf_res.filtered_future_reports_count + lims_res.filtered_future_count,
                "ab_ok": ab_ok,
                "ab_notes": ab_notes,
            }
        )

    return {"summary": dict(summary), "cases": results}


if __name__ == "__main__":
    report = run_dev_eval()
    print("=== 37-SAMPLE DEVELOPMENT EVALUATION SUMMARY ===")
    for k, v in report["summary"].items():
        print(f"  {k}: {v}")
    print("\n=== PER-CASE DETAILS (MISMATCHES OR NOTES) ===")
    for c in report["cases"]:
        flag = "OK" if (c["alloc_exact"] and c["metrics_exact"] and c["constraints_ok"] and c["ab_ok"]) else "DIFF"
        print(
            f"{c['case_id']:>8} | {flag:4} | alloc_ok={str(c['alloc_exact']):5} | metrics_ok={str(c['metrics_exact']):5} "
            f"| pairs={c['got_pairs_cnt']}/{c['exp_pairs_cnt']} | future_filt={c['future_filtered']}"
        )
        if not c["alloc_exact"]:
            print(f"    ALLOC DIFF: got={c['got_allocs']} (unalloc={c['got_unalloc']}) vs exp={c['exp_allocs']} (unalloc={c['exp_unalloc']})")
        if c["prim_mismatches"]:
            print(f"    PRIM DIFF: {c['prim_mismatches']}")
        if c["sec_mismatches"]:
            print(f"    SEC DIFF: {c['sec_mismatches']}")
        if c["status_mismatches"]:
            print(f"    STATUS DIFF: {c['status_mismatches']}")
        if c["ab_notes"]:
            print(f"    AB: {c['ab_notes']}")
