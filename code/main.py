"""Batch execution runner for HackerRank Orchestrate December 2026."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

# Support running both as `python code/main.py` and `python -m code.main`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from code.agent import CampaignAgent
from code.creative_engine import CreativeCache, CreativeEngine
from code.data_engine import DataEngine
from code.llm_client import BillingQuotaExhaustedError, LLMClient, ProviderAuthError, run_preflight, sanitize_error_text
from code.schemas import OUTPUT_COLUMNS, CampaignPlanRecord


def write_usage_report_markdown(
    path: Path,
    usage_summary: dict[str, Any],
    total_requests: int,
    completed_requests: int,
    failed_requests: int,
    run_id: str,
) -> None:
    """Write evaluation/usage_report.md matching problem_statement.md requirements."""
    denom = max(1, completed_requests)
    tot_tok = usage_summary.get("total_tokens", 0)
    tot_cost = usage_summary.get("estimated_cost_usd", 0.0)
    lines = [
        "# Token Usage & Cost Report",
        "",
        f"- **Run ID:** `{run_id}` (usage summed over {usage_summary.get('invocations', 1)} resumed invocation(s))",
        f"- **Requests in batch:** {total_requests} (completed: {completed_requests}, failed: {failed_requests})",
        f"- **Total model calls:** {usage_summary.get('calls', 0)} (retries: {usage_summary.get('retries', 0)})",
        f"- **Total input tokens:** {usage_summary.get('input_tokens', 0):,}",
        f"- **Total output tokens:** {usage_summary.get('output_tokens', 0):,}",
        f"- **Total tokens:** {tot_tok:,}",
        f"- **Average tokens per completed request:** {tot_tok / denom:,.1f}",
        f"- **Estimated total cost (USD):** ${tot_cost:.4f}",
        f"- **Estimated cost per completed request (USD):** ${tot_cost / denom:.6f}",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in usage_summary.get("by_model", {}).values():
        lines.append(
            f"| {m['provider']} | `{m['model']}` | {m['calls']} | {m['input_tokens']:,} | "
            f"{m['output_tokens']:,} | {m['total_tokens']:,} | ${m['estimated_cost_usd']:.4f} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def aggregate_usage_ledger(ledger_path: Path) -> dict[str, Any]:
    """Sum usage across every invocation recorded for one checkpoint directory."""
    total: dict[str, Any] = {
        "calls": 0, "retries": 0, "failures": 0, "pace_wait_sec": 0.0, "input_tokens": 0,
        "output_tokens": 0, "total_tokens": 0, "estimated_cost_usd": 0.0, "by_model": {}, "invocations": 0,
    }
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        u = json.loads(line)["usage"]
        total["invocations"] += 1
        for k in ("calls", "retries", "failures", "pace_wait_sec", "input_tokens", "output_tokens", "total_tokens", "estimated_cost_usd"):
            total[k] += u.get(k, 0)
        for key, m in u.get("by_model", {}).items():
            agg = total["by_model"].setdefault(
                key, {"provider": m["provider"], "model": m["model"], "calls": 0, "input_tokens": 0,
                      "output_tokens": 0, "total_tokens": 0, "estimated_cost_usd": 0.0},
            )
            for k in ("calls", "input_tokens", "output_tokens", "total_tokens", "estimated_cost_usd"):
                agg[k] += m.get(k, 0)
    return total


class BatchRunner:
    """Concurrent, checkpointed batch runner with atomic CSV output and official trace logging."""

    def __init__(
        self,
        agent: CampaignAgent,
        checkpoint_dir: Path,
        trace_dir: Path,
        workers: int = 4,
    ) -> None:
        self.agent = agent
        self.checkpoint_dir = checkpoint_dir
        self.trace_dir = trace_dir
        self.workers = max(1, workers)
        self._lock = threading.Lock()

    def _checkpoint_path(self, case_id: str) -> Path:
        return self.checkpoint_dir / f"{case_id}.json"

    def _trace_path(self, case_id: str) -> Path:
        return self.trace_dir / f"{case_id}.json"

    def _load_checkpoint(self, case_id: str) -> dict[str, Any] | None:
        p = self._checkpoint_path(case_id)
        if not p.exists():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            CampaignPlanRecord.model_validate(data["plan"])
            return data
        except Exception:
            return None

    def _save_checkpoint(self, case_id: str, plan: CampaignPlanRecord, trace: dict[str, Any]) -> None:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        cp_tmp = self._checkpoint_path(case_id).with_suffix(".tmp")
        cp_tmp.write_text(
            json.dumps({"case_id": case_id, "plan": plan.model_dump(), "trace": trace}, ensure_ascii=False),
            encoding="utf-8",
        )
        cp_tmp.replace(self._checkpoint_path(case_id))

        tr_tmp = self._trace_path(case_id).with_suffix(".tmp")
        tr_tmp.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
        tr_tmp.replace(self._trace_path(case_id))

    def run(
        self,
        case_ids: list[str],
        output_csv: Path,
        resume: bool = True,
        usage_report_path: Path | None = None,
        run_id: str = "run",
    ) -> dict[str, Any]:
        # Deduplicate preserving input order
        ordered_ids = list(dict.fromkeys(case_ids))
        plans_by_id: dict[str, CampaignPlanRecord] = {}
        traces_by_id: dict[str, dict[str, Any]] = {}
        failures: dict[str, dict[str, str]] = {}

        pending_ids: list[str] = []
        if resume:
            for cid in ordered_ids:
                cp = self._load_checkpoint(cid)
                if cp is not None:
                    plans_by_id[cid] = CampaignPlanRecord.model_validate(cp["plan"])
                    traces_by_id[cid] = cp.get("trace", {})
                else:
                    pending_ids.append(cid)
        else:
            pending_ids = ordered_ids

        def _process_one(cid: str) -> tuple[str, CampaignPlanRecord, dict[str, Any]]:
            plan, trace = self.agent.run_case(cid)
            return cid, plan, trace

        fatal_abort_err: Exception | None = None
        if self.workers == 1:
            for idx, cid in enumerate(pending_ids, 1):
                try:
                    _, plan, trace = _process_one(cid)
                    self._save_checkpoint(cid, plan, trace)
                    plans_by_id[cid] = plan
                    traces_by_id[cid] = trace
                except (BillingQuotaExhaustedError, ProviderAuthError) as exc:
                    failures[cid] = {"error_type": type(exc).__name__, "error": sanitize_error_text(str(exc))}
                    fatal_abort_err = exc
                    break
                except Exception as exc:
                    failures[cid] = {"error_type": type(exc).__name__, "error": sanitize_error_text(str(exc))}
        else:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                fut_map = {pool.submit(_process_one, cid): cid for cid in pending_ids}
                for fut in as_completed(fut_map):
                    cid = fut_map[fut]
                    try:
                        _, plan, trace = fut.result()
                        self._save_checkpoint(cid, plan, trace)
                        with self._lock:
                            plans_by_id[cid] = plan
                            traces_by_id[cid] = trace
                    except (BillingQuotaExhaustedError, ProviderAuthError) as exc:
                        with self._lock:
                            failures[cid] = {"error_type": type(exc).__name__, "error": sanitize_error_text(str(exc))}
                            fatal_abort_err = exc
                    except Exception as exc:
                        with self._lock:
                            failures[cid] = {"error_type": type(exc).__name__, "error": sanitize_error_text(str(exc))}

        # Write atomic CSV ONLY for successfully completed records (never fabricate failed rows)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        tmp_csv = output_csv.with_suffix(".tmp")
        written_rows = 0
        with tmp_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
            writer.writeheader()
            for cid in ordered_ids:
                if cid in plans_by_id:
                    writer.writerow(plans_by_id[cid].to_csv_row())
                    written_rows += 1
        tmp_csv.replace(output_csv)

        if failures:
            fail_path = self.trace_dir / "failures.json"
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            fail_path.write_text(json.dumps(failures, indent=2), encoding="utf-8")

        usage = self.agent.llm.usage
        usage_dict = {
            "calls": usage.calls,
            "retries": usage.retries,
            "failures": usage.failures,
            "pace_wait_sec": round(usage.pace_wait_sec, 2),
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "total_tokens": usage.total_tokens,
            "estimated_cost_usd": round(usage.estimated_cost_usd, 6),
            "by_model": usage.by_model,
        }
        # A scored run may span several resumed invocations (quota resets); the ledger keeps their usage
        ledger_path = self.checkpoint_dir / "usage_ledger.jsonl"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8", newline="\n") as lf:
            lf.write(json.dumps({"run_id": run_id, "finished_at": datetime.now().isoformat(), "usage": usage_dict}) + "\n")
        if usage_report_path is not None:
            write_usage_report_markdown(
                usage_report_path,
                aggregate_usage_ledger(ledger_path),
                total_requests=len(ordered_ids),
                completed_requests=written_rows,
                failed_requests=len(failures),
                run_id=run_id,
            )

        summary = {
            "run_id": run_id,
            "total_requested": len(ordered_ids),
            "resumed_from_checkpoint": len(ordered_ids) - len(pending_ids),
            "completed": written_rows,
            "failed": len(failures),
            "failures": failures,
            "output_csv": str(output_csv),
            "usage": usage_dict,
            "creative_cache": {
                "hits": self.agent.creative_engine.stats_hits,
                "misses": self.agent.creative_engine.stats_misses,
                "cached_items": self.agent.creative_engine.cache.size,
            },
            "aborted_error": sanitize_error_text(str(fatal_abort_err)) if fatal_abort_err else None,
        }
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        (self.trace_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run HackerRank Orchestrate marketing allocation agent.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--mode", choices=["sample", "scored"], default="scored")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--case-ids", type=str, default=None, help="Comma-separated case IDs")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--run-id", type=str, default=datetime.now().strftime("run_%Y%m%d_%H%M%S"))
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--trace-dir", type=Path, default=None)
    parser.add_argument("--cache-path", type=Path, default=Path("code/.cache/creative_cache.json"))
    parser.add_argument("--usage-report", type=Path, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--skip-preflight", action="store_true")
    args = parser.parse_args()

    llm_client = LLMClient()
    if not args.skip_preflight:
        pre = run_preflight(llm_client, quick=True)
        if not pre["checks"].get("auth_and_text", {}).get("ok"):
            print("Preflight failed:", json.dumps(pre, indent=2), file=sys.stderr)
            return 2

    engine = DataEngine(args.dataset_dir)
    creative_engine = CreativeEngine(
        data_engine=engine,
        llm_client=llm_client,
        cache=CreativeCache(args.cache_path),
    )
    agent = CampaignAgent(data_engine=engine, creative_engine=creative_engine, llm_client=llm_client)

    if args.case_ids:
        case_ids = [c.strip() for c in args.case_ids.split(",") if c.strip()]
    elif args.mode == "sample":
        case_ids = list(engine.sample_requests.keys())
    else:
        case_ids = list(engine.scored_requests.keys())

    if args.limit is not None:
        case_ids = case_ids[: args.limit]

    output_csv = args.output or (
        Path("output.csv") if args.mode == "scored" else Path(f"code/.runs/{args.run_id}/sample_output_pred.csv")
    )
    checkpoint_dir = args.checkpoint_dir or Path(f"code/.checkpoints/{args.mode}")
    trace_dir = args.trace_dir or Path(f"code/traces/{args.run_id}")

    runner = BatchRunner(agent=agent, checkpoint_dir=checkpoint_dir, trace_dir=trace_dir, workers=args.workers)
    summary = runner.run(
        case_ids=case_ids,
        output_csv=output_csv,
        resume=not args.no_resume,
        usage_report_path=args.usage_report,
        run_id=args.run_id,
    )
    print(json.dumps(summary, indent=2))
    return 1 if summary["failed"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())

