"""Run end-to-end demonstration pipeline on demo_dataset/ (offline mock default, --live optional)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from code.agent import CampaignAgent
from code.creative_engine import CreativeCache, CreativeEngine
from code.data_engine import DataEngine
from code.evaluation.main import evaluate_csv
from code.llm_client import LLMClient, LLMConfig
from code.main import BatchRunner
from code.tests.test_demo import MockDemoBackend


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Agentic Marketing Optimizer on the synthetic demo_dataset.")
    parser.add_argument("--live", action="store_true", help="Use live configured free-tier keys in .env instead of offline mock.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "demo_output")
    args = parser.parse_args()

    demo_dir = ROOT / "demo_dataset"
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.live:
        llm = LLMClient()
    else:
        llm = LLMClient(
            config=LLMConfig(provider="gemini", model="gemini-3.5-flash-lite", vision_provider="gemini", vision_model="gemini-3.5-flash-lite"),
            backend=MockDemoBackend(),
        )

    engine = DataEngine(demo_dir)
    creative = CreativeEngine(engine, llm_client=llm, cache=CreativeCache(out_dir / "creative_cache.json"))
    agent = CampaignAgent(engine, creative, llm)
    runner = BatchRunner(
        agent=agent,
        checkpoint_dir=out_dir / "checkpoints",
        trace_dir=out_dir / "traces",
        workers=1,
    )

    out_csv = out_dir / "output.csv"
    summary = runner.run(
        case_ids=list(engine.scored_requests.keys()),
        output_csv=out_csv,
        resume=False,
        usage_report_path=out_dir / "usage_report.md",
        run_id="demo_run",
    )
    eval_res = evaluate_csv(
        csv_path=out_csv,
        dataset_dir=demo_dir,
        mode="scored",
        trace_dir=out_dir / "traces",
        report_out=out_dir / "evaluation.md",
    )
    print(json.dumps({"batch_summary": summary, "evaluation": {"schema_errors": eval_res["schema_errors"], "counts": eval_res["counts"]}}, indent=2))
    return 0 if (summary["failed"] == 0 and eval_res["counts"].get("FAIL", 0) == 0) else 1


if __name__ == "__main__":
    raise SystemExit(main())

