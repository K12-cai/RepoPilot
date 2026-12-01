"""Run from repository root: python backend/scripts/run_agent_eval.py --suite my-suite --split all."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.schemas.agent_evals import AgentEvalRunRequest
from app.evaluation.agent_runner import run_agent_eval


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True)
    parser.add_argument("--split", choices=["all", "development", "validation", "test"], default="all")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--no-judge", action="store_true", help="仅调试执行与规则，语义验收不会冒充通过")
    parser.add_argument("--output", type=Path, default=Path(".data/evals/agent-v2.json"))
    args = parser.parse_args()
    result = asyncio.run(run_agent_eval(AgentEvalRunRequest(suite_id=args.suite, split=args.split,
                                                          repeats=args.repeats, run_judge=not args.no_judge)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    args.output.with_suffix(".md").write_text(result["report_markdown"], encoding="utf-8")
    print(result["report_markdown"])
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
