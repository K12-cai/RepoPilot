"""Run an offline Skill experiment on a configured private evaluation suite."""
import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import settings
from app.skills.rsi import run_skill_rsi


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True, help="New empty experiment directory")
    parser.add_argument("--baseline", type=Path, help="Existing real development baseline, never validation/test")
    parser.add_argument("--suite", required=True)
    parser.add_argument("--repeats", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    if not settings.llm_api_key:
        raise SystemExit("Configure LLM_API_KEY in the environment.")
    baseline = json.loads(args.baseline.read_text(encoding="utf-8")) if args.baseline else None

    async def progress(event):
        print(json.dumps(event, ensure_ascii=True), flush=True)

    result = await run_skill_rsi(args.output, baseline=baseline, suite_id=args.suite,
                                 repeats=args.repeats, progress_callback=progress)
    print(json.dumps({"stage": "finished", "status": result["status"],
                      "adopted": result["adopted"], "production_unchanged": result["production_unchanged"],
                      "recommendation": result.get("recommendation"), "reason": result.get("reason"),
                      "error": result.get("error"), "output": str(args.output)}, ensure_ascii=True), flush=True)
    return 1 if result["status"] == "error" else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
