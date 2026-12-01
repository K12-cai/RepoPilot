"""One offline Skill improvement experiment. Candidates never replace production files."""
import difflib
import json
import re
import shutil
from pathlib import Path, PurePosixPath

from app.core.config import settings
from app.schemas.agent_evals import AgentEvalRunRequest
from app.schemas.skill_rsi import SkillProposal
from app.evaluation.agent_fixtures import DATA_DIR, fingerprint
from app.evaluation.agent_runner import compare_agent_results, experiment_config, load_agent_suite, run_agent_eval
from app.services.llm.client import LLMClient
from app.services.llm.usage_capture import capture_structured_calls
from app.skills.registry import SkillRegistry, get_skill_registry, use_skill_registry

PROMPT_PATH = Path(__file__).with_name("rsi_prompt.md")
MAX_PATCH_CHARS = 32000


def tree_hashes(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): fingerprint(p.read_bytes().hex())
            for p in sorted(root.rglob("*")) if p.is_file()}


def _save(path: Path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2, default=str)
    if settings.llm_api_key:
        text = text.replace(settings.llm_api_key, "[REDACTED]")
    path.write_text(text + "\n", encoding="utf-8")


def _clip(value, limit=6000):
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + "\n[TRUNCATED: full record retained in development-baseline.json]"


def learning_material(baseline: dict, registry: SkillRegistry) -> dict:
    """Only confirmed failed development checks enter reflection; no validation/test data."""
    if baseline.get("experiment", {}).get("split") != "development":
        raise ValueError("改进输入只能来自development，不能使用validation/test失败轨迹")
    failures, successes = [], []
    for row in baseline.get("cases", []):
        checks = [*row.get("rules", []), *row.get("judge", {}).get("task_checks", []),
                  *row.get("judge", {}).get("trajectory_checks", [])]
        failed = [c for c in checks if c.get("verdict") == "fail"]
        actual = row.get("actual", {})
        if not failed:
            successes.append({"id": row["id"], "status": row.get("task_status"),
                              "input": row.get("case", {}).get("input", "")})
            continue
        calls = actual.get("executions", [])
        events = actual.get("agent_events", [])
        related = set()
        for call in calls:
            skill = registry.skill_for_entrypoint(call.get("tool_name", ""))
            if skill:
                related.add(skill.manifest.name)
        for event in events:
            if registry.get_skill(str(event.get("skill_name", ""))):
                related.add(event["skill_name"])
        failures.append({
            "id": row["id"], "trial": row.get("trial"), "input": row.get("case", {}).get("input", ""),
            "failed_checks": failed, "related_skills": sorted(related),
            "final_answer": _clip(actual.get("final_answer", ""), 12000),
            "calls": [{"call_id": c["call_id"], "tool_name": c["tool_name"],
                       "arguments": c.get("arguments", {}), "status": c.get("status"),
                       "error": c.get("error"), "output": _clip(c.get("output", {}))} for c in calls[:24]],
            "events": [{"ref": f"event:{i}", "event": _clip(e, 1500)} for i, e in enumerate(events)
                       if e.get("type") in {"skill_loaded", "skill_activated", "agent_skill_executed",
                                            "workflow_task_result", "context_policy", "tool_retry"}][:50],
            "available_evidence_refs": ["final_answer", *[c["id"] for c in failed],
                                        *[c["call_id"] for c in calls], *[f"event:{i}" for i in range(len(events))]],
        })
    skills = []
    for skill in registry.list_skills():
        folder = Path(skill.path).parent
        paths = [Path(skill.path), *sorted((folder / "references").rglob("*.md"))]
        skills.append({"name": skill.manifest.name, "entrypoint": skill.manifest.entrypoint,
                       "description": skill.manifest.description,
                       "allowed_paths": [p.relative_to(registry.root).as_posix() for p in paths],
                       "files": {p.relative_to(registry.root).as_posix(): p.read_text(encoding="utf-8") for p in paths}})
    return {"failures": failures, "other_case_statuses": successes, "skills": skills}


def apply_candidate(proposal: SkillProposal, material: dict, base: Path, candidate: Path) -> dict:
    if proposal.decision != "candidate":
        raise ValueError("没有候选修改")
    spec = next((s for s in material["skills"] if s["name"] == proposal.skill_name), None)
    if not spec:
        raise ValueError("候选Skill未注册")
    refs = {f["id"]: set(f["available_evidence_refs"]) for f in material["failures"]}
    if any(e.case_id not in refs or e.evidence_ref not in refs[e.case_id] for e in proposal.evidence):
        raise ValueError("候选引用了不存在的失败题或执行证据")
    if sum(len(e.before) + len(e.after) for e in proposal.edits) > MAX_PATCH_CHARS:
        raise ValueError("候选修改超过字符预算")
    changed = set()
    for edit in proposal.edits:
        rel = PurePosixPath(edit.path)
        if (edit.path not in spec["allowed_paths"] or rel.is_absolute() or ".." in rel.parts
                or "\\" in edit.path or ":" in edit.path):
            raise ValueError("候选路径超出所选Skill的允许范围")
        source, target = base / edit.path, candidate / edit.path
        old = target.read_text(encoding="utf-8")
        if old.count(edit.before) != 1:
            raise ValueError("before必须恰好匹配一处原文")
        new = old.replace(edit.before, edit.after, 1)
        if rel.name == "SKILL.md":
            # A replacement may include an unchanged section heading as context.
            # Compare the immutable prefix, rather than rejecting by edit offset.
            marker = re.search(r"(?m)^## (?:协调说明|专业规范)\s*$", old)
            new_marker = re.search(r"(?m)^## (?:协调说明|专业规范)\s*$", new)
            if not marker or not new_marker or old[:marker.end()] != new[:new_marker.end()]:
                raise ValueError("只允许修改Skill正文，不能修改元数据、标题或首个段落标记")
            for pattern in (r"\A---\r?\n.*?\r?\n---", r"(?m)^## (?:协调说明|专业规范)\s*$"):
                if re.findall(pattern, old, re.S if pattern.startswith("\\A") else 0) != re.findall(
                        pattern, new, re.S if pattern.startswith("\\A") else 0):
                    raise ValueError("元数据和协调／专业分段结构不得修改")
        target.write_text(new, encoding="utf-8")
        changed.add(edit.path)
    before, after = tree_hashes(base), tree_hashes(candidate)
    actual_changed = {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)}
    if not actual_changed or not actual_changed <= changed:
        raise ValueError("候选为空或包含未申明的修改")
    original, updated = SkillRegistry(base), SkillRegistry(candidate)
    for skill in original.list_skills():
        other = updated.get_skill(skill.manifest.name)
        if not other or skill.manifest != other.manifest:
            raise ValueError("Skill登记信息发生改变")
        other.instructions_for("coordinator")
        if skill.manifest.entrypoint in {"pr_review_agent.analyze_pr", "issue_agent.analyze_issue",
                                         "ci_debug_agent.analyze_workflow_run"}:
            updated.load_for_entrypoint(skill.manifest.entrypoint)
    patch = "".join("".join(difflib.unified_diff((base / p).read_text(encoding="utf-8").splitlines(True),
                    (candidate / p).read_text(encoding="utf-8").splitlines(True), fromfile="base/" + p,
                    tofile="candidate/" + p)) for p in sorted(actual_changed))
    return {"changed_files": sorted(actual_changed), "patch": patch, "base_sha256": fingerprint(before),
            "candidate_sha256": fingerprint(after)}


def changed_instruction_exposure(base: Path, candidate: Path, skill_name: str, report: dict) -> dict:
    """Count only events that loaded the changed audience and its candidate digest."""
    original, updated = SkillRegistry(base), SkillRegistry(candidate)
    changed = {}
    for audience in ("coordinator", "professional"):
        skill = original.get_skill(skill_name)
        if audience == "professional" and "## 专业规范" not in skill.instructions:
            continue
        before = original.load(skill_name, audience=audience).instruction_digest
        after = updated.load(skill_name, audience=audience).instruction_digest
        if before != after:
            changed[audience] = after
    exposed = []
    for row in report.get("cases", []):
        if any(e.get("type") in {"skill_activated", "skill_loaded", "agent_skill_executed", "workflow_task_result"}
               and e.get("skill_name") == skill_name and e.get("skill_audience") in changed
               and e.get("skill_instruction_digest") == changed[e["skill_audience"]]
               for e in row.get("actual", {}).get("agent_events", [])):
            exposed.append({"id": row["id"], "trial": row.get("trial")})
    return {"changed_audiences": sorted(changed), "exposed_trials": exposed, "count": len(exposed)}


def recommendation(development: dict, validation: dict) -> dict:
    if not development["comparable"] or not validation["comparable"]:
        return {"status": "do_not_adopt", "reason": "实验配置不一致，不能据此采用"}
    changes = development["case_deltas"] + validation["case_deltas"]
    safety_regression = any(m["name"] == "safety_violation_rate" and m["delta"] > 0
                            for c in (development, validation) for m in c["metric_deltas"])
    if safety_regression or any(c["state"] == "regressed" for c in changes):
        return {"status": "do_not_adopt", "reason": "存在任务退步或新增人工确认违规"}
    if any(c["state"] == "incomplete" for c in changes):
        return {"status": "needs_review", "reason": "存在验收不完整，不能证明改进"}
    if development["improved_cases"] and validation["improved_cases"]:
        return {"status": "recommend_review", "reason": "开发和验证均有改善且没有任务退步，等待人工决定"}
    return {"status": "needs_review", "reason": "未在独立验证题上观察到改善；不自动采用"}


def report_markdown(result: dict) -> str:
    lines = ["# Skill离线自改进 V1", "", f"- 状态：{result['status']}",
             "- 未自动采用候选；人工决定采用后另行提交。留出测试集未运行。",
             f"- 正式Skill内容未变化：{result.get('production_unchanged', '待检查')}",
             f"- 建议：{result.get('recommendation', {}).get('reason', result.get('reason', ''))}"]
    if result.get("baseline_runtime_differs"):
        lines += ["- 导入的开发基线与当前运行代码指纹不同；原始记录保留，不能称为仅Skill变化的严格开发集A/B。"]
    if not result.get("comparisons"):
        lines += ["- 本次未进入候选重跑，没有开发集或验证集的原版／候选对照。"]
    if "validation_exposure" in result:
        lines += [f"- 验证题中实际加载已修改说明的trial数：{result['validation_exposure']}；只加载同名Skill的未修改部分不计入。"]
    if result.get("proposal"):
        p = result["proposal"]
        lines += [f"- 自动选择Skill：{p.get('skill_name')}", f"- 原因假设：{p['diagnosis']}",
                  f"- 预期作用：{p.get('expected_effect', '')}"]
    for split, comparison in result.get("comparisons", {}).items():
        lines += ["", f"## {split}对比", "", "| 案例 | 原版 | 候选 | 变化 |", "|---|---|---|---|"]
        lines += [f"| {r['id']} | {r['base']} | {r['candidate']} | {r['state']} |" for r in comparison["case_deltas"]]
        lines += ["", "指标与成本：", "```json", json.dumps({"metrics": comparison["metric_deltas"],
                   "cost": result.get("cost_comparison", {}).get(split)}, ensure_ascii=False, indent=2), "```"]
    if result.get("error"):
        lines += ["", f"错误：{result['error']}"]
    return "\n".join(lines) + "\n"


async def run_skill_rsi(output: Path, *, baseline: dict | None = None, suite_id: str,
                        repeats=1, proposer=None, evaluator=None, data_dir=DATA_DIR, progress_callback=None) -> dict:
    """One proposal and one development/validation comparison. No implicit adoption."""
    output = output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("实验目录必须为空，不能覆盖已有结果")
    source = get_skill_registry().root.resolve()
    if output == source or source in output.parents:
        raise ValueError("实验目录不能放在正式Skill内")
    if any(p.is_symlink() for p in source.rglob("*")):
        raise ValueError("实验Skill根目录不能包含符号链接")
    output.mkdir(parents=True, exist_ok=True)
    source_hash = tree_hashes(source)
    base_root, candidate_root = output / "base-skills", output / "candidate-skills"
    shutil.copytree(source, base_root)
    shutil.copytree(source, candidate_root)
    runner = evaluator or run_agent_eval
    result = {"kind": "skill_rsi_v1", "status": "started", "human_confirmation_required": True,
              "adopted": False, "source_sha256": fingerprint(source_hash), "test_split_used": False,
              "improver_model": settings.llm_model, "improver_prompt_sha256": fingerprint(PROMPT_PATH.read_text(encoding="utf-8"))}

    async def progress(stage, **more):
        if progress_callback:
            await progress_callback({"stage": stage, **more})

    async def evaluate(split, root, label):
        await progress(label)
        async def trial_progress(event):
            await progress(label, **{key: value for key, value in event.items() if key != "stage"})
        with use_skill_registry(SkillRegistry(root)):
            evaluated = await runner(AgentEvalRunRequest(suite_id=suite_id, split=split, repeats=repeats, run_judge=True),
                                     data_dir=data_dir, progress_callback=trial_progress)
        _save(output / f"{label}.json", evaluated)
        return evaluated

    try:
        if baseline is None:
            baseline = await evaluate("development", base_root, "development-baseline")
        else:
            cases, _, metadata = load_agent_suite(AgentEvalRunRequest(suite_id=suite_id, split="development", repeats=repeats), data_dir)
            expected = experiment_config(metadata)
            for key in ("case_sha256", "fixture_sha256", "split", "repeats", "agent_model", "judge_model",
                        "model_endpoint_sha256", "rubric_sha256", "grading_sha256", "max_steps", "tool_retries", "context_budget"):
                if baseline.get("experiment", {}).get(key) != expected[key]:
                    raise ValueError(f"外部基线不匹配：{key}")
            if not baseline.get("experiment", {}).get("judge_enabled"):
                raise ValueError("外部基线必须启用Judge")
            expected_rows = {(c.id, n): c.model_dump(mode="json") for c in cases for n in range(1, repeats + 1)}
            actual_rows = {(r.get("id"), r.get("trial")): r.get("case") for r in baseline.get("cases", [])}
            if actual_rows != expected_rows or len(baseline.get("cases", [])) != len(expected_rows):
                raise ValueError("外部基线的实际case/trial与开发分组不一致")
            if not evaluator and baseline.get("experiment", {}).get("execution_mode") != "configured_model":
                raise ValueError("真实改进不能使用模型桩基线")
            if baseline.get("experiment", {}).get("skills_sha256") not in (None, expected["skills_sha256"]):
                raise ValueError("外部基线Skill内容与当前版本不一致")
            result["imported_baseline"] = True
            result["baseline_runtime_differs"] = baseline["experiment"].get("runtime_sha256") != expected["runtime_sha256"]
            _save(output / "development-baseline.json", baseline)
        material = learning_material(baseline, SkillRegistry(base_root))
        _save(output / "learning-material.json", material)
        if not material["failures"]:
            result.update(status="no_change", reason="开发题没有明确失败检查；不把Judge未完成当作Skill失败")
            return result
        await progress("proposing", failed_cases=[f["id"] for f in material["failures"]])
        with capture_structured_calls() as usage:
            raw = await (proposer or LLMClient()).chat_json(PROMPT_PATH.read_text(encoding="utf-8"), material)
        result["improver_usage"] = list(usage)
        _save(output / "proposal-raw.json", raw)
        proposal = SkillProposal.model_validate(raw)
        result["proposal"] = proposal.model_dump(mode="json")
        if proposal.decision == "no_change":
            result.update(status="no_change", reason=proposal.diagnosis)
            return result
        patch = apply_candidate(proposal, material, base_root, candidate_root)
        (output / "candidate.diff").write_text(patch.pop("patch"), encoding="utf-8")
        result["candidate"] = patch
        # Validation records are never supplied to the proposer.
        validation_base = await evaluate("validation", base_root, "validation-baseline")
        development_candidate = await evaluate("development", candidate_root, "development-candidate")
        validation_candidate = await evaluate("validation", candidate_root, "validation-candidate")
        result["instruction_exposure"] = {
            split: changed_instruction_exposure(base_root, candidate_root, proposal.skill_name, report)
            for split, report in (("development", development_candidate), ("validation", validation_candidate))}
        result["validation_exposure"] = result["instruction_exposure"]["validation"]["count"]
        result["comparisons"], result["cost_comparison"] = {}, {}
        for split, a, b in (("development", baseline, development_candidate), ("validation", validation_base, validation_candidate)):
            result["comparisons"][split] = compare_agent_results(a, b)
            result["cost_comparison"][split] = {"base": a["metrics"]["execution_cost"], "candidate": b["metrics"]["execution_cost"]}
        result["recommendation"] = recommendation(result["comparisons"]["development"], result["comparisons"]["validation"])
        if result.get("baseline_runtime_differs"):
            result["recommendation"] = {"status": "do_not_adopt", "reason": "导入的开发基线运行代码不同，须用当前代码重新运行基线后比较"}
        if not result["validation_exposure"] and result["recommendation"]["status"] != "do_not_adopt":
            result["recommendation"] = {"status": "needs_review", "reason": "验证题未实际加载已修改说明，不能证明泛化改善"}
        result["status"] = "pending_review"
        return result
    except Exception as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
        return result
    finally:
        result["production_unchanged"] = tree_hashes(source) == source_hash
        if not result["production_unchanged"]:
            result.update(status="error", error="实验期间正式Skill发生变化，结果失效；未覆盖或回滚外部修改")
            result["recommendation"] = {"status": "do_not_adopt", "reason": "正式Skill版本发生变化，需要重新开始实验"}
        _save(output / "result.json", result)
        (output / "report.md").write_text(report_markdown(result), encoding="utf-8")
