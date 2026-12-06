"""Scoped SQL queries, authoritative target resolution, and shared review material."""

import json
import re
import uuid
from copy import deepcopy
from datetime import datetime, timezone

from sqlalchemy import or_

from app.db.models import Issue, PullRequest, ToolOutput, WorkflowRun


class TargetResolutionError(ValueError):
    pass


PATTERNS = {
    "pr": (r"(?<![A-Za-z0-9_])(?:pr|pull[\s_-]*request)\s*(?:#|＃|no\.?|number|id)?\s*(\d+)", r"合并请求\s*(?:#|＃|编号)?\s*(\d+)"),
    "issue": (r"(?<![A-Za-z0-9_])issue\s*(?:#|＃|no\.?|number|id)?\s*(\d+)", r"(?:工单|议题)\s*(?:#|＃|编号)?\s*(\d+)"),
    "run": (r"(?<![A-Za-z0-9_])(?:ci|workflow[\s_-]*run)\s*(?:#|＃|no\.?|number|id)?\s*(\d+)", r"(?<![A-Za-z0-9_])run\s*#\s*(\d+)", r"(?:CI\s*运行|工作流运行|流水线)\s*(?:#|＃|编号|ID)?\s*(\d+)"),
}


def explicit_number(message, kind):
    numbers = {int(m.group(1)) for pattern in PATTERNS[kind] for m in re.finditer(pattern, message, re.I)}
    if len(numbers) > 1:
        raise TargetResolutionError("一次调用只能定位一个明确对象，请分别查询。")
    return next(iter(numbers), None)


def merge_request(message):
    lowered = message.lower()
    if any(t in lowered for t in ("不判断是否合并", "不判断能否合并", "只审查", "only review", "do not assess merge")):
        return False
    return bool(re.search(r"(?:能否|能不能|是否|可以|能|可不可以).{0,8}(?:合并|合入)|(?:can|ready|safe|readiness).{0,30}merge|merge.{0,15}(?:ready|readiness)", lowered))


def item_time(row):
    value = row.updated_at or row.created_at or datetime.min.replace(tzinfo=timezone.utc)
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def ci_matches_pr(run, pr):
    """PR-event runs may test a temporary merge commit; use the reported head link too."""
    if not pr.head_sha:
        return False
    numbers = run.pr_numbers or []
    if numbers and pr.number not in numbers:
        return False
    linked_head = (run.pr_head_shas or {}).get(str(pr.number))
    if linked_head:
        return pr.number in numbers and linked_head == pr.head_sha
    if run.head_sha == pr.head_sha:
        return True
    return bool(pr.number in numbers and pr.merge_commit_sha and run.head_sha == pr.merge_commit_sha)


def latest_ci_runs(runs):
    selected = {}
    for run in sorted(runs, key=lambda r: (item_time(r), r.run_attempt or 1), reverse=True):
        key = str(run.github_workflow_id) if run.github_workflow_id else run.name
        selected.setdefault(key, run)
    return list(selected.values())


def pr_payload(pr):
    return {"id": str(pr.id), "number": pr.number, "title": pr.title, "body": pr.body,
            "state": pr.state, "author": pr.author, "head_sha": pr.head_sha,
            "head_branch": pr.head_branch, "base_branch": pr.base_branch,
            "merged_at": pr.merged_at.isoformat() if pr.merged_at else None,
            "files": [{"filename": f.filename, "status": f.status, "additions": f.additions,
                       "deletions": f.deletions, "patch": f.patch} for f in pr.files],
            "comments": [{"body": c.body, "path": c.path, "line": c.line, "author": c.author} for c in pr.review_comments]}


def issue_payload(issue):
    return {"id": str(issue.id), "number": issue.number, "title": issue.title, "body": issue.body,
            "state": issue.state, "labels": issue.labels or [], "assignees": issue.assignees or [], "author": issue.author}


def run_payload(run, detail=True):
    data = {"id": str(run.id), "run_number": run.github_run_id, "name": run.name,
            "status": run.status, "conclusion": run.conclusion, "head_sha": run.head_sha,
            "pr_numbers": run.pr_numbers or [], "pr_head_shas": run.pr_head_shas or {},
            "workflow_id": run.github_workflow_id, "run_attempt": run.run_attempt or 1,
            "updated_at": item_time(run).isoformat()}
    if detail:
        data.update(jobs=run.jobs or [], logs_text=run.logs_text or "")
    return data


class RepositoryTools:
    def __init__(self, db, repo, conversation=None):
        self.db, self.repo, self.conversation = db, repo, conversation
        self.targets = {}
        self.reviews = {}
        self.detail_cache = {}

    def resolve(self, kind, args, message="", *, optional=False):
        cls, number_key = {"pr": (PullRequest, "number"), "issue": (Issue, "number"), "run": (WorkflowRun, "github_run_id")}[kind]
        id_value = args.get(f"{kind}_id")
        number = args.get(f"{kind}_number")
        user_number = explicit_number(message, kind)
        if user_number is not None and number is not None and int(number) != user_number:
            raise TargetResolutionError("工具参数与用户明确指定的编号冲突。")
        number = user_number if user_number is not None else number
        if not id_value and number is None:
            id_value = self.targets.get(f"{kind}_id")
        query = self.db.query(cls).filter(cls.repo_id == self.repo.id)
        if id_value:
            try:
                identity = uuid.UUID(str(id_value))
            except ValueError as exc:
                raise TargetResolutionError("对象ID必须是查询工具返回的真实UUID。") from exc
            row = query.filter(cls.id == identity).one_or_none()
            if row and number is not None and getattr(row, number_key) != int(number):
                raise TargetResolutionError("对象ID与用户指定编号不一致。")
        elif number is not None:
            row = query.filter(getattr(cls, number_key) == int(number)).one_or_none()
        else:
            if optional:
                return None
            raise TargetResolutionError("缺少明确对象，请先用repo.list_*寻找候选，再用repo.get_*取得真实ID。")
        if row is None:
            label = {"pr": "PR", "issue": "Issue", "run": "CI"}[kind]
            reference = f"{label} #{number}" if number is not None else f"{label} {id_value}"
            raise TargetResolutionError(f"当前仓库没有同步 {reference}；不会回退到最新对象。")
        self.targets[f"{kind}_id"] = str(row.id)
        return row

    def related_issues(self, pr):
        numbers = {int(m.group(1)) for m in re.finditer(
            r"\b(?:fix(?:es|ed)?|close[sd]?|resolve[sd]?)\s+(?:issue\s*)?#(\d+)\b", pr.body or "", re.I)}
        return self.db.query(Issue).filter(Issue.repo_id == self.repo.id, Issue.number.in_(numbers)).all() if numbers else []

    def related_runs(self, pr):
        runs = self.db.query(WorkflowRun).filter(WorkflowRun.repo_id == self.repo.id).all()
        return latest_ci_runs([r for r in runs if ci_matches_pr(r, pr)])

    def bundle(self, pr):
        issues, runs = self.related_issues(pr), self.related_runs(pr)
        failed = [r for r in runs if r.conclusion == "failure"]
        context = {"repo_id": str(self.repo.id), "related_issues": [issue_payload(i) for i in issues],
                   "ci_summary": {"head_sha": pr.head_sha, "failed_runs": len(failed),
                                  "latest_failed_run": failed[0].name if failed else None,
                                  "runs": [run_payload(r, False) for r in runs],
                                  "association_verified": bool(runs),
                                  "missing": None if runs else "没有当前提交的可靠CI关联，不能用其他运行代替"}}
        return pr_payload(pr), context, issues, runs

    def evidence(self, refs):
        evidence = []
        for raw in refs or []:
            try:
                identity = uuid.UUID(str(raw))
            except ValueError as exc:
                raise TargetResolutionError("evidence_refs必须是full_output.id引用。") from exc
            query = self.db.query(ToolOutput).filter(ToolOutput.id == identity, ToolOutput.repo_id == self.repo.id)
            query = query.filter(ToolOutput.conversation_id == self.conversation.id) if self.conversation else query.filter(False)
            row = query.one_or_none()
            if row is None:
                raise TargetResolutionError("证据引用不存在或不属于当前会话。")
            evidence.append({"id": str(row.id), "tool_name": row.tool_name, "content": row.output_text[:16000]})
        return evidence

    def reply(self, name, args, data, citations):
        return {"route": "repository_query", "data": data, "answer": json.dumps(data, ensure_ascii=False, default=str),
                "tool_calls": [{"tool_name": name, "arguments": args, "status": "success"}], "citations": citations}

    @staticmethod
    def citation(row, kind):
        return {"type": kind, "id": str(row.id), "title": getattr(row, "title", None) or getattr(row, "name", kind)}

    def tools(self):
        result = {}
        for kind, suffix in (("pr", "pull_requests"), ("issue", "issues"), ("run", "workflow_runs")):
            async def listing(args, context, kind=kind, suffix=suffix):
                cls = {"pr": PullRequest, "issue": Issue, "run": WorkflowRun}[kind]
                query = self.db.query(cls).filter(cls.repo_id == self.repo.id)
                term = str(args.get("query") or "").strip()
                if term:
                    query = query.filter(or_(cls.name.contains(term)) if kind == "run" else or_(cls.title.contains(term), cls.body.contains(term)))
                rows = query.order_by(cls.created_at.desc()).limit(200).all()
                if kind == "run":
                    pr = self.resolve("pr", args, context.get("_request_message", ""), optional=True)
                    if pr:
                        rows = latest_ci_runs([r for r in rows if ci_matches_pr(r, pr)])
                    if args.get("conclusion"):
                        rows = [r for r in rows if r.conclusion == args["conclusion"]]
                    if not pr:
                        rows = sorted(rows, key=item_time, reverse=True)
                start, limit = max(0, int(args.get("offset") or 0)), min(50, max(1, int(args.get("limit") or 20)))
                chosen = rows[start:start + limit]
                data = [run_payload(r, False) if kind == "run" else {"id": str(r.id), "number": r.number,
                         "title": r.title, "body_preview": (r.body or "")[:300], "state": r.state,
                         "updated_at": item_time(r).isoformat()} for r in chosen]
                name = f"repo.list_{suffix}"
                return self.reply(name, args, {"items": data, "has_more": len(rows) > start + limit,
                                             "next_offset": start + len(chosen)},
                                  [self.citation(r, {"pr": "pull_request", "issue": "issue", "run": "workflow_run"}[kind]) for r in chosen])
            result[f"repo.list_{suffix}"] = listing
        for kind, suffix in (("pr", "pull_request"), ("issue", "issue"), ("run", "workflow_run")):
            async def detail(args, context, kind=kind, suffix=suffix):
                row = self.resolve(kind, args, context.get("_request_message") or args.get("message", ""))
                # Resolve under the server-selected repo before consulting the cache.
                key = f"{self.repo.id}:{kind}:{row.id}"
                reused = key in self.detail_cache and not args.get("refresh", False)
                if reused:
                    data = deepcopy(self.detail_cache[key])
                else:
                    if args.get("refresh"):
                        self.db.refresh(row)
                        if kind == "pr":
                            self.db.expire(row, ["files", "review_comments"])
                    data = {"pr": pr_payload, "issue": issue_payload, "run": run_payload}[kind](row)
                    self.detail_cache[key] = deepcopy(data)
                reply = self.reply(f"repo.get_{suffix}", args, data,
                                   [self.citation(row, {"pr": "pull_request", "issue": "issue", "run": "workflow_run"}[kind])])
                reply.update(reused=reused, canonical_target={"repo_id": str(self.repo.id), "type": kind, "id": str(row.id)})
                reply["tool_calls"][0]["reused"] = reused
                return reply
            result[f"repo.get_{suffix}"] = detail
        return result
