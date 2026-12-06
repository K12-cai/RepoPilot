---
name: pr-review
title: PR 审查
version: 0.2.1
description: 审查已同步的 Pull Request，输出摘要、关键变更、P1/P2/P3 分级发现、阻塞项、测试缺口和需要关注的文件。
category: github-analysis
entrypoint: pr_review_agent.analyze_pr
tools:
  - repo.list_pull_requests
  - repo.get_pull_request
  - pr_review_agent.analyze_pr
  - workflow.run_engineering_review
  - workspace.read_file
  - workspace.search_code
  - rag.search_similar_documents
  - safety_agent.classify_action_risk
input_modes:
  - explicit_pr_target
  - pr_context_from_chat
triggers:
  - pr
  - pull request
  - 合并请求
  - 代码审查
  - review
  - 能不能合并
workflow_steps:
  - collect_pr_diff_and_comments
  - summarize_key_changes
  - classify_findings_by_p1_p2_p3
  - identify_risky_files
  - propose_tests
  - produce_merge_readiness_notes
output_contract: PRReviewOutput
safety_level: read_only
use_when: 需要组织指定PR的代码审查、补证或合并判断流程
not_for: 单纯查询已有文件列表或状态，不需要加载完整协调说明
---

# PR 审查

## 协调说明

沿用本轮已取得的PR真实ID、详情和证据。加载本Skill不需要重新收集同一份材料；编号和ID指向同一PR时也不要重复查询。详情不足时按原文引用补读，确需刷新当前数据库状态时才传refresh=true。

1. 先确认用户是在查PR字段、审查代码风险，还是判断能否合并。
2. 明确编号可直接用repo.get_pull_request；目标模糊时先list找候选，不用最新PR替代。
3. 简单文件列表、状态等依据查询结果回答，不必启动专业审查。
4. 代码风险分析交给pr_review_agent.analyze_pr，传真实pr_id；按需读工作区或查历史，通过evidence_refs交接已取得材料。
5. 合并判断必须调用workflow.run_engineering_review；后端会准备关联Issue与当前提交CI，不要求预先查询全部材料。
6. 用户要求准备评论时，根据同目标审查结果撰写draft_text，交给安全草稿工具，返回待确认草稿。
7. 最终说明结论、依据、缺口与下一步；不能把建议或待确认草稿说成已经执行。

## 专业规范

分析调用方已明确定位的PR代码变更，输出专业审查意见；综合合并判断仍由工程工作流组织。

审查时参考 `references/risk-checklist.md`，根据实际变更面选择检查项；没有相关证据时不要机械制造风险。

## 工作流

1. 收集 PR 标题、正文、变更文件、patch 和 Review 评论。
2. 用维护者能快速理解的语言总结实现变化。
3. 按 P1/P2/P3 输出 `review_findings`，每条都要有证据、需要动作和是否阻塞。
4. P1/P2 必须进入 `blocking_issues`，且不能给出「建议合入」。
5. 标出风险点和需要重点关注的文件。
6. 给出与变更面匹配的测试建议。

## 分级标准

- P1：会导致功能错误、安全问题、数据风险或失败 CI 阻塞，必须修复后再放行。
- P2：测试覆盖不足、重要边界遗漏、有证据确认尚未处理的 review comment、敏感文件缺少验证，必须补齐验证后再放行。
- P3：风格、命名、可维护性建议或非阻断改进，可以进入 backlog。

不能用「looks good」「没什么大问题」替代审查结论。没有 P1/P2 时，也要说明依据、保留的 P3 建议和最终人工确认 checklist。

## 边界

这个技能只生成审查建议，不能在 GitHub 上批准、要求修改、合并或发表评论。

CI摘要只代表传入的当前提交证据；缺少CI关联不等于成功。存在评论不证明评论尚未解决，缺乏状态证据时只能建议核实。
