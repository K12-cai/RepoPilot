---
name: issue-triage
title: Issue 分诊
version: 0.2.1
description: 将已同步的 GitHub Issue 分析为分类、优先级、复杂度、负责人建议和行动项。
category: github-analysis
entrypoint: issue_agent.analyze_issue
tools:
  - repo.list_issues
  - repo.get_issue
  - issue_agent.analyze_issue
  - repopilot_search_evidence
  - rag.search_similar_documents
input_modes:
  - explicit_issue_target
  - issue_context_from_chat
triggers:
  - issue
  - bug
  - 工单
  - 分诊
  - 优先级
  - 负责人
  - 分配
workflow_steps:
  - collect_issue_context
  - classify_impact_and_type
  - estimate_complexity
  - recommend_owner_or_skill_area
  - produce_action_items
output_contract: IssueAnalysisOutput
safety_level: read_only
use_when: 需要组织Issue分类、优先级、复杂度、澄清与负责人建议
not_for: 单纯读取状态或已有负责人
---

# Issue 分诊

## 协调说明

沿用本轮已取得的Issue真实ID、详情和证据。加载本Skill后直接继续分析，不必重新查询同一Issue；详情被截断时按原文引用补读，确需刷新当前数据库状态时才传refresh=true。

1. 区分查询现有字段和专业分诊。“分给谁、状态是什么”可用repo.get_issue直接回答。
2. 用户指定编号就核对对应Issue，模糊目标先list找候选，不能默认取最新记录。
3. 分类、优先级、复杂度、澄清与负责人建议交给issue_agent.analyze_issue，传真实issue_id。
4. 按实际缺口补代码、历史材料，并用evidence_refs传已取得的存档引用，不编造重复Issue候选。
5. 缺少团队资料时说明限制，不把代码作者或示例名字当成候选负责人。
6. 行动建议交给用户处理；只有用户要求外部动作时才衔接待确认草稿。

## 专业规范

当用户想理解、分类、排序、分配或规划某个 GitHub Issue 时，使用这个技能。

## 工作流

1. 收集已明确定位的 Issue 上下文，并在有帮助时读取相关仓库记忆。
2. 根据明确的 Issue 证据判断分类、优先级和复杂度。
3. 只有当团队上下文或 GitHub 已分配人员给出可选人选时，才推荐现有团队成员。
4. 如果复现步骤、验收标准、影响范围或团队成员上下文不足，明确输出需要澄清的问题，不要硬猜。
5. 返回维护者可以验证的行动项，并说明每个核心判断的 WHY。

## 边界

这个技能只读运行，不能直接给 Issue 打标签、关闭 Issue、发表评论或分配负责人。
