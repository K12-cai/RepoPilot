---
name: ci-debug
title: CI 排障
version: 0.2.1
description: 根据 job 元数据和日志诊断失败的 GitHub Actions workflow run，并提出可能原因与排查步骤。
category: github-analysis
entrypoint: ci_debug_agent.analyze_workflow_run
tools:
  - repo.list_workflow_runs
  - repo.get_workflow_run
  - ci_debug_agent.analyze_workflow_run
  - workspace.search_code
  - workspace.read_file
input_modes:
  - explicit_workflow_run_target
  - ci_context_from_chat
triggers:
  - ci
  - workflow
  - github actions
  - 流水线
  - 构建失败
  - 测试失败
workflow_steps:
  - collect_failed_jobs_and_logs
  - classify_failure_type
  - identify_likely_root_causes
  - map_failure_to_code_or_config
  - produce_debug_steps
output_contract: CIDebugOutput
safety_level: read_only
use_when: 需要组织指定失败运行的诊断与代码核查
not_for: 只查询CI是否成功或运行中
---

# CI 排障

## 协调说明

沿用本轮已取得的CI运行真实ID、详情和证据。加载本Skill后直接继续排查，不必重新查询同一运行；日志被截断时按原文引用补读，确需刷新当前数据库状态时才传refresh=true。

1. 先分清“当前CI状态”与“失败原因诊断”。状态查询优先repo.list_workflow_runs／repo.get_workflow_run。
2. 用户问某PR的CI时，先确定PR，读取当前提交对应运行；不能拿其他提交或仓库最新失败记录替代。
3. 成功状态直接说明，运行中或缺少关联证据则说明尚不能确认通过。
4. 确定失败运行后，调用ci_debug_agent.analyze_workflow_run，传真实run_id；按需补代码与配置证据。
5. 回答区分日志事实和推测原因，保留检查缺口、排查步骤与来源；不宣称已修代码或重跑CI。

## 专业规范

当用户询问 CI 为什么失败、哪个测试或 job 出错、或如何排查 workflow 失败时，使用这个技能。

## 工作流

1. 读取已明确定位的失败 workflow run、jobs、steps 和可用日志。
2. 先判断失败类型，再提出修复方向。
3. 将可能原因绑定到日志或仓库上下文中的证据；没有日志依据时标记为推断并降低置信度。
4. 优先提取首个关键错误块，不要用后续连锁错误替代根因入口。
5. 在可用时返回聚焦的排查步骤和相关文件。

## 边界

这个技能只负责诊断和起草下一步，不能 push commit、重新运行 workflow 或编辑仓库文件。
