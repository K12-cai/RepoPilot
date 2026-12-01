# RepoPilot

**面向 GitHub 仓库的研发协作 Agent**

RepoPilot 把 Issue、PR、CI 记录、仓库代码和项目文档集中到一个工作台。输入仓库问题后，可以查具体记录、核对代码或调度多 Agent 工程审查，并在同一处查看证据、工具轨迹和合并建议。

![RepoPilot 工作台](docs/images/workspace.png)

## 核心能力

| 模块 | 实现 |
| --- | --- |
| 仓库接入 | 使用 GitHub 链接接入，后台下载代码、同步 Issue、PR 和 GitHub Actions 运行记录。 |
| 工具调用 | ChatAgent 按需查询业务记录、搜索和读取工作区代码、检索知识库或回查会话资料。后端校验工具参数和仓库访问范围。 |
| 专用分析 | IssueAgent 判断类型和优先级并给出处理建议。PRAgent 分析 diff、风险点和测试缺口。CIAgent 从失败任务和日志中整理排查线索。 |
| 多 Agent 工程审查 | Planner 拆解任务，执行器按依赖调度，无依赖任务可并发。Observer 检查失败、证据缺口和结论冲突，必要时触发重规划，再汇总建议和证据。 |
| RAG | 前置检索和 Agent 主动补查共用混合检索链路。业务数据同步后后台更新索引，复用正文未变化的片段向量。 |
| 上下文与记忆 | 按输入预算整理历史、会话记忆和相关证据，保留来源用于分页回读。审核后的项目知识可以在同一仓库内跨会话检索。 |
| 权限与确认 | 浏览器自动创建本地身份。仓库按成员角色授权，聊天和会话记忆按用户隔离。GitHub 写操作先生成草稿，由有权限的用户确认。 |
| 评测与 Skill 迭代 | 支持 RAG 和 Agent 离线评测。Skill 迭代根据失败轨迹和评测反馈生成候选补丁，使用固定数据做对照和回归验证。 |

## 系统架构

```mermaid
flowchart TD
    UI["Next.js 工作台"] --> API["FastAPI · 身份和仓库权限校验"]
    API --> CTX["上下文组装 · 对话、记忆与前置检索"]
    CTX --> CHAT["ChatAgent · 模型决策与工具调用"]
    CHAT --> DATA["业务查询与工作区读代码"]
    CHAT --> RAG["RAG 与会话资料回读"]
    CHAT --> SPECIALISTS["Issue、PR、CI 专用分析"]
    CHAT --> PLAN["Planner · 工程审查计划"]
    PLAN --> WORKERS["按依赖调度专用 Agent"]
    WORKERS --> OBS["Observer · 检查结果与证据"]
    OBS -->|"需要补查"| PLAN
    OBS --> SYNTH["汇总工程建议与证据"]
    SYNTH --> CHAT
    CHAT --> DRAFT["外部写操作草稿"]
    DRAFT --> CONFIRM["人工确认后调用 GitHub API"]
    CHAT --> RESULT["回答、引用与执行轨迹"]
    RESULT --> STORE["归档消息和更新会话记忆"]
```

### 一次 PR 合并检查

以「PR #25 能合并吗？」为例，ChatAgent 确认目标 PR 后发起工程审查。工作流结合代码改动、Review 意见和关联 Issue 核对风险，并检查 CI 记录是否对应这个 PR 的当前提交。

报告列出当前的阻塞项、已取得的证据和仍需核实的事项。比如没有找到当前提交对应的 CI 记录时，它会指出还缺哪项验证。需要把审查结论发到 GitHub 时，可以先生成评论草稿，再由有权限的用户确认发送。

## 技术栈

| 层级 | 技术 |
| --- | --- |
| 后端 | Python 3.12、FastAPI、Pydantic、SQLAlchemy |
| Agent | LangGraph、LangChain、Markdown Skills、stdio MCP |
| 前端 | Next.js、React、TypeScript、Tailwind CSS |
| 数据 | MySQL 存业务数据、会话和知识正文，Milvus 存向量 |
| 评测 | Ragas Faithfulness、规则校验、LLM-as-Judge |
| 部署 | Docker Compose |

## 快速启动

准备 Docker Desktop 或 Docker Engine，以及支持 Compose 的 Docker CLI。首次构建需要访问镜像仓库和 Python、npm 依赖源。

### 1. 配置模型

在项目根目录复制 [.env.example](.env.example) 为 `.env`。

```powershell
Copy-Item .env.example .env
```

macOS 或 Linux 使用 `cp .env.example .env`。在 `.env` 中填入可调用对应模型的凭据。

| 用途 | 凭据 | 默认模型 |
| --- | --- | --- |
| 对话、专用分析、评测回答 | `LLM_API_KEY` | `qwen3.7-flash` |
| 查询与文档向量 | `EMBEDDING_API_KEY` | `qwen3.7-text-embedding-flash`，1024 维 |
| 检索结果重排 | `RERANK_API_KEY` | `qwen3.7-text-rerank` |

各服务的地址用 `LLM_BASE_URL`、`EMBEDDING_BASE_URL`、`RERANK_BASE_URL` 配置。Ragas 可以通过 `RAGAS_JUDGE_*` 使用独立的评分凭据和模型，留空时走聊天模型配置。

### 2. 启动服务

```shell
docker compose up -d --build --wait
```

| 服务 | 本机地址 |
| --- | --- |
| 工作台 | [localhost:3003](http://localhost:3003) |
| API 文档 | [localhost:18001/docs](http://localhost:18001/docs) |
| 后端健康检查 | [localhost:18001/health](http://localhost:18001/health) |

前端通过同源 `/api` 访问后端。需要调整本机端口时，在 `.env` 中设置 `FRONTEND_PORT`、`BACKEND_PORT`、`MYSQL_PORT` 或 `MILVUS_PORT`。

### 3. 接入仓库

1. 在「仓库接入」中粘贴 GitHub 仓库链接，点击「连接并自动同步」。
2. 在工作台选择仓库。可以问「PR #25 改了什么」「当前有哪些失败的 CI」，也可以在 PR 详情里直接启动专用审查。
3. 如需检索项目文档，可扫描仓库中的 README 和文档目录，也可以在知识库上传团队资料。

![RepoPilot 仓库接入](docs/images/repository-connect.png)

公开仓库可以留空 GitHub Token。接入私有仓库或保存个人 GitHub 凭据时，先配置 `TOKEN_ENCRYPTION_KEY`，再提供具有相应仓库权限的 Token。

「下载父目录」可以留空，也可以填写下载区内的相对目录。需要把下载区放在宿主机指定位置时，使用 `REPO_DOWNLOADS_ROOT` 设置挂载根目录。

### 4. 日常启停

```shell
docker compose up -d --no-build --pull never --wait
docker compose logs -f backend
docker compose down
```

第一条命令适用于本机已有镜像的情况。修改源码后重新构建。停止容器时，命名数据卷会保留已接入的仓库、聊天消息和知识索引。

## 评测与 Skills

| 功能 | 用法 |
| --- | --- |
| RAG 评测 | 选择仓库并导入题目。每题检索一次，按主命中的来源计算 Recall@K，再用相同的检索证据生成回答并计算 Faithfulness。 |
| Agent 评测 | 选择仓库并导入题目，每题运行一次。使用选中仓库当前已同步的数据，结果由规则校验和 LLM-as-Judge 验收。评测里的草稿留在临时执行环境。 |

Skills 在 [`backend/app/skills/definitions/`](backend/app/skills/definitions) 中维护。ChatAgent 可以按任务加载协调说明，专用 Agent 在执行时加载对应的业务规范。MCP 工具用于检索项目证据、回查聊天原文和读取会话归档。

## API 入口

浏览器调用前需要先建立身份，请求同一仓库时沿用身份 Cookie。

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| POST | `/api/identity/bootstrap` | 建立浏览器身份 |
| POST | `/api/repos/connect` | 接入 GitHub 仓库 |
| POST | `/api/chat/stream` | 流式对话 |
| POST | `/api/pull-requests/{pr_id}/analyze/stream` | 直接运行 PR 专用审查 |
| POST | `/api/rag/{repo_id}/search` | 检索仓库知识库 |
| POST | `/api/evals/rag/run` | 运行 RAG 评测 |
| POST | `/api/evals/agent/repository-run` | 对已接入仓库运行 Agent 评测 |
| POST | `/api/action-drafts/{draft_id}/confirm` | 确认执行草稿 |

## 项目结构

```text
RepoPilot/
├── backend/
│   ├── app/
│   │   ├── agents/       # ChatAgent、专用 Agent 和工程工作流
│   │   ├── api/          # FastAPI 路由
│   │   ├── db/           # MySQL 数据模型
│   │   ├── evaluation/   # Agent 与 RAG 评测
│   │   ├── memory/       # 上下文、会话归档与记忆
│   │   ├── mcp/          # 本地 MCP 服务
│   │   ├── rag/          # 切分、向量索引与混合检索
│   │   └── skills/       # Skill 定义、加载与迭代
│   ├── scripts/          # 固定数据评测和 Skill 实验
│   └── tests/
├── frontend/             # Next.js 工作台
├── docs/images/          # 界面截图
├── docker-compose.yml
└── .env.example
```

首次启动使用空工作区。真实凭据、本地下载、固定评测集和运行数据分别保存在本机配置或 Docker 数据卷中。
