# 财报投研助手

[English](README.md) · [![CI](https://github.com/aldrichYE/financial-research-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/aldrichYE/financial-research-agent/actions/workflows/ci.yml) · [建库与运维手册](OPERATIONS.md)

**站在当时的披露日，分析师能查到哪个数？** 这个个人项目围绕中国车企年报查数、比较和计算，让每个结果都能回查公司、报告期、报表口径、单位与 PDF 物理页。

**Local Interactive Demo（本地交互演示）** 在本地运行 `docker compose up --build`，打开 `http://127.0.0.1:8000`，点击「追溯重述」并切换两个日期。[内置快照](docs/public-demo.md) 来自 9 份年报，包含 657 条观测与 186 个原文块，零密钥即可体验。可用[采集脚本](frontend/tests/capture-demo.mjs)生成演示。

![45 秒财报工作台演示](docs/assets/demo.gif)

## 为什么做这个项目

|买方投研场景|在工作台核对什么|
|---|---|
|回测比亚迪 2023 年合并营业成本|截至 2025-03-24，原报 p.140 为 **480,558,350 千元**。到 2025-03-25，次年比较栏 p.145 为 **490,398,945 千元**。差额 **9,840,595 千元**。p.184 附注说明保证类质量保证支出（质保金）从销售费用改列营业成本，追溯调整比较数据。|
|核对上汽集团 2025 年投资活动现金流量净额|合并 **−27,561,161,950.79 元**（p.72–73），母公司 **+13,562,876,417.14 元**（p.74）。切换报表口径，现金流方向也变了。|
|复算比亚迪 2024 年研发费用率同比变动|从 p.145 和 p.126 取四个原值，分别求两年费用率再相减。七节点 DAG 得出 **+0.27 个百分点**。|
|追问比亚迪 2026 Q1 营收|快照未覆盖该期间，返回 `not_found`，**0 块进入上下文，0 次生成调用**。|

## 项目演进

[技术演进与案例](docs/PROJECT_EVOLUTION.md) · [版本记录](CHANGELOG.md) · [开发计划](ROADMAP.md)

**v0.1.0** 从研报 PDF 检索起步。**v3.0** 引入受管快照与问答服务。**v4.0–v4.3** 逐步补齐事实溯源、有限范围记忆、披露日过滤和版本比对。当前开发分支增加 Vue 工作台、完整模式下的 LLM-Native Research Agent 与离线演示，尚未正式发布 v5.0。

## 双引擎架构与取舍

```mermaid
flowchart TD
  A[Vue 经 FastAPI 或 stdio MCP] --> B[公司权限、快照与披露截止日]
  B --> C[SQLite 财务事实]
  B --> D[表格与正文检索]
  C --> E[类型校验与 Decimal 计算]
  D --> F[证据覆盖与有界补检]
  E --> G[原表行与物理页核验]
  F --> G
  B --> H[未覆盖期间拒答]
  G --> I[回答与执行记录]
  H --> I
```

|选择|收益与代价|
|---|---|
|限定范围检索与纯长上下文对比|先筛选可用报告和页码，减少跨期干扰。漏检仍可能丢掉关键附注。|
|[28 个注册指标](src/financial_report_rag/facts/metric_registry.py)、[12 个 DAG 算子](src/financial_report_rag/facts/dag_ir.py)与自由 NL2SQL 对比|程序能检查依赖和单位。未登记概念需要回查原文或标明缺口。|
|有界补检|标准模式可在原范围和快照内最多补检两步，生成前最多一步，失败也消耗预算。[原生研究助手](src/financial_report_rag/agent/native_loop.py)另设循环上限，最后一轮只做总结。|

## 评测与失败分析

|批次与配置|实测结果|
|---|---|
|2026-12-06 混合检索与在线模型|严格通过主集 **23/24**、独立未见集 **7/8**。留出集 7 道可答题的最终上下文命中由纯 BM25 **5/7** 提高到混合检索 **6/7**。|
|2026-12-13 压力题，BM25 关闭补检|压力题 **17/24**，另组复杂投研题严格审阅 **0/6**。|
|本地与 [GitHub Actions](https://github.com/aldrichYE/financial-research-agent/actions/runs/50290462656)（Ubuntu 24.04）离线回归 · Python 3.12 / Node 22|两端均通过。pytest **835 通过、41 跳过**，Vitest **25 通过、0 跳过**。[演示回归](scripts/ci/run_public_demo_regression.py) **4/4**、Vite 生产构建、Docker Compose 健康检查与 Playwright Chromium 离线演示交互采集均通过。跳过项涉及可选解析依赖、可选工具 `git-filter-repo`、样本、原 PDF 与完整索引。|

长安汽车 2023 年营收金额正确，引文在 p.91，冻结标准要求 p.6，保留严格判错。复杂投研 **0/6** 说明多项需求完整交付与解释依据仍需逐项验证。当前离线测试覆盖证据、计算和拒答，本轮未重测在线模型生成与原生 Agent。

## 性能与并发工程

本地 **6,460 块**压测用离线替身模拟生成与查询向量。下表为入库期间的读取吞吐，不能据此推算在线 LLM 问答吞吐。

|实现|入库耗时|同期读取|
|---|---:|---:|
|v4.1 发布基线|57.38 秒|6.51 req/s|
|拆锁后同进程写入|187.13 秒|13.10 req/s|
|独立写子进程|9.07 秒|12.21 req/s|

第一次拆锁提高了读取吞吐，却让写入退化。独立写子进程相对中间版提速约 **20.6 倍**，相对基线约 **6.3 倍**。API 进程峰值 RSS 从 **1,523 降至 1,323 MiB**，写子进程另有 **1,121.3 MiB** 峰值，不能推断整机内存下降。另一组 **16 并发纯读**吞吐提升 **41%–50%**，来自拆锁与 BM25 倒排索引优化的共同作用。

## MCP、Execution Trace 与安全护栏

- [6 个只读 MCP 工具](docs/MCP_INTEGRATION.md)覆盖库范围、查数、原文、问答、版本差异和分析。执行记录展示请求总耗时（`elapsed_ms`，单位为毫秒）、请求与快照标识、阶段、DAG 节点、引用和模型调用。回答状态 `answer_status` 与核验状态 `verification_status` 分开记录。未执行核验时，`verification_status` 为 `unavailable`。SQL 命中只统计实际采用的观测，`unavailable` 表示未采集，不能当成零。
- `allowed_companies` 前置过滤 BM25 文档、SQL 行与图节点，隔离缓存。发行人元数据必须可信。Prompt Injection 规则可能漏掉改写指令，也可能误拦引用攻击样本的文本。
- 公网演示模式由服务端强制离线、禁止写库，以 HttpOnly Cookie 隔离访客。[ROUTE_AUTH_POLICY](src/financial_report_rag/service/api.py)登记 **59 个方法与路径组合**，门禁检查遗漏和冗余。对外服务仍需 TLS、鉴权与网关限流。

## AI 辅助工程流程

人工定义金融口径、边界反例、冻结评测集与安全护栏，AI 辅助编码和编写测试。[越期问题复现](docs/REAL_QUERY_EVIDENCE_FIX_20261116.md)发现 8 个无关块，压测暴露 187.13 秒写入退化。[对抗测试](tests/test_public_demo.py)主动请求云端模式、尝试读取别人的会话，验证服务端确实拦截。

## 上游致谢与快速开始

延续 [linsh63 的 v0.1.0 早期基线](https://github.com/linsh63/financial_research_assistant)（linsh / Lin Sihan），保留 [Apache-2.0 许可证](LICENSE)。本项目为个人研究实践，无商业生产上线或真实对冲基金部署声明。

克隆仓库并用 Docker Compose 启动本地工作台。

```sh
git clone https://github.com/aldrichYE/financial-research-agent.git
cd financial-research-agent
docker compose up --build
```

若未安装 Compose，在仓库根目录用以下命令替代上面的最后一行。

```sh
docker build -t financial-research-agent . && docker run --rm -p 127.0.0.1:8000:8000 financial-research-agent
```

另开终端，在仓库根目录使用 Python 3.12 和 Node 22.12+ 复现测试并启动 stdio 服务。

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
PYTHONPATH=src python -m pytest -q tests && (cd frontend && npm ci && npm test && npm run build)
PYTHONPATH=src python scripts/ci/run_public_demo_regression.py
python -B scripts/ci/run_release_checks.py --mode offline --output work/ci/release-checks.json
FINANCIAL_RAG_PUBLIC_DEMO_MODE=1 python scripts/service/run_mcp.py --offline-only
```
