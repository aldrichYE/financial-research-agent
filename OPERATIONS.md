# 汽车财报 RAG 问答

面向比亚迪、上汽集团和长安汽车年报的查数、比较、原文解释与确定性计算。当前正式流程使用 **BM25 结构化表格／正文双通道 + DeepSeek API**，也可选用百炼云端 Embedding 和本机 FAISS。两条路径均无需运行本地 Embedding、重排模型或 Ollama。生成结果经 N1a 原文逐字锚定和物理页引用核验，计算由 Python `Decimal` 执行。

浏览器端可用 [Vue 财报问答 V1.0](docs/vue-qa-v1.md)，通过 FastAPI 查询、追问并核对本轮原文。原有 Streamlit 入口仍为 `demo/app.py`。

## MacBook Air 本地启动

**1. 安装依赖，配置生成凭据。** 在项目根目录运行。只检索时可跳过 `.env`。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-runtime.txt
```

如需生成，在本机忽略的 `.env` 中设置：

```dotenv
DEEPSEEK_API_KEY='替换为你的密钥'
DEEPSEEK_MODEL=deepseek-chat
```

```bash
set -a
source .env
set +a
```

**2. 选用现有索引或一键建库。** 已有 v3 时可直接进入第 3 步。为新 PDF 建库时，将可选中文字的年报放到 `data/raw/my_reports/`，为本次构建指定新目录。

```bash
python scripts/retrieval/build_bm25_corpus.py \
  --pdf-dir data/raw/my_reports --output-dir data/processed/bm25_my_reports/index
export FINANCIAL_RAG_INDEX_DIR="$PWD/data/processed/bm25_my_reports/index"
```

索引按 `FINANCIAL_RAG_INDEX_DIR`、已完成的百炼混合索引、v3 纯 BM25、最近完成的纯 BM25、旧索引的顺序发现。Git 工作树也会查主检出的数据目录。CLI `--index-dir` 和页面侧栏可覆盖默认选择。

启动前可用 `python -B scripts/ci/check_runtime.py --index-dir "$FINANCIAL_RAG_INDEX_DIR"` 核对 Python、依赖及索引身份。受管 KB 可追加 `--kb-version` 验证历史快照。预检仅报告凭据是否配置。

**3. 打开页面或运行 CLI。** 本机加载含年报与财务事实的受管快照时，先显示「深度分析」的仅计算预览。普通索引默认进入「财报问答」。问答默认只检索，在侧栏「问答生成设置」中取消“只检索证据”即可启用生成。

```bash
streamlit run demo/app.py
```

```bash
python scripts/generation/generate_answers.py --dry-run --retrieval-mode bm25 \
  --query '比亚迪2023年营收有多少？请按年报数字报到元。' \
  --output /tmp/financial-answer.jsonl
```

移除 `--dry-run` 即可生成回答。示例使用比亚迪、上汽和长安 2023–2025 年报，索引需要包含这些原件。任一公司或年份超出当前索引时，回答会说明证据缺口。

## 可选的百炼云端向量检索

在运行命令的检出根目录编辑本机忽略的 `.env`，保留生成用的 `DEEPSEEK_API_KEY`，并加上：

```dotenv
DASHSCOPE_API_KEY='替换为对应地域的百炼密钥'
# 默认是北京公共地址；使用其他地域或业务空间专属域名时填写：
# DASHSCOPE_EMBEDDING_BASE_URL=https://你的WorkspaceId.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1
```

显式 `--base-url` 优先于 `DASHSCOPE_EMBEDDING_BASE_URL` 和 `DASHSCOPE_BASE_URL`。建库后由索引锁定端点、模型和维度。换地域或工作空间时用匹配的密钥和新目录建库。默认模型为 `text-embedding-v4`、1024 维，每批最多 10 条，每条最多 8,192 tokens。客户端用字符数和 UTF-8 字节数保守截断，记录每次截断。[百炼 OpenAI 兼容 Embedding 文档](https://www.alibabacloud.com/help/en/model-studio/embedding-interfaces-compatible-with-openai)

```bash
set -a
source .env
set +a

BM25_INDEX="$PWD/data/processed/bm25_auto_2023_2025_stage5a_v3/index"
HYBRID_INDEX="$PWD/data/processed/hybrid_auto_2023_2025_v3_bailian_v4_1024/index"

python scripts/retrieval/build_cloud_vector_index.py \
  --source-index "$BM25_INDEX" --output-dir "$HYBRID_INDEX" --resume
```

同一命令可启动构建或续跑匹配的未完成构建。每个成功批次提交到 `.embedding_cache/`，已提交向量直接复用。完整索引不能被覆写。`build_report.json` 记录本次运行的请求尝试、输入 Token、缓存、截断和失败项。

```bash
FINANCIAL_RAG_INDEX_DIR="$HYBRID_INDEX" streamlit run demo/app.py

python scripts/generation/generate_answers.py --index-dir "$HYBRID_INDEX" \
  --retrieval-mode hybrid --dry-run --query '上汽2025年末总资产是多少？' \
  --output /tmp/financial-hybrid.jsonl
```

- `bm25` 只查关键词，无云端请求。CLI 默认使用此模式。
- `dense` 只查向量，`hybrid` 融合向量与 BM25。云端服务失败时两者均报错。
- `auto` 先尝试混合检索，服务失败后在 UI 与 Trace 明示 `bm25_fallback` 及原因。混合索引的页面默认用此模式。
- `--dry-run` 跳过 DeepSeek 生成。云端模式仍会编码查询；BM25 dry-run 可完全离线。
- 真实对照使用同一题集分别运行 `--index-dir "$BM25_INDEX" --retrieval-mode bm25` 和 `--index-dir "$HYBRID_INDEX" --retrieval-mode hybrid`，检查报告中的实际模式和 Top5／最终证据命中。

## 受管知识库与版本快照

既有索引可直接查询。需要添加报告、更正重述或停用文档时，在新目录初始化受管 KB。以下命令将现有混合索引的向量直接导入本机 Qdrant 并复制原 PDF，初始化无 Embedding 请求。

```bash
KB="$PWD/work/kb_auto"
INDEX="$PWD/data/processed/hybrid_auto_2023_2025_v3_bailian_v4_1024/index"
python scripts/retrieval/manage_kb.py --kb-root "$KB" init --from-index "$INDEX" --vector-backend qdrant
python scripts/retrieval/manage_kb.py --kb-root "$KB" status --json
FINANCIAL_RAG_INDEX_DIR="$KB" streamlit run demo/app.py
```

知识库管理标签页可登记新报告或更正版、停用、恢复失败任务和回滚。问答侧栏显示钉死的版本与向量后端，也可选历史快照。当前版本由 `current.json` 原子切换，问答及 Agent 补检沿用开始时的快照。每轮基准评测使用同一版本。

```bash
python scripts/retrieval/manage_kb.py --kb-root "$KB" add new-report.pdf --filing-date 2026-04-01
python scripts/retrieval/manage_kb.py --kb-root "$KB" correct restated-report.pdf   --supersedes-doc-id "$DOC_ID" --filing-date 2026-08-15 --report-version restated
python scripts/retrieval/manage_kb.py --kb-root "$KB" deprecate "$DOC_ID" --reason '发行人公告撤回'
python scripts/retrieval/manage_kb.py --kb-root "$KB" resume "$JOB_ID"
python scripts/retrieval/manage_kb.py --kb-root "$KB" versions
python scripts/retrieval/manage_kb.py --kb-root "$KB" rollback "$KB_VERSION"
python scripts/generation/generate_answers.py --index-dir "$KB" --kb-version "$KB_VERSION"   --as-of-date 2025-05-01 --retrieval-mode bm25 --dry-run   --query '比亚迪2024年末总资产是多少？' --output /tmp/kb-answer.jsonl
python scripts/evaluation/run_benchmark.py --index-dir "$KB" --kb-version "$KB_VERSION" --dry-run
```

`--kb-version` 选择整个历史知识库版本，`--as-of-date` 在该版本中按披露日筛选财报。导入时沿用原索引登记的披露日期。若旧索引未登记披露日，指定截止时点时会保守排除这些文档。重复上传活跃 PDF 返回 `noop_duplicate`，停用将文档从新快照的检索、父子证据及引用清单中移除，历史快照与受管原件保留供回溯。

- `bm25` 支持纯离线入库与查询。`faiss` 或本机 `qdrant` 可使用已登记云端向量。Qdrant 本机模式存储于快照的 `qdrant/`，无需 Docker 或守护进程。每个本机读句柄使用私有的磁盘副本以适配嵌入式客户端的独占锁。
- 远端 Qdrant 通过 `init --vector-backend qdrant --qdrant-url https://your-qdrant.example` 配置，密钥从 `QDRANT_API_KEY` 读取，版本使用独立集合。应为应用分配独立的受管库目录与访问凭据。
- 空向量库可用 `--embedding deterministic` 运行零付费验收。该模式使用词项哈希。百炼索引新增或更正时，仅向量化缓存未命中的输入。若从纯 BM25 索引启用向量，请显式选择 `--embedding cloud` 或 `--embedding deterministic`。

### 多市场批量入库与追问

在「知识库管理」选择多份 PDF，或向已初始化的受管库提交目录和文件。批次继承库的向量后端。离线验收可先在新目录用 `init --vector-backend qdrant --embedding deterministic` 建库。

```bash
python scripts/retrieval/manage_kb.py --kb-root "$KB" add-batch reports/ extra.pdf --manifest overrides.json
```

前 10 页的可选文本用于识别发行人、报告期和证券简称或代码，支持简体、繁体及英文年报和美股 10-K、10-Q。扫描件需要已有文本层。自动识别不到公司或期间时拒绝入库。可选的 `overrides.json` 按文件名提供覆盖值，例如

```json
{
  "extra.pdf": {
    "company_override": "示例股份有限公司",
    "report_period_override": {"start": "2024-10-01", "end": "2025-09-30"},
    "aliases_override": ["示例", "EXM"],
    "filing_date": "2025-11-12"
  }
}
```

自然年度也可填 `"2025"`。跨公司重名的别名须用全称消歧。单份 `add` 支持 `--company-override`、`--report-period-override` 和 `--aliases-override`。批量默认整体校验，重复内容标为 `skipped_duplicate`。任一文件无效时保留原发布指针及可恢复的任务、原件和缓存。加 `--skip-invalid` 可按文件跳过并查看 `results`。有效新增文件共用一次快照发布，索引、向量或事实校验失败仍阻止整个批次发布。

FastAPI 的 `POST /v1/kb/documents/batch` 接收 multipart 重复字段 `files`，可附带 JSON 字符串 `manifest`、`skip_invalid`、`candidate_only` 和会话 `session_id`。沿用上传总量限制、Bearer 鉴权、审计及 `Idempotency-Key`，通过 `GET /v1/kb/jobs/{job_id}` 查看结果。同一会话在新版本只新增一份报告时可以用「这份财报」指代它。

多轮问答在相同快照和披露截止日下承接追问。例如「比亚迪的业务范围是什么？」默认查最新有效年报中的实际主营业务，再选「第一个」「1和2」「都看看」或直接换题。「不用了」结束当前追问。「今年」「去年」按截止日或北京时间解析，「本期」按目标公司的最新有效报告解析。接口返回的 `follow_up` 可为空，选项查询也保留在 `follow_up_suggestions`。追问提示不作为答案证据。

核验已锁定年报的主营业务、经营展望等文字事实时，如果引文和事实值都能在原文中定位，但模型概括的标题在原文中找不到，系统可用「原文摘录」展示完整引文，保留其中的否定词和限定语。下一年度的展望须在同一份年报、同一物理页的已发送资料中找到年份依据，按披露该展望的年报标注。财务指标、数据表行、金额、百分比及带计量单位的事实仍须核对指标名。公司、财务期间和报表口径的核验规则保持不变。

## 历史时点与反馈回归

页面侧栏的「截止时点」只使用当日或此前已经登记披露的有效报告。选择截止日时，缺少可核验披露日的报告会被排除。版本登记表按索引中的 `doc_id` 填写，可用 `documents` 包装。单个条目可填写 `report_version`、`version_rank`、`filing_date`、`status`、`supersedes_doc_id` 和 `restatement_note`。省略截止日及额外登记表时，既有无版本元数据的索引沿用原检索行为。

```bash
python scripts/generation/generate_answers.py --dry-run --retrieval-mode bm25 \
  --query '上汽2024年末总资产是多少？' --as-of-date 2025-05-01 \
  --version-registry report_versions.json --output /tmp/historical.jsonl \
  --trace-output /tmp/historical-traces.jsonl
```

在答复下提交反馈会将评价与当前 Run ID 绑定。命令行可调用 `scripts/evaluation/manage_feedback.py --help`，依次使用 `submit`、`triage`、`mark-fixed`、`promote` 和 `verify`。日志和独立回归题默认保存在 `work/feedback/`。`promote --case-json` 接受与冻结题集相同的证据和预期字段。`verify --mode replay --verification-trace <文件> --verification-run-id <ID>` 可验证修复后已落盘的 Trace，`--mode dry-run` 只复测 BM25 证据，`--mode live` 会调用已配置的模型。

## 十阶段 Trace 与受控补检

正式 UI、生成 CLI 和评测 CLI 共用十阶段问答链路。UI 可下载 Trace，生成 CLI 用 `--trace-output` 新建 JSONL；评测目录会保存带确定性评分的 `traces.jsonl`。离线重放可选 `truncation`、`answer --dry-run` 或 `judge --eval <题集>`，直接使用 Trace 中已保存的证据。

混合索引页面默认开启受控补检，CLI 默认关闭。用 `--agent-mode auto --max-agent-steps 2` 可启用。每一步至多检索两条去重查询，沿用原公司、口径和财报版本范围。生成前检查发现覆盖缺口时，最多使用一步补检，失败也计入总预算。新证据须改善覆盖，并继续通过原有引文和计算核验。越期、库外拒答、已确认空白子行及数学拒算由各自的守卫处理。Trace 顶层的 `pre_generation_eval` 记录覆盖判断和补检结果，`agent_loop` 记录步数与总用量。

生成前纠错和生成后补检共用同一执行规则。单条查询直接执行，两条查询默认并行，设置 `FINANCIAL_RAG_FOLLOWUP_WORKERS=1` 可切回串行。证据和用量按查询计划顺序汇总。任一查询失败或降级时，整步不采纳新证据，仍统计两条查询的实际用量。客户端断连会触发协作取消，已发出的网络请求仍受供应商客户端超时限制。

检索默认保守过滤低分尾部候选，保留公司槽位前列、受保护表格、总览方面和图谱关联证据。Trace 顶层的 `dynamic_threshold` 记录剔除数量与片段 ID。调用侧可通过 `RoutedRetrieverConfig.dynamic_threshold_mode="off"` 或 `routing_options(..., dynamic_threshold_mode="off")` 对照关闭过滤。

## FastAPI、SSE 与多轮会话

Streamlit 默认本机直调。在「多轮会话」展开栏新建会话后，可以续问「那 2023 年呢？」或「母公司口径呢？」。页面会展示原始追问和用于检索的独立查询。SQLite 持久化用户问题、回答、引用与版本记录；生成仍从当次钉死的快照检索原文，通过引用与数值核验。

```bash
python scripts/service/run_api.py --host 127.0.0.1 --port 8000 \
  --index-dir "$KB" --session-db work/service/sessions.sqlite --feedback-dir work/feedback
curl -fsS http://127.0.0.1:8000/readyz
curl -fsS -X POST http://127.0.0.1:8000/v1/sessions \
  -H 'Content-Type: application/json' -d '{"title":"财报对照"}'
```

把返回的 `session_id` 填进后续请求。设置 `dry_run:true` 与 `retrieval_mode:"bm25"` 即可离线检查。选用「FastAPI 服务」时，Streamlit 从 API 读取会话与受管 KB 状态，问答走同一 HTTP 接口。地址可通过 `FINANCIAL_RAG_API_URL` 预填。

```bash
curl -N -X POST http://127.0.0.1:8000/v1/qa/stream \
  -H 'Content-Type: application/json' \
  -d '{"question":"比亚迪2024年营业收入是多少？","retrieval_mode":"bm25","dry_run":true}'

curl -fsS -X POST http://127.0.0.1:8000/v1/kb/documents \
  -F 'file=@new-report.pdf' -F 'filing_date=2026-04-01'
curl -fsS "http://127.0.0.1:8000/v1/kb/jobs/$JOB_ID"
```

- `/v1/qa` 同步返回结果。`/v1/qa/stream` 先发送阶段事件，核验后发送 `delta`，最后发送与同步契约一致的 `final` 和 `done`。`X-Request-ID` 贯穿 FastAPI、十阶段 Trace、`ops.sqlite` 及云端 Embedding、精排和生成请求头。客户端断连后停止后续阶段并丢弃未完成的结果，正在执行的同步上游调用返回或超时后释放租约。服务在优雅停机时回收共享 `httpx.Client`。
- `GET /v1/ops/audit` 可按请求 ID 查询安全拒绝和关键写入的前后快照。KB 上传、停用和回滚的 HTTP 202 审计记录受理时的快照和作业 ID，最终发布状态以该作业的回执为准。
- 路由鉴权由 `ROUTE_AUTH_POLICY` 显式声明并接入离线 CI 路由鉴权门禁；401/429 安全拒访独立落库 `audit_events`，关键变更写入前后快照（Profile 变更与 SQLite 事务同提交/同回滚），可通过受鉴权 `GET /v1/ops/audit` 查阅。
- 上传 PDF 后即返回 HTTP 202 及 `job_id`。发布前读请求继续使用旧快照。失败任务可用 `POST /v1/kb/jobs/{job_id}/resume` 恢复。更正上传填写 `operation=correct`、`supersedes_doc_id`、`filing_date`、`report_version`。
- 创建会话、上传 PDF、提交反馈等写入型 POST 可带 `Idempotency-Key`（建议每次新操作生成一个 UUID），重试时沿用同一身份、路径、键和载荷，默认 24 小时内重放首次成功响应并返回 `Idempotency-Replayed: true`。处理中或载荷不一致返回 409，未带键时沿用原行为。
- 默认监听回环。本机配置 `FINANCIAL_RAG_API_TOKEN` 后，所有 `/v1/*` 请求携带 `Authorization: Bearer <token>`。完整模式绑定非回环地址必须设置 Token，离线演示模式例外；携带 Token 的远端 UI 请求使用 HTTPS。`--rate-limit-per-minute` 配置滑动窗口，超限返回 429 和 `Retry-After`。
- API 串行调度受管 KB 写入。默认每个作业在独立 Python 子进程构建快照，退出时回收构建内存，服务优雅停机时等待队列收尾。嵌入应用可用 `create_app(execution_mode="thread")` 在同进程执行测试替身。会话使用 SQLite，持有同一服务 Token 的客户端共享会话与管理权限。

## 只读 MCP Server

使用项目已有的 Python 环境启动。索引目录或受管 KB 根目录在进程启动时固定，也可沿用 `FINANCIAL_RAG_INDEX_DIR` 和项目默认索引发现规则。受管 KB 的查询在单次调用内固定快照。支持 MCP `2025-03-26` 与 `2024-11-05` 的 [stdio 传输](https://modelcontextprotocol.io/specification/2025-03-26/basic/transports#stdio)。

```bash
python scripts/service/run_mcp.py --index-dir /absolute/path/to/index-or-kb --offline-only --self-check
python scripts/service/run_mcp.py --index-dir /absolute/path/to/index-or-kb --offline-only
```

`--self-check` 校验所选索引并打印一行 JSON 就绪信息，然后退出。`--offline-only` 将问答强制设为 `dry_run` 并使用本地 BM25，可查询原文和执行确定性计算。默认检索模式为 `bm25`，默认图谱模式为 `off`，可通过 `--retrieval-mode` 和 `--graph-mode` 在启动时设置。开启生成时，进程从环境读取 `DEEPSEEK_API_KEY` 和可选的 `DEEPSEEK_MODEL`。

| 工具 | 用途 |
| --- | --- |
| `list_kb_coverage` | 查看索引身份、公司、报告期、图谱、事实层与版本。资源 `financial-rag://kb/coverage` 提供相同的默认视图。 |
| `get_report_evidence` | 用离线 BM25 获取经范围检查的原文、来源文件名和物理页。 |
| `lookup_audited_facts` | 从受管快照读取已审计事实并执行 Decimal 计算。 |
| `query_financial_report` | 使用正式问答链路，返回核验后的事实、计算、引用和流水线摘要。 |
| `run_financial_analysis` | 执行盈利与现金流质量分析、杜邦 ROE 拆解或多公司横向对比。 |
| `diff_report_versions` | 同时指定 `from_version` 与 `to_version` 比较两个快照，或用 `kb_version` 扫描快照中的重述。 |

MCP 客户端的 stdio 配置示例。将路径换成本机 Python 环境、脚本以及索引或 KB 的绝对路径。

```json
{
  "mcpServers": {
    "financial-report-rag": {
      "command": "/absolute/path/to/financial_research_assistant/.venv/bin/python",
      "args": [
        "/absolute/path/to/financial_research_assistant/scripts/service/run_mcp.py",
        "--index-dir",
        "/absolute/path/to/index-or-kb",
        "--offline-only"
      ]
    }
  }
}
```

## v4.1 上下文模式与研究白板

在 Streamlit 侧栏选择「上下文模式」，在问答区展开「记忆与研究白板」管理偏好、会话约束与已核验发现。

| 模式 | 使用范围 |
| --- | --- |
| `stateless` | 单次审计。问答跳过会话历史、会话约束和长期偏好。 |
| `session_working` | 继承同快照近期追问中的槽位和已明确保存的会话约束，并支持汇总本会话已核验发现。 |
| `profile_memory` | 另用指定 `profile_id` 的关注公司与结构化默认值，可问「比较我关注的公司 2024 年营收」。 |

当轮显式条件优先于会话持久约束，长期偏好随后补充，剩余字段使用系统默认值。问答仍根据当次快照和截止时点重新核验原文或结构化事实。偏好单位仅提供额外的展示折算。点击「汇总本会话已核验发现」可查看有效书签的运行号和原文页码。快照或披露截止时点变化后，过期书签标为 `stale` 并提示重新查询。十阶段 Trace 的 `prepare` 记录 `context_mode`、`profile_id` 和 `memory_applied`。

使用受管知识库时，研究白板会保留带物理页引用的事实、原因分析、对比、定性披露和总结。可追问「这个参数对明年有啥影响？」「针对第 2 条公司有什么应对措施？」或说「把刚才聊的整理成纪要」。相对年份以承接的报告期为基准，编号指向上一相关回答中已核验的要点。通用概念题独立检索，显式指定的公司和期间优先。生成追问时，会话背景最多包含三条同快照、同截止日的相关发现，正文最多 1,200 字符。按本轮编号资料执行原文引用核验与确定性计算。

```bash
python scripts/service/manage_memory.py profile-set auto-research \
  --watchlist-companies 比亚迪 上汽 --default-display-unit yi_yuan --json
python scripts/generation/generate_answers.py --index-dir "$KB" \
  --context-mode profile_memory --profile-id auto-research --retrieval-mode bm25 --dry-run \
  --query '比较我关注的公司 2024 年营收'
python scripts/service/manage_memory.py session-constraints "$SESSION_ID" --statement-scope parent --json
python scripts/service/manage_memory.py session-recap "$SESSION_ID" --index-dir "$KB" --as-of-date 2025-05-01 --json
python scripts/service/manage_memory.py profile-forget auto-research --json
```

`--session-id` 关联已有会话。生成 CLI 与 FastAPI 缺省按是否提供会话选择 `session_working` 或 `stateless`。FastAPI 的 `/v1/qa` 和 `/v1/qa/stream` 支持 `context_mode` 与 `profile_id`。管理端点位于 `/v1/memory/profiles/{profile_id}` 和 `/v1/sessions/{session_id}/{working-memory,constraints,recap}`，通过 `FINANCIAL_RAG_API_TOKEN` 配置 Bearer Token 后访问。

会话与白板同存 `sessions.sqlite`，删除会话时同时删除白板。长期偏好另存 `work/service/memory.sqlite`，可使用 `FINANCIAL_RAG_MEMORY_DB` 或 CLI 的 `--memory-db` 指定。会话库使用 `FINANCIAL_RAG_SESSION_DB` 或 `--session-db` 指定。用 `backup --include-ops` 可连同这两个 SQLite 库一起备份。Streamlit「遗忘此 Profile」及 `profile-forget` 会删除当前长期偏好记录。

## v4.2 披露时点与精确缓存

内置披露日登记表覆盖比亚迪、长安汽车和上汽集团的 2023–2025 年报。历史查询按北京时间自然日筛选，截至日当天的披露可用。登记日绑定官方全文 PDF 的 SHA-256、发行人及报告期。截止日前尚未披露的年报和仍无可信披露日的报告都会被排除。Trace 记录命中的官方披露来源。

```bash
python scripts/generation/generate_answers.py --index-dir "$KB" --as-of-date 2025-04-30 \
  --retrieval-mode bm25 --query '上汽集团2024年合并经营活动产生的现金流量净额是多少？'
```

受管快照中的已核验 SQL 事实和计算可在进程内精确复用。缓存键绑定 KB 版本、披露截止日、上下文模式、结构化计划、事实库与登记表身份，并隔离会话与 Profile。解释性问答仍会检索原件并签发当轮引文。Trace 的 `prepare.output.exact_cache` 显示命中状态。设 `FINANCIAL_RAG_FACT_CACHE=off` 可停用，dry-run 始终绕过缓存。

## v3.0 运行治理与发布

问答继续走同一套财报原文检索、N1a 与 Decimal 核验（入站先执行确定性金融错别字纠错并记录在 Trace `prepare` 阶段）。API、Streamlit 本机直调和生成 CLI 会把运行指标写入 SQLite WAL，地址由 `FINANCIAL_RAG_OPS_DB` 或 `--ops-db` 指定，默认 `work/governance/ops.sqlite`。Streamlit「运行治理」页可查看总延迟分位数、分阶段耗时、查询转化漏斗、高频与高频拒答 Query 排行、窗口告警、版本对比、安全与变更审计日志、待审样本（含一键晋升回归评测用例）和灰度状态。远端页面通过鉴权后的 `/v1/ops/*` 访问同一账本。

```bash
export FINANCIAL_RAG_OPS_DB="$PWD/work/governance/ops.sqlite"
python scripts/governance/manage_ops.py --kb-root "$KB" summary --json
python scripts/governance/manage_ops.py --kb-root "$KB" alerts --window-hours 6 --json
python scripts/governance/manage_ops.py --kb-root "$KB" sample --export --json
```

`FINANCIAL_RAG_OPS_RATE_CARD` 接受 JSON 对象，键为 `embedding_tokens`、`rerank_tokens`、`llm_prompt_tokens`、`llm_completion_tokens`，值为每百万 Token 的人民币单价。成本标记 `estimated_rate_card`，缺单价或供应商计量会标记估算不完整。告警阈值通过 `FINANCIAL_RAG_SLO_THRESHOLDS` 配置，例如 `{"min_samples":20,"max_error_rate":0.02,"max_p95_latency_ms":10000}`。低于最小样本量处于观察期。负反馈率按已评级的运行计算。采样优先选负反馈、运行异常及边界案例；导出的 `sample_pool.jsonl` 可按 Feedback ID 继续分诊、确认与晋升回归集。

```bash
python scripts/retrieval/manage_kb.py --kb-root "$KB" add new-report.pdf --candidate-only --json
python scripts/governance/manage_ops.py --kb-root "$KB" gate "$CANDIDATE" --json
python scripts/governance/manage_ops.py --kb-root "$KB" rollout-start "$CANDIDATE" \
  --gate-id "$GATE_ID" --canary-percent 50 --json
python scripts/governance/manage_ops.py --kb-root "$KB" rollout-evaluate --auto-rollback --json
python scripts/governance/manage_ops.py --kb-root "$KB" rollout-promote --reason '离线门禁和灰度 SLO 已通过' --json
# 需要人工回退时，从活跃灰度回到现行稳定快照
python scripts/governance/manage_ops.py --kb-root "$KB" rollout-rollback --reason '发现线上异常' --json
```

- `--candidate-only` 将完整快照登记为候选，保留稳定指针。默认门禁用冻结 24+8 题执行 BM25 dry-run，支持 CLI 重复传 `--eval` 或在服务端用 `FINANCIAL_RAG_OPS_EVAL_FILES` 配置本地回归集。签名门禁单绑定基线、候选及清单哈希。
- 活跃灰度中按会话粘性分流，显式 `kb_version` 优先；无会话时使用请求 ID。回滚停止灰度，晋升原子更新正式指针。发生版本切换的后续追问只继承当前版本的历史槽位。晋升要求当次灰度的真实运行样本达到 SLO，dry-run 单列记账。
- 自动回滚由 `rollout-evaluate --auto-rollback` 或同名受鉴权 API 评估触发。HTTP 治理端点需要配置 `FINANCIAL_RAG_API_TOKEN`，并沿用现有服务限流和请求 ID。

## 发布检查与容量测试

```bash
python -m pip install -r requirements-dev.txt
python -B scripts/ci/run_release_checks.py --mode offline
python -B scripts/evaluation/benchmark_capacity.py --index-dir "$HYBRID_INDEX" --output-dir "$NEW_RUN_DIR"
```

GitHub CI 在 push 和 pull request 运行同一离线门禁。离线模式阻断 Python 出站网络，运行正式测试、源码检查和 Trace 复放。找到冻结 BM25 索引后会执行 24+8 题 dry-run。复验零漂移需同时传入 v3.0 的 `--baseline-benchmark-dir` 和 `--baseline-holdout-dir`。独立的 `--mode live-smoke` 要求显式运行及两种云端密钥，最多各发送一次最小探针。

容量脚本以 6,460 块 Hybrid 索引导入独立的 Qdrant Local 与 FAISS 受管 KB，启动 FastAPI 回环进程，记录并发 1、4、8、16 和后台入库时的分位延迟、吞吐量、RSS、租约命中与操作计时。测量进程走文档路径，使用可复现的离线生成与查询向量，输出 `capacity-baseline.json` 和 `CAPACITY_REPORT.md`。可传入 `--code-root` 用同一压测脚本运行旧版对照；两次运行各用单独输出目录。

## 快照回收、备份与恢复

```bash
python scripts/retrieval/manage_kb.py --kb-root "$KB" gc --dry-run --retain-recent 3 --json
python scripts/retrieval/manage_kb.py --kb-root "$KB" gc --retain-recent 3 --json
python scripts/retrieval/manage_kb.py --kb-root "$KB" backup "$NEW_BACKUP" --include-ops --json
python scripts/retrieval/manage_kb.py --kb-root "$NEW_KB" restore "$NEW_BACKUP" --json
python -B scripts/ci/check_runtime.py --index-dir "$NEW_KB"
```

- 先预览拟退役的版本、暂存任务及预计字节数。GC 保护当前与活跃灰度版本、在途租约、近期发布版、有效门禁及未完结反馈或采样引用版。可恢复入库任务和依赖的快照一并保留。退役审计与目录骨架留在 `.gc_retired/`，回收的是清单内的文件。命令与 FastAPI 同机使用时，它们须指向同一套治理数据。可通过 `--ops-db`、`--feedback-dir`、`--gates-dir`、`--sample-pool` 指明位置。
- API 提供 `GET /v1/ops/gc/preview?retain_recent=3` 与 `POST /v1/ops/gc`，执行端点接受 `{"retain_recent":3}`。两者均沿用治理端点的 Bearer 鉴权、限流和请求 ID。
- 备份包含保留快照、原件、可恢复任务与缓存。 `--include-ops` 归档可用的会话、遥测、反馈、Trace 和发布门禁。SQLite 通过热备 API 单库快照读取。恢复核对备份文件哈希、重定位原件与快照路径、核对全部快照后发布全新 KB 目录。只恢复可信备份，BM25 是本机 pickle 格式。远端 Qdrant 的集合须由其运维工具单独备份。
- 以恢复出的运行账本启动 API 时，分别将 `FINANCIAL_RAG_SESSION_DB`、`FINANCIAL_RAG_OPS_DB` 与 `FINANCIAL_RAG_FEEDBACK_DIR` 指向新 KB 的 `ops/sessions.sqlite`、`ops/ops.sqlite` 与 `ops/feedback`。恢复出的未完成任务可通过 `manage_kb.py --kb-root "$NEW_KB" resume "$JOB_ID"` 续跑。

## v4.0-M1 可追溯财务事实

受管 KB 的新快照在 `facts.sqlite` 登记 28 项主表指标，包含应收账款、存货、应付账款、应收票据、应收款项融资、应付票据、合同负债。查询按披露日过滤有效报告。同口径的新年报比较列与原报不同时，采用新披露值，并在观测中返回 `differs_from_original`、`original_observation_id` 和 `original_value_yuan`。差异本身不说明原因。

新解析的 PDF 按 0.5 pt 纵向容差归并同行文本，再从左到右排序。资产负债表、利润表和现金流量表出现空表头列夹带金额时，解析器用 PDF 年份列坐标和原生词块核对归属。对齐有冲突的行、资产与负债加权益不相等的同口径同期间余额标为 `rejected_ambiguous`，空值不补零。复杂附注沿用现有 Markdown 解析。已有快照保持原样，需从原件重新解析建库才能应用修复。若封面未识别出文字简称，可从公司中文全称匹配且简称唯一的公司信息页补录。

日常问答通过 `facts/dag_planner.py` 复用毛利率、期间费用率、净现比与 ROE 公式。批量调用可用 `facts.derived_formulas.build_derived_plan` 构造子图，交给 `execute_dag` 使用同一快照和截止日执行。净现比要求净利润为正。DSO、DIO、DPO 使用期初期末平均余额及默认 365 天，应付周转率按营业成本计算。营运资本现金影响为主表余额变动估算，不能替代现金流量表附注。仅当相邻两期的辅助项均为空白（`blank_cell`）或未列示（`not_listed_on_statement`），包括两种状态混合时，才从聚合中排除，并在 `basis_spec` 列明构成和排除原因。核心项无值、辅助项仅单期有数或观测缺失（`missing_observation`）时，依赖该项的公式拒算。所有空值均不补零。

单公司盈利能力与利润现金流质量分析支持结构化请求和自然语言。省略 `--periods` 时检查库内全部年报，可用 `--kb-version` 固定快照、`--as-of-date YYYY-MM-DD` 限制披露日期。CLI 默认 `calc_only`。母公司口径不计算归母净利润。同比只比较所选相邻年度，净利润非正时跳过净现比。结果中的 `partial` 保留已核实部分，`restatement_notice` 仅提示原报与比较列差异。

```bash
python scripts/analysis/run_analysis.py --index-dir "$NEW_KB" \
  --template profitability_cashflow_quality --company "$COMPANY" \
  --periods 2023 2024 2025 --scope consolidated --execution-mode calc_only \
  --output-json work/analysis.json --output-md work/analysis.md
```

也可运行自然语言分析。近三年以截止日可见的最新年报为终点。

```bash
python scripts/analysis/run_analysis.py --index-dir "$NEW_KB" \
  --query "帮我看看比亚迪近三年赚钱和回款质量咋样" \
  --execution-mode calc_plus_evidence --retrieval-mode bm25
```

Streamlit「深度分析」可用「选择条件」指定公司、年度和合并或母公司口径，或切换到「输入问题」使用自然语言。侧栏「截止时点」对两种输入都生效。修改条件会清空旧报告和下载入口，重新运行后只显示本次结果。指标概览按最新可用年度展示，趋势图最多展示最近五个可用年度。年度对比表保留全部选中且可用的年份，明细保留原始精度。进入页面时的本地预览只计算，不调用模型或检索，导出的也是当前预览。详见[页面说明](docs/demo.md)。

盈利能力与现金流质量模板（`profitability_cashflow_quality`）在 Streamlit「深度分析」、FastAPI 和只读 MCP 工具 `run_financial_analysis` 中默认使用 `calc_plus_evidence`，离线检索附注和管理层讨论。离线模式的 `auto` 也固定走 BM25。显式选择 `full_generation` 才会进行可能付费的模型归因，每个维度至多一次。母公司口径不使用集团材料推断原因。MCP 离线模式拒绝生成。

杜邦和同行模板仅支持合并报表、固定规则和 `calc_only`，不调用生成模型。结构化请求省略分析方式时自动采用该模式，自然语言按问题自动路由。可直接使用下列请求体。

| 模板 | FastAPI 或 MCP 结构化参数 | 自然语言示例 |
|---|---|---|
| 杜邦 ROE 拆解 | `{"template_id":"dupont_roe_analysis","companies":["比亚迪"],"periods":[2024,2025]}` | 比亚迪近三年 ROE 拆解 |
| 多公司横向对比 | `{"template_id":"peer_comparison","companies":["ALL_COVERED"],"periods":[2024,2025]}` | 比亚迪和上汽近三年横向对比 |

- `GET /v1/kb/status?catalog_version=...` 在知识库状态中附带所选快照的公司和年度清单 `annual_catalog`，沿用知识库接口鉴权。可用至少两家公司的名称列表替换 `["ALL_COVERED"]`。
- `POST /v1/analysis/run` 与 MCP 共用结构化参数，例如 `{"companies":["比亚迪"],"periods":[2024,2025]}`。
- `POST /v1/analysis/query` 接收 `{"query":"分析比亚迪盈利和经营现金流质量"}`。两个端点沿用问答的 Bearer Token、限流和请求 ID。
- `POST /v1/qa` 仅在显式设置 `analysis_mode="auto"` 且匹配时返回离线分析结果。其余问句仍走原问答流程。

Python 入口为 `AnalysisEngine(index_dir).run(AnalysisRequest(...))`，用 `result.to_dict()` 导出 JSON。请求的 `rule_thresholds` 支持十进制字符串。默认净现比低于 `cash_conversion=0.80`、利润率变化不高于 `margin_compression_pp=-1.0` 个百分点、应收账款或存货增加且增速领先营收至少 `outpace_pp=10` 个百分点时分别提示。主表估算营运资本现金影响与净现差额均为负且两者之比至少为 `wc_drain_ratio=0.30` 时提示现金拖累。信号只提供研究线索。

```bash
python scripts/retrieval/manage_kb.py --kb-root "$NEW_KB" init \
  --from-index "$HYBRID_INDEX" --vector-backend qdrant --json
python scripts/generation/generate_answers.py --index-dir "$NEW_KB" \
  --retrieval-mode bm25 --dry-run \
  --query '上汽集团2024年合并经营活动产生的现金流量净额是多少？' \
  --output "$NEW_ANSWER_JSONL"
```

计划只允许登记的公司、期间、科目和计算，数字通过参数化只读查询与 Python `Decimal` 计算签发。解释类问题用同一个快照和 `as_of_date` 检索已选公司，分别展示可追溯数字、已核验原文与缺口。Streamlit、CLI JSONL 和 FastAPI（含 SSE 最终负载）使用同一 `fact_layer` 结果。设置 `--dry-run` 和 BM25 可以取结构化结果并预览解释证据。未识别的问法或旧快照仍走文档问答。

### 年报多步计算与离线对照

含有效观测的受管快照默认使用 `planner_mode="rules"`。例如“比亚迪2024年研发费用率同比增长多少”计算两年比率的相对增长，改问“变化多少个百分点”则计算有符号的百分点差。两者均用未舍入的中间值。简化 ROE 须明确归母净利润与期初期末归母净资产算术平均口径，缺期初数时拒算。结果仅覆盖已登记的人民币年度报表。

生成 CLI 和评测 CLI 均可用 `--planner-mode legacy_single` 重现单步规则。Python 的 `answer_question` 和 `run_fact_query` 接受同名参数 `planner_mode`。两种模式隔离精确缓存。Trace 的 `prepare` 记录模式、计划和静态校验，`answer` 记录各节点，`fact_layer.observations_used` 可按观测 ID 回查原表行与 PDF 物理页。确认的类型、披露截止日或公司范围冲突返回 `not_found` 和诊断。无法完整识别的问法仍走文档检索。

离线验证可运行 `PYTHONPATH=scripts/ci/_offline:src:tests python -m unittest test_stage2_financial_dag`。测试从合成 PDF 构建受管 KB，验证 22 道冻结题。只有 BM25 文件的旧索引可验证文档检索与目录规划，无法验证真实财报的 SQL 数值。

### 财报重述与跨版本双阶段抗幻觉比对

受管 KB 支持基于 `facts.sqlite` 的两阶段版本比对：阶段一用规则与 Python `Decimal` 对两个快照（或单快照内的更正/重述及跨年对比列重述）做精确差分，保留双方文档、版本、物理页和原文行；阶段二可选检索目标公司附注/正文片段并由 LLM 做语义归因，所有归因引用须通过原文逐字锚定核验，绝不改写阶段一数值。

```bash
# 1) 扫描单快照内的更正重述与跨年对比列重述（完全离线、零 LLM 调用）
python scripts/retrieval/manage_kb.py --kb-root "$KB" diff --restatements --json

# 2) 跨快照版本比对（含候选快照）；加 --with-analysis 开启阶段二语义研判（--dry-run 仅预览检索片段）
python scripts/retrieval/manage_kb.py --kb-root "$KB" diff \
  --base-version "$BASE_KB_VERSION" --target-version "$TARGET_KB_VERSION" \
  --with-analysis --dry-run --json

# 3) FastAPI 端点（沿用 Bearer 鉴权、限流与 X-Request-ID）
curl -fsS -X POST http://127.0.0.1:8000/v1/kb/diff \
  -H 'Content-Type: application/json' \
  -d '{"mode":"restatement_scan","with_analysis":true,"dry_run":true}'
```

Streamlit 的「知识库管理」标签页同步提供「版本与重述比对」交互面板，本机直调与 FastAPI 服务模式均共用同一正式实现。

## 冻结评测

下表保留早期 Stage-6 记录。12 月 6 日混合检索结果见[项目首页](README_CN.md)。

以下命令使用同一套正式问答服务和确定性评分。每轮将原始预测、评分 JSON 与 Markdown 报告写入新时间戳目录 `work/eval_runs/`。去掉 `--dry-run` 会调用 DeepSeek，`--max-requests` 可限制请求数。由于两套金标的来源页绑定到指定原件，复测须使用收录这 9 份年报的 v3 索引。

```bash
INDEX="${FINANCIAL_RAG_INDEX_DIR:-data/processed/bm25_auto_2023_2025_stage5a_v3/index}"
python scripts/evaluation/run_benchmark.py --index-dir "$INDEX" --dry-run
python scripts/evaluation/run_benchmark.py --index-dir "$INDEX" \
  --eval data/eval/auto_financial_holdout_v1.jsonl --dry-run
```

| 题集与版本 | 最终送模证据命中 | 真实严格通过 |
|---|---:|---:|
| 24 题冻结主基准，Stage-4 v2 | 10/21 | 11/24 |
| 24 题冻结主基准，Stage-5A v3 | 21/21 | 20/24 |
| 24 题冻结主基准，Stage-6 v3 | 21/21 | 23/24 |
| 8 题独立未见集，Stage-6 v3 | 5/7 | 5/8 |

最终证据命中按冻结集登记的物理页和原文判定。独立集第 H01 题引用了同份年报的合并利润表，并给出正确金额。该页未登记为金标证据，表中保留预先冻结的原始分数。

## 历史基线结果

以下指标来自既有 routed_v17 的 120 题评测。Docling 和日常入口的 20 题验证见后文对应报告。

数据与评测集：

| item | value |
|---|---:|
| PDF 文档 | 150 |
| 解析页面 | 1092 |
| 表格数量 | 1014 |
| chunk 数 | 6826 |
| 自建评测集 | 120 |
| 评测类型 | fact 70 / compare 30 / summary 20 |

检索阶段当前最佳策略是 `routed_v17_compare_raw_entity_slots`：

| scheme | Recall@5 | Recall@8 | HitAny@8 | HitAll@8 |
|---|---:|---:|---:|---:|
| routed_v17 | 94.90% | 96.35% | 98.33% | 94.17% |

按问题类型：

| question_type | strategy | Recall@8 | HitAll@8 |
|---|---|---:|---:|
| fact | hybrid Top5 + parent window | 97.14% | 97.14% |
| compare | query rewrite + entity slots + rerank + parent fill | 100.00% | 100.00% |
| summary | hybrid Top50 + source diverse Top8 | 88.08% | 75.00% |

生成阶段当前结果：

| metric | value |
|---|---:|
| answer_rate | 100.00% |
| citation_rate | 97.50% |
| reference_hit_all | 93.33% |
| numeric_coverage | 86.31% |
| judge_correct_rate | 80.00% |
| judge_avg_score | 86.62 |

完整实验总览见 [docs/experiments/summary.md](docs/experiments/summary.md)。

## 目录结构

```text
configs/                  RAG 流程配置
data/raw/                 原始 PDF，默认不提交到 Git
data/processed/           页面、chunk、索引、query rewrite 等中间产物
data/eval/                120 条自建评测集
data/generated/           生成答案和 dry-run 输出
demo/                     Streamlit 可视化 Demo
docs/                     项目文档、实验报告、badcase、面试问答
models/                   本地 embedding / reranker 模型，默认不提交到 Git
scripts/                  数据处理、索引构建、检索评测、生成评测脚本
src/financial_report_rag/  可复用核心代码
```

## 历史实验与可选索引命令

以下命令用于复现实验和构建可选索引。日常财报问答使用上面的纯 BM25 入口。
已审核的单页两列键值表，以及经显式来源审读的单层年度比较原生片段生成完整事实；
年度片段仅覆盖自身原生行，不自动连接下一页，不将片段完整等同于逻辑整表完整。
不支持的表型或来源关联不完整的表进入
`ingestion/table_reviews.json`。普通正文继续使用现有切片函数，已有索引可保留并校验复用。
当前验证配置是本地 `qwen3-embedding:0.6b`、FAISS Flat/IP、jieba，以及显式登记的
Docling 原 PDF/JSON、来源关联和 tokenizer。Docling 可使用独立 Python 环境，依赖见
`requirements-docling.txt`。正式源码映射、完整命令、测试与固定 20 题回归见
[主链集成交付报告](docs/FINANCIAL_RAG_MAINLINE_INTEGRATION_V1_20261116.md)。

```bash
python scripts/retrieval/rebuild_full_indexes.py \
  --table-strategy native_facts \
  --native-manifest /absolute/path/to/reviewed/native_manifest.json \
  --native-python /absolute/path/to/docling-environment/bin/python \
  --chunks /absolute/path/to/accepted/chunks_meta.jsonl \
  --output-dir /absolute/path/to/a/new/index-directory \
  --backend ollama --model qwen3-embedding:0.6b \
  --batch-size 8 --index-types flat --tokenizer jieba

python scripts/retrieval/search_hybrid.py \
  --index-dir /absolute/path/to/the/built/index-directory \
  --query '查询原生表格事实' --with-context --context-token-budget 4096
```

建库目标必须是新目录；可加 `--reuse-index` 从身份、文本和向量均核验一致的索引复用。
新语料若没有已有片段，传 `--chunks ''` 会从登记的 Docling 文本对象构建正文片段。
表格审核关联不会由解析器自动批准；原生表事实的实际入库前会再次核验来源。
生成脚本和 Demo 选择带 `evidence_manifest.json` 的索引后，会自动使用原生来源回读。

日常 Demo 可用 `FINANCIAL_RAG_INDEX_DIR` 指定可见的初始索引目录，也可在侧栏明确输入
其他索引目录。Dense、BM25 和来源登记随同一个目录加载；界面与查询结果显示实际
索引路径、manifest SHA、模型及片段数量。加载失败直接显示错误，不自动回退旧库。
默认“仅检索”不调用生成模型；事实题使用正式 `RoutedRetriever`，无需比较题改写文件。
原比较题与总结题配置保持原入口，其模型和配置资源需要单独具备。

```bash
FINANCIAL_RAG_INDEX_DIR=/absolute/path/to/the/built/index-directory \
  .venv/bin/python -m streamlit run demo/app.py

.venv/bin/python scripts/retrieval/search_hybrid.py \
  --index-dir /absolute/path/to/the/built/index-directory \
  --query '比亚迪2024年的研发人员有多少人？' \
  --vector-weight 0.6 --bm25-weight 0.4 \
  --with-context --context-token-budget 4096
```

切回旧库时显式更改侧栏目录或 `--index-dir`；旧索引不被覆盖。新表型支持条件、
同口径 20 题对照和真实入口验收见
[年度表证据恢复交付报告](docs/MAINLINE_EVIDENCE_RECOVERY_V2_20261116.md)。

### 本地 MinerU 4.x 解析、切片与候选建库

MinerU 4.x 的正文、标题、整页文本和表格统一使用 LangChain 的
`RecursiveCharacterTextSplitter`。正文优先按段落和中文标点分块，使用 `--overlap`
控制重叠（默认 100 字符）。表格按完整数据行分块，每块保留表头和单位，数据行不重叠。
`--chunk-size` 默认 512 字符，表格预算包含表头和单位；超长单行独立成块。
`--chunks-out` 输出正文和表格，候选建库的 `--mineru-chunks` 仍只追加表格。

从原 PDF 开始时，使用已配置本地模型的 `mineru-kit` 4.x。已有 4.x 产物时，
用新版入口生成的 `--source-manifest` 重新导入。入口直接从父 PDF 取页，重新导入时核验原 PDF、解析结果及物理页映射。

```bash
python scripts/data/parse_mineru.py --run-local \
  --parent-pdf /absolute/path/to/report.pdf --page-range 28-32 \
  --mineru-kit /absolute/path/to/mineru-kit --mineru-home /absolute/path/to/mineru-home \
  --doc-id registered_doc_id --out-dir work/mineru4_parse \
  --chunks-out work/mineru4_parse/chunks.jsonl

python scripts/data/parse_mineru.py --source-manifest work/mineru4_parse/source_manifest.json \
  --doc-id registered_doc_id --out-dir work/mineru4_cached \
  --chunks-out work/mineru4_cached/chunks.jsonl

python scripts/retrieval/rebuild_full_indexes.py \
  --mineru-chunks work/mineru4_parse/chunks.jsonl \
  --reuse-index /absolute/path/to/verified/v2-index \
  --output-dir work/mineru_candidate --index-types flat --batch-size 8
```

仅传 `--middle-json` 可以预览切片。可入库的片段须携带这次本地解析的来源凭证。
已有 3.x 解析需要用原 PDF 重新生成 4.x 产物后才进入新候选。
固定题结果及样本范围见 [MinerU 4.2.3 本地验证](docs/MINERU4_LOCAL_20261117.md)。

重建完整 FAISS + BM25 索引：

```bash
python scripts/retrieval/rebuild_full_indexes.py \
  --chunks data/processed/chunks/chunks_boundary.jsonl \
  --output-dir data/processed/indexes/bge_large_zh_v15 \
  --model models/bge-large-zh-v1.5 \
  --backend sentence-transformers \
  --tokenizer jieba
```

运行当前正式检索评测：

```bash
python scripts/evaluation/evaluate_routed_retrieval.py \
  --eval data/eval/financial_qa_dev.jsonl \
  --index-dir data/processed/indexes/bge_large_zh_v15 \
  --index-type flat \
  --bm25-path data/processed/indexes/bge_large_zh_v15/bm25.pkl \
  --embedding-model models/bge-large-zh-v1.5 \
  --embedding-backend sentence-transformers \
  --reranker-model models/bge-reranker-v2-m3 \
  --reranker-backend transformers \
  --compare-rewrite-file data/processed/query_rewrites/compare_financial_table_no_unit_rule.jsonl \
  --compare-rewrite-mode separate \
  --compare-rewrite-top-k 8 \
  --compare-rewrite-per-query-keep 2 \
  --compare-coarse-to-fine-supplement \
  --compare-coarse-doc-top-n 2 \
  --compare-coarse-adaptive-doc-ratio 3.0 \
  --compare-coarse-page-top-k 12 \
  --compare-coarse-per-entity-keep 4 \
  --compare-coarse-guarantee-per-entity 4 \
  --compare-parent-fill \
  --compare-parent-fill-pool 12 \
  --parent-window-pages 1 \
  --output docs/experiments/rerank/17_routed_compare_raw_entity_slots/report.md \
  --details-output docs/experiments/rerank/17_routed_compare_raw_entity_slots/details.json
```

运行全量回答生成：

```bash
python scripts/generation/generate_answers.py \
  --eval data/eval/financial_qa_dev.jsonl \
  --output data/generated/eval_runs/routed_v17_deepseek_full_answers.jsonl \
  --base-url "$OPENAI_BASE_URL" \
  --model "$OPENAI_MODEL" \
  --api-key-env DEEPSEEK_API_KEY \
  --index-dir data/processed/indexes/bge_large_zh_v15 \
  --index-type flat \
  --bm25-path data/processed/indexes/bge_large_zh_v15/bm25.pkl \
  --embedding-model models/bge-large-zh-v1.5 \
  --embedding-backend sentence-transformers \
  --reranker-model models/bge-reranker-v2-m3 \
  --reranker-backend transformers \
  --compare-rewrite-file data/processed/query_rewrites/compare_financial_table_no_unit_rule.jsonl \
  --compare-rewrite-mode separate \
  --compare-rewrite-top-k 8 \
  --compare-rewrite-per-query-keep 2 \
  --compare-coarse-to-fine-supplement \
  --compare-coarse-doc-top-n 2 \
  --compare-coarse-adaptive-doc-ratio 3.0 \
  --compare-coarse-page-top-k 12 \
  --compare-coarse-per-entity-keep 4 \
  --compare-coarse-guarantee-per-entity 4 \
  --compare-parent-fill \
  --compare-parent-fill-pool 12 \
  --parent-window-pages 1 \
  --max-contexts 8 \
  --max-chars-per-context 1800 \
  --max-total-context-chars 9000 \
  --sleep-seconds 1
```

运行生成效果评测：

```bash
python scripts/evaluation/evaluate_generation.py \
  --eval data/eval/financial_qa_dev.jsonl \
  --pred data/generated/eval_runs/routed_v17_deepseek_full_answers.jsonl \
  --output docs/experiments/generation/routed_v17_deepseek_full/report.md \
  --details-output docs/experiments/generation/details/routed_v17_deepseek_full/details.json \
  --match-level page
```

## 文档入口

- [docs/README.md](docs/README.md)：文档导航。
- [docs/architecture.md](docs/architecture.md)：系统架构和模块选型。
- [docs/demo.md](docs/demo.md)：Demo 使用说明。
- [docs/experiments/summary.md](docs/experiments/summary.md)：阶段性实验总览。
- [docs/experiments/generation/badcase_analysis/report.md](docs/experiments/generation/badcase_analysis/report.md)：生成 badcase 分析。
- [docs/experiments/rerank/badcase_analysis.md](docs/experiments/rerank/badcase_analysis.md)：检索 badcase 分析。
- [docs/interview/high_frequency_questions.md](docs/interview/high_frequency_questions.md)：面试高频追问。

## 项目亮点

- 深入参考 RAGFlow DeepDoc 的 PDF 解析思想，针对多栏文本、表格区域和页面块顺序做了定制处理。
- 采用表格保护切块策略，避免表格行被切断，保留表格作为完整证据块。
- 基于 `bge-large-zh-v1.5 + FAISS` 和 `jieba BM25` 构建混合召回。
- 参考 Langchain-Chatchat 和 QAnything 的思路，引入多路召回、Cross-Encoder rerank、父子文档扩展和阈值/路由实验。
- 自建 120 条三类评测集，形成检索、生成、LLM Judge 和 badcase 分析闭环。
