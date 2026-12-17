# 研究助手可选路由与实测记录

2026-12-17，分支 `feature/llm-native-qa-router` 从本地 develop `4957402124be26f5bcda7ffe8bcb0771542e550f` 创建。检查时 origin 没有 develop。保留原规则路由、默认索引和三轮实验产物。

## 使用与契约

沿用 [Vue 和 API 启动说明](../../vue-qa-v1.md)，后端指定受管 KB 根目录，配置现有 DeepSeek 客户端。Vue 顶部选择「研究助手」。默认「标准问答」沿用原请求。直接调用 POST /v1/qa 或 POST /v1/qa/stream 使用相同请求体，例如

```json
{"qa_mode":"llm_native","question":"帮我做一份比亚迪的深度财务分析，先说你要怎么拆。"}
```

- 不传 qa_mode 或指定 legacy 都沿用旧路径。原有 agent_mode 和 analysis_mode 不负责启用新模式。Python 入口为 generation/answer_service.py 的 answer_question。显式选择新模式会先于旧自然语言解析器分流。dry_run 不调用模型。
- agent/native_qa.py 负责受管快照、截止日、最近三轮内的同版本同截止日历史、十阶段 pipeline_trace 和 agent_loop 记账。native_loop.py 最多 6 次模型请求，末轮关闭工具。同一响应出现澄清时先截断其他调用并记录 mixed 和 suppressed。native_tools.py 使用租用的 BM25Store、文档白名单和轮内 chunk 去重，复用 execute_dag 和 AnalysisEngine。只有已验证计算和模板回执可签发数值表。
- 前端先判断 clarification.needed。兼容旧状态 not_found 和 prompt、suggested_queries，新增 clarification_type、options 和仅用于 approach_choice 的可选字符串数组 plan_preview。要续问，先 POST /v1/sessions 建会话，提问带 session_id 和 context_mode=session_working。点击将选项原文作为下一轮 question，保留 qa_mode、session_id、kb_version、as_of_date，并用上一轮 turn_id 填写 expected_latest_turn_id。过期卡片不可点击。session_store 沿用原有存储格式。
- native_render.py 输出 verified_table.summary（最多 12 行，跨公司优先近期核心指标）和 rows（含摘要的全部明细）。中文指标、口径、原值、人民币亿元换算与逐条来源均由程序生成。sources 区分 data_year、source_report_year、physical_page，ref_id 回查本轮证据。Vue 使用 narrative 和结构化表，普通客户端可直接读 answer。SSE 的 delta 只预览签发摘要，以 final 为准。
- 正文对照本轮原值、亿元、百分比和年度，核对正负号及单位。未匹配的阿拉伯数字单独标记，保留同句其余内容并提示 partial。模型表格不参与签发。白名单不证明数字与主体的语义绑定、中文概数或因果分析正确。仅有搜索片段、缺少可签发表格时不会返回已核验回答。

## 真实模型与正式入口

使用隔离会话库、受管版本 kb_v0001_cb0ebdb5ef3c（28 项基础指标）、截止日 2026-12-17 和 deepseek-flash。Q05、Q07 走 FastAPI，Q18 走 Chrome、Vue 生产构建、FastAPI SSE。用量按本轮统计，Q05 不含前置轮。

| 场景 | 结果 | 模型请求 | Token | 摘要 / 全量 | 引用 |
|---|---|---:|---:|---:|---:|
| Q05 指代与前提纠偏 | partial | 4 | 32,840 | 12 / 39 | 9 |
| Q07 三家公司合并资产 | answered | 2 | 6,494 | 12 / 12 | 6 |
| Q18 先确认方案 | not_found + approach_choice | 1 | 3,018 | 无 | 0 |
| Q18 点击全量执行 | partial | 5 | 65,953 | 12 / 274 | 27 |

1. 先问“说说比亚迪2025年和2024年的归母净利润与经营现金流。”，同会话再问“为什么它利润在涨，现金却越来越少？”。回答纠正了上涨前提，归母净利润由 402.54 亿元降至 326.19 亿元。19 处数字未匹配回执，存在取数缺口。run_id 为 `465fe6d4-68b0-4945-b7c4-e4275e53bf58`。
2. “比亚迪、上汽集团和长安汽车2024至2025年合并总资产差额和同比增幅是多少？” 三家差额分别为 100374028000、3064043719、-5207087785.1 元，同比为 12.81%、0.32%、-2.50%。run_id 为 `9913b582-7f92-465b-941d-dec2e2a7a2e3`。
3. Q18 使用上面的示例。浏览器呈现 7 项大纲，点击“按上述七个模块全量执行（2023–2025，合并口径）”后同会话完成回填。旧卡禁用，展开与收起明细、点击来源成功。续答有 29 处数字标记和数据缺口。两轮 run_id 为 `9851a61a-8133-4362-8e3b-5308da3414d2` 和 `27e85ac7-3240-411e-8f86-0e8e0ebeee4b`。

逐行检查 325 行指标名及来源关联，152 项人民币金额换算一致。通过会话证据接口回读 42 条引用，版本、文档及页码全部匹配。未逐页人工重审 PDF，未验收全部归因。以上为实测时原始输出。随后完善年度范围识别、核心摘要排序与同页引用按钮合并，用单测和已保存真实会话刷新复核，未重新付费生成。标记数量为当次记录。

## 离线与回归

- Python 3.12，基线正式测试 503 项，候选 511/511，含 tests/test_native_qa.py 的 8 项。路由鉴权 59/59，回放 3/3，云请求与被拦网络尝试均为 0。冻结 BM25 对同一索引逐题比较，24+8 题差异均为空。主集 Top5 命中 20/21，最终上下文 21/21，留出集均为 6/7。另有 4 题不计入正向证据分母。原有 H01 漏召回仍在。这里验证的是离线路径和证据覆盖。
- 主环境扩展回归运行 799 项，失败 0、跳过 23 项，涉及独立索引、外部解析样本、公开快照等。该次包含当时的 7 项新测试，补充摘要排序测试后重跑了正式 CI。Docling 独立环境 61/61。Vue 单测 16/16，生产构建和旧浏览器断流回归通过。下列验收命令退出码均为 0。

```bash
# repo 指向已有数据和虚拟环境的项目根目录，从 feature 工作区运行
export PYTHONPATH=src:tests
py="$repo/.venv/bin/python"
$py -B scripts/ci/run_release_checks.py --mode offline --index-dir "$repo/data/processed/bm25_auto_2023_2025_stage5a_v3/index" --baseline-benchmark-dir work/native/base-artifacts/benchmark --baseline-holdout-dir work/native/base-artifacts/holdout --output work/native/acceptance.json
$py -B -m unittest -v $(rg --files tests -g 'test_*.py' | grep -E '^tests/test_[^/]+\.py$' | grep -Ev '/test_(annual_tables|annual_transfer|native_tables|table_facts|table_pipeline)\.py$' | sed -E 's|tests/(.+)\.py|\1|' | sort)
data="$repo/data/processed/mainline_evidence_recovery_v2_20261116T181736"; FINANCIAL_RAG_ANNUAL_MAIN_MANIFEST="$data/main_manifest.json" FINANCIAL_RAG_ANNUAL_TRANSFER_MANIFEST="$data/native_manifest.json" FINANCIAL_RAG_TOKENIZER_DIR="$repo/learning/docling_f01/assets/qwen3_embedding_06b_tokenizer" FINANCIAL_RAG_NATIVE_MANIFEST="$repo/data/processed/mainline_integration_20261116T1700/native_manifest.json" "$repo/.venv-docling/bin/python" -B -m unittest -v test_annual_tables test_annual_transfer test_native_tables test_table_facts test_table_pipeline
# 后端使用 18587，前端预览使用 14587。后两项浏览器验证需要运行中的服务。
cd frontend
npm test
npm run build
QA_WEB_URL=http://127.0.0.1:14587 npm run test:live
# 以下命令会调用真实模型，请指定新的输出目录
QA_WEB_URL=http://127.0.0.1:14587 QA_GENERATE=1 QA_SHOTS="$shots" node tests/native-live.mjs
```

本地记录位于工作区 work/native/，包括 preflight.md、base.json、acceptance.json、all.log、tables-full.log 和 candidate-files.json。final-live/ 内保留请求脚本 accept.py、Q05.json、Q07.json、confirm.json、plan.png、table.png、traces/ 和逐项回查汇总 checked.json。会话数据库和记录不纳入 Git。该验收覆盖可选模式集成，未执行合并后回归和正式发布验收。

## 正文数字核验与 Vue 复测（2026-12-17）

分支 `feature/llm-native-polish-and-parity` 从本地 develop `d93e6262` 创建。没有切换默认模式、扩大查询范围或修改实验数据。所有本轮本地产物位于 `work/native/polish/`。

### 历史标记抽检

核对了 `work/native/final-live/` 的 Q05、confirm 续答、对应 Trace 的 selected_ids 和同版本索引。原始模型正文未落盘，answer 和 narrative 中的数值已被替换，Trace 的 messages 为空。下表按标记出现顺序列出全部 48 个位置，能够确定证据类型，无法追认被替换的具体值或符号。不能把无支撑直接判为事实错误。

| 题目和位置 | 证据与判断 |
|---|---|
| Q05 第 1–3、6–8 处 | 归母和经营现金流的变化、经营现金流入和流出增幅。现金流相关原文有 −55.69%、5.76%、17.79%，属于可能的误伤。归母同比缺少本轮直接结果。 |
| Q05 第 4–5 处 | 净现比有长小数回执，可能是舍入或“倍”的写法。 |
| Q05 第 9–10、11–17、18–19 处 | 采购付现、营运资本和折旧。部分片段只含裸数或列被截断，差额也缺少计算回执，不能凭惯例换算。 |
| Q18 第 1–2 处 | 标题年度区间，结构性误伤线索。旧截图对应的实测早于 develop 已有的区间修复。 |
| Q18 第 3–12、25–26、28 处 | 共 13 处标记后保留 pp，回执使用“个百分点”。有同类型回执，旧值和符号未知。 |
| Q18 第 13–16、20–22 处 | 周转率、权益乘数、净现比有原始高精度值，需辨别精度、单位与指标归属。 |
| Q18 第 17–19、23–24 处 | 经营、投资、筹资现金流金额，可能涉及取整或流出符号，需结合当轮原文。 |
| Q18 第 27、29 处 | 流动比率比较阈值，没有直接的阈值回执。 |

### 处理边界

- native_tools.py 带回来源报告年度。native_render.py 只在当前轮成功的 search_filings 返回片段中匹配，要求命中文档白名单、片段、物理页、局部指标、数值和单位。列上有数据年度时按列绑定，表格裸金额须有紧邻的明确单位、表头和年份，缺单位不从相邻片段借用。保留逐字引文，以正文中的 [资料N] 绑定当前会话的证据接口。原文匹配不会生成核验表行。
- 仅行首列表标记豁免，年度区间两端都须有回执。百分点 pp 与百分比区分。对具有明确指标、唯一回执的差额方向、两位小数比率和同单位序列做等价校验。整亿元表述还要求明确年份，按原值 Decimal 四舍五入一致才替换为核验表两位小数金额。没有设置误差容忍区间。缺少计算表或仍有工具缺口时沿用原状态策略。
- Answer.vue 由有序列表统一编号，只在展示时去掉重复前缀。确认选项和会话原文不变。原有核心指标排序已经生效，无须另写前端排序。

### 同一份模型输出的配对核对

受管库 kb_v0001_cb0ebdb5ef3c，截止日 2026-12-17，deepseek-flash。原题、Q05 前置轮及 Q18 点击执行流程同上。真实请求只跑一个批次。测试进程在本地单独保留该次原始回答和当轮搜索片段，正式接口不新增未核验原文。随后完善序号后接年度、差额方向和显示精度等识别，用同一份原始回复、同一份计算表和同一批搜索回执分别跑 d93e6262 与最终代码，避免重复付费与模型随机性。真实接口列记录中间版本，最终列为离线同文复核。

| 场景 | 旧历史标记 | 这次回复用 d93e6262 | 这次真实接口 | 最终同文复核 | 状态 |
|---|---:|---:|---:|---:|---|
| Q05 | 19 | 12 | 12 | 6 | partial |
| Q18 确认后 | 29 | 24 | 20 | 7 | partial |

- Q05 续问 run_id 为 `77051aef-4f90-43fb-9280-b75d1157b252`。3 次模型请求，23,883 Token，49 行。纠正了利润上涨的错误前提。减少的 6 处包括 1 处原文同比、2 处净现比、3 处负差额的“减少”表达。新增资料 12 经隔离会话回放和真实索引证据接口逐字回查，指向 2025 年报物理第 40 页的 −55.69%。保留 6 处标记，包括本轮没有直接回执的归母同比、2 处单位不明的折旧、1 处不完整的现金净变动和 2 处需要跨单位及流入流出方向解释的金额。
- Q18 确认及续问 run_id 分别为 `64fd303a-5e8a-4db6-a33c-663342ee7bef` 和 `85585cc2-2f1a-44a3-9e23-0a0715d1065e`。点击完整方案后 4 次模型请求，44,315 Token，264 行。减少的 17 处包括 5 个列表序号、7 个按回执还原的整亿元金额、3 个比率和 2 个共用尾部单位的周转天数。保留 4 处比较阈值、1 处筹资现金流取整和 2 处权益乘数简称。后三处虽有相近回执，自动绑定仍不充分。
- 36 处标记中能明确按规则恢复 23 处。剩余 13 处有部分可疑误伤，不能当作 13 个幻觉。两题另有工具缺口，状态没有升级。浏览器恢复真实会话后核对默认 12 行，前三项依次为营业收入、归母净利润和经营现金流净额。常规视口内表格需要滚动，另用高视口截全 12 行。见 plan-checked.png、summary.png、summary-12.png 和 browser.json。
- 配对记录为 comparison.json，重放脚本为 paired_check.py。真实验收使用隔离 FastAPI 18589、Vue 14589、accept.py 和 frontend/tests/native-live.mjs，最终展示用 screenshot.cjs 复查。回放和截图不额外调用模型。

### 验证命令

沿用上文的 repo、py、PYTHONPATH 和冻结基线。下列命令在 feature 工作区执行。

```bash
$py -B -m unittest test_native_qa
$py -B work/native/polish/paired_check.py
$py -B scripts/ci/run_release_checks.py --mode offline --index-dir "$repo/data/processed/bm25_auto_2023_2025_stage5a_v3/index" --baseline-benchmark-dir work/native/base-artifacts/benchmark --baseline-holdout-dir work/native/base-artifacts/holdout --output work/native/polish/final-ci.json
cd frontend && npm test && npm run build
```

命令均退出 0。专项单测 13/13，正式离线 CI 516/516，路由鉴权 59/59，回放 3/3，云调用 0。冻结主集和留出集逐题差异为空，指标与 develop 相同，原有 H01 仍漏召回。Vue 17/17，生产构建通过。
