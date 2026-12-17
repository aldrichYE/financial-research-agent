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
