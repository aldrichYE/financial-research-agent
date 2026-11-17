# FINANCIAL_RAG_MAINLINE_INTEGRATION_V1 — 2026-11-16 交付报告

> 这是历史运行记录。报告中的开发机路径和本地验证产物需按各自环境配置。

本次集成已在主项目正式入口完成真实入库、检索和来源回读；暂停时发现的两处父页扩展兼容问题已修复。最终 112 项相关测试全部通过，固定 20 题回归通过。范围仍限于已审核的单页两列键值表，没有扩展剩余十题表型。

仓库为 `<LOCAL_HOME>/Projects/financial_research_assistant`；分支 `main`，HEAD `9aa17cfc5bc6add1d6abc426a00aec360d16c25d`。仓库及相关父目录未发现磁盘版 AGENTS.md，遵守用户提供的禁止批量删除指令。任务开始时无已跟踪文件改动；原有未跟踪 `.venv-docling/`、`learning` 链接及 `work/` 均保留。暂停后核对 HEAD 与工作区延续一致。未删除、reset、clean、commit、push 或部署。

正式源码差异：[完整补丁（含新增源码与测试）](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/final_validation/source_changes.patch)；[逐文件 SHA256 与状态清单](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/final_validation/source_changes.json)。此补丁不把历史实验、模型资源或索引打包为业务代码。

**正式模块与调用位置**

| 正式路径 | 类型 | 职责 | 主流程调用位置 |
|---|---|---|---|
| [src/financial_report_rag/parsing/docling_parser.py](../src/financial_report_rag/parsing/docling_parser.py) | 新建 | 真实 PDF 的本地 Docling 转换、固定资源和原生注册；新转换不自动批准语义关联 | `scripts/data/parse_pdfs.py --parser docling → parse_native_pdf` |
| [src/financial_report_rag/parsing/native_tables.py](../src/financial_report_rag/parsing/native_tables.py) | 新建 | TableItem 原生对象、定位、数字/单位/期间/来源校验、整表与行集合回读 | `table_pipeline.build_native_tables；evidence 原生子进程` |
| [src/financial_report_rag/processing/table_facts.py](../src/financial_report_rag/processing/table_facts.py) | 新建 | 事实身份与原值、单位/分母/期间来源；单一确定性句子渲染；完整行预算 | `table_pipeline → build_facts / make_fact_chunks；evidence 重新构建核对` |
| [src/financial_report_rag/processing/table_pipeline.py](../src/financial_report_rag/processing/table_pipeline.py) | 新建 | 正文和表格分流、已审来源适配、needs_review、保留旧 B 片段 | `scripts/processing/build_chunks.py → ingest_manifest` |
| [src/financial_report_rag/retrieval/index_builder.py](../src/financial_report_rag/retrieval/index_builder.py) | 新建 | 真实 embedding 输入、严格向量复用、FAISS/BM25/原始事实顺序一致及发布回读 | `scripts/retrieval/rebuild_full_indexes.py → build_index` |
| [src/financial_report_rag/retrieval/evidence.py](../src/financial_report_rag/retrieval/evidence.py) | 新建 | 索引绑定 registry、完整原生来源回读、事实重新验证、隔离 Docling 与 FAISS 进程 | `context_formatter；search_hybrid；generation 和 Demo 的 configure_context_for_index` |
| [src/financial_report_rag/retrieval/embeddings.py](../src/financial_report_rag/retrieval/embeddings.py) | 修改 | 保留旧后端，增加 Ollama truncate=false、digest、请求计量；恢复新旧 manifest 模型配置 | `建库、search_hybrid、RoutedRetriever、routed evaluation` |
| [src/financial_report_rag/retrieval/bm25_store.py](../src/financial_report_rag/retrieval/bm25_store.py) | 修改 | 优先采用显式 bm25_text；旧片段无该字段时沿用原逻辑 | `build_index 与原检索接口` |
| [src/financial_report_rag/retrieval/parent_document.py](../src/financial_report_rag/retrieval/parent_document.py) | 修改 | 保留实际 child 排名/来源；父页原生邻表和普通正文按对象保存 | `RoutedRetriever 等调用 expand_results_to_parents` |
| [src/financial_report_rag/generation/context_formatter.py](../src/financial_report_rag/generation/context_formatter.py) | 修改 | 命中先于邻居、整块读回/去重/预算、来源引用与 fact_ids、显式 skipped | `search_hybrid、generate_answers、Demo` |
| [src/financial_report_rag/retrieval/routed_retriever.py](../src/financial_report_rag/retrieval/routed_retriever.py) | 修改 | 从索引恢复 query instruction、后端和模型身份；排序规则保持 | `Demo 及原 routed 检索调用者` |
| [scripts/data/parse_pdfs.py](../scripts/data/parse_pdfs.py) | 修改 | 新增 Docling/已注册缓存入口；旧解析器惰性导入；新输出不覆盖 | `正式 PDF 解析 CLI` |
| [scripts/processing/build_chunks.py](../scripts/processing/build_chunks.py) | 修改 | 单一 table-strategy 选择 native_facts；输出 chunks/facts/reviews/evidence manifest | `正式切片 CLI；rebuild_full_indexes 调用` |
| [scripts/retrieval/rebuild_full_indexes.py](../scripts/retrieval/rebuild_full_indexes.py) | 修改 | 正式 native_facts 建库编排；新目录、明确本地模型和无截断条件 | `正式建库 CLI` |
| [scripts/retrieval/build_faiss_index.py](../scripts/retrieval/build_faiss_index.py) | 修改 | 旧编码缓存绑定实际文本、ID 顺序、模型配置、向量哈希；阻止绕过原生来源入口 | `legacy 建库 CLI` |
| [scripts/retrieval/search_hybrid.py](../scripts/retrieval/search_hybrid.py) | 修改 | 保持检索接口，新增 --with-context 回读及实际请求统计 | `正式实时检索 CLI` |
| [scripts/evaluation/evaluate_routed_retrieval.py](../scripts/evaluation/evaluate_routed_retrieval.py) | 修改 | 原 generation 复用的模型资源加载支持新旧索引模型身份 | `generate_answers.load_vector_resources 调用链` |
| [scripts/generation/generate_answers.py](../scripts/generation/generate_answers.py) | 修改 | 从索引自动加载来源回读配置并记录上下文 token/跳过原因 | `正式回答生成入口；本任务未调用生成模型` |
| [demo/app.py](../demo/app.py) | 修改 | 选择新索引后自动装配原生证据 | `现有 Streamlit Demo；本任务未进行 UI 验收` |
| [scripts/evaluation/evaluate_table_integration.py](../scripts/evaluation/evaluate_table_integration.py) | 新建 | 固定题目、标签、模型、BM25、来源别名与候选重放的离线评测适配 | `最终 20 题回归 CLI；检索业务仍调用正式包` |

另外新增 `requirements-docling.txt` 声明本机验证的可选 Docling 依赖；README 添加正式入口说明。`processing/chunker.py` 保持原实现，由 `native_pages → chunk_pages` 复用普通正文切片。测试与最小真实 registry/association fixture 位于 `tests/`，完整文件列表在源码清单。

**暂停时两处问题的修复**

1. 长父页：原来两段约 1000 字的 B 片段合并后超过默认 1800 字，导致整页被跳过，连原本能容纳的命中也丢失。现在以原始完整 child 为单位先装配，保留原 B 来源前缀；父页邻接证据与正文作为可选补充。
2. 原生邻表：正文命中后的父页曾只保留文字，丢掉相邻表与其引用。现在父页保存完整原生对象引用；formatter 经索引绑定 registry 回读，补回表头、单位、期间、分母与事实引用。来源校验失败不降级为原始文本。

原始候选分数与排序规则保持；父页去重后按记录的原 child 排名预算，先处理全部已选命中，再考虑邻居。最终引用块数量仍受 max_contexts 限制，4096-token 预算包含引用头和分隔符；事实不被截断。新增真实装配测试使用比亚迪 2025 年报 p31 的 `#/texts/300`、`#/tables/21`、`#/tables/23`，通过正式子进程读回全部六事实；测试构造检索命中，来源数据是真实文档。

**实验到正式代码的迁移映射**

| 原实验 | 正式承接 | 迁移边界 |
|---|---|---|
| `learning/docling_f01/d2_tables.py` 与最终 `learning/table_facts_f01/d2_tables_v2.py` | `parsing/native_tables.py` | 以最终严格版为准，迁入原生对象与关联校验、原生 serializer/行集合定位；替换实验路径与策略标识。 |
| `learning/table_facts_f01/facts.py` | `processing/table_facts.py` | 保留严格数字/单位/事实身份；移除恰好三行的 M/S 配对实验编排，只有一个完整事实渲染器。 |
| `learning/table_facts_f01/prepare_facts.py` | `processing/table_pipeline.py` + 正式 build_chunks | 登记、事实构建和待审分流进入正式入口；不保留另一个实验 release 入口。 |
| `learning/llm_chunking_f01/evidence.py` 的来源前缀、完整块预算原则 | `retrieval/evidence.py` + `generation/context_formatter.py`，来源数字验证由 native_tables/table_facts 承接 | 没有把旧 LLM 表格组织与全部复杂表型验证器迁为第二套正式实现；原 B 数据原样保留。 |
| `learning/docling_f01/d2_index.py`、旧 retrieval/index 编排 | `retrieval/index_builder.py` + 正式 rebuild/search CLI | 真实编码、索引顺序、复用身份与使用量进入正式建库。 |
| `learning/table_facts_f01/experiment.py` / `assess.py`、旧 compare_full 回归装配 | `scripts/evaluation/evaluate_table_integration.py` | 仅保留固定题目/标签/向量缓存的评测适配；业务检索调用主项目模块。 |

历史实验脚本、原 B/D2/M/S 索引和已保存结果全部保留为证据与对照，不是新增正式业务入口。正式包无对这些实验 Python 模块的运行导入；当前登记仍显式引用历史生成的 native JSON 和本地 tokenizer 资源作为只读输入。

**真实 PDF 到上下文的调用链**

```text
scripts/data/parse_pdfs.py
  --parser docling → parsing.docling_parser.parse_native_pdf → Docling native JSON/registry
  或 --native-manifest → 核对原 PDF/JSON SHA256 → native_pages
    ↓
scripts/processing/build_chunks.py --table-strategy native_facts
  table_pipeline.ingest_manifest
    正文 → native_pages → 原 chunk_pages
    表格 → native_tables.adapt_simple_table → table_facts.build_facts/make_fact_chunks
    不支持/未审来源 → table_reviews.json；不产生新事实
    ↓
scripts/retrieval/rebuild_full_indexes.py --table-strategy native_facts
  index_builder.build_index → 原生来源复核 → encode_passages(实际 embedding_text, truncate=false)
  → embeddings.npy + chunks_meta.jsonl + FAISS Flat/IP + BM25 + index_manifest.json
    ↓
search_hybrid 或 RoutedRetriever → 原有召回/融合/父页流程
  → format_contexts → 索引绑定 EvidenceResolver → 原生表/行集 + 事实重构复核
  → 带完整来源引用和 fact_ids 的预算内上下文
  → 现有 prompt/生成入口（本任务未调用生成模型）
```

本次执行重用已验证的真实 PDF 对应原生 JSON，并在正式入口重新核验 PDF/JSON、页号、单元格和来源关联；正式缓存解析入口产出 199 页。没有重新执行全 PDF 的 Docling 模型推理。新 PDF 转换路径已接线并校验本地资源/配置，但不把本轮称为全 PDF 重解析验收。

**真实事实与索引**

真实源为比亚迪 2025 年年度报告物理页 31，两张原生表共六条事实：

| 原生表 | 指标 | 原始披露值 | 单位/分母 |
|---|---|---|---|
| `#/tables/21` | 前五名客户合计销售金额 | 145,648,095,000.00 | 元；分母不适用 |
| `#/tables/21` | 上述销售金额占比 | 18.12% | %；年度销售总额 |
| `#/tables/21` | 关联方销售金额占比 | 0.00% | %；年度销售总额 |
| `#/tables/23` | 前五名供应商合计采购金额 | 98,700,166,000.00 | 元；分母不适用 |
| `#/tables/23` | 上述采购金额占比 | 15.31% | %；年度采购总额 |
| `#/tables/23` | 关联方采购金额占比 | 1.15% | %；年度采购总额 |

金额保留源值与 Decimal 精度，不擅自换算；单独的“元”不自动推断 CNY。0.00% 保留为明确零值，空白不当作零。相较最终严格实验，数字/单位/复合单位/期间校验未降低；[严格规则 AST 对比证据](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/resume_native_validation/strict_rule_audit.json)记录了 10 项原生校验函数/常量及 6 项事实函数的一致性，正式可发布校验还增加单位语义和单元格一致性检查。

交付索引为 [index_verified](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/index_verified)，6,746 条 metadata/向量，其中保留旧 B 6,744 条，加两个正式事实块。首次正式构建真实编码两块；随后正式入口复验复用了全部 6,746 条已核验向量。原索引仍在 [首次真实编码索引](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/index)。登记页域内另外 208 个表对象进入待审（198 个形状不支持、7 个非数值或实际表头、2 个缺失单元格、1 个合并单元格）；这个数量仅对应本次登记文档页域。

**最终测试**

112 项通过，0 跳过。下面每条命令都有独立日志、退出码和环境记录。不同测试会读取同一份真实源，不能把测试项数理解为独立文档数量。

| 测试文件 | 数量 | 退出码 | 执行记录 |
|---|---:|---:|---|
| [test_native_tables.py](../tests/test_native_tables.py) | 20 | 0 | [native.command.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/resume_native_validation/native.command.json) |
| [test_table_facts.py](../tests/test_table_facts.py) | 19 | 0 | [facts.command.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/resume_native_validation/facts.command.json) |
| [test_table_pipeline.py](../tests/test_table_pipeline.py) | 11 | 0 | [pipeline.command.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/resume_native_validation/pipeline.command.json) |
| [test_embedding_cache.py](../tests/test_embedding_cache.py) | 10 | 0 | [test_embedding_cache.py.command.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/resume_index_validation/test_embedding_cache.py.command.json) |
| [test_index_integration.py](../tests/test_index_integration.py) | 9 | 0 | [test_index_integration.py.command.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/resume_index_validation/test_index_integration.py.command.json) |
| [test_context_evidence.py](../tests/test_context_evidence.py) | 31 | 0 | [context_tests_final_20261116T095133973558Z.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/resume_context_validation/context_tests_final_20261116T095133973558Z.json) |
| [test_table_regression.py](../tests/test_table_regression.py) | 12 | 0 | [execution.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/resume_evaluator_validation/execution.json) |

其中 105 项是合成来源、Mock 或流程/配置契约测试，7 项读取同两张真实表或已完成真实编码的索引。模型服务验收独立列在下文：实际请求与实际索引回读不以 Mock 替代。另 7 个正式 CLI 的 --help 与 27 个 Python 文件 AST 检查通过，git diff --check 通过。未重跑原项目全量 120 题生成/reranker 评测，也未宣称本轮验证了最终回答质量。

完整测试命令（实际环境见各 receipt；可直接从仓库根目录复现）：

```bash
cd <LOCAL_HOME>/Projects/financial_research_assistant
env PYTHONPATH=<LOCAL_HOME>/Projects/financial_research_assistant/src FINANCIAL_RAG_TOKENIZER_DIR=<LOCAL_HOME>/Documents/Codex/2026-11-15/https-github-com-linsh63-financial-research/outputs/docling_f01/assets/qwen3_embedding_06b_tokenizer FINANCIAL_RAG_NATIVE_MANIFEST=<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/native_manifest.json <LOCAL_HOME>/Projects/financial_research_assistant/.venv-docling/bin/python -B -m unittest discover -s tests -p test_native_tables.py -v
```

```bash
cd <LOCAL_HOME>/Projects/financial_research_assistant
env PYTHONPATH=<LOCAL_HOME>/Projects/financial_research_assistant/src FINANCIAL_RAG_TOKENIZER_DIR=<LOCAL_HOME>/Documents/Codex/2026-11-15/https-github-com-linsh63-financial-research/outputs/docling_f01/assets/qwen3_embedding_06b_tokenizer FINANCIAL_RAG_NATIVE_MANIFEST=<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/native_manifest.json <LOCAL_HOME>/Projects/financial_research_assistant/.venv-docling/bin/python -B -m unittest discover -s tests -p test_table_facts.py -v
```

```bash
cd <LOCAL_HOME>/Projects/financial_research_assistant
env PYTHONPATH=<LOCAL_HOME>/Projects/financial_research_assistant/src FINANCIAL_RAG_TOKENIZER_DIR=<LOCAL_HOME>/Documents/Codex/2026-11-15/https-github-com-linsh63-financial-research/outputs/docling_f01/assets/qwen3_embedding_06b_tokenizer FINANCIAL_RAG_NATIVE_MANIFEST=<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/native_manifest.json <LOCAL_HOME>/Projects/financial_research_assistant/.venv-docling/bin/python -B -m unittest discover -s tests -p test_table_pipeline.py -v
```

```bash
cd <LOCAL_HOME>/Projects/financial_research_assistant
env PYTHONPATH=<LOCAL_HOME>/Projects/financial_research_assistant/src FINANCIAL_RAG_BUILT_INDEX=<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/index <LOCAL_HOME>/Projects/financial_research_assistant/.venv/bin/python -B -m unittest discover -s tests -p test_embedding_cache.py -v
```

```bash
cd <LOCAL_HOME>/Projects/financial_research_assistant
env PYTHONPATH=<LOCAL_HOME>/Projects/financial_research_assistant/src FINANCIAL_RAG_BUILT_INDEX=<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/index <LOCAL_HOME>/Projects/financial_research_assistant/.venv/bin/python -B -m unittest discover -s tests -p test_index_integration.py -v
```

```bash
cd <LOCAL_HOME>/Projects/financial_research_assistant
env FINANCIAL_RAG_TOKENIZER_DIR=<LOCAL_HOME>/Projects/financial_research_assistant/learning/docling_f01/assets/qwen3_embedding_06b_tokenizer PYTHONPATH=<LOCAL_HOME>/Projects/financial_research_assistant/src <LOCAL_HOME>/Projects/financial_research_assistant/.venv-docling/bin/python -m unittest discover -s tests -p test_context_evidence.py -v
```

```bash
cd <LOCAL_HOME>/Projects/financial_research_assistant
<LOCAL_HOME>/Projects/financial_research_assistant/.venv/bin/python -B -m unittest discover -s tests -p test_table_regression.py -v
```

**固定 20 题最终回归**

问题、标签、split、模型 digest、query instruction、candidate20、Top5、jieba、Dense/BM25 权重 0.6/0.4 均固定；20 条 query 向量从原已验证缓存读取。18 题可计分，另外 2 题保持资料不足标签并单独列出。

| 完整证据覆盖 | 旧 B | D2 | 正式主链 |
|---|---:|---:|---:|
| 入库 | 7/18 | 8/18 | 8/18（44.44%） |
| Dense20 | 7/18 | 8/18 | 8/18（44.44%） |
| BM2520 | 6/18 | 7/18 | 7/18（38.89%） |
| Top5 | 6/18 | 7/18 | 7/18（38.89%） |
| 4096-token 直接上下文 | 7/18 | 8/18 | 8/18（44.44%） |
| 4096-token 原生回读上下文 | 7/18 | 8/18 | 8/18（44.44%） |

相对旧 B，各阶段 `holdout_05` 改善，其他 17 题持平，0 退步；相对 D2，18 题全部持平，0 退步。B 与 D2 的 Dense、BM25、融合与 Top5 分数/排名分别 20/20 精确重放成功。回归还验证了实际落盘 BM25 分词结果、索引绑定 registry 和事实来源别名与原生表/行集合的一致性。

主案例客户/供应商两块在 Top1/Top2，六个 fact_id 均保留；回读到两张表各自的 `[0,1,2]` 行。最终上下文 4088 tokens，包括引用包装；20 题无来源解析错误。正式上下文预算包含引用头，而历史 B/D2 context 指标沿用已保存的 plain-join 口径；本次未改历史结果，这一包装差异已在回归报告标记。

[完整逐题结果](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/final_regression.json)；[最终命令、退出码及源码冻结记录](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/final_regression_execution.json)；[运行日志](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/final_regression.log)。退出码 0；评测内部耗时 19.134 秒。

```bash
<LOCAL_HOME>/Projects/financial_research_assistant/.venv/bin/python -B <LOCAL_HOME>/Projects/financial_research_assistant/scripts/evaluation/evaluate_table_integration.py --index-dir <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/index_verified --questions <LOCAL_HOME>/Projects/financial_research_assistant/learning/llm_chunking_f01/runs/20261116T104816362934/evaluation/development_questions.v1.jsonl <LOCAL_HOME>/Projects/financial_research_assistant/learning/llm_chunking_f01/runs/20261116T104816362934/evaluation/holdout_questions.v1.jsonl --labels <LOCAL_HOME>/Projects/financial_research_assistant/learning/docling_f01/runs/D2_20261116T060906316613Z/regression_assessment.json --query-cache <LOCAL_HOME>/Projects/financial_research_assistant/learning/llm_chunking_f01/runs/20261116T104816362934/query_vectors --frozen-config <LOCAL_HOME>/Projects/financial_research_assistant/learning/llm_chunking_f01/runs/20261116T104816362934/baseline_audit.json --baseline-b-index <LOCAL_HOME>/Projects/financial_research_assistant/learning/llm_chunking_f01/runs/20261116T104816362934/index_B_full --baseline-d2-index <LOCAL_HOME>/Projects/financial_research_assistant/learning/docling_f01/runs/D2_20261116T060906316613Z/index_B_D2 --baseline-regression <LOCAL_HOME>/Projects/financial_research_assistant/learning/docling_f01/runs/D2_20261116T060906316613Z/regression --tokenizer <LOCAL_HOME>/Projects/financial_research_assistant/learning/docling_f01/assets/qwen3_embedding_06b_tokenizer/tokenizer.json --native-manifest <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/index_verified/evidence_manifest.json --output <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/final_regression.json
```

**真实服务、耗时与资源消耗**

| 执行阶段 | 新增 embedding 请求 | 输入文本条数 | 模型 prompt tokens | 时间口径 |
|---|---:|---:|---:|---|
| 首次正式入库 | 1 | 2 | 368 | embedding 1.666 秒；索引阶段 8.990 秒 |
| 正式入口验证复用 | 0 | 0 | 0 | 完整命令 12.337 秒；复用 6,746 向量 |
| 暂停前真实搜索 | 1（query） | 1 | 51 | 请求 0.137 秒；入口约 6.028 秒 |
| 恢复后最终真实搜索 | 1（query） | 1 | 51 | 请求 1.334 秒；完整命令 8.725 秒 |
| 最终 20 题离线回归 | 0 | 0 | 0 | 评测 19.134 秒；使用 20 条原 query 缓存 |
| 本任务可见累计 | 3 | 4 | 470 | 所有生成模型与 reranker 推理调用为 0 |

恢复后最终真实搜索经正式 search_hybrid.py 入口完成，六个原始值和六个 fact_id 全部出现，上下文 1033 tokens，skipped 为空。[实际请求与命令 receipt](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/final_validation/live_search_execution.json)；[完整检索上下文与来源](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/final_validation/live_search.json)。模型返回的 prompt tokens 与本地上下文 token 预算计数是不同指标，未相加混用。

```bash
<LOCAL_HOME>/Projects/financial_research_assistant/.venv/bin/python -B <LOCAL_HOME>/Projects/financial_research_assistant/scripts/retrieval/search_hybrid.py --index-dir <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/index_verified --query '比亚迪2025年向前五名客户销售和前五名供应商采购的金额、占比以及关联方占比是多少？' --vector-weight 0.6 --bm25-weight 0.4 --with-context --context-token-budget 4096
```

正式建库复验的实际命令（目标目录已存在，复跑需换新目录）：

```bash
<LOCAL_HOME>/Projects/financial_research_assistant/.venv/bin/python -B <LOCAL_HOME>/Projects/financial_research_assistant/scripts/retrieval/rebuild_full_indexes.py --table-strategy native_facts --native-manifest <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/native_manifest.json --native-python <LOCAL_HOME>/Projects/financial_research_assistant/.venv-docling/bin/python --chunks <LOCAL_HOME>/Projects/financial_research_assistant/learning/llm_chunking_f01/runs/20261116T104816362934/index_B_full/build_attempt_20261116T033626937305_d30a37/chunks_meta.jsonl --output-dir <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/index_verified --backend ollama --model qwen3-embedding:0.6b --batch-size 8 --index-types flat --reuse-index <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/index
```

**验收范围与保留限制**

- 支持已审关联、单页、两列、至少两行的原生 metric/value 表；完整事实块超预算时只在完整行之间分组，单行超预算则待审。
- 跨页续表、合并单元格、多层/实际列头、多年度、RichTableCell、缺格，以及元/股、万元/人等未支持复合单位继续拒绝或待审。来源关联、公司、期间、比例分母或数值缺失也不生成可发布事实。
- 语义关联沿用既有有来源记录的 Codex 辅助审核；哈希与原生回读保证内容一致性，不等于独立财务专家的语义审批。
- 当前原生事实无截断编码验收只覆盖本地 qwen3-embedding:0.6b/Ollama、冻结 tokenizer、Flat/IP。旧模型后端继续可用于 legacy 流程；未对其他模型宣称原生事实预算验收。
- 新主链只扩展本次成熟的两表六事实。剩余十题完整证据覆盖没有被本轮补齐；本次不继续扩展表型。
- 当前数据与模型资源使用显式绝对登记路径；换机器需重新登记实际文件/资源。正式源码不依赖实验 Python 实现，但不是完整数据/模型分发包。

修复过程中保留了此前缓存解析入口缺 fitz 的失败日志，以及最后新增真实父页测试因测试 fixture 缺 source 的失败日志。后者通过补入正式 pipeline 使用的登记 PDF 路径并使用真实原生正文来源修复；没有放宽生产来源校验。最终成功命令与失败记录均可追溯。

本报告对应未提交工作区。正式代码、测试、源差异和执行记录已交付；任务在此停止。
