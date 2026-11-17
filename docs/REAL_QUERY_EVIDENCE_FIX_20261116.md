# REAL_QUERY_EVIDENCE_FIX 交付报告

> 这是历史运行记录。报告中的开发机路径和本地验证产物需按各自环境配置。

生成于 2026-11-16T20:02:25.139843+08:00。正式项目 `<LOCAL_HOME>/Projects/financial_research_assistant`。

**结果与边界**

已修复可确认真实问题“比亚迪2026 Q1 营收多少”的证据范围错误：在用户确认的 `http://127.0.0.1:8502/` 实际页面，明确说明当前索引未覆盖该报告期间，最终上下文与引用为0；原始候选与父页扩展保留在同次诊断记录。另在实际页面工程对照中复现并修复明确错公司的上下文混入。没有以打开生成模型、改融合权重或改问题替代证据修复。

历史只找回1条真实用户财务查询，未找到另外2–4条原话；原始那一次页面返回未持久化，仍标unknown。修复前记录是本轮在8502上的新复现，不冒称历史原始返回。3个自然变体和1个供应商对照是工程测试，绝不计作新增真实用户问题或独立盲测。

历史边界：[history_audit.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/history_audit.json)；用户确认入口后的纠正：[history_entry_correction.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/history_entry_correction.json)。8501旧样本只属于旁支检查，已明确排除用户问题复现与验收。

**真实入口与基线**

- 用户确认8502。初始所查8501不是用户入口，这一早期判断已纠正。8502于19:32:20运行PID2718，cwd为正式项目，启动`demo/app.py`，加载V2索引6753片段、9个native事实块。
- 项目配置`fileWatcherType="none"`，刷新网页不能重载磁盘改动；按原路径、同一8502地址与同一索引重启本地服务加载最终代码。最终PID28549保持运行。重启过程中曾在监听就绪前导航出现connection refused，已在同一地址恢复，无额外临时验收服务。
- Git仍为`main`，HEAD `9aa17cfc5bc6add1d6abc426a00aec360d16c25d`。85个任务前源码快照保留；79个既有文件未改，6个修改，5个新增。无reset、clean、删除、commit、push或部署。

实际进程、命令和源码哈希：[actual_entry_company_gate_start.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/actual_entry_company_gate_start.json)。

**真实问题的证据链**

| 项目 | 实际结果 |
|---|---|
| 原话 | 比亚迪2026 Q1 营收多少 |
| 修复前入口 | 用户确认8502；V2索引；fact，Dense50、BM2550、weighted0.6/0.4、Top5、parent±1、最多8块、4096tokens |
| 修复前最终上下文 | 8块、964tokens；含2025分季度表标题、2025收入段、2026报送日期、2024产能单位及邻居章节 |
| 必要证据 | 同一来源中明确关联比亚迪、2026年1–3月、营业收入、原值与单位；同比问题另需同口径上年期间与比较关系 |
| 最早缺口 | 当前索引注册9份2023–2025年报，没有2026Q1报告；不是仅凭检索未命中判不存在 |
| 原文核验 | 9份PDF共2165物理页，来源SHA与索引逐个一致；核验登记期间、原始目录及全文期间标识，没有2026Q1标识。2025年报2026年发布不能变成2026Q1数据 |
| 后续错误 | 召回与父页扩展未区分候选相关性和目标期间证据可用性；错误期间片段进入最终context |
| 正式修复 | 明确单公司、单期间且晚于该公司全部有效注册报告结束日时，标outside_registered_report_periods；候选保留，最终上下文拒绝，不调用生成补足 |
| 修复后 | 实际8502原话查询：50/50原始候选仍有、Top5未改变；最终0块/0tokens/0引用；明确当前资料覆盖缺口，不说原报告未披露 |
| 验收 | 真实浏览器查询与落盘记录同次，PID28549，0页面异常，0生成 |

修复前完整同次证据：[actual_before_full_flow.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/actual_before_full_flow.json)；修复后完整同次证据：[real_001_final.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/real_001_final.json)；页面回执：[real_001_final_ui.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/real_001_final_ui.json)；原文清单：[source_inventory.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/source_inventory.json)。

前两次未重载进程的浏览器复现也保留，日志没有完整trace字段，不能冒充全链采集。观测版采集保留原查询路径，只新增导出；实际embedding重复调用存在约0.0001量级的显示分数变化，原问题Top5 IDs相同。固定查询向量的20题新旧候选分数则逐项完全相同。

**工程对照发现的公司混入**

原问法：比亚迪2025年前五名供应商采购额占年度采购总额的比例是多少？其中关联方采购额占年度采购总额比例是多少？

修复前：供应商原生事实首条正确，但最终8块中有6块来自上汽，1801tokens。最早错误在上下文准入：用户公司已明确，但不同公司的parent也被允许进入context。该问题来自本轮真实页面工程对照，不冒称用户历史原话。

修复后：同一原始Top5保留，排除3个上汽parent，不重新搜索、不改排序、不从更低候选补位；最终8块1249tokens，异公司块从6降0。比亚迪2025年报物理第31页`#/tables/23`的3条事实全部保留，包括98,700,166,000.00元、15.31%、1.15%，两个比例的分母均为年度采购总额。

剩余同公司相邻章节/客户表属于未改动的parent±1策略，仍有噪声；必要供应商证据位于第一块且完整，没有被挤掉。未将本轮公司筛选描述为通用指标相关性过滤。

原始噪声证据：[公司筛选前实际记录](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/positive_control_after.json)；筛选后：[positive_control_final.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/positive_control_final.json)；来源与事实期望在查询前冻结于[positive_control_acceptance_frozen.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/positive_control_acceptance_frozen.json)。

**修复规则的拒绝与保留边界**

- 不用发布日期代替数据期间，不把类似年份的金额/人数当成期间；发布/披露年份、未来预测/目标、公司前缀歧义、缺失或冲突注册信息返回未判定。
- 公司名称来自索引元数据，业务代码没有题号、真实公司名、页码、答案值硬编码。只有明确匹配单公司时执行context公司约束；多公司或识别不确定时不猜。
- 不按文档年份直接删同公司比较数据。年度报告可能包含季度数据、上年比较数，因此报告范围以内的问题继续走原证据路径。
- 覆盖范围内不等于指标完整；本轮没有实现所有指标的事实充分性判定。`holdout_08`仍单列资料不足，不错误归为时间范围缺失。
- 数字、原值、零值、单位、复合单位、分母、原生来源校验和既有表型适配器保持原样；本轮没有扩表型、解析推理或新PDF下载。

**正式源码与调用关系**

| 文件 | 职责 |
|---|---|
| [demo/app.py](../demo/app.py) | 现有8502入口接共享查询函数；同次运行记录持久化/下载，显示明确资料缺口；保留只检索默认值。 |
| [scripts/evaluation/evaluate_table_integration.py](../scripts/evaluation/evaluate_table_integration.py) | 保留旧冻结pool协议，新增daily-entry协议；新侧调用正式共享runner，旧侧加载本任务前快照。 |
| [src/financial_report_rag/generation/context_formatter.py](../src/financial_report_rag/generation/context_formatter.py) | 只加逐候选证据回读、trim、预算、去重和未入选原因trace；已有装配行为不变。 |
| [src/financial_report_rag/retrieval/evidence.py](../src/financial_report_rag/retrieval/evidence.py) | 新增注册报告期覆盖判断；不改原生回读或数字/单位/来源校验。 |
| [src/financial_report_rag/retrieval/query_service.py](../src/financial_report_rag/retrieval/query_service.py) | 新增单一共享编排职责：retrieve一次、报告范围与公司证据准入、format一次、同次日志；串行保护共享retriever用量。 |
| [src/financial_report_rag/retrieval/routed_retriever.py](../src/financial_report_rag/retrieval/routed_retriever.py) | 保留原候选算法/排序；保存Dense/BM25/fusion/选中子片段/父页扩展等实际trace。 |
| [tests/test_daily_entry.py](../tests/test_daily_entry.py) | 正式测试：查询trace、期间与公司边界、同次用量、页面入口及同协议回归契约。 |
| [tests/test_daily_regression.py](../tests/test_daily_regression.py) | 正式测试：查询trace、期间与公司边界、同次用量、页面入口及同协议回归契约。 |
| [tests/test_query_coverage.py](../tests/test_query_coverage.py) | 正式测试：查询trace、期间与公司边界、同次用量、页面入口及同协议回归契约。 |
| [tests/test_query_service.py](../tests/test_query_service.py) | 正式测试：查询trace、期间与公司边界、同次用量、页面入口及同协议回归契约。 |
| [tests/test_query_trace.py](../tests/test_query_trace.py) | 正式测试：查询trace、期间与公司边界、同次用量、页面入口及同协议回归契约。 |

正式调用链：`demo/app.py main → load_retriever → run_evidence_query → retrieve_question → RoutedRetriever.retrieve → Dense/BM25/fuse/Top5/parent → assess_query_coverage → 公司/期间context准入 → configure_context_for_index → format_contexts（原生回读及预算）→ persist_query_record`。评测`--daily-entry`新侧直接调用同一个`run_evidence_query`，不复制搜索实现。

每次记录包含实际索引身份、路由与配置、Dense/BM25/fusion完整候选、原索引chunk与实际编码文本、父页扩展前后、原生回读结果、逐候选预算/裁剪/去重/未选原因和最终context。parent临时拼接文本标为runtime_parent_context，不能当作实际入embedding的文本。Routed配置中的兼容默认模型字段与实际manifest恢复的模型分开理解：本次生效的是索引登记的Qwen3 embedding，而非默认BGE。

同一缓存retriever的完整查询在独立RLock内执行，防止两个页面并发把对方embedding回执计入本次。真实服务验收与Mock测试分开。日志只保存查询/证据/非秘密运行信息，目录`data/processed/query_runs/`，文件唯一且不覆盖。

**20题同入口回归**

| 指标（18道可答题分母） | 任务前同入口基线 | 最终代码 | 原冻结pool协议当前结果 |
|---|---:|---:|---:|
| 入库完整证据 | 9/18 | 9/18 | 9/18 |
| Dense20 | 9/18 | 9/18 | 9/18 |
| BM2520 | 7/18 | 7/18 | 8/18 |
| Top5完整证据 | 8/18 | 8/18 | 8/18 |
| 4096上下文完整证据 | 8/18 | 8/18 | 9/18 |

日常协议使用全索引及真实50候选，Dense20/BM2520从实际50取前20评分；旧冻结pool按split重建BM25与子索引、20候选、无同样parent流程。两者分别保留，不把旧9/18冒称页面验收9/18。差异dev04(context)、dev06(BM25)在本轮改前已存在，非本轮退步。

最终20题Dense/BM25完整50及Top5的IDs、rank、score全部精确相同；18可答题各指标改善0、退步0、持平18。公司筛选改变dev01、holdout02、holdout03、holdout08上下文并剔除异公司parent；dev12报告期不覆盖时0context。所有明确公司约束题最终无异公司doc违规。2道不足题dev12、holdout08不纳入18分母。

逐题表：[per_question_results.csv](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/per_question_results.csv)，结构化结果[per_question_results.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/per_question_results.json)，最终一致性摘要[daily_regression_final_consistency_20261116T115450750144Z.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/daily_regression_final_consistency_20261116T115450750144Z.json)。

**执行命令、退出码与测试**

最终聚合178个测试通过、0失败/错误/跳过：本次最新91项新跑，加上此前同源码/测试hash不变的87项。不是最后一次重跑了178项。完整177项前置验证耗时50.89s，最后受影响91项17.96s。[前置全套命令与日志](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/final_validation/validation_summary.json)；[最终91项与87项沿用依据](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/final_validation_company_gate/validation_summary.json)。

测试分类：合成/Mock契约与真实既有PDF/native/index回读单列；实际模型请求由浏览器记录单独验收。查询范围、并发用量和公司筛选均保留先失败后通过的日志。

以下是最终20题实际执行的完整命令，exit=0；运行内部50.385s，进程52.298s。

```bash
<LOCAL_HOME>/Projects/financial_research_assistant/.venv/bin/python -B <LOCAL_HOME>/Projects/financial_research_assistant/scripts/evaluation/evaluate_table_integration.py --index-dir <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/index --questions <LOCAL_HOME>/Projects/financial_research_assistant/learning/llm_chunking_f01/runs/20261116T104816362934/evaluation/development_questions.v1.jsonl <LOCAL_HOME>/Projects/financial_research_assistant/learning/llm_chunking_f01/runs/20261116T104816362934/evaluation/holdout_questions.v1.jsonl --labels <LOCAL_HOME>/Projects/financial_research_assistant/learning/docling_f01/runs/D2_20261116T060906316613Z/regression_assessment.json --query-cache <LOCAL_HOME>/Projects/financial_research_assistant/learning/llm_chunking_f01/runs/20261116T104816362934/query_vectors --frozen-config <LOCAL_HOME>/Projects/financial_research_assistant/learning/llm_chunking_f01/runs/20261116T104816362934/baseline_audit.json --baseline-b-index <LOCAL_HOME>/Projects/financial_research_assistant/learning/llm_chunking_f01/runs/20261116T104816362934/index_B_full --baseline-d2-index <LOCAL_HOME>/Projects/financial_research_assistant/learning/docling_f01/runs/D2_20261116T060906316613Z/index_B_D2 --baseline-regression <LOCAL_HOME>/Projects/financial_research_assistant/learning/docling_f01/runs/D2_20261116T060906316613Z/regression --tokenizer <LOCAL_HOME>/Projects/financial_research_assistant/learning/docling_f01/assets/qwen3_embedding_06b_tokenizer/tokenizer.json --native-manifest <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/index/evidence_manifest.json --output <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/daily_regression_final_20261116T115450750144Z.json --comparison-index <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/index_verified --comparison-native-manifest <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/index_verified/evidence_manifest.json --source-equivalence <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/source_equivalence.json --source-equivalence-sha256 ec9075cac804dacd6cd393e53d29a42b3ed549eb1d03452602e65406603df44e --daily-entry --baseline-source <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/baseline_source --baseline-source-manifest <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/baseline_source_manifest.json
```

执行回执[daily_regression_final_execution_20261116T115450750144Z.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/daily_regression_final_execution_20261116T115450750144Z.json)。原冻结pool20题也执行exit=0，内部46.40s，独立保留于[frozen_regression_execution_20261116T114116749596Z.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/frozen_regression_execution_20261116T114116749596Z.json)。

**索引、模型用量与实际页面**

- 当前V2索引未变，6753片段/9事实块；新增/删除/替换chunk、编码文本变化、向量变化、语料embedding请求、新建索引均为0。历史B/D2/V1/V2及对应PDF/原生JSON的hash核对均通过。
- 模型始终qwen3-embedding:0.6b，digest `ac6da0dfba84a81fdbfbaf330198c33cd77c4cdfc53e8bc50eb581914a15621d`；权重0.6/0.4、weighted、Top5与50候选不变，无reranker、改写或融合调参。
- 最终实际UI验收5次query embedding，共194tokens；全程正式8502的13次可核对查询共496tokens、查询总耗时17.602s。旁支8501受控重放另1次/36tokens；旁支旧UI另有1次查询，其token回执未暴露，明确未知，不记0、不猜36。所有有回执请求合计14次/532tokens。
- 最终daily20前后各20条精确查询缓存读取，模型请求/token/生成均0。所有阶段生成请求0、Docling推理0；缓存回读不称为重新解析。

用量逐请求：[model_usage.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/model_usage.json)；索引变更清单：[index_change_manifest.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/index_change_manifest.json)；最终UI检查汇总：[real_query_acceptance_results.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/real_query_acceptance_results.json)。

当前页面地址 `http://127.0.0.1:8502/` 保持可用，刷新即可加载本轮服务。以下命令供以后停止当前进程后重新启动；不要在8502已占用时并行再启动。

```bash
cd <LOCAL_HOME>/Projects/financial_research_assistant
FINANCIAL_RAG_INDEX_DIR=<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/index .venv/bin/python -m streamlit run demo/app.py --server.address 127.0.0.1 --server.port 8502 --server.headless true
```

**尚未解决与停止边界**

没有补录2026Q1报告，因此本地库仍不能给出该营收数字；现在能正确说明覆盖缺口。只有1条确认用户失败，其他历史原问法/返回未找回。20题依然仅8/18在日常上下文完整，原文存在而切片/表型入库失败的其他题仍是处理缺口，不描述为原报告未披露。

公司/期间解析采取保守规则，未知别名、多公司、多年份、预测问题不会被强行判定。它不是通用财务语义理解或所有指标充分性审查。parent同公司相邻章节仍有噪声，本轮保存并明确呈现，不扩大到更多指标过滤、表型开发、query rewrite或排序调参。比较/汇总/生成路线未做新的真实模型验收，也不宣称最终回答准确率。

**交付文件**

- [source_changes.patch](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/source_changes.patch)：相对于本任务开始时已保留的工作区差异，11个正式源码/测试文件；不是相对于HEAD包含前两轮的混合diff。
- [source_changes.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/source_changes.json)：逐文件before/after SHA与职责在本报告对应表。
- [source_patch_validation.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/source_patch_validation.json)：`git apply --reverse --check`及`git diff --check`均exit0，未真正应用/撤回补丁。
- [review_bundle.zip](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/real_query_evidence_fix_20261116T1927/review_bundle.zip)：必要当前源码、对应基线、测试、逐题摘要、真实前后证据与命令记录；不含密钥、环境、模型权重或索引向量。
