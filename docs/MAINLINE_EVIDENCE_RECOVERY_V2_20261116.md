# MAINLINE_EVIDENCE_RECOVERY_V2 — 正式交付报告

> 这是历史运行记录。报告中的开发机路径和本地验证产物需按各自环境配置。

日期：2026-11-16。项目：`<LOCAL_HOME>/Projects/financial_research_assistant`。

本轮已完成一种表型的正式扩展、主样本全范围事实构建、冻结后第二真实对象检查、实际增量编码建库、固定20题回归及真实 CLI / 浏览器 Demo 验收。停止在此范围；未扩展剩余九题，未 commit、push 或部署。

## 基线与边界

当前分支 `main`，HEAD `9aa17cfc5bc6add1d6abc426a00aec360d16c25d`。项目及父目录未发现磁盘 AGENTS.md，本轮遵守用户传入的删除限制及保留工作区指令。开始时30个正式文件与V1交付SHA全部一致，保留原有未提交修改、`.venv-docling/`、`learning` 链接、`work/`、历史实验和全部旧索引。

[起始工作区与源码快照清单](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/baseline_worktree.json)；[旧文件保护与PDF核对](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/preservation_and_visual_review.json)。本轮补丁相对于该已集成V1工作区快照，不把V1已有未提交代码再算作V2新增。

V1真实索引 `data/processed/mainline_integration_20261116T1700/index_verified` 的artifact哈希、元数据/向量以及旧报告均重新核对；其8/18入库、7/18 Top5、8/18上下文只是基线。本轮下表全部通过实际重新检索和当前上下文装配器计算。

## 缺口定位和本轮选择

[十题缺口与131条原始来源逐项核验](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/gap_audit.json)；[208张待审表逐对象结构审计](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/pending_table_structure_audit.json)；[实施前写下的选择依据](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/selection_rationale.json)。

原208个待审对象：198先遇到 unsupported_shape，7非数字/表头，2缺原生格，1合并。198张形状不支持对象均为三列及以上；其中179有原生表头标记、91含两个以上表头年份、34有多层表头拓扑、52有合并单元格、179有未覆盖位置。以上统计互相重叠，不能相加。空角、章节行和定性表不能等同解析损坏。明确网格重叠仅发现 `#/tables/240` p240 的两格同时占 `(0,5)`；续表如 `#/tables/19`→`#/tables/20` 是另一类关系问题。

十题最早已证实损失均在完整证据组织/入库阶段；适配器缺支持不等于 Docling 解析失败。上汽研发投入两列表可用V1机制恢复，但不构成新表型，因此本轮未借它冒充新能力。选定“单层年度比较的完整原生片段”，先处理比亚迪2024人员表，再冻结规则检查比亚迪2025现金流表。题号、公司、页码、答案只出现在评估、定位及fixture中；业务分派只看经审读的结构/来源契约。

## 正式源码与调用关系

| 文件 | 职责 | 主流程调用点 |
|---|---|---|
| [src/financial_report_rag/parsing/native_tables.py](../src/financial_report_rag/parsing/native_tables.py) | 按已审阅 table_scope 分派两列/年度片段；严格网格、两年度表头、单位及来源约束。 | `table_pipeline.build_native_tables → adapt_table；EvidenceResolver → _prepare_annual` |
| [src/financial_report_rag/processing/table_facts.py](../src/financial_report_rag/processing/table_facts.py) | 一行三事实；年度期间、披露变化率及同一行比较基准；完整行≤512 tokens。 | `build_native_tables → build_facts / make_fact_chunks；回读再次 build_facts` |
| [src/financial_report_rag/processing/table_pipeline.py](../src/financial_report_rag/processing/table_pipeline.py) | 正式入库切换到统一 adapt_table 分派；全片段原子接受或待审。 | `scripts/processing/build_chunks.py → ingest_manifest → build_native_tables` |
| [src/financial_report_rag/retrieval/evidence.py](../src/financial_report_rag/retrieval/evidence.py) | 一行多事实回读；混合 split registry 按可信命中文档派生默认 scope。 | `index_builder 建库前校验；context_formatter.format_contexts 命中后回读` |
| [src/financial_report_rag/retrieval/index_identity.py](../src/financial_report_rag/retrieval/index_identity.py) | 新增职责：校验被明确选择的索引文件与 registry 哈希，形成可显示身份。 | `search_hybrid.main；Demo 侧栏索引选择` |
| [scripts/retrieval/search_hybrid.py](../scripts/retrieval/search_hybrid.py) | 保留原命令参数与默认融合权重，增加实际索引身份输出。 | `日常 CLI --index-dir / --with-context` |
| [demo/app.py](../demo/app.py) | 显式索引选择、BM25 同目录、身份缓存隔离、真实查询用量/上下文下载；事实题使用现有 RoutedRetriever。 | `streamlit run demo/app.py；fact → RoutedRetriever.retrieve` |
| [scripts/evaluation/evaluate_table_integration.py](../scripts/evaluation/evaluate_table_integration.py) | 旧/新同版本 formatter 与预算对照；冻结来源等价映射；原标签组评分单列。 | `正式 20 题评估命令 --comparison-index` |
| [tests/test_table_regression.py](../tests/test_table_regression.py) | 扩展既有评估测试，校验映射、原标签隔离和上下文引用。 | `unittest` |
| [tests/test_annual_tables.py](../tests/test_annual_tables.py) | 新增主表型严格规则及真实主样本测试。 | `unittest；ANNUAL_MAIN_MANIFEST` |
| [tests/test_annual_transfer.py](../tests/test_annual_transfer.py) | 新增冻结后另一真实表的全部30数值与回读测试。 | `unittest；ANNUAL_TRANSFER_MANIFEST` |
| [tests/test_annual_mainline.py](../tests/test_annual_mainline.py) | 新增实际服务建成索引、旧向量/元数据不变、编码输入与完整证据回读验收。 | `unittest；ANNUAL_INDEX / PREVIOUS_INDEX` |
| [tests/test_daily_entry.py](../tests/test_daily_entry.py) | 新增索引选择合同和 Streamlit AppTest，检索由 Mock 隔离。 | `unittest` |
| [tests/fixtures/byd_annual_transfer_cells.json](../tests/fixtures/byd_annual_transfer_cells.json) | 小型真实迁移表 fixture，只有行列、指标、原值。 | `test_annual_transfer` |
| [README.md](<LOCAL_HOME>/Projects/financial_research_assistant/README.md) | 日常明确索引选择与单一 native_facts 策略说明；修正既有建库示例参数。 | `项目文档入口` |

精确函数和行号见 [source_call_map.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/source_call_map.json)。既有 `context_formatter.py`、`index_builder.py`、`embeddings.py`、父页扩展和 RoutedRetriever 算法本轮复用，没有另造并行业务实现。

## 新表型接受条件与拒绝边界

- 单物理页、四列：指标、明确的当前年度、相邻前一年度、原文“变动比例”或“同比增减”。每个数据行全部三格必须是严格数字。
- 一层表头、无合并/重叠/缺数据格；空左上角必须有显式审读记录，不生成伪原生格。非空角只支持“项目”或“指标”。
- 年度值必须有明确金额/计数单位；保留原值、Decimal精度、单位尺度，不转换金额。年度值自身是百分比/百分点时整片段拒绝，避免误解变化列语义。
- 两个年度值分别绑定自己的原生表头。年度片段禁止旧式单一 metric_period 关联。普通比例仍要求原有分母；披露年度变化率使用独立严格 comparison/comparison_basis，绑定同一指标的前期表头、前期值及当前值，不以角色标记或百分号绕过校验，不重算披露比例。
- 事实组在完整原生行边界切分，一行三事实不可拆散；任何一行未满足条件，整个选定原生片段待审，不把局部成功称为整表完整。
- 继续拒绝：跨页拼接、多层表头、合并格、缺数据格、季度矩阵、年度比例行、复合单位、未知单位、会计括号负数等仍未支持的数字格式及来源关联不完整对象。

[旧数字/单位/复合单位/期间规则AST未改核对](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/final_validation/strict_rule_compatibility.json)；[独立源码审查](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/reviews/context_annual_final_20261116T103743197188Z.json)。原六条客户/供应商事实及 `0.00%`、`1.15%`、万元、亿元、错误数字和期间冲突测试继续通过。

## 两个真实对象与冻结检查

| 对象 | 原生结构 | 事实和真实编码文本 | 完整性范围 |
|---|---|---|---|
| 比亚迪2024，物理p33，`#/tables/32` | 2×4，空表头角；2024年、2023年、变动比例 | 3/3数字事实：`121,598人`、`102,844人`、披露`18.24%`；1个实际embedding输入 | 原生片段完整；逻辑研发人员表续至p34 `#/tables/33`，明确排除 |
| 比亚迪2025，物理p40，`#/tables/36` | 11×4，项目/2025年/2024年/同比增减，明确单位元 | 30/30数字事实；6个实际embedding输入，局部tokens403/407/241/415/414/250 | 10个原生数据行全覆盖；整对象回读1770tokens；通用输出不宣称跨页逻辑整表 |

[原生对象—完整事实—实际索引编码文本对照](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/two_object_comparison.json)；[逐单元格CSV](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/two_object_cells.csv)；[主样本PDF核对图](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/byd2024_main-033.png)；[迁移样本PDF核对图](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/byd2025_transfer-040.png)。

四个核心模块在18:37:11冻结后才执行第二表，之后hash全部未变，第二表特例新增数0。[规则冻结](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/rule_freeze.json)；[迁移接受记录](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/transfer_acceptance.json)。本轮仅复用已保存且身份一致的Docling JSON，并对本地PDF作渲染审读；Docling推理次数0，没有下载模型、升级环境或全库重新解析/embedding。

新库仍有208个待审对象：原BYD2025待审208减去已恢复现金流表1，剩207；新登记BYD2024第33页另有1个未支持对象，合计208。数量相同不表示没有恢复对象。待审清单在 [table_reviews.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/index/ingestion/table_reviews.json)。

## 实际建库和完整调用链

新索引：`<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/index`。manifest SHA256：`7a42d0a882ab4ab90fa276e7035d35b494474cc574e74193256d329c2d7400bc`。6753条chunk，其中9个正式事实块、39条表格事实。原6746条metadata逐字段和向量逐字节保持一致，仅7个新增事实块重新编码。旧索引没有覆盖。

```text
本地真实PDF + 已保存Docling JSON（双哈希/文档身份检查）
  → reviewed native_manifest
  → rebuild_full_indexes --table-strategy native_facts --reuse-index
  → build_chunks → ingest_manifest → build_native_tables → adapt_table
  → _prepare_annual → build_facts → make_fact_chunks（完整行≤512tokens）
  → build_index → 原生rows回读再次校验 → encode_passages(embedding_text)
  → FAISS + BM25 + embeddings.npy + chunks_meta + index/evidence manifest
  → search_hybrid / Demo → RoutedRetriever
  → format_contexts → registered native EvidenceResolver（独立Docling进程）
  → 完整原生对象/行集合 + header/unit/source/fact IDs → 4096token最终上下文
```

本轮原生解析入口未执行推理；可选的正式 `parse_pdfs --parser docling` 仍调用 `parsing/docling_parser.py`。普通正文使用已有chunker，本次旧B正文全部保留。以下为实际执行并退出0的正式建库命令（输出目录已存在，复跑应使用新的明确目录）：

```bash
<LOCAL_HOME>/Projects/financial_research_assistant/.venv/bin/python -B <LOCAL_HOME>/Projects/financial_research_assistant/scripts/retrieval/rebuild_full_indexes.py \
  --table-strategy native_facts \
  --native-manifest <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/native_manifest.json \
  --native-python <LOCAL_HOME>/Projects/financial_research_assistant/.venv-docling/bin/python \
  --chunks <LOCAL_HOME>/Projects/financial_research_assistant/learning/llm_chunking_f01/runs/20261116T104816362934/index_B_full/build_attempt_20261116T033626937305_d30a37/chunks_meta.jsonl \
  --output-dir <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/index \
  --backend ollama \
  --model qwen3-embedding:0.6b \
  --batch-size 8 \
  --index-types flat \
  --tokenizer jieba \
  --reuse-index <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/index_verified
```

[建库命令/退出码/耗时](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/build_execution.json)；[实际embedding请求及向量索引核验](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/index/index_manifest.json)。

## 固定20题同口径回归

原问题、标签、模型digest、query instruction、split、jieba口径、Dense20/BM2520、Top5、0.6/0.4融合和4096token预算保持固定；BM25语料统计随新增文本自然变化。两版候选使用同一当前 formatter，引用包装计入预算。20个V1候选的排序及分数与保存基线精确复现。

旧标签对剩余十题的完整 evidence_groups 本来为空，故另在检索前冻结仅dev_07的来源等价映射，绑定原四项来源要求、PDF/JSON/表/格hash，并同时评分旧和新索引。原标签文件未改，原chunk-group指标另行保留，未伪造旧chunk ID。映射SHA：`ec9075cac804dacd6cd393e53d29a42b3ed549eb1d03452602e65406603df44e`。

| 完整证据指标 | V1同版本重算 | V2 | 变化 |
|---|---:|---:|---:|
| 入库 | 8/18 | 9/18 | +1 |
| Dense20 | 8/18 | 9/18 | +1 |
| BM2520 | 7/18 | 8/18 | +1 |
| Top5 | 7/18 | 8/18 | +1 |
| 4096直接上下文 | 8/18 | 9/18 | +1 |
| 4096原生回读上下文 | 8/18 | 9/18 | +1 |

所有阶段只有dev_07改善、17题持平、0退步。它的目标事实Dense排名2、BM25排名1、融合排名1，完整回读上下文4084tokens。原八道成功题dev_01、dev_02、dev_04、dev_05、dev_06、holdout_01、holdout_02、holdout_05逐一保留。dev_12与holdout_08为资料不足，单列，不计入18分母。

尚未恢复九题：dev_03、dev_08、dev_09、dev_10、dev_11、holdout_03、holdout_04、holdout_06、holdout_07。本轮不调参追分，也不报告生成答案准确率。

[20题逐题前后CSV](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/per_question.csv)；[指标、逐阶段退步清单及旧八题检查](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/regression_summary.json)；[完整逐候选/上下文证据（约40.8MB，留原目录）](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/final_regression.json)。

实际评估命令，退出0：

```bash
<LOCAL_HOME>/Projects/financial_research_assistant/.venv/bin/python -B <LOCAL_HOME>/Projects/financial_research_assistant/scripts/evaluation/evaluate_table_integration.py \
  --index-dir <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/index \
  --questions <LOCAL_HOME>/Projects/financial_research_assistant/learning/llm_chunking_f01/runs/20261116T104816362934/evaluation/development_questions.v1.jsonl <LOCAL_HOME>/Projects/financial_research_assistant/learning/llm_chunking_f01/runs/20261116T104816362934/evaluation/holdout_questions.v1.jsonl \
  --labels <LOCAL_HOME>/Projects/financial_research_assistant/learning/docling_f01/runs/D2_20261116T060906316613Z/regression_assessment.json \
  --query-cache <LOCAL_HOME>/Projects/financial_research_assistant/learning/llm_chunking_f01/runs/20261116T104816362934/query_vectors \
  --frozen-config <LOCAL_HOME>/Projects/financial_research_assistant/learning/llm_chunking_f01/runs/20261116T104816362934/baseline_audit.json \
  --baseline-b-index <LOCAL_HOME>/Projects/financial_research_assistant/learning/llm_chunking_f01/runs/20261116T104816362934/index_B_full \
  --baseline-d2-index <LOCAL_HOME>/Projects/financial_research_assistant/learning/docling_f01/runs/D2_20261116T060906316613Z/index_B_D2 \
  --baseline-regression <LOCAL_HOME>/Projects/financial_research_assistant/learning/docling_f01/runs/D2_20261116T060906316613Z/regression \
  --tokenizer <LOCAL_HOME>/Projects/financial_research_assistant/learning/docling_f01/assets/qwen3_embedding_06b_tokenizer/tokenizer.json \
  --native-manifest <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/index/evidence_manifest.json \
  --output <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/final_regression.json \
  --comparison-index <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/index_verified \
  --comparison-native-manifest <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/index_verified/evidence_manifest.json \
  --source-equivalence <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/source_equivalence.json \
  --source-equivalence-sha256 ec9075cac804dacd6cd393e53d29a42b3ed549eb1d03452602e65406603df44e
```

[命令、代码前后hash及退出码](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/final_regression_execution.json)。回归执行墙钟43.32秒，内部42.50秒，全部查询复用原向量缓存，新增模型请求/token均0。

## 测试与真实服务用量

最终相关测试149项通过，退出码均0；合成规则/Mock合同、真实缓存、真实建库产物与实际服务验收分开列示，详见 [汇总命令及证据分类](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/validation_summary.json)。首轮context出现的旧错误码兼容问题已恢复；另两项是测试使用相对tokenizer路径，改为绝对路径后31项全部通过。失败日志保留，以独立的最终回测receipt为准。

| 测试模块 | 数量 | 证据类别 |
|---|---:|---|
| native_tables / table_facts / table_pipeline / context_evidence | 20 / 19 / 11 / 31 | 严格合成规则 + 真实原生缓存/进程回读；无模型请求 |
| annual_tables / annual_transfer | 10 / 1 | 主规则 + 两真实原生对象；无Docling推理 |
| embedding_cache / index_integration | 10 / 9 | Mock编码合同 + 已存真实索引读回 |
| table_regression | 21 | 评估来源契约测试，无模型 |
| daily_entry | 10 | 索引合同 + Streamlit AppTest，Mock检索；独立于真实UI |
| annual_mainline | 7 | 本轮真实服务建成索引、全旧向量/metadata一致、实际text/引用/30事实回读 |

测试实际命令为各receipt内 `python -B -m unittest discover -s tests -p <模块.py> -v`，使用已存在`.venv-docling`与`.venv`，未安装或升级环境。

| 实际模型阶段 | 新请求 | 新文本 | prompt_eval_count | 耗时 |
|---|---:|---:|---:|---|
| 新事实入库 | 1 | 7 | 2338 | 编码3.260s；正式建库总36.015s |
| 20题离线回归 | 0 | 0 | 0 | 43.32s墙钟 |
| 正式CLI真实查询 | 1 | 1 | 44 | 3.640s |
| 浏览器Demo真实查询 | 1 | 1 | 44 | 检索/装配6.514s |
| 合计 | 3 | 9 | 2426 | 不含人工审读/操作等待 |

生成、reranker、新Docling推理、模型下载：均0。本轮模型仍为本地 `qwen3-embedding:0.6b`，digest `ac6da0dfba84a81fdbfbaf330198c33cd77c4cdfc53e8bc50eb581914a15621d`，1024维，显式L2 float32，truncate=false。

## 日常入口与真实浏览器验收

默认配置不会静默寻找新库。用以下明确命令选择本轮已验收索引（也可以在侧栏输入同一绝对目录）：

```bash
cd <LOCAL_HOME>/Projects/financial_research_assistant
FINANCIAL_RAG_INDEX_DIR=<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/index \
  .venv/bin/python -m streamlit run demo/app.py \
  --server.address 127.0.0.1 --server.port 8502 --server.headless true
```

旧库可在同一个“索引目录”输入框显式切为：

```text
<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_integration_20261116T1700/index_verified
```

界面显示实际绝对目录、manifest身份、embedding模型、6753片段/9事实块；BM25与Dense同目录，资源缓存和上次结果绑定索引身份。事实题走原RoutedRetriever的50候选→Top5、0.6/0.4和parent window1；离线评估保持20候选，二者没有混报。同一页面切到旧6746库后新库结果被隐藏，再切回新库恢复其结果，未重复查询。

真实查询：**比亚迪2024年年报中，2024年的研发人员数量是多少人？**

- 正式CLI退出0：新索引身份正确，634token最终上下文，引用原PDF物理p33、`#/tables/32`及同一行3个fact IDs。
- 浏览器实际选择fact、确认“只检索证据”，点击“开始问答”，打开“召回证据”，看到2024人数121,598、2023人数102,844及18.24%原披露变化率；最终上下文991tokens，8个资料块含父页补充。保存了页面下载的完整运行JSON。
- 仅验收事实检索/来源/上下文；未把CLI或Mock测试当作UI通过。原compare/summary及生成配置保留，但缺失的旧reranker/改写资源和生成模型路径不在本轮真实验收范围。
- 本次临时本地8502进程和验收浏览器空间已关闭；现场原8501进程未修改。用户日常启动需明确选择上述新库，没有改变现有实例的索引选择。

[CLI真实命令/退出码](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/live_cli_execution.json)；[CLI最终上下文](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/live_cli.json)；[真实浏览器验收记录](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/ui_acceptance.json)；[从页面实际下载的完整查询记录](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/ui_live_query.json)；[显式旧新索引切换检查](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/ui_index_switch.json)；[页面截图](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/ui_native_evidence.png)。

CLI日常命令：

```bash
<LOCAL_HOME>/Projects/financial_research_assistant/.venv/bin/python -B <LOCAL_HOME>/Projects/financial_research_assistant/scripts/retrieval/search_hybrid.py \
  --index-dir <LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/index \
  --query '比亚迪2024年年报中，2024年的研发人员数量是多少人？' \
  --vector-weight 0.6 \
  --bm25-weight 0.4 \
  --with-context \
  --context-token-budget 4096
```

## 交付文件和历史实现保留

- [source_changes.patch](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/source_changes.patch)：本轮正式代码/测试/说明相对于V1工作区快照的差异；配套 [source_changes.json](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/source_changes.json) 登记前后SHA与文件范围。
- [review_bundle.zip](<LOCAL_HOME>/Projects/financial_research_assistant/data/processed/mainline_evidence_recovery_v2_20261116T181736/review_bundle.zip)：小型源码、测试和必要运行证据；完整列表/hash在包内 `bundle_manifest.json`。不包含密钥、环境变量转储、整个虚拟环境、模型权重、PDF全集或旧向量全集。
- 原生结构/事实/编码文本、逐题结果、实际命令和真实查询记录均有独立机器可读文件，不仅提供叙述报告。完整40.8MB回归明细保留在项目数据目录，小包只带紧凑逐题结果、必要引用与原报告SHA。

本轮没有再次迁移D2/facts/evidence实验；上一轮正式模块继续拥有业务职责，V2只在这些模块内扩展一种表型。旧`outputs`实验代码、历史报告、查询缓存、B/D2/V1索引只作为原始证据及显式回归对照保留，正式运行不import实验业务代码。本轮没有新增`outputs/xxx`业务目录、版本化并行适配器、长期实验开关或未经授权的删除/reset/clean/commit/push/部署。
