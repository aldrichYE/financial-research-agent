# MinerU 候选索引验证 · 2026-11-17

> 文中 `../data/processed/` 路径指向未随仓库分发的本地实验产物。

候选索引完成建库和固定 20 题对照。冻结标签下，18 道可答题的 Top5 和最终上下文证据覆盖均为 8/18，逐题无退步。原件回读另确认 `holdout_04` 新增了完整产品成本证据。候选同时增加了其他问题的无关表格上下文，因此保留为候选，日常入口继续使用原索引。

## 表格准入和建库

`parse_mineru.py` 使用已缓存的 268 页 `middle.json` 和同一个登记 PDF。解析读取 PDF 文本层中的金额单位标签，按物理页和表格上沿的位置关联。已有待审原因、缺显式金额单位、单位无法在原件就近回读的表留在 `table_reviews.json`。百分比可保留原百分号，整数金额也须关联显式单位。跨页表的片段继承表头和单位所在页，再加入片段各数据行对应的物理页。共用切片器、正式索引写入器和两个旧直建入口都会检查 MinerU 表格准入。

| 处理阶段 | 数量 |
| --- | ---: |
| 复用的 MinerU 物理页 | 268 |
| 发现的表格 | 281 |
| 待审表格 | 249 |
| 符合准入的表格 | 32 |
| 新增 MinerU 表格片段 | 139 |
| 复用的 V2 片段和向量 | 6,753 |
| 候选索引片段 | 6,892 |

候选走同一个 `build_index`，保留 V2 的 9 个 Docling 事实块、注册 PDF、向量模型身份、Flat/IP、jieba 及来源登记。MinerU 的 1,798 个正文和标题片段未追加。两个索引的原有记录和向量经回读逐项相同。待审示例包括物理 p29 的 `0,01%` 原始解析异常、p126 缺可就近绑定的金额规模，以及 p253 只有整数金额的薪酬表。部分使用表内专属单位或非金额单位的表也会被当前保守规则隔离。

## 固定题结果

复用冻结的 20 题、已有 `dev_07` 来源映射和查询向量。两边都调用日常事实问答的 `run_evidence_query`，实际各取 Dense/BM25 50 个候选，取前 20 评分，再记录融合 Top5 和最终引用上下文。最终预算为 8 块、4,096 tokens。表中只计冻结标签的 18 道可答题，另两题单列为资料不足。

| 完整证据覆盖 | V2 | MinerU 候选 |
| --- | ---: | ---: |
| 入库 | 9/18 | 9/18 |
| Dense Top20 | 9/18 | 9/18 |
| BM25 Top20 | 7/18 | 7/18 |
| 双路并集 | 9/18 | 9/18 |
| 融合 Top5 | 8/18 | 8/18 |
| 最终引用上下文 | 8/18 | 8/18 |

`holdout_04` 的新证据在融合第 1 和最终首条引用，按原件单独核验。物理 p30 的产品分类表有 2025、2024 两层表头，以及「单位：元」「占营业成本比重」。物理 p31 的续表中，「汽车、汽车相关产品及其他产品」的「其他业务成本」一行显示 2025 年 **13,179,877,000.00 元，1.99%**，2024 年 **11,130,096,000.00 元，1.78%**，同比增减 **18.42%**。实际目标片段引用 `[30, 31]`。同表首片的正文全在 p30，引用 `[30]`。p30 的行业分类表另有同样的数字，核对采用产品表的完整行与表头。该收获单列，冻结标签未改写。

4 道题的最终上下文引用了 MinerU，共 12 次。逐次核对了物理页集合以及原 PDF 的「单位：元」标签。对 10 个去重片段抽取的 96 个数字和百分比做了按页或表区域的原值核对，均可找到。`holdout_04` 另完成目标行与列口径核对。逐引用 PDF 核验 `../data/processed/mineru_candidate_20261117_v2/pdf_citation_audit.md`

`dev_01` 已有总资产证据，候选又带入 4 个 p41 资产构成片段，上下文由 1,588 增至 2,313 tokens。`holdout_05` 保留原 p31 的客户和供应商事实，但加入了两块无关的营业收入成本表。`holdout_08` 出现三块同类干扰，原件仍只披露「客户一」。候选里还有与 Docling 事实重叠的 p40 现金流片段，本次 20 题未引用这些新增片段。p29 续表有两条纯文字分组行仍沿用起始页标签，其片段的引用覆盖了两页。

## 运行记录

- 最终候选通过本地 Ollama 的 `qwen3-embedding:0.6b` 编码 139 条新增文本，18 次 passage embedding，34,570 prompt tokens。20 题对照共读取 40 个冻结查询向量，评测阶段无模型调用。
- 现有 `demo/app.py` 用 Streamlit `AppTest` 在独立测试进程显式选中候选，实跑 `holdout_04`。实际调用 Ollama 编码 1 次，82 prompt tokens。界面返回 1,431-token 的上下文，第一条引用为 p30–31。日常 8502 服务保持原进程。
- 19 项 MinerU 测试和 70 项索引、问答、评测相关测试通过。另一个测试类需要专用的历史六事实索引，当前跳过。在线生成准确率待验证。
- 首轮诊断候选和日志保留在 `data/processed/mineru_candidate_20261117T1015/`。首轮用了 22 次 passage embedding，42,452 prompt tokens。首轮评测在 BM25 文本字段校验处退出，随后让双索引评测复用正式 BM25 的文本拼接规则，并在收紧整数金额与跨页规则后完成最终对照。

最终结果位于 `data/processed/mineru_candidate_20261117_v2/`。其中 `ingestion/table_reviews.json` 是表格准入单，`index/index_manifest.json` 是索引和用量回执，`daily_comparison.json` 有逐题 Top5、最终引用和上下文原文，`entry_smoke/` 有实际页面入口的同次运行记录。

## Feature 回归复验

- 旧解析路径用比亚迪年报物理第 25–31 页复跑，49 个切片（15 个表格片段）的序列化输出与 `develop` 一致。
- 同一 PDF 的 268 页本地结果通过凭证复用，更换 PDF 后拒绝复用，解析结果和凭证的文件哈希未变。无凭证与 JSON 篡改等情况由测试覆盖。本次使用已核对的历史样本，抓取测试使用模拟传输。
- 候选复用 V2 的 6,753 个片段及向量，新加 139 个表格片段。正式日常入口回查 `holdout_04` 首条引用为物理页 30–31。固定题的 Top5 与最终证据覆盖均为 8/18，2 道资料不足题单列，逐题无退步。候选中的无关上下文仍需单独改善。
- 两套 Python 环境共 218 项测试通过，零跳过。日常固定题回放使用缓存查询向量，真实建库与页面检索使用本地 Ollama。在线 MinerU 上传和生成准确率尚未在本轮验收。

## 复跑方式

从仓库根目录运行，`run` 使用新的路径。令 `MINERU_SOURCE_RECEIPT` 指向已核对的
全页凭证。历史归档里的旧缓存回执不符合当前自动复用要求。

```bash
run=data/processed/mineru_candidate_review_new
V2=data/processed/mainline_evidence_recovery_v2_20261116T181736
F=learning/llm_chunking_f01/runs/20261116T104816362934
D=learning/docling_f01/runs/D2_20261116T060906316613Z
cache=data/processed/mineru_cache/710d8b2e08e37ba521f1c4071d2c3e2369d3cadabc21a45073215d9f72138b0b__vlm__full
pdf=data/raw/auto_financial_2023_2025_20261115_v1/byd_2025_annual_1225045351.pdf

.venv/bin/python -B scripts/data/parse_mineru.py \
  --middle-json "$cache/middle.json" --pdf "$pdf" --receipt "${MINERU_SOURCE_RECEIPT:?}" \
  --doc-id byd_2025_710d8b2e08e3 \
  --out-dir "$run/ingestion" --chunks-out "$run/ingestion/chunks.jsonl"
.venv/bin/python -B scripts/retrieval/rebuild_full_indexes.py \
  --mineru-chunks "$run/ingestion/chunks.jsonl" --reuse-index "$V2/index" \
  --output-dir "$run/index" --index-types flat --batch-size 8
.venv/bin/python -B scripts/evaluation/evaluate_table_integration.py \
  --daily-index-comparison --index-dir "$run/index" --comparison-index "$V2/index" \
  --questions "$F/evaluation/development_questions.v1.jsonl" "$F/evaluation/holdout_questions.v1.jsonl" \
  --labels "$D/regression_assessment.json" --query-cache "$F/query_vectors" --frozen-config "$F/baseline_audit.json" \
  --baseline-d2-index "$D/index_B_D2" --baseline-regression "$D/regression" \
  --tokenizer learning/docling_f01/assets/qwen3_embedding_06b_tokenizer/tokenizer.json \
  --source-equivalence "$V2/source_equivalence.json" \
  --source-equivalence-sha256 ec9075cac804dacd6cd393e53d29a42b3ed549eb1d03452602e65406603df44e \
  --source-equivalence-index data/processed/mainline_integration_20261116T1700/index_verified \
  --output "$run/daily_comparison.json"
```
