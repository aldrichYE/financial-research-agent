# MinerU 4.2.3 本地 Standard 接入与候选索引验证 · 2026-11-17

本文记录 `feature/mineru-4-local` 的开发实验及接入约束。下文的历史运行结果对应当时的候选；部署时需显式选择新验收的候选索引。

## 结论

- 4.2.3 本地 Standard 已通过正式入口 `scripts/data/parse_mineru.py` 接入：既支持 `--run-local`（本地模型、分档 Standard、显式页范围），也支持用本地凭证重新导入 4.x 产物。CLI 与增量建库接收 4.x；底层仍能读历史 3.x `pdf_info`。
- 五页样本 p28–32 从 PDF 走到 `pages.jsonl` 与 `chunk_pages`：11 张表通过准入、1 张进 `table_reviews.json`；A 的「境外」续行、B 的两层表头与 p31 续行、C 三项汇总全部逐值一致（见§4）。
- 当前候选索引 = V2 的 6,753 块 + 165 块 MinerU 4.x 表格片段 = 6,918 块；复用 6,753 条旧向量，只新增 165 条编码。早期 209/6,962 候选保留备查（见§6）。
- 冻结 20 题：Top5 完整证据 8/18 → **9/18**，最终上下文 8/18 → **9/18**，逐题**无退步**；2 道资料不足题不变。唯一变化 `dev_04` 来自 BM25 重排（新增块进入 BM25 前 20），不是 MinerU 新证据。
- `holdout_04` 的候选 Top3 全部是 4.x 表块，第 1 名 `p031:t01` 引用 `[30,31]`；但冻结等价映射只认旧候选块 ID，覆盖仍记 partial，本轮按原件人工核对确认数值、单位与页。
- 公司范围判定的试验已独立保全，默认问答仍使用既有的公司及报告期规则。
- 建议：**默认入口暂不切换**，候选交付为可复核状态。切换条件见§9。

## 1. 实现与改动

| 文件 | 作用 |
|---|---|
| `src/financial_report_rag/parsing/mineru4.py`（新） | 4.x `docvortex.middle/2.0` 适配：`pages[].blocks[]`、`page_idx`（0 基→1 基）、归一化 bbox→PDF 点、`content[]` 拆 text/caption/footnote/table_body、`continues_prev`。 |
| `src/financial_report_rag/parsing/mineru_source.py`（新） | 子 PDF/父 PDF/`page_map` 身份凭证与校验；用父 PDF 原件或由入口抽取的页运行解析；校验三份文件哈希、解析页数和物理页映射；MinerU 专用 source registry（不修改 Docling 原生 evidence registry）。 |
| `src/financial_report_rag/parsing/mineru.py` | schema 分派；物理页映射；续表只在 `continues_prev=true` + 前一物理页 + 同列数时借用上一段表头/单位，仍保留自己的页码；单位优先按 PDF 文本位置绑定（**不读 footnote**），无位置标签时接受表内 `（元）` 标签（排除 `元/股`）；新增 `orphan_continuation`/`unverified_amount_unit` 等隔离原因；manifest 记录 `page_map`、`pages_covered`、父/子 PDF 身份；`block.index` 与 `blocks[]` 数组下标分开记录。 |
| `scripts/data/parse_mineru.py` | 新增 `--run-local`（调用 `mineru-kit parse --tier standard --format zip`，`MINERU_MODEL_SOURCE=local`）、`--parent-pdf/--page-range`、`--source-manifest`；记录实际输入 PDF、命令及耗时。 |
| `scripts/retrieval/rebuild_full_indexes.py` | 增量入口新增 `--register-pdf DOC_ID=PDF`：为 base 语料中已存在、但未被原生登记的其他公司 PDF 写独立 source registry（PDF 哈希 + 逐页几何），native evidence registry 字节不变，候选身份与基线一致；表块须通过本地运行凭证核验。 |
| `tests/test_mineru4_local.py`（新） | 覆盖 schema/页码映射、明确续表借用表头与两页引用、孤儿续表隔离、footnote 单位不泄漏、cell-label 单位、3.x 兼容（含 3.x 不采用表内标签单位）、普通切片路径、真实样本三表。 |
| `docs/MINERU4_LOCAL_20261117.md` | 本报告。 |

关键设计取舍：

- **续表**：4.2.3 把跨页表拆成两个 block（并带 `continues_prev`）。转换时把上一段表头/单位并入续表片段，`pages` 记为 `[30,31]`，`provenance.header_source` 记录来源表与页；数据行页码仍是自己的 31。只有关联不成立（缺前表、隔页、列数不同或前表有单位冲突）才写 `orphan_continuation`。
- **单位归属**：B 表（产品分类）取 PDF 上 y≈631 的「单位：元」标签，行业分类表取 y≈477 的标签；行业表 footnote 里那份「单位:元」不参与绑定。C 表没有独立单位行，用行标签「（元）」并标记 `method=cell_label`。表内标签单位只对 4.x 适配器启用，出现多个显式金额单位的表进入待审。
- **来源校验**：BYD 5 页直接绑定已登记父 PDF 的 28–32 页；Changan 2024 不在 Docling 原生登记中，增量入口要求显式 `--register-pdf`，写入独立 registry（PDF sha `56d524e8…`、252 页几何），拒绝哈希不符或路径不符。

## 2. 正式命令

```bash
# 2.1 用父 PDF 直接运行 MinerU，入口抽取需要的物理页
PDF=data/raw/auto_financial_2023_2025_20261115_v1/byd_2025_annual_1225045351.pdf
python scripts/data/parse_mineru.py --run-local \
  --parent-pdf "$PDF" --page-range 28-32 \
  --mineru-kit /path/to/mineru-kit --mineru-home /path/to/mineru-home \
  --doc-id byd_2025_710d8b2e08e3 --out-dir work/mineru4_byd \
  --chunks-out work/mineru4_byd/chunks.jsonl

# 2.2 复用同次运行凭证
python scripts/data/parse_mineru.py --source-manifest work/mineru4_byd/source_manifest.json \
  --doc-id byd_2025_710d8b2e08e3 --out-dir work/mineru4_byd_cached \
  --chunks-out work/mineru4_byd_cached/chunks.jsonl

# 2.3 另一家公司年报（Changan 2024，252 页）本地 Standard
python scripts/data/parse_mineru.py --run-local \
  --parent-pdf data/raw/auto_financial_2023_2025_20261115_v1/changan_2024_annual_1223057073.pdf \
  --page-range 1-252 --mineru-kit .../mineru-kit --mineru-home .../home \
  --doc-id changan_2024_56d524e8d25e --out-dir /tmp/mineru4_accept/changan_2024_local2 \
  --chunks-out /tmp/mineru4_accept/changan_2024_local2/chunks.jsonl

# 2.4 候选索引（V2 + 增量表块）
python scripts/retrieval/rebuild_full_indexes.py \
  --mineru-chunks /tmp/mineru4_accept/combined_chunks.jsonl \
  --reuse-index data/processed/mainline_evidence_recovery_v2_20261116T181736/index \
  --output-dir data/processed/mineru4_local_candidate_20261117/index \
  --register-pdf changan_2024_56d524e8d25e=data/raw/.../changan_2024_annual_1223057073.pdf \
  --batch-size 8

# 2.5 正式评测（冻结 20 题，Top5 与最终上下文）
python scripts/evaluation/evaluate_table_integration.py --daily-index-comparison \
  --index-dir data/processed/mineru4_local_candidate_20261117/index \
  --comparison-index data/processed/mainline_evidence_recovery_v2_20261116T181736/index \
  --questions .../development_questions.v1.jsonl .../holdout_questions.v1.jsonl \
  --labels .../regression_assessment.json --query-cache .../query_vectors \
  --frozen-config .../baseline_audit.json --baseline-d2-index .../index_B_D2 \
  --baseline-regression .../regression --tokenizer .../tokenizer.json \
  --source-equivalence .../source_equivalence.json --source-equivalence-sha256 ec9075ca… \
  --source-equivalence-index data/processed/mainline_integration_20261116T1700/index_verified \
  --output data/processed/mineru4_local_candidate_20261117/daily_comparison.json
```

## 3. 输入与身份

- 原 PDF `byd_2025_annual_1225045351.pdf`，SHA256 `710d8b2e…38b0b`，268 页；子 PDF 5 页 SHA256 `0c75fca4…7bdb5`，页映射 1→28 … 5→32（写入 `source_manifest.json` 与每个 chunk 的 metadata）。
- 转换记录 `parser_schema=mineru4`、`schema_version=2.0`、`tier=standard`、`parse_mode=txt`；chunk metadata 同时保留父 PDF sha（`mineru_pdf_sha256`）、子 PDF sha、page map 与 `pages_covered`。
- 局部产物在 manifest 里 `coverage.full_document=false`，只声明 p28–32，不冒充完整报告。

已有松散 JSON 可以用 `--middle-json` 本地预览。由旧入口生成且缺少父 PDF 输入证明的凭证应使用新入口重新解析。建库核验源凭证、PDF、JSON 及 chunk 引用页。

## 4. 三张表专项（p28–32，原件核对）

| 表 | 原件核对项 | 4.2.3 本地输出 | 位置 |
|---|---|---|---|
| A p29–30 占营业收入 10% 以上 | 1 层 7 列；p30「境外」310,740,988,000.00 / 250,270,945,000.00 / 19.46% / 40.05% / 36.86% / 1.88% | p29 段 5 行（表头+分行业+2 行+分产品）；p30 段 8 行，`continues_prev` 借用 7 列表头，片段引用 `[29,30]`；境外值一致 | `p029:t11`、`p030:t01`；`pages.jsonl`/`chunks.jsonl` |
| B p30–31 产品成本两层表头 | 2 层 7 列（产品分类/项目 rowspan2，2025/2024 colspan2）；p31「汽车…其他业务成本」13,179,877,000.00 / 1.99% / 11,130,096,000.00 / 1.78% / 18.42% | p30 段 2 层表头 + 3 行；p31 段 2 行，借表头后 `header_rows=2`，片段引用 `[30,31]`；数值一致；单位取 p30 y≈631 的 PDF 标签，`header_source.page=30` | `p030:t12`、`p031:t01` |
| C p31 供应商三项 | 98,700,166,000.00；15.31%；1.15%，无表头行 | 3×2，单位 `单位：元`（`method=cell_label`，来自「（元）」标签），值一致 | `p031:t15` |

单位归属核对：行业分类表 `p030:t11` 绑定 y≈477 的「单位：元」，产品分类表 `p030:t12` 绑定 y≈631 的「单位：元」；行业表 footnote 中那份「单位:元」没有被当作任何表的单位。唯一待审表是 p32 的研发投入表（`unverified_amount_unit`，单位无法按位置回读），保留在 `table_reviews.json`。

## 5. 测试

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_mineru4_local.py'   # 16 项通过
PYTHONPATH=src python -m unittest discover -s tests -p 'test_company_scope.py'  # 8 项通过
```

覆盖：4.x 0 基页码映射、明确续表借用表头/两页引用、孤儿续表隔离且不进索引、footnote 单位不泄漏、cell-label 单位（`（元）` 接受、`元/股` 拒绝）、`block.index` 与数组下标分离、3.x `pdf_info` 兼容、普通页面 chunk_id 不变、真实样本 A/B/C、source manifest 哈希与错页拒绝。

主环境 16 个测试模块共 172 项通过、14 跳过、0 失败；依赖 `docling_core` 的 5 个模块在 docling 环境运行 4 项（9 跳过）通过。跳过项均为外部索引/历史样本缺失的既有用例，未计为通过。

3.x 兼容性另做了成品对照：用同一份 268 页云端 `middle.json` 重建，32 张原本准入的表逐表 `text` 完全一致，准入数量不变（32→32）；表内标签单位只对 4.x 生效，因此历史云端导入的 `table_reviews.json` 结论不漂移。

## 6. 候选索引

当前候选（LangChain 切片，2026-11-17 复验使用）：

| 项 | 值 |
|---|---|
| 基线 | `data/processed/mainline_evidence_recovery_v2_20261116T181736/index`（6,753 块，9 个 Docling 事实） |
| 新增 | **165 块** MinerU 4.x 表块（BYD p28–32：18；Changan 2024：147） |
| 候选 | `/tmp/accept_mineru4_20261117/run.aOAuGi/index`，**6,918 块** |
| 向量 | 复用 6,753，新增编码 165 条 / 49,672 prompt tokens |
| 身份 | evidence registry 与基线同 sha `cf17794c…`；`index_manifest.json` `f8565b5b…`；source registry `af47ebe2…` |
| 构建 | 33 s（Ollama `qwen3-embedding:0.6b` 本地） |

早期候选（RecursiveCharacterTextSplitter 接入前，保留备查）：

| 项 | 值 |
|---|---|
| 产物 | `data/processed/mineru4_local_candidate_20261117/index` |
| 新增 / 总量 | 209 块 / 6,962 块（复用 6,753，新编码 52,079 tokens） |
| 身份 | `index_manifest.json` `1f120629…` |

两次候选的证据登记均与基线同 sha（`cf17794c…`），只追加通过准入的表块，正文片段不进入索引。

Changan 2024 的 344 张表中 63 张通过准入，281 张因单位无法按位置确认、跨页关系不明确或表头置信度低留在 `table_reviews.json`；只有通过准入的表进入候选。

## 7. 评测结果（冻结 20 题，18 可答）

| 阶段 | 基线 | 候选 |
|---|---:|---:|
| 完整证据覆盖 Top5（all） | 8/18 | **9/18** |
| 最终上下文覆盖（all） | 8/18 | **9/18** |
| development Top5 / 上下文 | 5/11 | 6/11 |
| new_questions Top5 / 上下文 | 3/7 | 3/7 |
| 退步 | — | **0** |
| 资料不足题 | dev_12、holdout_08 | 不变，未参与评分 |

逐题：

- `dev_04`（比亚迪 2024 营业收入）Top5 与上下文由 absent→full：新增表块进入 BM25 前 20，使既有 p10–11 证据进入 Top5。**这是重排带来的改善，不是 4.x 表块直接被引用。** 回原件核对：比亚迪 2024 年报 p10「营业收入（元）」2024 年 **777,102,455,000.00**，单位与期间一致，引用页 [10,11] 命中表头与数值行。
- `holdout_04`（产品成本表）：候选 Top5 第 1–3 名全是 4.x 表块（`p031:t01 [30,31]`、`p030:t12` 两片）。冻结等价只认旧候选块 ID，覆盖仍为 partial；按原件回读，2025/2024 金额、占比、同比与单位均正确。
- `holdout_02`（Changan 2024 销量）、`holdout_05`（BYD 客户/供应商）不变；Changan 4.x 表块未进入这两题的 Top5。
- 其余 14 题逐题不变。

## 8. Demo 与生成实测

- `demo/app.py` 用 `streamlit.testing.v1.AppTest` 显式选中候选索引，问 `holdout_04`：8 块上下文、1,323 tokens，引用首条为 `byd_2025_710d8b2e08e3:p031:t01`，页 `[30,31]`。
- 同一 AppTest 生成的 messages（1,621 tokens）直接调用正式 `OpenAIChatClient`（本地 Ollama `qwen2.5:7b-instruct`，`http://127.0.0.1:11434/v1`）：
  - `holdout_04` 回答「2025 年 13,179,877,000.00 元、1.99%；2024 年 11,130,096,000.00 元、1.78%；同比 18.42%」，引用 `[资料1]`，与候选 Top1 一致。
  - `holdout_05` 回答供应商三项与 15.31%/1.15%，引用 `[资料1]`（原生事实）与 `[资料2]`（本项目 C 表块 `p031:t15`）。
  - `holdout_02` 回答长安 2024 销量/海外销量，引用既有 p10/p11 块；Changan 4.x 表块未被引用，与评测“无变化”一致。

生成只在上述 3 题做了单题实测，未跑整套生成评测。

### 公司范围试验

库外公司误答的修复试验独立处理。本 Feature 复用合并前的公司及报告期判定；试验分支上库外公司拒答的结果不作为本次验收结论。

## 9. 耗时与未验收项

| 阶段 | 耗时 |
|---|---:|
| 5 页本地 Standard（kit，含模型加载与导出） | 7.0 s（同一 5 页样本）；首次冷启动 15.8 s |
| 5 页入口总耗时（含解包、导入、切片） | 7.8–16.5 s |
| Changan 2024（252 页）本地 Standard | 178.3 s（入口 181.5 s） |
| 候选索引构建 | 36.1–39.4 s |
| 20 题正式对照 | 44.5 s |
| Demo AppTest + 生成 3 题 | 未单独计时 |

未验收/风险：

- 未跑 120 题全量回归，只跑冻结 20 题；未跑整套生成评测（仅 3 题真实模型实测）。
- 4.x 新块没有冻结等价 ID，`holdout_04` 的覆盖指标低估了实际证据命中；若要计入指标需扩展等价映射或重新冻结。
- Changan 2024 准入率 63/344，其余待审；未评估“放行更多表”的收益与噪声。
- 如果续表的表头与金额单位来自两个不同的历史页，当前金额准入会将该片段留在待审。
- 本地 Standard 依赖 `/private/tmp/mineru_local_compare_20261117` 的模型与 `mineru-kit`；仓库内没有固化该环境（本轮按要求用独立环境）。
- 默认索引、`demo/app.py`、运行中的 8502 服务均未改动。

## 10. 是否达到切换默认入口的条件

**尚未达到。** 当前证据只覆盖 1 份五页样本 + 1 家其他公司年报的表格增量，20 题中只有 1 道因重排改善、1 道的新证据因等价映射未计分；不足以保证替换默认索引。建议的切换门槛：

1. 至少再覆盖 2–3 家公司/年份的完整年报，记录准入率与表块噪声；
2. 重新冻结或扩展等价映射，使 4.x 表块在 `holdout_04` 这类题上能计入 Top5/上下文；
3. 跑 120 题全量回归与整套生成评测（含拒答与引用支持）；
4. 确认本地模型环境可复现（`mineru-kit` 4.2.3、模型哈希、MINERU_HOME）。

本候选可复核：`data/processed/mineru4_local_candidate_20261117/`（`index/`、`daily_comparison.json`、`index/mineru_source_registry.json`）。
