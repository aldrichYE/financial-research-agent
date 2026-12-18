# MINERU_INGESTION — MinerU 解析接入

> 历史实验记录。下面的缓存和命令描述当时的行为。当前入口会校验 PDF 与解析结果的凭证，使用方式见 [运维手册](../OPERATIONS.md#本地-mineru-4x-解析切片与候选建库)。

日期：2026-11-17。范围：把 MinerU 作为解析器接入正式页级/切片入口；
不切换默认解析器，不重建生产索引。

## 结论

MinerU 现在作为**解析器**接入：`middle.json → pages.jsonl → 现有 chunk_pages →
现有 FAISS/BM25/引用回读`。切片、token 预算、表格行保护、来源字段都留在项目侧；
没有第二套检索实现，也没有把 MinerU 输出直接当成已验证事实。

比亚迪 2025 年报已补齐到 268 页（前 200 页复用已有结果，后 68 页走 API 后合并）。
合并结果、切片和缓存都已落盘；默认链路仍可继续用原 PyMuPDF + Docling 原生表，
是否切换由索引/20 题回归决定。

## 变更文件

| 文件 | 职责 |
|---|---|
| `src/financial_report_rag/parsing/mineru.py` | middle.json → 页/节/表；表头层数、表级单位、导语、跨页页标、原始异常标记 |
| `src/financial_report_rag/parsing/mineru_api.py` | 云端 API v4 客户端：申请上传 → PUT → 轮询 → 下载 zip → 取 `layout.json` |
| `src/financial_report_rag/parsing/mineru_merge.py` | 把缺失页范围的解析结果按 `page_idx` 合并进已有 middle.json |
| `scripts/data/parse_mineru.py` | 本地入口；写 `pages.jsonl`、`mineru_manifest.json`、`table_reviews.json`，可选写 `chunks.jsonl` |
| `scripts/data/fetch_mineru.py` | API 入口；按 `pdf_sha256 + model + 页范围` 缓存，命中后不再请求；支持 `--extract-pages` 和 `--merge-into` |
| `src/financial_report_rag/processing/chunker.py` | 向后兼容地支持跨页 `pages`；表 chunk 增加 unit/header/pages/provenance；超长文本行按句切分并重复表头 |
| `tests/test_mineru_ingestion.py` | 真实比亚迪 2025 middle.json 的解析/切片/索引验收，API 假传输与合并测试 |

## 数据契约

- `pages.jsonl` 与现有解析器同构：`doc_id/source/page/text/sections/tables/metadata`。
- 正文节带 `pages`；MinerU 的 `cross_page` span 通过 `preproc_blocks` 行匹配回填物理页，
  例如 Q06 的 p27→p28 片段现在 `pages=[27,28]`。
- 表记录带 `unit/lead_in/header_rows/header_confidence/pages/provenance/review_reasons`。
- 表 chunk 默认只在行边界切分；单行正文超过预算时按句切分，重复 caption/表头并标记
  `row_split`。`0,01%` 等原始异常值原样保留，并写入 `table_reviews.json` 的 `comma_decimal`。
- `parse_mineru.py --strict-tables` 会把缺单位、低置信表头、无表头金额表或原始异常表移出切片，
  只留在待审清单。

## 验收（比亚迪 2025，物理 pp25–31）

输入：MinerU 3.4.4、hybrid/medium；样本窗口 7 页。

| 项 | 结果 |
|---|---:|
| 页记录 | 7 |
| 表 | 8 |
| 切片 | 79（表切片 22） |
| 切片 token：min/median/max/sum | 2 / 53 / 314 / 7,889 |
| 超过 512 tokens | 0 |

逐项抽查：

- **Q04 产品营业成本跨页**：`p030:t11`，`pages=[30,31]`，2 层表头，`单位：元`；
  两段切片都带单位和两层表头；`13,179,877,000.00`、`68,232,000.00`、`18.42%`、`-29.20%`
  各出现一次。同页行业表 `p030:t10` 未被错误标成跨页。
- **Q07 境外收入**：`p029:t07` 的每个切片都带 `单位：元`；境外行含
  `310,740,988,000.00`、`38.65%`、`40.05%`，2024 年的 `0,01%` 原样保留并标记。
- **Q06 具身智能跨页正文**：切片 `pages=[27,28]`，正文把 p27 末句和 p28 续句连起来。
- **Q08 经销模式**：`p029:t10` 同一切片含直销/经销的营业收入、营业成本、毛利率、
  同比和三组单位。
- **Q03/Q02 三行汇总**：`p031:t09`、`p031:t15` 均识别为无表头（`header_rows=0`），
  三行数值都保留（含 `0.00%`、`1.15%`）。
- **Q09 第五大供应商**：`p031:t16` 7 行明细完整，含第五行 `8,612,338,000.00`。
- **索引入口**：抽取 30 条切片通过正式 `build_index`（mock embedder）写入
  `chunks_meta.jsonl`、FAISS 和 BM25，`fact_chunk_count=0`，未触发 native evidence 拒绝。

## 全 268 页结果与 API 合并

原附件只有前 200 页；本账号的 MinerU API 对单个 PDF 有 **200 页上限**，直接提交 268 页
会返回 `number of pages exceeds limit (200 pages)`。处理方式不是重跑前 200 页：

1. 复用已有前 200 页 `middle.json`；
2. 用 PyMuPDF 抽出物理页 201–268，作为 68 页 PDF 上传 API；
3. 把返回的 `pdf_info` 按 `page_idx` 偏移 200 合并，校验 0–267 连续；
4. 把合并结果写入全量缓存，下次整本请求直接命中缓存。

合并元数据：base `3.4.4 / hybrid / medium`，tail `3.4.4 / vlm`，`_merge.offset=200`，
268 页连续。前 200 页内容未变。

全 268 页切片：

| 项 | 结果 |
|---|---:|
| 页 | 268 |
| 表 | 281 |
| 切片 | 2,716（表切片 918） |
| 切片 token：min/median/max/sum | 2 / 37 / **454** / 279,871 |
| 超过 512 tokens | **0** |
| 带待审原因的表 | 216 |

超长“研发项目进展”表的问题已修：表头识别在遇到长正文单元格时停止，避免把第一条数据
当表头；单行正文超预算时按句切分并重复表头，`row_split=1` 保留来源。修前最大 1,761
tokens、29 条超 512；修后最大 454、0 条超 512。

## 缓存与防重复

缓存目录：`data/processed/mineru_cache/`（已被 `.gitignore` 忽略）。

- 键：`pdf_sha256 + model_version + full/页范围`。
- 已有同键且页数满足请求时，直接复制缓存，不提交 API。
- 合并出完整 268 页后，额外登记 `...__vlm__full`；整本再次请求命中该缓存。
- 实测：同一 201–268 请求第二次 0.26 s 返回；整本 268 页请求 0.24 s 命中，未发 API。
- `--force` 才重新生成。

## 已知限制

1. **混合解析版本**：前 200 页是本地 hybrid/medium，201–268 页是 API vlm；两者版本号
   都是 3.4.4，但后端不同。表格 HTML 风格可能不完全一致，已在 `_merge` 记录。
2. **待审表较多**：281 张表里 216 张带原因（缺单位/低置信表头/无表头金额表/逗号小数），
   主要是财报附注的定性或单位在表外的表；`--strict-tables` 会隔离，但尚未逐表人工确认。
3. **尚未建 MinerU 索引**：还没有用这 2,716 条切片重建 FAISS/BM25，也没有跑固定 20 题
   回归、引用页闭合和单位/分母检查；因此默认解析仍未切换。
4. **回读层级**：当前页级契约不含 PDF bbox 级原生回读；表 chunk 的来源回读仍是索引内
   文本，不是 Docling 原生单元格证据。
5. **API 额度**：单文件 ≤200MB；本账号单 PDF ≤200 页；上传即把文件交给第三方，仅对
   允许外发的文档使用。

## 命令

```bash
# 1) 补齐缺失页：抽取 201-268，走 API，再合并回已有 middle.json
MINERU_API_TOKEN="$(cat /path/to/token)" python scripts/data/fetch_mineru.py \
  --pdf data/raw/auto_financial_2023_2025_20261115_v1/byd_2025_annual_1225045351.pdf \
  --out-dir work/mineru_api/byd_2025_tail \
  --extract-pages 201-268 --model-version vlm \
  --merge-into /absolute/path/to/existing/middle.json

# 2) 整本再取：命中 full 缓存，不会重复解析
MINERU_API_TOKEN="$(cat /path/to/token)" python scripts/data/fetch_mineru.py \
  --pdf data/raw/auto_financial_2023_2025_20261115_v1/byd_2025_annual_1225045351.pdf \
  --out-dir work/mineru_api/byd_2025_full --model-version vlm

# 3) 解析合并后的 268 页并切片
python scripts/data/parse_mineru.py \
  --middle-json data/processed/mineru_cache/<sha>__vlm__full/middle.json \
  --pdf data/raw/auto_financial_2023_2025_20261115_v1/byd_2025_annual_1225045351.pdf \
  --doc-id byd_2025_mineru_v2 \
  --out-dir work/mineru_merged_268 \
  --chunks-out work/mineru_merged_268/chunks.jsonl
```

## 下一步

1. 用 `--strict-tables` 生成待审清单，人工确认表头/单位规则后再放行。
2. 以这 2,716 条切片重建独立索引，跑固定 20 题回归、引用页闭合和单位/分母检查。
3. 通过后再把对应文档/表型的默认解析切到 MinerU；未通过则保留为候选输入。
4. 如还要处理其他年报，先查缓存；同 PDF 同模型不会重复提交 API。
