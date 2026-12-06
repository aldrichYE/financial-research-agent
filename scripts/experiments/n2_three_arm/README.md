# N2 三种切片的离线检索实验

A 使用固定窗口 Poppler 切片（540 块）。B 对同一份文本调用项目切片器，按语义边界切分（514 块）。C 使用已登记的 Docling 段落和表行（2,737 块）。三组共用 A 的分词、BM25 参数、Top5 及 3,000 字符预算。每个输出目录的 index.jsonl、segments.json、packets.json 和 sealed-packets.json 记录索引、段落来源、实际检索片段及其摘要。

## 用自有问题运行

先按相邻的 [A + N1a 说明](../naive_evidence/README.md) 从指定 PDF 准备 A 的 `RUN` 目录。Python 与 Poppler 依赖相同。设置 `DOCLING_ASSETS` 指向仅含以下两项公开数据的目录，`OUTPUT` 指向新目录。

| 文件 | SHA-256 |
| --- | --- |
| chunks.jsonl | 24194264107f306fe65de7ee3c8ef868abd519cf5937a0f89f290dd9b40b6eb7 |
| receipt.json | 8af35e67a9b5114961db5eab81f69c2112367ef7cb4bdf4fab1e5dc60e933322 |

数据来自 Docling 桥接导出的 byd-scoped 目录，也可由归档保管方按下节列出的文件名从独立归档取出。公开运行无需题集或评分数据。输入格式与 A 相同。

```sh
"$PYTHON" scripts/experiments/n2_three_arm/run.py \
  --base-run "$RUN" --docling-assets "$DOCLING_ASSETS" \
  --questions scripts/experiments/naive_evidence/public-two.jsonl --out "$OUTPUT"
"$PYTHON" -m unittest discover -s scripts/experiments/n2_three_arm -p 'test_projection.py'
```

## 独立验收回放

`N2_CHECKPOINT` 是受限归档 `n2-three-arm-independent-20261202.zip`，SHA-256 为 `5b8523940e4d5f6c073545687494d8af67ea391ed13f2e294c8b5a82d81e1a4d`。公开资产取自 `sources/docling/chunks.jsonl` 和 `sources/docling/receipt.json`。源算法为该归档的 `experiment/retrieval.py`、`experiment/experiment.py` 和 `sources/public_comparison.py`。此入口将原机的绝对路径改为显式输入，并直接调用 A 的检索实现。

```sh
"$PYTHON" scripts/experiments/n2_three_arm/run.py \
  --base-run "$RUN" --archive "$N2_CHECKPOINT" --verify-frozen --out "$REVIEW_OUTPUT"
```

复跑会将 82 个历史输入的三组检索片段写入验收人的新目录。索引、物理页片段映射和 246 份检索包按冻结摘要逐一核对，随后复核 54 份历史模型回执的摘要、模型身份及 HTTP 状态。该命令没有生成或评分调用。历史 14 道留出题严格通过 A 11 道、B 11 道、C 8 道。B、C 均未产生新的 BYD64 全卷回答正确率。日常问答继续使用自身的配置。
