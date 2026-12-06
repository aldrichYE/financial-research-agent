# 比亚迪 2025 年报 Docling B0 结构实验

输入包包含冻结的年报 PDF、Docling `document.json`、`config.json`、`table_manifest.jsonl` 以及 BYD 题集的 `manifest.json` 和 `questions.jsonl`。后二者只用于登记版本和计数。包内 `asset-sha256.json` 列出六个输入文件的校验和。

从干净检出执行以下命令，`DOCLING_B0_ASSETS` 指向输入包，`NEW_RUN` 指向尚未存在的输出路径；使用项目已有 Python 环境（含 PyMuPDF）。

```sh
F=scripts/experiments/docling_table_aware
python -B "$F/build.py" --asset-root "$DOCLING_B0_ASSETS" --output "$NEW_RUN"
python -B "$F/verify_b0.py" --asset-root "$DOCLING_B0_ASSETS" --output "$NEW_RUN"
export DOCLING_B0_ASSETS
python -B -m unittest discover -s "$F/tests" -p test_structure_engine.py
```

2026-12-03 从迁移后的输入重建了 268 页中 271 张原生表，得到 237 张逻辑表、2,361 行。40 对续表候选中，34 对通过、4 对拒绝、2 对无法确认。13 项结构测试通过，覆盖同页多表、跨页行、分层表头、原值保留和未知状态。`review.html` 及定位图只写进本次输出目录。该结果覆盖冻结 BYD B0 结构重建。后续分组与检索的业务收益需要相应独立验收。
