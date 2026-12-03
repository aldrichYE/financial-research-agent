# Docling Phase 7 三份年报的逻辑表重建

用长安 2025、上汽 2025、比亚迪 2023 的冻结 PDF 和 Docling 原生 JSON 复现跨文档逻辑表。配套 `reports.json` 指明六份原件的摘要、登记的公司/期间和预期结果。运行器逐一验证输入并使用 B0 的表头、续表、分组和原值处理代码。

```sh
F=scripts/experiments/docling_table_aware/phase7
python -B "$F/build_tables_generic.py" --manifest "$PHASE7_ASSETS/reports.json" --output "$NEW_RUN"
DOCLING_PHASE7_MANIFEST="$PHASE7_ASSETS/reports.json" DOCLING_PHASE7_OUTPUT="$NEW_RUN" \
  python -B -m unittest discover -s "$F" -p test_rebuilt_tables.py
```

2026-12-03 重建长安 271、上汽 317、比亚迪 224 张逻辑表。两项测试遍历全部三份报告，对比结构、原值、布局和来源指针；812 张表的全部内容在校正迁移后的原生文件路径后与历史快照一致。历史结构验证中分别有 1、6、1 张表带有 `issues`。此次从冻结解析开始，重新从原 PDF 运行 Docling 模型及在线跨文档召回仍待验收。
