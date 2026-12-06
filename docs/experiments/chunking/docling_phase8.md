# Docling Phase 8 跨报告表格标注

研究输入是比亚迪 2025、长安 2025、上汽 2025、比亚迪 2023 的四份冻结逻辑表，以及作为对照的 C0 切片。输入包用 SHA-256 逐文件登记。标注器在新的输出目录保存单位状态、表头期间、单元格长文本分段和原表行内容，并生成供人工查看的 HTML。

```sh
F=scripts/experiments/docling_table_aware/phase8
python -B "$F/run.py" --tables "$PHASE8_ASSETS/tables" --output "$NEW_RUN"
DOCLING_PHASE8_OUTPUT="$NEW_RUN" DOCLING_C0_CHUNKS="$PHASE8_ASSETS/c0.jsonl" \
  python -B -m unittest discover -s "$F" -p tests_phase8.py
```

本次从四份冻结输入重新标注 1,049 张逻辑表，重建的 15 个文件与历史输出逐字节相同，5 项产物测试通过。标注保留未知单位、通用表头、冲突和待人工判断的范围。上游三份跨公司解析与正式查表回答另作验收。
