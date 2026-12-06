# V3 冻结索引与 BM25 检索

研究入口 `financial_rag_v3.phase2.retrieval` 从固定收据打开 FAISS 与 BM25。输入包的 `index/` 保存检索收据、Dense 向量、分词记录和运行探针；`source/` 保存有 5,061 个切片的已冻结来源快照、页、原生单元格与关系。包中 `asset-sha256.json` 登记每个文件。两份收据保持原样，`--source` 显式指定迁移后的地址并校验关联快照与输出摘要。

在干净检出中将 `V3_ASSETS` 指向这两个目录的父目录。以项目 Python 环境运行：

```sh
export V3_SEARCH_INDEX="$V3_ASSETS/index" V3_SEARCH_SOURCE="$V3_ASSETS/source"
export PYTHONPATH=src:tests
python -B -m financial_rag_v3.phase2.retrieval search "$V3_SEARCH_INDEX" \
  50fcb62e724be8aeb5a6368da1947a7e9fe8b5e332e886611c4be24708c79b0a \
  '研发费用' --mode bm25 --top-k 5 --source "$V3_SEARCH_SOURCE"
python -B -m unittest test_v3_ingestion test_docling_text_map test_phase2_embedding_progress test_phase2_full_index
```

2026-12-03 在迁移后的真实索引上运行上面的命令，检索返回 5 个候选，排第一的是 `chunk:#/texts/2182:0-7`。23 项专项通过，包括来源结构、跨页正文映射、向量缓存与真实索引。此处只验收候选检索。在线 Dense、Hybrid、新回答、数值签发及后续规划均另行验收。
