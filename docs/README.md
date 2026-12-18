# 项目文档导航

这个目录保存项目设计、实验、Demo 和面试准备材料。

## 主线文档

- [技术演进](PROJECT_EVOLUTION.md)、[MCP 接入](MCP_INTEGRATION.md)与[建库运维手册](../OPERATIONS.md)。

- [离线投研工作台](public-demo.md) 介绍演示快照、重述核对、权限和离线验收。

- [Vue 财报问答 V1.0](vue-qa-v1.md) 介绍前后端启动、会话、证据回读和联调。

- [project_guide_project2.md](project_guide_project2.md)：原始项目指导。
- [step_by_step_guide.md](step_by_step_guide.md)：阶段实践指南。
- [todo.md](todo.md)：任务拆分和阶段规划。
- [architecture.md](architecture.md)：系统架构、模块选型和关键设计。
- [demo.md](demo.md)：Streamlit Demo 使用说明。

## 2026-11-16 开发验证

- [原生表主链集成](FINANCIAL_RAG_MAINLINE_INTEGRATION_V1_20261116.md)和[年度表证据恢复](MAINLINE_EVIDENCE_RECOVERY_V2_20261116.md)记录了 Docling 原生事实、复用索引向量和证据回读。固定 20 题里有 18 道可答题，从 V1 到 V2，完整 Top5 证据由 7 道增至 8 道，完整上下文证据由 8 道增至 9 道。
- [真实问句的证据检查](REAL_QUERY_EVIDENCE_FIX_20261116.md)记录了日常问答和评测共用的查询逻辑。实际页面复现过未覆盖报告期的问句，修复后模型上下文和引用均为空。另一个工程对照中，异公司证据块从 6 块降为 0 块。

## MinerU 候选

- [4.2.3 本地 Standard 接入](MINERU4_LOCAL_20261117.md)记录本地模型解析、4.x 续表/页码映射、候选索引与逐题对照。
- 当前入口见 [本地 MinerU 4.x 解析、切片与候选建库](../OPERATIONS.md#本地-mineru-4x-解析切片与候选建库)。
- 3.x 的[解析接入](MINERU_INGESTION_20261116.md)和[候选索引验证](MINERU_CANDIDATE_20261117.md)保留为历史记录。

## 实验与评测

- [TAT-QA Direct / Step-wise 给定上下文评测](TATQA_DEEPSEEK_STEPWISE.md)包含两种运行模式、离线复现命令及评分依据。

- [experiments/summary.md](experiments/summary.md)：阶段性实验总览，包含当前最佳检索和生成结果。
- [experiments/chunking/chunking_experiment.md](experiments/chunking/chunking_experiment.md)：切块实验。
- [experiments/vector_index/vector_index_baseline.md](experiments/vector_index/vector_index_baseline.md)：FAISS 索引构建实验。
- [experiments/retrieval/retrieval_badcase_and_hybrid_tuning.md](experiments/retrieval/retrieval_badcase_and_hybrid_tuning.md)：混合召回与 badcase。
- [experiments/rerank/README.md](experiments/rerank/README.md)：rerank、父子文档和路由检索实验索引。
- [金融财报问答入口](FINANCIAL_ANSWER_SERVICE.md)说明页面与生成 CLI 的共同接口、回答状态和固定题册。
- [experiments/generation/README.md](experiments/generation/README.md)：生成评测索引。
- [experiments/generation/badcase_analysis/report.md](experiments/generation/badcase_analysis/report.md)：生成 badcase 分析。

## 参考项目学习

- [ref_project/LEARNING_NOTES_DEEPDOC_RAG.md](ref_project/LEARNING_NOTES_DEEPDOC_RAG.md)：RAGFlow DeepDoc 学习记录。
- [ref_project/LEARNING_NOTES_CHATCHAT_RAG.md](ref_project/LEARNING_NOTES_CHATCHAT_RAG.md)：Langchain-Chatchat RAG 学习记录。
- [ref_project/LEARNING_NOTES_BM25_KNN.md](ref_project/LEARNING_NOTES_BM25_KNN.md)：BM25 + KNN 学习记录。
- [ref_project/LEARNING_NOTES_QANYTHING_RETRIEVAL.md](ref_project/LEARNING_NOTES_QANYTHING_RETRIEVAL.md)：QAnything 检索学习记录。

## 面试准备

- [interview/high_frequency_questions.md](interview/high_frequency_questions.md)：围绕本项目的高频追问和回答要点。

## 个人临时文档

`record.md` 和 `tmp.md` 是个人记录文档，不作为正式项目产物整理，也不建议随最终项目提交。
