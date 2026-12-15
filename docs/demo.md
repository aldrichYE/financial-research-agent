# 财报研究室使用说明

正式入口为 `demo/app.py`。页面保留财报问答、深度分析、知识库管理和运行治理四个入口。

## 深度分析

本机连接含财务事实和年报目录的受管快照时，页面按目录首家公司生成仅计算预览。初次预览使用本机计算，不会发起检索或模型请求。普通索引默认打开财报问答。

1. 展开「数据源与版本」可以核对目录、版本和索引身份。侧栏常驻的截止时点按实际披露日期筛选年报。
2. 用「选择条件」指定公司、起始年、结束年和报表口径，或点「输入问题」后输入“帮我看看比亚迪近三年赚钱和回款质量咋样”。
3. 分析方式默认「计算与取证」，使用离线 BM25。选择「仅计算」只跑财务计算，选择「模型归因」并点击运行后可能产生模型费用。问答页的只检索选项只对财报问答生效。
4. 点击「运行深度分析」。指标与诊断信号对应最新可用年度，金额以亿元展示。图表保留负值，缺少数据时显示破折号。可在「证据与口径」展开披露事实、计算明细、诊断依据、模型引文、未确认事项和原始引用。
5. 下载 JSON 或 Markdown 可保留本次结果和完整精度。公司、口径、输入方式、年度、截止日、分析方式或数据源变化时，原报告和导出入口随即失效。

## 财报问答

- 输入 query。
- 自动按问题类型执行 routed retrieval。
- 展示召回证据、来源文档、页码和 chunk id。
- 支持下载本次引用到的原始 PDF。
- 调用 OpenAI-compatible API 生成答案。
- 默认只检索证据并展示引用和 prompt。可在侧栏开启生成。

## 启动命令

从仓库根目录启动日常问答页面。

```bash
FINANCIAL_RAG_INDEX_DIR=/absolute/path/to/validated/index \
  .venv/bin/python -m streamlit run demo/app.py
```

旧版 `demo/app_chat.py` 是待迁移的流式聊天原型，其旧检索调用与当前事实问答接口不兼容。当前启动入口为 `demo/app.py`。

启动后浏览器会打开本地页面。如果没有自动打开，终端会显示类似：

```text
Local URL: http://localhost:8501
```

## 连接与生成

在「数据源与版本」中选择本机直调或 FastAPI 服务。使用本地生成前，按[启动文档](../README.md)配置 DeepSeek。问答页默认只检索证据，取消侧栏「问答生成设置」中的“只检索证据（不调用生成模型）”后，再点击「开始问答」即可生成。服务模式下由 API 服务管理生成配置。

## Dry-run 模式

页面默认选中下方选项，可以直接核对证据。

```text
只检索证据（不调用生成模型）
```

此时 Demo 会完成：

1. 加载所选索引的 FAISS、BM25 和 embedding。比较与总结题按配置加载 reranker。
2. 执行正式 routed retrieval。
3. 展示进入 LLM 的证据块和完整 prompt。

不会调用生成模型。

## PDF 下载

每次回答后，`回答与引用` 标签页会展示引用来源表，并在 `PDF 下载` 区域按来源文档去重生成下载按钮。下载的是本地 `data/raw/` 中对应的原始 PDF。

## 当前 Demo 使用的正式策略

| question_type | strategy |
|---|---|
| fact | hybrid Top5 + parent window |
| compare | query rewrite + raw coarse-to-fine entity slots + rerank + parent fill |
| summary | hybrid Top50 + source diverse Top8 |

对应实验结果见：

- `docs/experiments/rerank/17_routed_compare_raw_entity_slots/report.md`
- `docs/experiments/generation/routed_v17_deepseek_full_judge/report.md`

## 推荐演示问题

事实型：

```text
2025年，全国高校毕业生达多少人？
```

对比型：

```text
保利发展 vs 华发股份，哪家公司2025年实现营收更高
```

汇总型：

```text
新型储能政策对发展目标、应用场景、技术路线和市场机制是如何安排的？
```

## 演示时可以强调的点

- Demo 不是单独写的简化流程，而是复用正式评测中的 routed retrieval 和 prompt。
- 每个回答都能查看引用来源和页码，便于解释“答案为什么这么来”。
- dry-run 模式可以直接展示检索证据，用于排查召回是否命中。
- 对比型问题会通过实体槽位保障两家公司证据都进入候选池。
