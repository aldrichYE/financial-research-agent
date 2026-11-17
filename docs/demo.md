# Demo 使用说明

项目提供了一个 Streamlit Demo，用于面试或本地演示：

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

## API 配置

Demo 侧边栏支持一键切换 `GPT` 和 `DeepSeek`。页面会自动切换 API Key 环境变量名、Base URL 和模型名。

使用 GPT：

```bash
export OPENAI_API_KEY="你的 key"
```

使用 DeepSeek：

```bash
export DEEPSEEK_API_KEY="你的 key"
```

当前 Demo 内置配置：

| provider | api_key_env | base_url | model |
|---|---|---|---|
| GPT | `OPENAI_API_KEY` | `https://api.vveai.com/v1` | `gpt-5.4-mini` |
| DeepSeek | `DEEPSEEK_API_KEY` | `https://api.deepseek.com` | `deepseek-chat` |

要生成答案，取消勾选「只检索证据（不调用生成模型）」，然后点击「开始问答」。页面会读取所选供应商的环境变量。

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
