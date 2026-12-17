# Vue 财报问答 V1.0

开发预审基线为本地 develop 的 49c4a37b12c4bc219274c8dec0efe28711a4b6a6。2026-12-16 核对 origin 没有 develop。使用已有干净工作区和独立分支 feature/vue-financial-qa-v1。

## 范围与通过条件

Vue 复用 FastAPI 的正式会话、知识库目录和流式问答。Streamlit 入口继续可用。保留原有检索、计算、生成、核验和发布策略，不做 PDF 阅读器、上传管理或模型配置。

- 首页显示真实年报范围。能新建、自动命名、手动重命名和恢复会话。先显示阶段，核验后显示正文。断流不能把预览当成答案。
- 单值、跨年及多公司、原因题使用指标卡、透视表和带引用的段落。保留原始数值精度、口径、币种、期间、单位和缺口。无证据不得生成替代答案。
- 面板按轮次选择引用。只查本轮、本版本、本文档的正式引用。引用不存在、跨会话、版本丢失、权限错误、引用不唯一都不能返回其他证据。表格和原句在无法匹配上下文时仍能阅读。
- 旧记录缺字段可读，新记录刷新后能恢复结构化内容。验证路由鉴权、历史写入和并发、SSE、浏览器、真实年报与 PDF。分别报告离线、模拟和真实生成验证。

## 本地使用

默认使用「标准问答」。顶部选择「研究助手」可启用可选路由、方案确认和折叠核验表，详见[接口契约与实测记录](experiments/generation/llm_native_qa_integration.md)。

在检出本分支的目录启动两个进程。Python 3.12 依赖及后端生成配置沿用根目录 README。下面的示例使用当前工作区已有的受管年报库，不修改索引或服务默认值。换机器时把 --index-dir 换成实际的受管知识库根目录。需要生成原因分析时，仅向后端进程提供项目的 DeepSeek 配置。

```bash
python scripts/service/run_api.py --host 127.0.0.1 --port 8000 \
  --index-dir work/phase0_p1_candidate_kb \
  --session-db work/vue-local/sessions.sqlite --memory-db work/vue-local/memory.sqlite \
  --ops-db work/vue-local/ops.sqlite --feedback-dir work/vue-local/feedback
```

在另一个终端用 Node.js 22.12 或更高的兼容版本启动前端。

```bash
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

打开 Vite 打印的本地链接。默认代理 /v1 到 http://127.0.0.1:8000。后端换端口时可用 FINANCIAL_RAG_API_URL=http://127.0.0.1:18476 npm run dev。npm run build 生成 frontend/dist。托管静态文件时，同源代理 /v1 并关闭 SSE 响应缓冲。未设置服务令牌时仅限本机使用。已配置 FINANCIAL_RAG_API_TOKEN 时，访问令牌仅存于浏览器内存。沿用服务原有的共享会话权限，未增加账号与用户隔离。

## 接口和行为

- 客户端先取 GET /v1/kb/status，再以 current.kb_version_id 作为 catalog_version 获取 annual_catalog。未受管索引没有目录时，不显示示例公司。该目录描述当前库，历史会话按每轮实际版本取证。
- POST /v1/sessions 在首次发送时创建会话。POST /v1/qa/stream 使用 session_working，沿用服务默认 BM25。stage 展示实际进度，delta 来自核验后的文本，final 覆盖预览。持久化成功时同步和流式结果均带 turn_id。未收到 final 时不把预览保留为答案。客户端提供可选的 expected_latest_turn_id，显式 null 表示预期会话为空。服务端在执行前校验并在写入时复核末轮。发生冲突时同步接口返回 409，流式接口发出带 error_code 的错误事件。断流后客户端回读历史，已保存的相同问题直接恢复，无法确认时保留问题。
- GET /v1/sessions 和 GET /v1/sessions/{session_id} 恢复列表和问答。SQLite 使用独立的 session_title_pins 表记录手工命名，保留原有 sessions 列结构和旧的非默认标题。首轮提交与自动标题在同一事务中完成。PUT /v1/sessions/{session_id}/title 接受 {"title":"自定义标题"} 或 {"auto":true}，二选一。自动命名从首问生成，不能覆盖手动命名。
- GET /v1/sessions/{session_id}/turns/{turn_id}/evidence 接受 ref_id 和 chunk_id。服务只读取已回答或部分回答中唯一匹配的引用，按持久化的 kb_version_id 获取索引，再核对文档、原文块和页码。无权限返回 401，找不到合规来源返回 404。只返回允许的原文和定位字段。原文块是索引中的片段，可能包含来源前缀及跨页的单位说明。灰色页码取自回答引用。页码或章节缺失时不推测，不提供 PDF 阅读器。
- 前端按字符串格式化金额，保留币种、原始单位与小数精度。计算公式来自服务。正文与表格共用本轮的引用编号。Markdown 禁止原始 HTML、图片及外链，只启用可定位的资料按钮。证据面板按唯一原句匹配高亮，无法匹配时仍显示引文。
- 对“那上一年呢？”只在上一轮为公司、年度和指标均明确的简单金额或数值查询时回退一年。同比、利润率、分部和原因问题不改写成总额查询。单一公司和年度下，经营现金流变动原因追问继承主体。多年份结果后追问原因时提示补全公司、年份和指标，再提交完整问题。

## 复测

前端的浏览器用例会写入对话和改名。请将前端连到独立的测试会话库。使用 Chrome 或用 QA_BROWSER 指定 Playwright 已安装的 Chromium 通道。以下 URL 按实际启动端口调整。本次复测使用 FINANCIAL_RAG_API_URL=http://127.0.0.1:18479 ./node_modules/.bin/vite preview --host 127.0.0.1 --port 14179 --strictPort 预览生产构建。QA_GENERATE=1 会向后端配置的生成服务发起真实请求。

```bash
cd frontend
npm test
npm run build
npm audit
QA_WEB_URL=http://127.0.0.1:15173 npm run test:live
QA_WEB_URL=http://127.0.0.1:14179 QA_GENERATE=1 npm run test:live
```

后端专项用例使用临时 PDF、确定性向量和离线生成替身。运行命令均从项目目录执行。以下路径适用于本次使用的已有工作区。主环境与 Docling 环境分进程执行，避免加载冲突的 OpenMP 运行库。

```bash
PYTHONPATH=src ../../.venv/bin/python -m unittest discover -s tests -p 'test_vue_qa.py'
PYTHONPATH=src:tests ../../.venv/bin/python -m unittest -v $(rg --files tests -g 'test_*.py' | grep -E '^tests/test_[^/]+\.py$' | grep -Ev '/test_(annual_tables|annual_transfer|native_tables|table_facts|table_pipeline)\.py$' | sed -E 's|tests/(.+)\.py|\1|' | sort)
FINANCIAL_RAG_TOKENIZER_DIR="$PWD/../../learning/docling_f01/assets/qwen3_embedding_06b_tokenizer" FINANCIAL_RAG_NATIVE_MANIFEST="$PWD/../../data/processed/mainline_integration_20261116T1700/native_manifest.json" PYTHONPATH=src:tests ../../.venv-docling/bin/python -m unittest -v test_annual_tables test_annual_transfer test_native_tables test_table_facts test_table_pipeline
```

## 2026-12-16 验收记录

- 主环境运行 792 项，报告 23 项跳过。Docling 环境运行 61 项，报告 2 项跳过。两组均无失败。跳过项依赖特定全量索引、真实解析缓存、历史公开快照、原生上下文环境或年度迁移清单。单进程 discover 不通过，详见[复测记录](vue-qa-v1/impossible.md)。
- npm ci 和 npm audit 在新目录验证锁文件，审计报告 0 个已知漏洞。前端 14 项 Vitest 通过。通过 npm run build，并在 Chrome 验证首屏、追问、新会话隔离、改名刷新、双向切换引用、跨年与跨公司比较、缺口、计算、窄屏、断流后重试。分别模拟请求未送达、服务端已保存但最终事件丢失，其余回答来自真实 FastAPI。原因题另用真实 DeepSeek 生成，未把离线替身算作生成验收。
- 受管库 kb_v0001_cb0ebdb5ef3c 包含 3 家公司 2023–2025 年的 9 份年报，6460 个块，向量后端 FAISS。联调按默认 BM25，结构化查数与计算可直接命中财务事实，不等于生成。Streamlit AppTest 实际加载相同快照，验证比亚迪、长安汽车的不同来源，2035 年没有替用其他年份。
- 逐页回查比亚迪 2025 年报 PDF 第 126 页合并利润表，2024 年经重述比较列为 777,102,455，2025 年列为 803,964,958。第 140 页注明人民币千元。上一年追问命中 2024 年报第 145 页 2023 年比较列 602,315,354，第 158 页注明人民币千元。同比计算为 29.02%。长安汽车 2024 年年报第 91 页收入 159,733,034,213.25 元，比较时保留两种原始单位。
- 比亚迪 2025 年经营现金流原因题核对第 40 页的购买商品、接受劳务支付现金增加说明，第 130 页合并现金流量表和第 140 页单位说明。前端将披露与推断分别呈现。
- 离线回归另用历史 V2 索引、冻结的开发与保留题 20 道，分别从 develop 提交归档和本分支导入 run_evidence_query，BM25、fact、同一原生回读及评分函数。18 道可答题中 Top 5 与最终上下文完整覆盖均为 8/18，两版逐题一致。资料不足的 dev_12 无最终上下文，holdout_08 有 8 个上下文，未据此判定生成或拒答正确。此对照与历史双路 --daily-entry 门禁的差异见[复测记录](vue-qa-v1/impossible.md)。
- 本次验收针对 Vue 接入及会话问答。尚未执行正式发布、全量真实生成评测或合并后回归。

合并前复测中，真实模型原因题首次返回部分回答，严格浏览器用例退出码为 1。原断言复跑通过，退出码为 0。另行回读首次结果，确认部分回答、缺口及第 40 页证据显示正确。两次结果和限制见[生成状态记录](vue-qa-v1/impossible.md#生成状态有波动)。两组 Python 测试、前端单测、构建、依赖审计、断流浏览器测试和 BM25 对照均以退出码 0 完成。
