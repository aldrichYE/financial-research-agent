# Vue V1.0 复测记录

本记录仅覆盖 Vue V1.0 的问题和复测，独立于项目根目录的任务登记。

## 追问错误已修复

在 kb_v0001_cb0ebdb5ef3c 上，先问“比亚迪2024年营业收入是多少？”，再问“那上一年呢？”。原本未继承公司和指标，修复后命中 2023 年比较列。另一个反例是在比亚迪两年营收对比后问“为什么经营现金流下降了？”，旧路径混入长安汽车。现要求写明年度，指定比亚迪 2025 年后可核对第 40 页原文。复跑 tests/test_vue_qa.py 和 frontend/tests/live.mjs，命令见 docs/vue-qa-v1.md。

## 合并前复测

- 先问“比亚迪2024年合并营业收入同比增长多少？”，再问“那上一年呢？”。旧逻辑误查 2023 年的收入金额。现要求补全问题。对半年报、分部和原因分析也执行同类保护。多年份后使用“它”“同比”追问原因仍需明确期间。
- 让真实服务完成“那上一年呢？”并保存，但在浏览器收到 final 前截断流。旧逻辑直接重试会多退一年。现在先回读保存结果，发送时校验上一轮 ID，过期请求不写入会话。服务端测试覆盖冲突，浏览器测试覆盖落库前后两类断流。
- 同一资料中的分析句与数值行须各自高亮。文本类型标记不得追加为单位，带百分号的值不得重复显示百分号。由 frontend/tests/answer.test.js 覆盖。

## Python 单进程环境

主环境单独运行 PYTHONPATH=src ../../.venv/bin/python -m unittest discover -s tests 时，5 个表格模块缺 docling_core。把两个虚拟环境的 site-packages 直接叠加，会在 test_index_integration 的实际嵌入输入测试加载第二个 OpenMP 运行库。未禁用冲突检查。按 docs/vue-qa-v1.md 的两组命令分别执行通过，剩余跳过项未验收。

## 历史双路评测仍不可直接复跑

原命令见 docs/REAL_QUERY_EVIDENCE_FIX_20261116.md 第 109 行。使用当前检出的 scripts/evaluation/evaluate_table_integration.py，输出指向新的工作文件，勿覆盖历史评测。原 --baseline-source 对应 2026-11-16，parent_document.py 已变化。另以 git archive 49c4a37b src/financial_report_rag 生成新基线并校验 SHA256 后，脚本仍要求 Dense 与 BM25 各返回 50 条候选，当前默认 BM25 未满足。未改动脚本的校验和历史数据。未来需要单独复核双路检索配置、冻结查询向量与基线兼容性。

本次按实际默认 BM25 分别执行两版正式检索与上下文组装。仅用于本次本机复核的脚本和结果位于忽略目录 work/vue-v1-check。可依次运行以下命令。仅衡量离线检索覆盖，不能代表真实生成质量。

```bash
PYTHONPATH=src:scripts/evaluation:work/vue-v1-check/tables ../../.venv/bin/python work/vue-v1-check/coverage.py baseline
PYTHONPATH=src:scripts/evaluation:work/vue-v1-check/tables ../../.venv/bin/python work/vue-v1-check/coverage.py mainline
```

## 生成状态有波动

使用独立会话重复提问“比亚迪2025年经营现金流为什么下降？”。合并前第一次真实模型运行返回 partial，要求完整核验的浏览器断言失败，退出码 1。保留原断言复跑，同一构建返回 answered，退出码 0。两轮都引用了比亚迪 2025 年报 PDF 第 40 页披露和第 130、140 页现金流数据。单独打开首轮历史，已确认其仍显示“部分回答”和证据缺口，并能定位第 40 页命中原句。

复跑入口为 frontend 下的 QA_WEB_URL=http://127.0.0.1:14179 QA_GENERATE=1 npm run test:live。该检查使用真实模型，需独立会话库。正式发布前仍需重复生成评测，区分模型返回的部分覆盖与核验器拒绝的事实。不得为通过界面测试将 partial 标成已核验。

## 可选研究助手与冻结集复测（2026-12-17）

- Q05 纠正了追问前提，Q18 点击方案后正常续跑。两者仍有部分取数缺口，正文中未匹配回执的数字会被标记。复跑时用同一受管快照核对标记、缺口和表格，禁止把标记项当作核验通过。原问、前置轮和浏览器命令见[集成记录](../experiments/generation/llm_native_qa_integration.md)。
- 冻结留出集 H01“长安汽车2023年赚了多少营收？报年报里营业收入的原值，单位元。”的目标证据为 changan_2023_annual_1219647347.pdf 物理页 6。原 develop 和候选均未命中，复跑集成记录中的 offline 命令，核对 holdout 的 Top5 与最终上下文。未改默认检索。

## 正文数值与确认卡复测（2026-12-17）

原 Q05 的 19 处、Q18 续答的 29 处标记未保留原始数字。使用新一批真实输出作同文对照，分别由 12 降至 6、24 降至 7。两题仍有工具缺口。待复核跨单位现金流表述、归母权益乘数简称、无回执的比较阈值，继续拒绝单位不明表格中的裸数。按[集成记录](../experiments/generation/llm_native_qa_integration.md)中的 paired_check.py 复跑，不以清空标记为目标。大纲双重编号已修复，原有 12 行核心摘要顺序经真实浏览器复验。

## 研究助手原文证据复测（2026-12-17）

冻结题 A04 的原因摘句位于正确的物理页 23，但没有同行指标名，独立引用内容检查未命中。另一条第 146 页表格引文缺少追加投资列的实值，不能独立支撑两个变动项目同时发生。A02 的减值引文不能证明非经常性损益分类。复测时用[集成记录](../experiments/generation/llm_native_qa_integration.md)中的原题、同一快照及 paired/frozen.py、paired/audit.py，同时核对引文完整性和推断是否由证据支持。不得仅凭逐字匹配认定论点为真。
