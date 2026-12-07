# 财报重述与跨版本双阶段抗幻觉比对交付说明

- 分支：`feature/fact-version-diff`（基于 `develop` `993c3c0b`）
- 核心模块：[version_diff.py](../src/financial_report_rag/facts/version_diff.py)
- 正式入口：
  - CLI：`scripts/retrieval/manage_kb.py diff`
  - FastAPI：`POST /v1/kb/diff`（[api.py](../src/financial_report_rag/service/api.py)）
  - Streamlit：「知识库管理」标签页 → 「版本与重述比对」（[demo/app.py](../demo/app.py)）
- 测试与门禁：[test_fact_version_diff.py](../tests/test_fact_version_diff.py)，已接入 [run_release_checks.py](../scripts/ci/run_release_checks.py)

## 研发任务六个问题（按 `financial-rag` Skill 记录）

1. **业务缺口 / 失败现象是什么？**
   - 既有 v4.2 已支持 `manage_kb.py correct` 上传重述版年报、不可变快照与 `facts.sqlite` 单点查询，但用户无法在发布候选前或年报换版后系统性地比对两个快照之间（或单快照内原报与重述/跨年对比列之间）所有财务指标的精确数值变化与变更原因。若把两份长报表直接交给 LLM 比对，易产生串行、算错差值或编造重述原因的幻觉。
2. **最早在哪里出错 / 架构边界如何划分？**
   - 长表比对的根因在于将「精确数值差分」与「语义原因归因」混在一次 LLM 生成里。本次按「**阶段一：规则精确差分（`facts.sqlite` + `Decimal`）→ 阶段二：受限检索 + 逐字锚定核验的 LLM 语义研判**」解耦：阶段一数值永远不可被阶段二修改；阶段二对任何未逐字出现在目标公司检索片段中的引用、跨公司引用或未知 `diff_id` 全部确定性拦截。
3. **单变量与真实现场验证情况？**
   - 离线合成单测验证了 `modified` / `added` / `removed` / `unchanged`、候选快照预检、零基数拒算百分比、符号翻转（`sign_flip`）、科目口径不一致保护（`营业收入` vs `营业总收入`）、无变更短路（0 次 LLM 调用）、dry-run 与编造引用拦截。
   - **真实 2023–2025 车企年报验证**（基于 `data/processed/bm25_auto_2023_2025_stage5a_v3/index` 9 份真实年报构建临时受管 KB 运行 `manage_kb.py diff --restatements`）：在 81 对可比年度观测中，零幻觉识别出 **76 项未变动** 与 **5 项真实跨年对比列重述**（全部为三家车企 2024 年报因会计准则变更对 2023 年度 `营业成本` 的追溯调整），每项均精确到分并带双方物理页与原文行：
     - 比亚迪 2023 合并营业成本：2023 年报第 140 页 `480,558,350` 千元 → 2024 年报第 145 页（`2023年（经重述）`）`490,398,945` 千元，差值 `+9,840,595,000` 元（`+2.05%`）。
     - 上汽集团 2023 合并营业成本：2023 年报第 74 页 `652,206,818,063.04` 元 → 2024 年报第 72 页 `657,301,172,463.53` 元，差值 `+5,094,354,400.49` 元（`+0.78%`）；母公司营业成本差值 `+496,614,702.39` 元（`+0.53%`）。
     - 长安汽车 2023 合并营业成本：2023 年报第 91 页 `123,522,656,353.72` 元 → 2024 年报第 91 页 `125,190,310,396.69` 元，差值 `+1,667,654,042.97` 元（`+1.35%`）；母公司营业成本差值 `+1,129,775,535.65` 元（`+1.15%`）。
4. **可复现的测试命令与结果？**
   - 专项测试：`PYTHONPATH=src:tests:. python -B -m unittest -v test_fact_version_diff`（6/6 通过，修改前因模块缺失预期失败）。
   - 完整离线门禁：`python -B scripts/ci/run_release_checks.py --mode offline`（`formal_tests`: 299/299 通过、0 跳过；`source_checks`: 108/108；`frozen_bm25`: 32/32；`replays`: 3/3；`offline_network`: 0 出站尝试）。
5. **如何确认已有行为无退步？**
   - 未改动 `facts.sqlite` schema、`fact_executor.py` 现有取数逻辑及既有问答接口契约；完整离线门禁全部 299 项正式测试与 24+8 冻结基准 dry-run 均零退步通过（基准 Top5 20/21、最终上下文 21/21；未见集 Top5 5/7、最终上下文 5/7）。
6. **可迁移性与未验证边界？**
   - 机制不绑定特定公司，适用于任意导入受管 KB 并生成 `facts.sqlite` 的年报快照、候选快照和重述链路（支持公司简称归一化、按指标/口径/年份过滤、按 `as_of_date` 截断）。
   - **未验证项（显式标记）**：阶段二真实在线 LLM 调用（DeepSeek API）因本次在离线验收环境中执行，仅验证了离线 Mock LLM 的逐字引用放行/拦截与 `dry_run` 检索链路；真实云端生成效果待配置 `DEEPSEEK_API_KEY` 后实测。
