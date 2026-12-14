# 金融财报问答入口

Streamlit 的 `demo/app.py` 和生成 CLI `scripts/generation/generate_answers.py` 调用
`financial_report_rag.generation.answer_service.answer_question`。调用者提供惰性加载的检索器和生成客户端、问题、题型及已核对的索引身份。返回值是回答字典和本次检索记录；检索初始化失败时第二项为 `None`。

| 状态 | 含义 |
|---|---|
| `answered` | 事实题从已定位的引文和经复算的数值生成答案。 |
| `partial` | 返回有证据的事实、引用及 `missing` 中的具体缺项。比较或总结只展示通过事实校验的内容，比较结论与综述完整性仍待验证。 |
| `not_found` | 索引登记范围或本次可见片段提供了独立的缺证依据。`scope` 保存索引和检索来源。 |
| `error` | 检索、回读、生成或输出校验失败；查看 `error.stage`。在有证据时只收到模型拒答，也需要复核。 |

事实题复用索引登记的 Embedding 配置、既有路由检索、公司范围检查、来源回读及上下文预算。模型看到的片段沿用原引用编号。服务核对指标行、年度数值列、单位、引文和简单算式，用同一组已核对的值渲染答案与计算说明。最终引用在 `references`，全部检索来源在 `scope.sources`。候选证据因预算无法进入上下文时返回 `error`。检索预览若有可用证据则 `status` 为 `null`。

DeepSeek Flash 为默认生成接口，使用 `DEEPSEEK_API_KEY`，关闭 SDK 自动重试。CLI 的 `--provider openai` 和旧的 `--api-key-env OPENAI_API_KEY` 用显式参数或 `OPENAI_BASE_URL`、`OPENAI_MODEL` 配置服务，未指定地址时使用 OpenAI 官方端点。自定义兼容服务需要明确指定凭据变量、端点和模型。远程地址须使用 HTTPS。程序拒绝书写含糊的主机名，并用 HTTPX 规范化后的主机检查凭据归属，将同一规范化地址传给 SDK。已知凭据与供应商错配会在读取索引和创建客户端前报错。每行保存实际请求次数、可用的 token 回执、原始输出及校验状态。失败且无供应商回执时用量为空。使用新输出文件以区分不同运行；CLI 延续追加写 JSONL 的行为。

可选评分入口 `scripts/evaluation/evaluate_generation.py --llm-judge` 复用相同的凭据路由。默认使用 OpenAI 官方端点和 `OPENAI_API_KEY`。设置了 `OPENAI_BASE_URL` 时沿用并校验该端点，`--judge-base-url` 优先。OpenAI 的模型优先级依次为 `--judge-model`、`OPENAI_JUDGE_MODEL`、`OPENAI_MODEL`、`gpt-5.4-mini`。选择 `--judge-provider deepseek` 或 `--judge-api-key-env DEEPSEEK_API_KEY` 时使用 DeepSeek 凭据、官方端点和 Flash 默认模型。自定义评分服务使用 `--judge-provider custom` 并同时给出 `--judge-api-key-env`、`--judge-base-url` 和 `--judge-model`。本地规则评测在不启用 `--llm-judge` 时无需评分凭据。

```sh
PYTHONPATH=src python scripts/generation/generate_answers.py \
  --index-dir "$FINANCIAL_RAG_INDEX_DIR" --query '比亚迪2025年前五名供应商采购额占年度采购总额的比例是多少？' \
  --dry-run --output "$NEW_RUN_DIR/preview.jsonl"
```

`--dry-run` 跳过生成，实际检索仍可能调用索引指定的 Embedding 服务。真实生成批次通过 `--max-requests` 限定次数，401 或 403 会终止后续题目。固定题册在 `configs/financial_answer_cases.json`，包含指标判据、物理页及归档哈希。部分题目的预期状态仅适用于指定的可见片段；用 CLI 重检整库时需要按实际证据另判。原固定 20 题仍通过 `evaluate_table_integration.py --daily-entry` 衡量检索覆盖。

从 `develop` 的工作目录运行 `python -m streamlit run demo/app.py --server.address 127.0.0.1`。在环境中配置 `DEEPSEEK_API_KEY` 和可读取的 `FINANCIAL_RAG_INDEX_DIR`，并启动该索引清单指定的 Embedding 服务。本机验收使用 `mainline_evidence_recovery_v2_20261116T181736/index` 和 `127.0.0.1:11434` 的 Ollama `qwen3-embedding:0.6b`。勾选“只检索证据”可预览检索。取消勾选后询问“比亚迪 2024 年研发人员数量是多少？”，可用回答的对应引用打开原 PDF 的物理第 33 页或下载完整报告。

### 年报事实计划的边界

受管快照的事实路径通过 `facts/query_plan.py` 的 `build_query_plan` 生成单步计划。
`facts/metric_registry.py` 登记 21 个标准科目，含 13 个期间流量和 8 个时点存量。
抽取、规划、执行、解释、查询改写和图谱共用这份定义。图谱中的衍生指标关系只用于证据导航，能直接规划的具名比率以 `KNOWN_RATIOS` 为准。

“比亚迪2024年研发费用率是多少”可直接计算。问同比增幅或变动多少个百分点时，需要先算两期比率，规划器返回 `None`，由后续问答路径处理。解释尾句中的“表现最弱的一家”仍可用于选择解释对象。

冻结题集 [financial_dag_multistep_v1.jsonl](../data/eval/financial_dag_multistep_v1.jsonl) 用于检查规划边界。把索引清单中的 `documents`、题目 `question` 和可选 `as_of_date` 传给规划器。14 道多步题标为 `defer`，5 道对抗题标为 `reject`，两类在单步规划阶段均应返回 `None`。3 道对照题按 `expected_behavior` 核对操作，其中 `none` 表示有计划的直接查数。任何不符合预期的非空计划均计入误接。回退本身无法证明后续回答正确或已拒答。

### 事实回答的规范化与证据范围

题面用领属形式指定公司时，即使未给年份，也按已登记别名或明示名称核对来源主体。登记别名只映射到唯一主体，母公司与子公司的名称分别处理。“前五名供应商的采购额”等指标领属仍按财务口径处理。

数值末尾的单位与独立单位字段相同时只保留一份，例如 `15.31%` 与 `unit="%"` 得到 `15.31` 和 `%`。“百分点”和“个百分点”使用同一单位，百分比仍使用 `%`。互相冲突的单位或不同金额量级会触发校验失败。百分比相减得到百分点；相对增减率还需要独立核实基数。

对于已回读的原生表格事实，服务用来源引用中的对象、行单元格和指标期间关联验证短引。对于已有的单表切片，服务按切片中的表头、行分类、指标列、年度和单位定位唯一单元格，保留实际支持该值的行及单位引文。返回事实的 `requested_report` 表示问题限定的报告；`period` 表示证据支持的指标期间。只可证实报告中披露了某金额时，可以保留金额并在 `missing` 标记无法确定的绝对指标期间。

多项回答逐项验证。未获支持的数值不会进入 `facts`；已有独立支持的事实及其引用保留为 `partial`，全部事实均无法核实时返回 `error`。

显式指定公司、年报、合并或母公司现金流量表、年度和项目名的单项查数，可从命中页的已登记原 PDF 回读。只有文件摘要、原文身份、表格标题、原始单位、年度和唯一项目格均得到核对时，日常入口才返回该原格的值。空白格保留为未列示并附原件引用。引用包含值、行名、列头的坐标与报告身份和会计年度的支持页；这一请求可直接由原件完成，无需调用生成接口。
