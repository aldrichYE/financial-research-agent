# DeepSeek + TAT-LLM Step-wise Pipeline，zero-shot，未接外部执行器

首轮单臂和后续配对使用两批不同的 Dev 十题。配对样本、复现命令、历史结果及合入依赖见下面的「固定配对实验」。

实验使用固定 10 道 TAT-QA Dev 题。每题提供一张完整原始表和同一 context 的全部关联段落。范围是给定上下文的问答能力，检索、引用交付和资料不足时的拒答留待独立评估。

## 方法与接口适配

- 论文 §3.1 的步骤为抽取证据、推理和得出答案。Appendix D 指定用 Appendix C 的 TAT-QA 五步模板移除完整 `Response` 部分做 zero-shot。本实现固定作者发布的指令，保留预测类型、抽取证据、构造等式、答案、量级五行与最终答案行。模板采用 CC BY 4.0，来源为 Zhu 等人。 [论文 §3.1](https://arxiv.org/html/2401.13223v3#S3.SS1) · [Appendix D](https://arxiv.org/html/2401.13223v3#A4) · [作者仓库](https://github.com/fengbinzhu/TAT-LLM) · [指令固定版本](https://huggingface.co/datasets/next-tat/tat-llm-instructions/blob/6ccfc12b0ed481e26f7bc078edcfa01a722e13b3/README.md)
- 模板以一条 user 消息发送。表格复用项目的逐行 JSON 数组序列化以保留原列、空单元格、符号和精度。段落按原始 order 用空行连接。Flash 使用文本输出、禁用 thinking、温度 0、最多 2048 输出 token、45 秒 SDK 超时。SDK 重试和 HTTP 跳转均关闭，每题最多一次串行请求。首题兼作连通性验证，单臂首题 API 失败即停；配对遇到 401/403 即停，其余失败保留在原槽位。
- 本地解析读取第一行预测题型与指定最终答案行。按公开的 `#` 分隔多段，`none` 转官方空量级。其余各步照录，等式只作为文本保存。分析时可对照每一步与原文。遇到截断、缺失字段、重复最终答案或无效量级时保留失败记录。
- 沿用旧分支的公开数据读取、Chat Completions SDK 客户端、排他写入和固定评分器。独立入口移植自实验提交 `47686756`，集成基准为 `develop@bd9d74af`。TAT-QA Gold 仅用于实验抽样和离线评分。 [TAT-QA 原始项目](https://github.com/NExTplusplus/TAT-QA) · [固定评分器](https://github.com/NExTplusplus/TAT-QA/blob/870accc41953dcde885aabeb963d94aabdc0fbc3/tatqa_metric.py)

## 固定样本与评分

[样本清单](../configs/tatqa/stepwise-dev10.json)记录 Dev 数据 SHA256、随机种子 `20261118`、分层配额、排除集合、抽样顺序和固定 ID。先按 context 和 question ID 排序。依清单顺序逐层筛选尚未选过的 context，使用同一个 Python `random.Random(20261118)` 对池洗牌，依配额选取不同 context，最后再洗牌得到请求顺序。Smoke 和已冻结 Dev30 涉及的 7 个上下文整组排除，另排除预留 Dev100 的题目 ID。抽样时的题型和证据来源标签只用于设计和评测，不进入生成阶段。

`prepare` 将公开字段投影为独立输入文件。原始 Dev JSON 本身含 Gold，准备阶段仅取其问题、表格与段落，模型阶段只读公开输入产物。先按实际响应落盘所有预测和 SHA256，`score` 校验冻结预测后才载入 Gold。题型和量级从实际响应提取。官方 EM、numeracy F1 和 Scale Accuracy 使用固定 `TaTQAEmAndF1`，按 10 题汇总，包含服务错误、截断、解析失败及未发送的题。官方评分的算术、计数 F1 等于该题 EM。另外按四种 Gold 题型、表文联合与 numeracy 子集报告。

## 复现

从开发 worktree 根目录执行。 `DEEPSEEK_API_KEY` 由调用环境提供。每次使用一个全新的实验目录。

```bash
py=python
run=work/tatqa/stepwise-dev10-唯一运行名
"$py" -B scripts/evaluation/evaluate_tatqa_stepwise.py prepare --run-dir "$run"
"$py" -B scripts/evaluation/evaluate_tatqa_stepwise.py generate --run-dir "$run"
"$py" -B scripts/evaluation/evaluate_tatqa_stepwise.py score --run-dir "$run"
```

`prepare.json` 记录数据、分支、代码、模板、评分器和 SDK 版本。 `inputs.json` 保存完整输入及上下文定位。 `generation/01/` 至 `generation/10/` 保存逐题尝试、原始 HTTP 响应体与预测，日志省略请求头并遮盖与凭据完全相同的字符串。没有 HTTP 响应时保留异常类型和状态。 `generation/predictions.json` 和 `generation/freeze.json` 保存评分前预测及哈希。 `scores.json` 保存 Gold 对照、自动评分、耗时及 token 用量。请求目录、预测、评分，以及准备目录均排他创建。

## 固定配对实验

仓库内的[冻结清单](../configs/tatqa/paired-dev10.json)记录种子 2026111802、分层配额、排除项和最终十对问题与上下文 ID。准备阶段按清单顺序从已校验 SHA256 的 Dev 快照恢复原表及全部段落。清单中的历史排除文件路径供追溯，重建时使用清单内固定的 ID。每个 context 只取一道题。

### 从干净 checkout 重建与离线回放

在仓库根目录使用已安装项目依赖的 Python。以下命令获取两个固定上游版本；已有相同文件时可以直接执行准备和测试两步。联网仅用于获取公开 Dev 文件和评分器。

```bash
uv tool run --from modelscope modelscope download --repo-type dataset \
  --revision 8d64c441239133dd8042c28e0afeb52e09887b5c \
  --local-dir data/external/tatqa evalscope/TAT-QA tatqa_dataset_dev.json
rev=870accc41953dcde885aabeb963d94aabdc0fbc3
dir="data/external/tatqa-scorer-$rev"
mkdir -p "$dir"
for name in tatqa_metric.py tatqa_utils.py LICENSE; do
  curl -fsSL "https://raw.githubusercontent.com/NExTplusplus/TAT-QA/$rev/$name" -o "$dir/$name"
done

export PYTHONPATH=src:tests
run=work/tatqa/paired-dev10-rebuild
python -B scripts/evaluation/evaluate_tatqa_stepwise.py prepare --paired --run-dir "$run"
python -B -m unittest test_tatqa_stepwise.StepwiseTests.test_frozen_paired_dev10_replays_recorded_responses -v
```

每次准备使用尚不存在的运行目录。历史配对运行的 `inputs.json` SHA256 为 `4eab70385920efd3fc6db62323eb773d0d32e04edca22134bf4f79750da023f0`。回放验证此哈希、逐题逐方法提示的 SHA256，以及 20 条留档响应的解析与官方 EM、numeracy F1、量级得分。预期该测试实际执行并通过；测试组若因外部数据或 scorer 缺失而跳过，应先完成上面的下载。回放不需要密钥。[真实输出文本与逐题参考分](../tests/fixtures/tatqa_paired_dev10_responses.json)

自带清单使用 `prepare --paired`，外部数据包继续使用 `prepare --paired-data <目录>`，省略两项时仍运行原单臂流程。配对模式下 `generate` 才会发送请求，`score` 在预测冻结后从固定 Dev 读取 Gold，也可用 `--gold-file` 校验外部副本。奇数题先 Direct，偶数题先 Step-wise，每组最多十次，鉴权失败时停止。两组使用相同的上下文、模型配置和最终答案行格式，Step-wise 另报步骤完整率。

### 2026-11-18 真实结果

| 固定新 Dev10 | Direct | Step-wise |
| --- | ---: | ---: |
| 原文完整支持的最终答案（盲审） | 9/10 | 10/10 |
| 官方 EM / numeracy F1 / 量级准确率 | 80% / 80% / 80% | 90% / 90% / 90% |
| 成功请求 / 最终答案可解析 | 10 / 10 | 10 / 10 |
| 输入 / 输出 token | 5,909 / 167 | 9,519 / 721 |

逐题胜平负为 Step-wise 胜 1、平 9、负 0。第 9 题问总排放量变化，原表两年分别为 4,785.7 和 5,087.6 吨 CO₂e。Step-wise 得到 −301.9 吨，Direct 回答 6.14%。第 7 题 −19.2% 和 −19.17% 均获人工认可，官方 EM 仅认可后者。十题均有充分证据，结论限于给定上下文。盲审和服务耗时属于历史观察；离线测试只重现输入、响应解析及官方评分。

### 独立入口与归档来源

入口 `scripts/evaluation/evaluate_tatqa_stepwise.py` 调度 `tatqa_evaluation.py` 的三个阶段。数据模块 `tatqa_data.py` 校验快照并投影公开表文，`tatqa_stepwise.py` 渲染提示、解析答案与步骤。生成阶段使用 `generation/llm_client.py`，评分阶段才加载固定版本的官方 MIT 评分代码。提示和代码哈希随本次 prepare 落盘。

夹具来自 `work/tatqa/paired-dev10-20261118-aNyPcbsu/real/generation/01…20/http-response.json` 的真实消息正文和结束原因。每条附原请求提示 SHA256 及 `real/scores.json` 中对应的官方逐题分数。数据与模板采用 CC BY 4.0；评分器 LICENSE 的 SHA256 与两份源码一起校验。离线回放只需固定 Dev、评分器和项目依赖。产品检索、引用、拒答和 PDF 解析另行验收。
