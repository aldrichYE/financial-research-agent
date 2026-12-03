# A + N1a 财报问答实验

这个入口固定使用比亚迪 2025 年年报。A 按物理页切 700 字符窗口、重叠 120 字符，用 jieba 和 BM25 取 Top5，在 3,000 个原文字符内组装模型输入。N1a 在回答后将每一条引用回读到发送给模型的原文范围，记录物理页和字符区间。引文有多处匹配或无法定位时，保留模型原答并给出原因。N1a 的定位结果不判定陈述是否正确。日常应用入口仍见项目的 `demo/app.py`。

## 公开离线复跑

从仓库根目录执行。设置 `PYTHON` 为已有环境的解释器路径，`PDF` 为原 PDF 的完整路径，`RUN` 为新的输出目录。项目数据目录中常用的相对路径是 `data/raw/auto_financial_2023_2025_20261115_v1/byd_2025_annual_1225045351.pdf`。原件 SHA-256 为 `710d8b2e08e37ba521f1c4071d2c3e2369d3cadabc21a45073215d9f72138b0b`。

```sh
EXPERIMENT=scripts/experiments/naive_evidence
"$PYTHON" "$EXPERIMENT/run.py" prepare --pdf "$PDF" \
  --questions "$EXPERIMENT/public-two.jsonl" --out "$RUN"
"$PYTHON" "$EXPERIMENT/run.py" answer --pdf "$PDF" \
  --packet "$RUN/packets/00002.json" --receipt "$EXPERIMENT/public-control-receipt.json"
"$PYTHON" -m unittest discover -s "$EXPERIMENT" -p 'test_binding.py'
```

第二条命令使用人工构造的公开回执。预期在物理第 5 页定位原文，起止偏移为 184 和 205，`mode` 为 `receipt`，模型调用为空。自有问题文件支持 JSON 数组或 JSONL，每条提供唯一的 `id` 和 `question`。带有其他问题、其他检索包或不同 PDF 身份的同名资源会被拒绝。若需要对选定的问题发起一次官方 deepseek-flash 生成，将 `--receipt PATH` 换成 `--live`，凭据来自调用环境的 `DEEPSEEK_API_KEY`。集成复核只运行了离线命令。

冻结环境为 Python 3.12.13、Poppler pdftotext 25.10.0、jieba 0.42.1、rank-bm25 0.2.2、numpy 2.5.4、jsonschema 4.26.0。Python 直接依赖见同目录 requirements.txt。准备阶段核验 268 页原文、540 块索引和构建记录的 SHA-256。两道公开问题的 packets/manifest.json 历史摘要为 `707a8604d2b7d130b038299cce6751e5a22206d2ac9a5130739aeabdd8cd7066`。

## 完整 N1a 历史回放

归档由独立验收人保管。全卷回放显式读取既有模型输出和已发检索片段，只打印条数和 SHA-256，无需评分文件。回执归档 sealed-answers-and-traces.zip SHA-256 为 `b224fc6e9c09e00443d7cca7ed6d4873be8acbec2c87b8f591005da14713e211`。源归档 `before-evaluation.zip` 身份为 `fc9071671fe35b87c11be1579cbdf6b48fd07ba84ddd50feb36cda6779ce1408`，内含原版本 EvidenceReader、`public/report.pdf` 及 `public/report.json`。仅需后两项公共原件。将 `CHECKPOINT` 指向持有该源归档及 `sealed-answers-and-traces.zip` 的目录；`NATIVE` 指向上述 Docling JSON。只传 PDF 时，公开命令仍能定位到页和字符，`native_pointer` 为空。

```sh
PYTHONPATH="$CHECKPOINT/before-evaluation.zip/src" "$PYTHON" "$EXPERIMENT/verify_frozen.py" \
  --pdf "$PDF" --native-json "$NATIVE" \
  --receipts-archive "$CHECKPOINT/sealed-answers-and-traces.zip"
```

这条命令的历史预期是 64 条回答的完整摘要 `396187d02849fd62440aafe90c6cd0151163d03b8984492bbe3ce9cddae7d581`。同样的 PYTHONPATH 配合 `run.py answer --native-json "$NATIVE"` 可以回读可选原生指针。原生指针模式另使用 PyMuPDF 2.1 和 Pydantic 2.14.3。两道公开问题的第二题可定位到 `#/texts/33`。

## 来源及适用范围

A 的代码、配置、提示和响应 schema 源于独立归档 `sealed-answers-and-traces.zip/naive/`，历史 seal 为 `cb95fa36028d116bae42604b8539ab4c5764223a4577e742c1f5309ea0f2ed64`。本目录保留原检索、截断和输出字段，把文件路径改成显式参数。N1a 取自 `n1-evidence-independent-20261202.zip/n1_evidence_20261202/n1_evidence.py`（源文件 SHA-256 为 `97319649c29bd02e52e5bca09d2a8794bdb3dc3487233119a0e296df65a24ebe`）。这里保留 N1a 的回读能力。历史基础严格正确 12/30，BYD64 严格正确 19/64，N1a 将 209 条引文中的逐字可回读数量从 181 提高到 207，严格过题和引用支持数均与 A 相同。其他报告及问法上的增益、日常入口的在线问答与正式发布仍须分别验收。
