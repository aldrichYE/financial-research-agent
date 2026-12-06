# V3 Phase 5 冻结回答的主张核对

本实验重跑 Phase 4 的 claim validator，输入是 Phase 5 当时提交给模型的可见证据包及模型原答。输入包内 `asset-sha256.json` 登记这两个文件。现有输出通过排他方式保护。

```sh
PYTHONPATH=src python -B scripts/evaluation/replay_v3_claims.py \
  --packets "$V3_CLAIMS/packets.json" --results "$V3_CLAIMS/results.json" --output "$NEW_JSON"
PYTHONPATH=src:tests python -B -m unittest test_phase4_qa
```

从冻结输入重放 20 次历史输出，共 21 个主张，按历史验证器判断为 12 个通过、9 个拒绝。5 项专项检查通过。该判断复现当时的规则，原规则对 `consolidated` 口径没有强制匹配，不能用作今日数值签发或计入新生成正确率。证据包的上游组装和新生成单独待收。
