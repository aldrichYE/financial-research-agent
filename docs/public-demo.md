# 零密钥财报投研工作台

从仓库根目录使用 Python 3.12 和 Node 22 执行以下命令。

```sh
python -m pip install -r requirements-dev.txt
(cd frontend && npm ci && npm test && npm run build)
PYTHONPATH=src python scripts/ci/run_public_demo_regression.py
PYTHONPATH=src python -m pytest -q tests
FINANCIAL_RAG_PUBLIC_DEMO_MODE=1 FINANCIAL_RAG_FRONTEND_DIST=frontend/dist python scripts/service/run_api.py
```

打开 http://127.0.0.1:8000 。比亚迪重述案例默认选 2025-03-25。点 03-24 和 03-25 可按披露日重新查数。版本对照展示原报、比较栏及同一份年报内能逐行核对三项金额的追溯调整附注。可通过 `POST /v1/kb/diff` 单独复核。

```json
{"mode":"restatement_scan","company":"比亚迪","period_year":2023,"statement_scope":"consolidated","metric_code":"operating_cost"}
```

## 数据与复现

未指定索引时，演示模式加载 `demo/public_demo_kb`。这是快照 `kb_v0001_a4cc47607b98` 的只读节选，保留 9 份年报的全部 657 条观测和 186 个原文块，沿用源版本号以保持事实关联。新清单登记节选产物哈希。只收录部分正文，无原 PDF、向量及图谱。请使用可信的本地索引，BM25 文件包含 Python pickle 数据。

```sh
PYTHONPATH=src python scripts/ci/build_public_demo.py "$SOURCE_SNAPSHOT" "$NEW_KB_ROOT"
```

源目录应指向包含 `index_manifest.json` 的快照，目标使用新目录。核心测试缺少 docling-core 时跳过原生表模块。可选环境另装 `requirements-docling.txt`，真实缓存测试仍需相应数据和分词器。

## 服务端边界

- `FINANCIAL_RAG_PUBLIC_DEMO_MODE=1` 强制 BM25、规则规划和确定性计算，关闭模型、重排和写库管理操作。分析只执行计算。请求正文最多 64 KiB，问题最多 4000 字符，默认每分钟 120 次、4 个并发查询、30 秒超时。超时可中断等待，已开始的同步计算可能继续到下一个取消检查点。
- `FINANCIAL_RAG_ALLOWED_COMPANIES=比亚迪,上汽集团` 可限制 API 和 MCP 的公司范围。也可在构造服务时传入 `allowed_companies`。空集合拒绝全部公司。启用范围限制时使用授权文档的 BM25 子集，按公司过滤 SQL 和图节点，隔离检索缓存。仅公网演示模式按 HttpOnly Cookie 隔离访客历史，清除 Cookie 后无法恢复原访客身份。单独设置公司权限时保留完整服务路由、Bearer 鉴权和原有会话机制。
- 注入防护通过规范化和中英文指令模式识别高风险输入，隔离可疑证据，工具按注册名称和严格参数模型校验。规则可能漏掉改写指令，也可能误拦引用攻击样例的文档。公司隔离依赖可信的发行人元数据。公网仍需 HTTPS、鉴权及网关限流。
- Execution Trace 中 SQL 命中指最终采用的观测数，引用数按回答引用列表统计。未采集的数据标为 unavailable。离线演示仅验证事实、计算和证据边界，未验收在线模型生成质量。
