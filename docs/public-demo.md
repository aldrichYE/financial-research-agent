# 零密钥财报投研工作台

从仓库根目录使用 Python 3.12 和 Node 22 执行以下命令。

```sh
python -m pip install -r requirements-dev.txt
(cd frontend && npm ci && npm test && npm run build)
PYTHONPATH=src python scripts/ci/run_public_demo_regression.py
PYTHONPATH=src python -m pytest -q tests
FINANCIAL_RAG_PUBLIC_DEMO_MODE=1 FINANCIAL_RAG_FRONTEND_DIST=frontend/dist python scripts/service/run_api.py
```

打开 http://127.0.0.1:8000 。比亚迪重述案例默认选 2025-03-25。手动填写截止日或点 03-24、03-25 后，其他案例也沿用所选日期。点「恢复默认」清空截止日，再选案例即可使用其默认值。上汽 2025 年报在 2026-04-01 尚不可用，2026-04-02 起可查。版本对照展示原报、比较栏及同一份年报内能逐行核对三项金额的追溯调整附注。可通过 `POST /v1/kb/diff` 单独复核。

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
- Execution Trace 的 elapsed_ms 从进入 ask 到完成响应投影，单位为毫秒。answer_status 表示回答状态，verification_status 仅记录实际核验结论。仅执行运行时状态汇总时，核验状态为 unavailable。SQL 命中指最终采用的观测数，引用数按回答引用列表统计。未采集的数据标为 unavailable。离线演示仅验证事实、计算和证据边界，未验收在线模型生成质量。

## 单容器和自动采集

在根目录运行 `docker compose up --build`。Compose 只映射宿主机回环 8000 端口，限制 2 CPU 与 2 GiB 内存。容器以 UID 10001 运行，快照内容只读，租约登记在库下的 .active_leases。会话、记忆、运维、反馈与 traces 写入 /tmp/fra-state，重建容器后不保留。完整模式在非回环地址监听仍要求 Token。

启动后另开终端执行下列命令。也可针对上面的本地服务执行。需要安装 Node 22.12+、中文字体及可选的 ffmpeg。

```sh
cd frontend
npm ci
npx playwright install chromium
DEMO_URL=http://127.0.0.1:8000 node tests/capture-demo.mjs
```

[采集脚本](../frontend/tests/capture-demo.mjs) 在 1440×900 与 390×844 的独立访客会话下，核对日期切换、原文、口径、计算与拒答，检查浏览器错误和横向溢出。可通过 CHROMIUM_PATH 指定浏览器可执行文件。PNG 和可选的 WebM 写入 `CAPTURE_PNG_DIR`，默认在系统临时目录下新建独立子目录，启动时打印路径。仅设置 `RECORD_VIDEO=1` 时录制 WebM，需要 Playwright 配套的 ffmpeg（`npx playwright install ffmpeg`）。安装系统 ffmpeg 后，脚本会将九张桌面关键帧各展示五秒，默认生成 `docs/assets/demo.gif`，可用 CAPTURE_GIF_DIR 指定其他输出目录，合成过程不依赖 WebM。重复运行会更新同名展示文件。仅针对可信离线演示服务执行。
