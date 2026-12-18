# 财报 MCP 接入与隔离

[首页](../README_CN.md) · [服务实现](../src/financial_report_rag/service/mcp_server.py) · [分析参数](../src/financial_report_rag/service/analysis_inputs.py)

在仓库根目录激活 Python 3.12 环境，安装 `python -m pip install -r requirements-runtime.txt`。服务使用 stdio，每行一条 UTF-8 JSON-RPC 2.0 消息。支持 2025-03-26 与 2024-11-05。日志走 stderr。以下命令各自独立。

```sh
# 内置演示，零密钥
FINANCIAL_RAG_PUBLIC_DEMO_MODE=1 python scripts/service/run_mcp.py --offline-only
# 完整受管库，换成自己的可信绝对路径
python scripts/service/run_mcp.py --index-dir /absolute/path/to/kb --offline-only --self-check
python scripts/service/run_mcp.py --index-dir /absolute/path/to/kb --offline-only
```

完整库可独立选用在线能力。仅在授权了模型费用和数据外发后才考虑移除 `--offline-only` 并关闭演示模式。只读注解不保证无网络请求。不要把密钥写进客户端配置。

## 六个工具

所有工具共享 `readOnlyHint=true, destructiveHint=false, idempotentHint=true, openWorldHint=false`。成功回复的 `result.structuredContent` 为业务对象，`content[0].text` 为同一对象的 JSON，`isError=false`。工具错误有 `isError=true` 与 `error.{code,message}`，协议错误在顶层 `error`。未知参数拒绝。完整约束以 `tools/list` 的 inputSchema 为准。

- V 代表可选 `kb_version`，默认当前快照。D 代表 V 加可选 `as_of_date`（YYYY-MM-DD）。
- F 代表 D 加必填 `question`（1–4000 字符）与可选 `question_type`（默认 auto，可选 fact、compare、summary）。
- E 代表 F 加可选 `retrieval_mode`（bm25、auto、hybrid、dense）与 `graph_mode`（off、auto、on）。离线强制 BM25。演示快照不含图谱。

|工具与用途|输入|业务返回主要字段|
|---|---|---|
|list_kb_coverage 查看覆盖|D|index_identity、kb_version_id、active_companies、report_years、report_periods、document_count、versions、retrieval_modes 及图谱和事实可用性|
|lookup_audited_facts 查数与计算|F|supported、kb_version_id，支持时有 status、answer、facts、calculations、missing、references、fact_layer，否则 reason、hint|
|get_report_evidence 离线找原文|E|status、run_id、coverage、references、evidences（ref_id、source、pages、doc_id、text）、retrieval_mode_actual|
|query_financial_report 核验问答|E 加 agent_mode（off 或 auto）、max_agent_steps（0–2，默认 2）、dry_run（默认 false）|status、answer、references、context_references、graph_retrieval、pipeline_trace_summary，按路径有事实、计算、用量及 offline_only_enforced|
|diff_report_versions 比较受管版本|V 加 from_version、to_version（成对提供时比较，其他情况扫描单快照）、company、period_year（2000–2099）、dry_run（默认 true）|schema、mode、base_kb_version_id、target_kb_version_id、filters、summary、diff_items、semantic_analysis|
|run_financial_analysis 分析盈利现金流、杜邦或同行|D 加必填 companies（非空数组），可选 template_id、periods（整数数组）、statement_scope（consolidated 或 parent）、rule_thresholds（字符串映射）、execution_mode、retrieval_mode|status、template_id、request_resolved、disclosed_facts、computed_metrics、diagnostic_signals、audited_claims、coverage_gaps、references、dag_execution_receipt、trace_summary|

默认模板 `profitability_cashflow_quality` 支持 calc_only、calc_plus_evidence（默认）、full_generation。离线拒绝 full_generation 并固定 calc_only。`dupont_roe_analysis` 与 `peer_comparison` 仅计算，后者可用多家公司或 `["ALL_COVERED"]`，其余模板限一家公司。另有资源 `financial-rag://kb/coverage`。

## 客户端与最小权限

Claude Desktop 的 `claude_desktop_config.json` 与 Cursor 的 `.cursor/mcp.json` 均可合并以下配置。把 /ABS/repo 全部替换成仓库绝对路径，重启或刷新客户端。

```json
{
  "mcpServers": {
    "financial": {
      "command": "/ABS/repo/.venv/bin/python",
      "args": ["/ABS/repo/scripts/service/run_mcp.py", "--offline-only", "--index-dir", "/ABS/repo/demo/public_demo_kb"],
      "env": {"FINANCIAL_RAG_PUBLIC_DEMO_MODE":"1","FINANCIAL_RAG_ALLOWED_COMPANIES":"比亚迪"}
    }
  }
}
```

Claude Code 在项目根目录执行以下本地配置。

```sh
claude mcp add --transport stdio --scope local --env FINANCIAL_RAG_PUBLIC_DEMO_MODE=1 --env FINANCIAL_RAG_ALLOWED_COMPANIES=比亚迪 financial -- "$PWD/.venv/bin/python" "$PWD/scripts/service/run_mcp.py" --offline-only --index-dir "$PWD/demo/public_demo_kb"
```

每个授权范围运行独立进程。未设置 FINANCIAL_RAG_ALLOWED_COMPANIES 时不限制公司，逗号分隔可授权多家。检索、SQL 和图节点按可信发行人元数据预过滤，缓存分隔，输出再检查。禁止让调用方改环境或选任意库路径。只用可信快照（BM25 含 pickle），快照文件只读，受管库根下 .active_leases 需可写。即使服务器离线，外部客户端仍可能把工具输出传给模型。

## 可复现的协议检查

```sh
FINANCIAL_RAG_ALLOWED_COMPANIES=比亚迪 python scripts/service/run_mcp.py --offline-only --index-dir demo/public_demo_kb <<'RPC'
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"demo","version":"1"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"lookup_audited_facts","arguments":{"question":"比亚迪 2023 年合并营业成本是多少？","as_of_date":"2025-03-24"}}}
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"lookup_audited_facts","arguments":{"question":"上汽集团2025年合并投资活动产生的现金流量净额是多少？"}}}
RPC
```

通知无响应。应收到 4 条回复，第三条含 480558350 千元，第四条为 invalid_arguments。运行 `python -m pytest -q tests/test_mcp_demo_stdio.py` 可自动检查协议、工具、授权覆盖与拒绝。
