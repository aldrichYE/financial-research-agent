# Financial Research Assistant

[简体中文](README_CN.md) · [![CI](https://github.com/aldrichYE/financial-research-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/aldrichYE/financial-research-agent/actions/workflows/ci.yml) · [Operations](OPERATIONS.md)

**Which number could an analyst have known on a given day?** This personal research project answers questions about Chinese auto filings with the issuer, reporting period, statement scope, unit and physical PDF page attached.

**Local Interactive Demo** — Run `docker compose up --build` and open `http://127.0.0.1:8000`. Start with 追溯重述 and switch the two March dates. The local Vue workbench uses a [real filing excerpt](docs/public-demo.md) with 657 observations and 186 chunks from nine reports. No API key or hosted deployment is required. [Capture the walkthrough](frontend/tests/capture-demo.mjs).

![45-second financial research walkthrough](docs/assets/demo.gif)

## Why This Project

|Buy-side check|What to verify in the workbench|
|---|---|
|Backtest BYD's consolidated FY2023 cost of sales|As of 2025-03-24, p.140 gives **480,558,350 thousand CNY**. On 2025-03-25, the next filing's comparative column gives **490,398,945 thousand CNY** on p.145. The difference of **9,840,595 thousand CNY** reflects a retrospective reclassification of assurance warranty expenses from selling expenses to cost of sales (p.184).|
|Reconcile SAIC's 2025 net investing cash flow|Consolidated **−27,561,161,950.79 CNY** (pp.72–73) and parent **+13,562,876,417.14 CNY** (p.74) have opposite signs. Keep both scopes visible.|
|Recompute BYD's 2024 R&D expense ratio change|Four values from pp.145 and 126 feed two divisions and a difference. The seven-node DAG yields **+0.27 percentage points** year over year.|
|Check BYD Q1 2026 revenue|The snapshot lacks this period. The service returns `not_found` with **0 context chunks and 0 generation calls**.|

## Project Evolution

[Engineering history](docs/PROJECT_EVOLUTION.md) · [Changelog](CHANGELOG.md) · [Roadmap](ROADMAP.md)

**v0.1.0** established PDF retrieval. **v3.0** added managed snapshots and a query service. **v4.0–v4.3** introduced traceable facts, scoped memory, disclosure cutoffs and version comparison. Current development adds the Vue workbench, a constrained LLM-Native Research Agent in the full service and an offline demo. These changes have no v5.0 release designation.

## Architecture & Design Trade-offs

```mermaid
flowchart TD
  A[Vue via FastAPI or stdio MCP] --> B[Issuer scope, snapshot and filing cutoff]
  B --> C[SQLite audited facts]
  B --> D[Table and prose retrieval]
  C --> E[Typed DAG and Decimal arithmetic]
  D --> F[Evidence coverage and bounded follow-up]
  E --> G[Source rows and physical pages]
  F --> G
  B --> H[Refuse uncovered periods]
  G --> I[Answer and trace]
  H --> I
```

|Choice|Benefit and cost|
|---|---|
|Scoped retrieval vs. pure long context|Restricts evidence to eligible reports and pages. A retrieval miss can still omit the decisive note.|
|[28 registered metrics](src/financial_report_rag/facts/metric_registry.py) and [12 DAG operators](src/financial_report_rag/facts/dag_ir.py) vs. free-form NL2SQL|The program checks dependencies and units. Unregistered concepts need evidence retrieval or an explicit gap.|
|Bounded follow-up|The standard agent can spend up to two steps within the original scope and snapshot, at most one before generation. A failed attempt consumes budget. The separate [native loop](src/financial_report_rag/agent/native_loop.py) reserves its final turn for synthesis.|

## Evaluation & Failure Analysis

|Batch and settings|Observed result|
|---|---|
|2026-12-06 · hybrid retrieval with online generation|Strict passes **23/24** main and **7/8** independent unseen. On seven answerable holdout questions, final-context hits rose from BM25 **5/7** to hybrid **6/7**.|
|2026-12-13 · BM25 stress run, follow-up disabled|**17/24** stress questions. Separate strict review of complex research tasks **0/6**.|
|Offline checks locally and on [GitHub Actions](https://github.com/aldrichYE/financial-research-agent/actions/runs/50290462656) (Ubuntu 24.04) · Python 3.12 / Node 22|Both runs recorded pytest **835 passed, 41 skipped** and Vitest **25 passed, 0 skipped**. All **4/4** [demo cases](scripts/ci/run_public_demo_regression.py), the Vite production build, Docker Compose health checks and Playwright Chromium capture of the offline demo passed. Optional parsing dependencies, optional `git-filter-repo`, samples, PDFs and full indexes account for skips.|

Changan's FY2023 revenue matched the amount on p.91. The frozen rubric required p.6, so the citation failed. We kept that score. The **0/6** result leaves end-to-end coverage of multi-part questions and support for explanations unproven. Offline checks verify evidence, arithmetic and refusal. Online model generation and the native agent have not been re-evaluated here.

## Performance & Concurrency Engineering

A local **6,460-chunk** benchmark used offline substitutes for generation and query vectors. Reads below ran during ingestion. These rates measure local service work, excluding online LLM latency.

|Implementation|Ingestion time|Reads during ingestion|
|---|---:|---:|
|v4.1 baseline|57.38 s|6.51 req/s|
|Split locks, in-process writer|187.13 s|13.10 req/s|
|Dedicated writer subprocess|9.07 s|12.21 req/s|

The first change improved reads while slowing the writer. Moving writes to a subprocess sped up ingestion **~20.6×** over that intermediate version and **~6.3×** over v4.1. API peak RSS moved from **1,523 to 1,323 MiB**. The writer separately peaked at **1,121.3 MiB**. These process peaks establish no host-wide memory savings. In a separate **16-way read-only** test, split locks and BM25 inverted-index optimization **together** raised throughput **41%–50%**.

## MCP, Execution Trace Observability & Security Guardrails

- [Six read-only MCP tools](docs/MCP_INTEGRATION.md) expose coverage, facts, evidence, QA, version differences and analysis. Execution Trace shows total request time in milliseconds (`elapsed_ms`), request and snapshot IDs, stages, DAG nodes, citations and model calls. It reports `answer_status` and `verification_status` separately. If verification did not run, `verification_status` is `unavailable`. SQL hits count adopted observations. `unavailable` means unmeasured, distinct from zero.
- `allowed_companies` filters BM25 documents, SQL rows and graph nodes before use and separates caches. Issuer metadata must be trustworthy. Prompt injection patterns may miss paraphrases or flag quoted attacks.
- The server forces offline operation in demo mode, blocks KB writes and isolates visitor sessions with an HttpOnly cookie. [ROUTE_AUTH_POLICY](src/financial_report_rag/service/api.py) covers **59 method/path pairs** and checks for drift. Internet exposure still needs TLS, authentication and gateway controls.

## AI-Assisted Engineering Workflow

Humans define accounting scope, adversarial examples, frozen evaluation sets and authorization boundaries. AI assists implementation and test drafting. The [wrong-period regression](docs/REAL_QUERY_EVIDENCE_FIX_20261116.md) exposed eight irrelevant chunks. Load tests caught the 187.13 s write regression. [Adversarial tests](tests/test_public_demo.py) request cloud modes and attempt cross-visitor reads to check server enforcement.

## Upstream Attribution & Quick Start

Built on [linsh63's v0.1.0 baseline](https://github.com/linsh63/financial_research_assistant) (linsh / Lin Sihan), under [Apache-2.0](LICENSE). This is a personal project with no claim of commercial production or hedge-fund deployment.

Clone the repository and start the local workbench with Docker Compose.

```sh
git clone https://github.com/aldrichYE/financial-research-agent.git
cd financial-research-agent
docker compose up --build
```

If Compose is unavailable, replace the last line above with this command from the repository root.

```sh
docker build -t financial-research-agent . && docker run --rm -p 127.0.0.1:8000:8000 financial-research-agent
```

In a separate shell at the repository root, use Python 3.12 and Node 22.12+ to reproduce the checks and start the stdio server.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
PYTHONPATH=src python -m pytest -q tests && (cd frontend && npm ci && npm test && npm run build)
PYTHONPATH=src python scripts/ci/run_public_demo_regression.py
python -B scripts/ci/run_release_checks.py --mode offline --output work/ci/release-checks.json
FINANCIAL_RAG_PUBLIC_DEMO_MODE=1 python scripts/service/run_mcp.py --offline-only
```
