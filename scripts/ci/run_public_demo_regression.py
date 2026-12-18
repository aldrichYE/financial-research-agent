"""Run against the built-in managed fixture with generation disabled at the server."""
from decimal import Decimal
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

from fastapi.testclient import TestClient
from financial_report_rag.service.api import create_app, validate_route_auth_policy

KB = Path(__file__).resolve().parents[2] / "demo/public_demo_kb"
COST = "比亚迪 2023 年合并营业成本是多少？"
FLOW = "上汽 2025 年投资活动现金流量净额，母公司和合并分别是多少元？"
RATIO = "比亚迪 2024 年研发费用率同比变化了多少个百分点？"
FUTURE = "比亚迪 2026 Q1 营收多少？"


def app_at(directory, **kwargs):
    with patch.dict(os.environ, FINANCIAL_RAG_PUBLIC_DEMO_MODE="1"):
        app = create_app(index_dir=KB, session_db=directory/"sessions.db", ops_db=directory/"ops.db",
                         feedback_dir=directory/"feedback", api_token="", **kwargs)
    validate_route_auth_policy(app)
    return app


def ask(client, question, cutoff=None, **kwargs):
    payload = dict(question=question, as_of_date=cutoff, dry_run=False, qa_mode="llm_native",
                   retrieval_mode="hybrid", rerank_mode="cloud", **kwargs)
    response = client.post("/v1/qa/stream", json=payload)
    assert response.status_code == 200, response.text[:300]
    events = [block.splitlines() for block in response.text.split("\n\n") if block.startswith("event:")]
    assert events[0][0] == "event: stage" and events[-1][0] == "event: done", events[-2:]
    final, = [json.loads(data[6:]) for event, data in events if event == "event: final"]
    trace = final["execution_trace"]
    assert trace["model_calls"] == trace["token_usage"]["total_tokens"] == 0
    assert trace["qa_mode"] == "legacy" and trace["retrieval_mode"] == "bm25"
    assert trace["request_id"] == response.headers["x-request-id"]
    assert "/Users/" not in response.text and "trace_path" not in response.text
    return final


def check(client):
    old = ask(client, COST, "2025-03-24")
    new = ask(client, COST, "2025-03-25")
    for result, value, page in ((old, "480558350", 140), (new, "490398945", 145)):
        assert result["status"] == "answered"
        fact, = result["facts"]
        assert (fact["value"], fact["unit"], result["references"][0]["pages"]) == (value, "千元", [page])
    assert not old["restatements"]
    diff, = new["restatements"]
    assert diff["delta"] == "9840595" and diff["original"]["physical_page"] == 140
    assert diff["note"]["pages"] == [184] and "保证类质量保证" in diff["note"]["quote"]
    assert "9,840,595" in diff["note"]["quote"]
    early = ask(client, FLOW, "2026-04-01")
    assert early["status"] == "not_found" and not early["facts"] and not early["references"]
    assert "尚未披露" in early["answer"]
    flow = ask(client, FLOW, "2026-04-02")
    assert ask(client, FLOW)["facts"] == flow["facts"]
    assert flow["status"] == "answered"
    expected = {"合并": "-27561161950.79", "母公司": "13562876417.14"}
    assert {f["scope"]: f["value"] for f in flow["facts"] if f["unit"] == "元"} == expected
    assert [r["table_pages"] for r in flow["references"]] == [[72, 73], [74]]
    ratio = ask(client, RATIO)
    assert ratio["status"] == "answered" and ratio["execution_trace"]["dag_node_count"] == 7
    assert [r["pages"] for r in ratio["references"]] == [[145], [145], [126], [126]]
    a, b, c, d = [Decimal(f["value"]) for f in ratio["facts"]]
    assert ((c/d-a/b)*100).quantize(Decimal(".01")) == Decimal("0.27")
    assert ratio["calculations"][-1]["computed_value"] == "0.27"
    for part in ("6.5705%", "6.8453%", "未舍入"):
        assert part in ratio["answer"] and any(part in calc["formula"] for calc in ratio["execution_trace"]["calculations"])
    missing = ask(client, FUTURE)
    assert missing["status"] == "not_found" and "未覆盖" in missing["answer"]
    assert not missing["references"] and not missing["context_references"]
    assert missing["execution_trace"]["context_count"] == 0
    for scope, value in expected.items():
        single = ask(client, f"上汽集团2025年{scope}投资活动产生的现金流量净额是多少？")
        assert [(f["scope"], f["value"]) for f in single["facts"]] == [(scope, value)]
    revised = ask(client, "请问比亚迪2023年度合并营业成本为多少？", "2025-03-26")
    assert revised["facts"][0]["value"] == new["facts"][0]["value"]
    for question in ("比亚迪2030年营业收入是多少？", "贵州茅台2024年营业收入是多少？"):
        result = ask(client, question)
        assert result["status"] == "not_found" and not result["references"], result["answer"]


def main():
    directory = Path(tempfile.mkdtemp(prefix="public-regression-"))
    with TestClient(app_at(directory)) as client:
        check(client)
    with TestClient(app_at(directory, allowed_companies=["比亚迪"])) as client:
        for path in ("/v1/qa", "/v1/qa/stream"):
            assert client.post(path, json={"question": FLOW}).status_code == 403
    print("PASS · 4 cases, cutoff, paraphrase, scope, wrong issuer/period and access controls")


if __name__ == "__main__":
    main()
