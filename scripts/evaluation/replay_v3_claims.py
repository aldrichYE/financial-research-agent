"""Re-evaluate frozen Phase 5 model claims and their visible Phase 4 citation packets."""
import argparse
import json
from pathlib import Path

from financial_rag_v3.phase4.qa_control import Claim, validate_claim


def replay(packets, results):
    by_id = {item["id"]: item for item in packets["items"]}
    checked = []
    for run in results["runs"]:
        packet = by_id[run["id"]][run["arm"]]
        content = run.get("content", {})
        claims = []
        for index, raw in enumerate(content.get("claims") or []):
            claim = Claim(f"c{index}", raw.get("kind", "fact"), raw.get("metric", ""),
                          raw.get("period", ""), raw.get("scope", ""), raw.get("value"),
                          raw.get("unit"), raw.get("citation"), raw.get("explanation"), None)
            try:
                verdict = validate_claim(claim, packet, allow_document=True)
            except (TypeError, ValueError, KeyError, ArithmeticError) as exc:
                verdict = {"status": "rejected", "reason": str(exc)}
            claims.append({"claim": raw, "validation": verdict})
        checked.append({"id": run["id"], "arm": run["arm"], "answer": content.get("answer", ""),
                        "claims": claims, "elapsed": run.get("elapsed"),
                        "error": run.get("error") or content.get("parse_error")})

    def count_verified(rows):
        return sum(c["validation"]["status"].startswith("verified") for r in rows for c in r["claims"])

    summary = {"runs": len(checked), "claims": sum(len(r["claims"]) for r in checked),
               "technical_failures": sum(bool(r["error"]) for r in checked),
               "verified": count_verified(checked),
               "rejected": sum(c["validation"]["status"] == "rejected" for r in checked for c in r["claims"]),
               "by_arm": {}}
    for arm in ("A", "B"):
        rows = [r for r in checked if r["arm"] == arm]
        summary["by_arm"][arm] = {"runs": len(rows), "claims": sum(len(r["claims"]) for r in rows),
                                  "verified": count_verified(rows), "answers": sum(bool(r["answer"].strip()) for r in rows)}
    return {**results, "runs": checked, "summary": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packets", "results", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = replay(json.loads(args.packets.read_text()), json.loads(args.results.read_text()))
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
