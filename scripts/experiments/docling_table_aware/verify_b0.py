"""Verify the frozen B0 manifest (read-only)."""
from __future__ import annotations
import hashlib, json
from pathlib import Path

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def main(root, out):
    m = json.loads((out / "b0_manifest.json").read_text())
    checks = []
    for key in ("source_pdf", "document_json", "table_manifest", "parse_config"):
        rec = m[key]
        assert (root / rec["path"]).exists(), rec["path"]
        checks.append({"file": key, "path": rec["path"], "sha256_ok": sha(root / rec["path"]) == rec["sha256"]})
    for key in ("manifest", "questions"):
        rec = m["eval_set"][key]
        checks.append({"file": f"eval_{key}", "path": rec["path"], "sha256_ok": sha(root / rec["path"]) == rec["sha256"]})
    doc = json.loads((root / m["document_json"]["path"]).read_text())
    tables = [t for t in doc["tables"] if t.get("label") == "table"]
    counts = {"pages": len(doc["pages"]), "tables": len(tables),
              "pages_with_tables": len({(t.get("prov") or [{}])[0].get("page_no") for t in tables})}
    ok = all(c["sha256_ok"] for c in checks) and counts["pages"] == m["counts"]["pages"] and counts["tables"] == m["counts"]["tables"]
    result = {"ok": ok, "checks": checks, "counts": counts, "manifest_counts": m["counts"]}
    (out / "b0_verify.json").write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(json.dumps(result, ensure_ascii=False, indent=1))
    if not ok:
        raise SystemExit(1)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Existing build result")
    args = parser.parse_args()
    main(args.asset_root, args.output)
