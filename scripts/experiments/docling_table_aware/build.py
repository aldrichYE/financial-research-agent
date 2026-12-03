"""B0 freeze + Table Structure Engine run (read-only, isolated)."""
from __future__ import annotations
import hashlib, json, sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import native, header, groups as group_mod, linker, rows as row_mod, context as ctx, normalize, chunks

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

def b0_manifest(doc, root, out):
    b0 = root / "data/processed/docling_d2_byd2025"
    document_json = b0 / "document.json"
    pdf = Path(doc.source_pdf)
    bench = root / "BYD_2025_Financial_RAG_Benchmark_v1"

    cfg = json.loads((b0 / "config.json").read_text())
    pv = cfg.get("package_versions", {})
    opts = cfg.get("options", {})
    m = {
        "schema": "docling.b0.table_parse.v1",
        "document_id": doc.document_id,
        "source_pdf": {"path": str(pdf.relative_to(root)), "sha256": sha(pdf), "bytes": pdf.stat().st_size},
        "document_json": {"path": str(document_json.relative_to(root)), "sha256": sha(document_json), "bytes": document_json.stat().st_size},
        "table_manifest": {"path": str((b0 / "table_manifest.jsonl").relative_to(root)),
                           "sha256": sha(b0 / "table_manifest.jsonl")},
        "parse_config": {"path": str((b0 / "config.json").relative_to(root)), "sha256": sha(b0 / "config.json")},
        "docling": {"docling": pv.get("docling"), "docling-core": pv.get("docling-core"),
                    "docling-ibm-models": pv.get("docling-ibm-models"), "docling-slim": pv.get("docling-slim")},
        "tableformer": {**opts.get("table_structure_options", {}), "do_ocr": opts.get("do_ocr"),
                        "accelerator": opts.get("accelerator_options", {})},
        "counts": {"pages": len(doc.page_sizes), "table_objects": len(doc.tables) + 1,
                   "tables": len(doc.tables), "pages_with_tables": len({t.page for t in doc.tables})},
        "multi_page_table_count": 0,
        "eval_set": {"manifest": {"path": str((bench / "manifest.json").relative_to(root)), "sha256": sha(bench / "manifest.json")},
                     "questions": {"path": str((bench / "questions.jsonl").relative_to(root)), "sha256": sha(bench / "questions.jsonl")},
                     "count": sum(1 for _ in open(bench / "questions.jsonl"))},
        "freeze_note": "B0 is a parse-product baseline only. No Docling chunk baseline exists for this report.",
        "verify_command": "python3 scripts/experiments/docling_table_aware/verify_b0.py --asset-root <input> --output <run>",
    }
    (out / "b0_manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=1))
    return m

def main(asset_root, out):
    asset_root = asset_root.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source_pdf = asset_root / "data/raw/auto_financial_2023_2025_20261115_v1/byd_2025_annual_1225045351.pdf"
    document_json = asset_root / "data/processed/docling_d2_byd2025/document.json"
    doc = native.load(document_json, source_pdf=source_pdf)
    b0 = b0_manifest(doc, asset_root, out)
    T = {t.ref: t for t in doc.tables}
    base_headers = {t.ref: header.resolve(t) for t in doc.tables}
    pairs = linker.candidates(doc.tables)
    decisions = []
    for a, b in pairs:
        d = linker.judge(a, b, base_headers[a.ref].paths)
        decisions.append(d)
    # union chains
    parent = {t.ref: t.ref for t in doc.tables}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[rb] = ra
    for d in decisions:
        if d.decision == "link":
            union(d.a, d.b)
    chains = defaultdict(list)
    for t in doc.tables:
        chains[find(t.ref)].append(t)
    # roots only, ordered
    results, all_groups, all_links = [], [], []
    for root_ref, tabs in chains.items():
        tabs = sorted(tabs, key=lambda t: t.page)
        root = tabs[0]
        infos, gs = [], []
        prev_info = None
        for i, t in enumerate(tabs):
            is_cont = i > 0
            info = header.resolve(t, prev_info if is_cont else None, is_cont)
            if is_cont:
                link = next((d for d in decisions if d.a == tabs[i-1].ref and d.b == t.ref), None)
                if link and link.evidence.get("first_row", {}).get("kind") == "header_repeat":
                    info.rows = []
                    info.reason = "repeated_header"
            infos.append(info)
            gs.append(group_mod.resolve(t, info.rows))
            prev_info = info
        chain_rows = row_mod.build_chain(list(zip(tabs, infos, gs)))
        root_info = infos[0]
        c = ctx.bind(root, root_info, doc.company, doc.report_year)
        if root_info.period_row is not None:
            ptxt = root.grid[root_info.period_row][0]
            c["table_period_label"] = ptxt
        links = [d.__dict__ for d in decisions if d.a in [t.ref for t in tabs] and d.b in [t.ref for t in tabs]]
        groups_out = []
        for r in chain_rows:
            if r.group and r.group not in [g["path"] for g in groups_out]:
                groups_out.append({"path": r.group, "source": "native_or_inferred"})
        max_cols = max(t.cols for t in tabs)
        if len(root_info.paths) < max_cols:
            root_info.paths += [f"列{i+1}" for i in range(len(root_info.paths), max_cols)]
        cont_headers = [{"table_ref": t.ref, "rows": info.rows, "reason": info.reason,
                         "corrected": info.corrected, "confidence": info.confidence,
                         "paths": info.paths} for t, info in zip(tabs[1:], infos[1:])]
        obj = normalize.build_object(doc, tabs, root_info, groups_out, chain_rows, c, links, cont_headers)
        results.append(obj)
        all_links.extend(links)
        all_groups.extend(r.group for r in chain_rows if r.group)

    # outputs
    with open(out / "tables_normalized.jsonl", "w") as f:
        for o in results: f.write(json.dumps(o, ensure_ascii=False) + "\n")
    with open(out / "table_links.jsonl", "w") as f:
        for d in decisions: f.write(json.dumps(d.__dict__, ensure_ascii=False) + "\n")
    vals = [{"table_id": o["table_id"], **o["validation_status"]} for o in results]
    (out / "validation.json").write_text(json.dumps(vals, ensure_ascii=False, indent=1))
    # chunk previews for representative tables
    preview_refs = ["#/tables/15", "#/tables/21", "#/tables/39", "#/tables/41", "#/tables/52", "#/tables/233", "#/tables/159", "#/tables/26", "#/tables/78"]
    prev = []
    for o in results:
        if not any(r in o["native_table_refs"] for r in preview_refs):
            continue
        prev.append({"table_id": o["table_id"], "type": "table_card", "text": chunks.table_card(o)})
        seen = set()
        for r in o["rows"]:
            if r.get("is_note"):
                continue
            g = " / ".join(r["group"])
            if g and g not in seen:
                seen.add(g)
                grs = [x for x in o["rows"] if x["group"] == r["group"]]
                prev.append({"table_id": o["table_id"], "type": "group_parent", "group": g,
                             "text": chunks.group_parent(o, r["group"], grs)})
        data_rows = [r for r in o["rows"] if not r.get("is_note")]
        for r in data_rows[:6]:
            prev.append({"table_id": o["table_id"], "type": "row_child", "row": r["row_index"],
                         "text": chunks.row_child(o, r)})
    with open(out / "chunks_preview.jsonl", "w") as f:
        for p in prev: f.write(json.dumps(p, ensure_ascii=False) + "\n")
    # native table export for native-vs-normalized comparison
    with open(out / "native_tables.jsonl", "w") as f:
        for t in doc.tables:
            f.write(json.dumps({
                "table_ref": t.ref, "page": t.page, "bbox": t.bbox,
                "rows": t.rows, "cols": t.cols, "title": t.title,
                "section_path": list(t.section_path), "unit": t.unit,
                "native_header_rows": header.native_header_rows(t),
                "grid": t.grid,
                "flags": {f"{r},{c}": ("H" if t.cell_at[(r, c)].column_header else "S" if t.cell_at[(r, c)].row_section else "R" if t.cell_at[(r, c)].row_header else "")
                          for (r, c) in t.cell_at if t.grid[r][c]},
            }, ensure_ascii=False) + "\n")
    import review
    review.main(asset_root, out)
    stats = {
        "b0_counts": b0["counts"], "chains": len(chains), "root_tables": len(results),
        "link_candidates": len(decisions),
        "link_decisions": dict(Counter(d.decision for d in decisions)),
        "tables_linked": sum(len(o["native_table_refs"]) - 1 for o in results),
        "rows": sum(len(o["rows"]) for o in results),
        "validation": dict(Counter(o["validation_status"]["status"] for o in results)),
        "preview_chunks": len(prev),
    }
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print(json.dumps(stats, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    args = parser.parse_args()
    main(args.asset_root, args.output)
