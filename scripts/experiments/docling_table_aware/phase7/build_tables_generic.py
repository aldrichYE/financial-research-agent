"""Phase 7: generic table-structure reconstruction for held-out docs."""
from __future__ import annotations
import argparse, hashlib, json, sys
from collections import Counter, defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts/experiments/docling_table_aware"))
import native, header, groups as group_mod, linker, rows as row_mod, context as ctx, normalize



def run(name, company, year, pdf, document_json, output):
    doc = native.load(document_json, document_id=name, source_pdf=pdf)
    doc.company = company; doc.report_year = year; doc.source_pdf = str(pdf)
    base_headers = {t.ref: header.resolve(t) for t in doc.tables}
    pairs = linker.candidates(doc.tables)
    decisions = [linker.judge(a, b, base_headers[a.ref].paths) for a, b in pairs]
    parent = {t.ref: t.ref for t in doc.tables}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[rb] = ra
    for d in decisions:
        if d.decision == "link": union(d.a, d.b)
    chains = defaultdict(list)
    for t in doc.tables: chains[find(t.ref)].append(t)
    results = []
    for root_ref, tabs in chains.items():
        tabs = sorted(tabs, key=lambda t: t.page)
        infos, gs = [], []
        prev_info = None
        for i, t in enumerate(tabs):
            is_cont = i > 0
            info = header.resolve(t, prev_info if is_cont else None, is_cont)
            if is_cont:
                link = next((d for d in decisions if d.a == tabs[i-1].ref and d.b == t.ref), None)
                if link and link.evidence.get("first_row", {}).get("kind") == "header_repeat":
                    info.rows = []; info.reason = "repeated_header"
            infos.append(info); gs.append(group_mod.resolve(t, info.rows)); prev_info = info
        chain_rows = row_mod.build_chain(list(zip(tabs, infos, gs)))
        root_info = infos[0]
        c = ctx.bind(tabs[0], root_info, doc.company, doc.report_year)
        links = [d.__dict__ for d in decisions if d.a in [t.ref for t in tabs] and d.b in [t.ref for t in tabs]]
        groups_out = []
        for r in chain_rows:
            if r.group and r.group not in [g["path"] for g in groups_out]:
                groups_out.append({"path": r.group, "source": "native_or_inferred"})
        max_cols = max(t.cols for t in tabs)
        if len(root_info.paths) < max_cols:
            root_info.paths += [f"列{i+1}" for i in range(len(root_info.paths), max_cols)]
        cont = [{"table_ref": t.ref, "rows": info.rows, "reason": info.reason, "corrected": info.corrected,
                 "confidence": info.confidence, "paths": info.paths} for t, info in zip(tabs[1:], infos[1:])]
        results.append(normalize.build_object(doc, tabs, root_info, groups_out, chain_rows, c, links, cont))
    d = output / name
    d.mkdir(parents=True, exist_ok=False)
    with open(d / "tables_normalized.jsonl", "w") as f:
        for o in results: f.write(json.dumps(o, ensure_ascii=False) + "\n")
    stats = {"document": name, "company": company, "year": year, "pages": len(doc.page_sizes),
             "native_tables": len(doc.tables), "chains": len(chains), "root_tables": len(results),
             "rows": sum(len(o["rows"]) for o in results),
             "links": dict(Counter(x.decision for x in decisions)),
             "validation": dict(Counter(o["validation_status"]["status"] for o in results))}
    (d / "table_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    return stats

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Frozen source locations and byte hashes")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    reports = json.loads(args.manifest.read_text())["reports"]
    base = args.manifest.resolve().parent
    inputs = []
    names = set()
    for report in reports:
        name = report["document"]
        if not name or name in names or Path(name).name != name or name in {".", ".."}:
            raise ValueError(f"Invalid or repeated report name: {name}")
        names.add(name)
        paths = {}
        for kind in ("pdf", "native"):
            source = base / report[kind]
            with source.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != report[kind + "_sha256"]:
                    raise ValueError(f"{name} {kind} source changed")
            paths[kind] = source
        inputs.append((name, report["company"], report["year"], paths["pdf"], paths["native"]))
    args.output.mkdir(parents=True, exist_ok=False)
    for row in inputs:
        print(json.dumps(run(*row, args.output), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
