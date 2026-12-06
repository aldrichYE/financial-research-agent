"""Phase 8: Logical Row -> Field Child -> Part for long-text tables."""
from __future__ import annotations
import json, re, sys
from collections import Counter
from pathlib import Path
SENT = re.compile(r"(?<=[。！？!?；;])")

def split(text, limit=360):
    if len(text) <= limit: return [text]
    parts, buf = [], ""
    for s in SENT.split(text):
        if len(buf) + len(s) <= limit: buf += s
        else:
            if buf: parts.append(buf)
            while len(s) > limit:
                parts.append(s[:limit]); s = s[limit:]
            buf = s
    if buf: parts.append(buf)
    return parts

def run(tables, output):
    summary = {}
    for name, path in tables.items():
        tabs = [json.loads(l) for l in open(path)]
        rows_out = []
        for t in tabs:
            for r in t["rows"]:
                cells = [c for c in r["cells"] if len(str(c.get("raw", ""))) >= 80]
                if not cells: continue
                first = next((c for c in r["cells"] if c.get("col") == 0 and str(c.get("raw", "")).strip()), None)
                entity = (first["raw"] if first else (r.get("label") or f"row{r['row_index']}")).split("｜")[0][:80]
                parent = f"[{name}] {t.get('title') or t['table_id']} | {entity} | " + " | ".join(
                    f"{c.get('header')}: {str(c.get('raw'))[:700]}" for c in r["cells"])
                for c in cells:
                    text = str(c["raw"])
                    for k, part in enumerate(split(text)):
                        rows_out.append({
                            "chunk_id": f"{t['table_id']}:r{r['row_index']}:c{c['col']}:p{k}",
                            "chunk_type": "field_child", "document": name,
                            "table_id": t["table_id"], "row_id": f"{t['table_id']}:r{r['row_index']}",
                            "field_id": f"c{c['col']}", "field_name": c.get("header") or f"col{c['col']}",
                            "part_id": k, "entity": entity, "text": f"{entity} — {c.get('header')}：{part}",
                            "parent_row_text": parent, "source_cell_ref": {"row": r["row_index"], "col": c["col"], "page": r.get("page")},
                            "pages": t["pages"], "section_path": t.get("section_path") or [],
                        })
        (output / f"{name}_field_chunks.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in rows_out))
        summary[name] = {"field_chunks": len(rows_out),
                         "tables_with_fields": len({x["table_id"] for x in rows_out}),
                         "rows_with_fields": len({x["row_id"] for x in rows_out}),
                         "parts": dict(Counter(x["part_id"] for x in rows_out))}
    (output / "field_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))
