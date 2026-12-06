"""Phase 8: unit/header/field human review page."""
from __future__ import annotations
import json, html
from pathlib import Path
def run(tables, output):
    parts = ["""<!doctype html><meta charset="utf-8"><title>Phase 8 表格语义复核</title>
<style>body{font-family:-apple-system,"PingFang SC",sans-serif;max-width:1300px;margin:18px auto;padding:0 16px}
h2{margin-top:30px;border-left:4px solid #2f6f4e;padding-left:8px}table{border-collapse:collapse;width:100%;font-size:11px}
td,th{border:1px solid #ddd;padding:4px;vertical-align:top}.t{white-space:pre-wrap;max-width:520px}.u{color:#b33}.g{color:#276}
</style><h1>Phase 8：单位、表头、字段复核（人工）</h1><p>自动标注不是金标；本页用于逐条确认。</p>"""]
    for d in tables:
        units = [json.loads(l) for l in open(output / f"{d}_units.jsonl")]
        heads = [json.loads(l) for l in open(output / f"{d}_headers.jsonl")]
        fields = [json.loads(l) for l in open(output / f"{d}_field_chunks.jsonl")]
        parts.append(f"<h2>{d} · 单位（每类最多5条）</h2><table><tr><th>表/页</th><th>状态</th><th>单位/证据</th><th>表头/数值比例</th><th>标题</th></tr>")
        seen = {}
        for u in units:
            if seen.get(u["status"], 0) >= 5: continue
            seen[u["status"]] = seen.get(u["status"], 0) + 1
            cls = "u" if u["status"] in ("conflict", "unknown") else "g"
            parts.append(f"<tr><td>{u['table_id']}<br>{u['pages']}</td><td class='{cls}'>{u['status']}<br>{u['scope']}</td><td>{html.escape(str(u['unit']))}<br>{html.escape(str(u['evidence']))}</td><td>cols={u['column_units']}<br>rows={u['row_units']}<br>num={u['numeric_ratio']}</td><td class='t'>{html.escape(str(u['title'])[:300])}</td></tr>")
        parts.append("</table>")
        parts.append(f"<h2>{d} · 表头问题样例</h2><table><tr><th>表/页</th><th>scope</th><th>generic</th><th>period known</th><th>paths</th></tr>")
        shown = 0
        for h in heads:
            if h["generic_paths"] == 0 and h["period_known_paths"] == len(h["header_paths"]): continue
            if shown >= 8: break
            shown += 1
            parts.append(f"<tr><td>{h['table_id']}<br>{h['pages']}</td><td>{h['statement_scope']}</td><td>{h['generic_paths']}</td><td>{h['period_known_paths']}/{len(h['header_paths'])}</td><td class='t'>{html.escape(str([p['path'] for p in h['header_paths']]))}</td></tr>")
        parts.append("</table>")
        parts.append(f"<h2>{d} · 字段切片（最多8条）</h2><table><tr><th>row/field</th><th>entity</th><th>field</th><th>text</th><th>parent row 可回读</th></tr>")
        for f in fields[:8]:
            parts.append(f"<tr><td>{f['row_id']}<br>{f['field_id']} p{f['part_id']}</td><td>{html.escape(f['entity'][:60])}</td><td>{html.escape(f['field_name'])}</td><td class='t'>{html.escape(f['text'][:400])}</td><td class='t'>{html.escape(f['parent_row_text'][:300])}</td></tr>")
        parts.append("</table>")
    (output / "review.html").write_text("\n".join(parts))
    print("wrote", output / "review.html")
