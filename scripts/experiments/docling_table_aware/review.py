"""Before/after visualization for representative tables."""
from __future__ import annotations
import html, json
from pathlib import Path
import pymupdf

CASES = ["p029:tn015", "p031:tn021", "p042:tn039", "p043:tn041", "p063:tn052",
         "p233:tn233", "p184:tn159", "p089:tn078", "p032:tn026", "p029:tn016"]

def load(out):
    objs = [json.loads(l) for l in open(out / "tables_normalized.jsonl")]
    return {o["table_id"]: o for o in objs}

def native_grid(ref, doc):
    t = next(x for x in doc["tables"] if x["self_ref"] == ref)
    data = t["data"]
    g = [["" for _ in range(data["num_cols"])] for _ in range(data["num_rows"])]
    f = {}
    for c in data["table_cells"]:
        r, col = c["start_row_offset_idx"], c["start_col_offset_idx"]
        g[r][col] = c.get("text", "")
        f[(r, col)] = ("H" if c.get("column_header") else "S" if c.get("row_section") else "R" if c.get("row_header") else "")
    return g, f

def main(root, out):
    objs = load(out)
    doc = json.loads((root / "data/processed/docling_d2_byd2025/document.json").read_text())
    pdf = pymupdf.open(root / "data/raw/auto_financial_2023_2025_20261115_v1/byd_2025_annual_1225045351.pdf")
    imgdir = out / "img"
    imgdir.mkdir(exist_ok=True)
    by_ref = {t["self_ref"]: t for t in doc["tables"] if t.get("label") == "table"}
    parts = ["""<!doctype html><meta charset="utf-8"><title>Docling 表格结构重建复核</title>
<style>body{font-family:-apple-system,"PingFang SC",sans-serif;max-width:1180px;margin:24px auto;padding:0 18px;color:#222;line-height:1.5}
h1{font-size:24px}h2{margin-top:36px;border-left:4px solid #2f6f4e;padding-left:10px}
.meta{color:#666;font-size:13px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
img{max-width:100%;border:1px solid #ccc;border-radius:4px}
table{border-collapse:collapse;font-size:12px;width:100%}td,th{border:1px solid #ddd;padding:3px 5px;vertical-align:top}
.card{border:1px solid #ddd;border-radius:8px;padding:10px;background:#fafafa;white-space:pre-wrap;font-size:13px}
.tag{display:inline-block;background:#e8f3ec;color:#235f42;border-radius:4px;padding:1px 7px;font-size:12px;margin-right:6px}
.warn{background:#fff4e5;border-color:#f0c36d}</style>
<h1>Docling 原生表格 → 规范化表格 复核</h1>
<p class="meta">B0: byd_2025_710d8b2e08e3 / docling 2.150.1 / TableFormer accurate / 268 页 271 表。红框=根表，蓝框=已链接续页；H=原生列头，S=原生分组行，R=原生行头。</p>"""]
    for tid in CASES:
        o = objs.get(tid)
        if not o: continue
        refs = o["native_table_refs"]
        # page images with overlays
        imgs = []
        for p in o["pages"]:
            page = pdf[p - 1]
            for i, ref in enumerate(refs):
                t = by_ref.get(ref)
                if not t: continue
                prov = (t.get("prov") or [{}])[0]
                pno = prov.get("page_no")
                if pno != p: continue
                b = prov.get("bbox") or {}
                h = page.rect.height
                r = pymupdf.Rect(b.get("l", 0), h - b.get("t", 0), b.get("r", 0), h - b.get("b", 0))
                color = (0.85, 0.1, 0.1) if i == 0 else (0.1, 0.3, 0.85)
                page.draw_rect(r, color=color, width=1.6)
                page.insert_text((r.x0 + 2, max(r.y0 - 3, 10)), f"{ref}", fontsize=7, color=color)
            name = f"{tid.replace(':','_')}_p{p}.png"
            page.get_pixmap(dpi=120).save(imgdir / name)
            imgs.append(f"<figure style='margin:6px 0'><img src='img/{name}'><figcaption class='meta'>第 {p} 页</figcaption></figure>")
        parts.append(f"<h2>{html.escape(o['title'])} <span class='meta'>{tid}</span></h2>")
        parts.append(f"<p class='meta'>页 {o['pages']} · 原生表 {len(refs)} 张 · 行 {len(o['rows'])} · 单位 {o['units']['table_unit']} · 表头纠错 {o['header_correction']['reason'] or '无'} · 验证 {o['validation_status']['status']}</p>")
        parts.append("<div class='grid'><div>" + "".join(imgs) + "</div><div>")
        # native header rows
        g, f = native_grid(refs[0], doc)
        rows = []
        for r in range(min(4, len(g))):
            cells = []
            for c in range(len(g[0])):
                if not g[r][c]: continue
                mark = f.get((r, c), "")
                cells.append(f"{html.escape(g[r][c])}<sup>{mark}</sup>")
            rows.append("<tr><td>" + str(r) + "</td><td>" + " ｜ ".join(cells) + "</td></tr>")
        parts.append("<div class='card'><span class='tag'>原生表头</span><table>" + "".join(rows) + "</table></div>")
        parts.append("<div class='card'><span class='tag'>规范化列路径</span>\n" + html.escape("\n".join(f"[{i}] {p}" for i, p in enumerate(o["column_header_paths"]))) + "</div>")
        # normalized rows
        nr = []
        for row in o["rows"][:6]:
            vals = "；".join(f"{o['column_header_paths'][c['col']]}={c['raw']}" for c in row["cells"] if c["col"] not in row["label_cols"])
            nr.append(f"<tr><td>{html.escape(row['label'] or '（缺标签）')}</td><td>{html.escape(vals)}</td></tr>")
        parts.append("<div class='card'><span class='tag'>规范化行</span><table>" + "".join(nr) + "</table></div>")
        if o["continuation_links"]:
            parts.append("<div class='card'><span class='tag'>跨页判断</span>\n" + html.escape("\n".join(f"{d['a']} → {d['b']}: {d['decision']} / {d['confidence']} / {'; '.join(d['reasons'])}" for d in o["continuation_links"])) + "</div>")
        parts.append("</div></div>")
    (out / "review.html").write_text("\n".join(parts))
    print("wrote", out / "review.html")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.asset_root, args.output)
