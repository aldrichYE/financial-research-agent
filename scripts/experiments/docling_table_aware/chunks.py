"""Preview chunks: Row Child, Group Parent, Table Card."""
from __future__ import annotations

def _head(obj, pages):
    pg = f"第{pages[0]}页" if len(pages) == 1 else f"第{pages[0]}–{pages[-1]}页"
    unit = obj["units"]["table_unit"]
    unit = "未标注" if unit in ("unknown", "", None) else unit
    return f"{obj['title']}（单位：{unit}；{pg}）"

def row_child(obj, row):
    cols = obj["column_header_paths"]
    vals = []
    for c in row["cells"]:
        if c["col"] in row["label_cols"]:
            continue
        vals.append(f"{cols[c['col']]} {c['raw']}")
    label = row["label"] or ("（行标签缺失）" if row.get("label_missing") else "（本行）")
    lines = [
        f"{obj['company']}{obj['periods']['report_period']}",
        " / ".join(obj["section_path"][-3:]),
        "表：" + _head(obj, obj["pages"]),
    ]
    if row.get("block_header"):
        lines.append("口径：" + " / ".join(row["block_header"]))
    if row["group"]:
        lines.append("分组：" + " / ".join(row["group"]))
    lines.append(f"{label}：" + "；".join(vals))
    return "\n".join(x for x in lines if x)

def group_parent(obj, group_path, rows):
    lines = [
        f"{obj['company']}{obj['periods']['report_period']}",
        " / ".join(obj["section_path"][-3:]),
        "表：" + _head(obj, obj["pages"]),
        "分组：" + " / ".join(group_path),
    ]
    for r in rows:
        vals = "；".join(f"{obj['column_header_paths'][c['col']]} {c['raw']}" for c in r["cells"] if c["col"] not in r["label_cols"])
        lines.append(f"{r['label']}：{vals}" if vals else r["label"])
    return "\n".join(x for x in lines if x)

def table_card(obj):
    lines = [
        f"{obj['company']}{obj['periods']['report_period']}",
        "表：" + _head(obj, obj["pages"]),
        "章节：" + " / ".join(obj["section_path"]),
        "列：" + "、".join(obj["column_header_paths"]),
    ]
    groups = []
    for r in obj["rows"]:
        g = " / ".join(r["group"])
        if g and g not in groups: groups.append(g)
    if groups:
        lines.append("分组：" + "、".join(groups))
    labels = [r["label"] for r in obj["rows"] if r["label"] and not r.get("is_note")]
    if labels:
        lines.append("行：" + "、".join(labels[:24]) + (f" 等 {len(labels)} 行" if len(labels) > 24 else ""))
    return "\n".join(lines)
