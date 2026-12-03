"""Phase 8: unit + header resolver (read-only annotations)."""
from __future__ import annotations
import json, re, sys
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
UNIT = re.compile(r"(人民币)?\s*(亿元|万元|千元|百万元|元|万股|股|人|台|吨|%)")
YEAR = re.compile(r"(20\d{2})\s*年?")
COLNUM = re.compile(r"^列\d+$")

def dec(s):
    s = str(s or "").replace(",", "").replace("，", "").replace("%", "").strip()
    s = s.strip("()（）")
    if not s: return None
    try: return Decimal(s)
    except InvalidOperation: return None

def numeric_ratio(o):
    vals = [c for r in o["rows"] for c in r["cells"] if str(c.get("raw", "")).strip()]
    nums = [c for c in vals if dec(c.get("raw")) is not None]
    return len(nums) / max(1, len(vals))

def source_unit(o):
    sp = o.get("section_path") or []
    if isinstance(sp, list): sp = " / ".join(map(str, sp))
    txt = " ".join([o.get("title") or "", str(sp), str(o.get("units", {}).get("source") or "")])
    m = UNIT.search(txt)
    if m: return m.group(2), f"title/section/source:{m.group(0)}"
    return None, None

def annotate_units(name, path, output):
    tabs = [json.loads(l) for l in open(path)]
    by_ref = {}
    for o in tabs:
        for ref in o["native_table_refs"]: by_ref[ref] = o
    out = []
    for o in tabs:
        ratio = numeric_ratio(o)
        explicit, ev = source_unit(o)
        if not explicit and o["units"]["table_unit"] not in (None, "unknown"):
            explicit, ev = o["units"]["table_unit"], o["units"].get("source", "table_unit")
        # inherited from root continuation
        inherited = None; inh_src = None
        if not explicit and len(o["native_table_refs"]) > 1:
            root = by_ref.get(o["native_table_refs"][0])
            if root and root["units"]["table_unit"] not in (None, "unknown"):
                inherited, inh_src = root["units"]["table_unit"], f"inherited_root:{root['table_id']}"
        # scope units from header/row text
        htxt = " ".join(o["column_header_paths"])
        rt = " ".join(str(c.get("raw", "")) for r in o["rows"] for c in r["cells"])
        col_units = sorted({m.group(2) for m in UNIT.finditer(htxt)})
        row_units = sorted({m.group(2) for m in UNIT.finditer(rt)})
        pct = "%" in col_units or "%" in row_units
        amount_units = sorted({u for u in ([explicit] if explicit else []) + ([inherited] if inherited else []) + col_units + row_units if u and u != "%"})
        distinct = sorted(set(amount_units))
        if ratio == 0:
            status, scope, conf = "not_applicable", "table", 0.95
        elif explicit and any(u != explicit for u in distinct):
            status, scope, conf = "conflict", "mixed", 0.4
        elif pct or len(distinct) > 1:
            status, scope, conf = "mixed", "mixed" if pct else "column/row", 0.6
        elif explicit:
            status, scope, conf = "explicit", "table", 0.9
        elif inherited:
            status, scope, conf = "inherited", "table", 0.7
        elif distinct:
            status, scope, conf = "mixed", "column/row", 0.5
        else:
            status, scope, conf = "unknown", "table", 0.0
        out.append({"document": name, "table_id": o["table_id"], "pages": o["pages"],
                    "title": o.get("title"), "unit": explicit or inherited or (distinct[0] if distinct else "unknown"),
                    "status": status, "scope": scope, "confidence": conf,
                    "evidence": ev or inh_src or ("header/row" if distinct else ""),
                    "numeric_ratio": round(ratio, 3), "column_units": col_units, "row_units": row_units,
                    "native_refs": o["native_table_refs"], "provenance": o.get("provenance", {})})
    (output / f"{name}_units.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out))
    return out

def annotate_headers(name, path, output):
    tabs = [json.loads(l) for l in open(path)]
    out = []
    for o in tabs:
        title = f"{o.get('title') or ''} {' / '.join(o.get('section_path') or [])}"
        scope = "consolidated" if "合并" in title else ("parent" if "母公司" in title else "unknown")
        paths = []
        for p in o["column_header_paths"]:
            p = str(p)
            periods = sorted(set(YEAR.findall(p)))
            if "期末" in p: periods.append("period_end")
            if "期初" in p: periods.append("period_begin")
            if "本期" in p: periods.append("current")
            if "上期" in p: periods.append("prior")
            vtype = "percent" if ("%" in p or "率" in p or "占比" in p) else ("amount" if UNIT.search(p) else "unknown")
            paths.append({"path": p, "periods": periods, "value_type": vtype,
                          "generic": bool(COLNUM.match(p)), "unknown": bool(COLNUM.match(p)) or not periods})
        generic = sum(1 for p in paths if p["generic"])
        period_known = sum(1 for p in paths if p["periods"])
        out.append({"document": name, "table_id": o["table_id"], "pages": o["pages"],
                    "title": o.get("title"), "statement_scope": scope,
                    "header_paths": paths, "generic_paths": generic,
                    "period_known_paths": period_known,
                    "header_quality": "unknown" if generic else ("partial" if period_known < len(paths) else "complete"),
                    "native_refs": o["native_table_refs"], "provenance": o.get("provenance", {})})
    (output / f"{name}_headers.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out))
    return out

def run(tables, output):
    summary = {}
    for name, path in tables.items():
        us = annotate_units(name, path, output)
        hs = annotate_headers(name, path, output)
        summary[name] = {
            "tables": len(us),
            "unit": dict(Counter(x["status"] for x in us)),
            "unit_applicable": sum(1 for x in us if x["status"] != "not_applicable"),
            "unit_resolved": sum(1 for x in us if x["status"] in ("explicit", "inherited", "mixed")),
            "unit_conflict": sum(1 for x in us if x["status"] == "conflict"),
            "unit_unknown": sum(1 for x in us if x["status"] == "unknown"),
            "header_generic_paths": sum(x["generic_paths"] for x in hs),
            "header_tables_with_generic": sum(1 for x in hs if x["generic_paths"]),
            "header_period_known": sum(x["period_known_paths"] for x in hs),
            "header_scope": dict(Counter(x["statement_scope"] for x in hs)),
        }
    (output / "annotation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    print(json.dumps(summary, ensure_ascii=False, indent=1))
