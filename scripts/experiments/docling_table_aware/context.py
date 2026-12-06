"""Context Binder: company, report period, units and column period mapping."""
from __future__ import annotations
import re
from native import NativeTable

PERIOD_COL = re.compile(r"(期末|期初|年末|年初|本年|上年|2025|2024)")

def bind(t: NativeTable, headers, company: str, report_year: int) -> dict:
    unit = t.unit or "unknown"
    unit_source = t.unit_source
    if unit == "unknown":
        hay = [t.title] + [t.grid[r][0] for r in range(t.rows) if t.grid[r][0]]
        hay += [p for p in headers.paths]
        for txt in hay:
            m = re.search(r"[（(](亿元|万元|千元|元)[）)]|(亿元|万元|千元|元)$", txt or "")
            if m:
                unit = m.group(1) or m.group(2)
                unit_source = f"header_or_label:{txt[:40]}"
                break
    column_units = {}
    for i, p in enumerate(headers.paths):
        m = re.search(r"(亿元|万元|千元|百万元|元|%|％)", p)
        if m:
            column_units[p] = m.group(1)
    col_periods = {}
    for p in headers.paths:
        if p in ("期末数", "期末余额"):
            col_periods[p] = f"{report_year}年末"
        elif p in ("期初数", "期初余额"):
            col_periods[p] = f"{report_year}年初"
        elif "2025年" in p:
            col_periods[p] = "2025年"
        elif "2024年" in p:
            col_periods[p] = "2024年"
    return {
        "company": company,
        "report_period": f"{report_year}FY",
        "table_unit": unit,
        "table_unit_status": "confirmed" if unit != "unknown" else "unknown",
        "table_unit_source": unit_source,
        "column_units": column_units,
        "column_periods": col_periods,
        "period_source": "report_metadata+column_label" if col_periods else "report_metadata",
        "period_inferred": bool(col_periods),
    }
