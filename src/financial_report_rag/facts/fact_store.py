"""Create and verify the snapshot-local, read-only financial observation store."""

from __future__ import annotations

from collections import Counter
from contextlib import closing
from pathlib import Path
import sqlite3

from .fact_extractor import extract_observations


FACT_STORE_NAME = "facts.sqlite"
FACT_STORE_SCHEMA_VERSION = 1

_COLUMNS = (
    "observation_id", "kb_version_id", "doc_id", "company", "metric_code", "metric_label_raw",
    "period_start", "period_end", "period_type", "statement_scope", "raw_value", "unit",
    "currency", "scale_to_cny_yuan", "normalized_value_yuan", "report_version", "version_rank",
    "filing_date", "source_role", "physical_page", "chunk_id", "table_title", "row_label",
    "col_index", "col_header", "raw_row_quote", "verification_status",
)
_STATUSES = ("verified", "blank_cell", "not_listed_on_statement", "rejected_ambiguous")
_CREATE = """
CREATE TABLE fact_observations (
    observation_id TEXT PRIMARY KEY NOT NULL,
    kb_version_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    company TEXT NOT NULL,
    metric_code TEXT NOT NULL,
    metric_label_raw TEXT NOT NULL,
    period_start TEXT NOT NULL,
    period_end TEXT NOT NULL,
    period_type TEXT NOT NULL CHECK (period_type IN ('annual', 'point_in_time', 'interim', 'quarterly')),
    statement_scope TEXT NOT NULL CHECK (statement_scope IN ('consolidated', 'parent', 'unspecified')),
    raw_value TEXT,
    unit TEXT,
    currency TEXT,
    scale_to_cny_yuan TEXT,
    normalized_value_yuan TEXT,
    report_version TEXT NOT NULL CHECK (report_version IN ('original', 'revised', 'restated', 'corrected')),
    version_rank INTEGER NOT NULL CHECK (version_rank >= 1),
    filing_date TEXT,
    source_role TEXT NOT NULL CHECK (source_role IN ('primary_period', 'comparative_period')),
    physical_page INTEGER NOT NULL CHECK (physical_page >= 1),
    chunk_id TEXT NOT NULL,
    table_title TEXT NOT NULL,
    row_label TEXT NOT NULL,
    col_index INTEGER NOT NULL CHECK (col_index >= 0),
    col_header TEXT NOT NULL,
    raw_row_quote TEXT NOT NULL,
    verification_status TEXT NOT NULL CHECK (verification_status IN ('verified', 'blank_cell', 'not_listed_on_statement', 'rejected_ambiguous')),
    CHECK ((verification_status = 'verified') = (normalized_value_yuan IS NOT NULL)),
    CHECK (verification_status != 'verified' OR raw_value IS NOT NULL AND currency = 'CNY' AND scale_to_cny_yuan IS NOT NULL),
    CHECK (verification_status NOT IN ('blank_cell', 'not_listed_on_statement') OR raw_value IS NULL)
) STRICT;
CREATE INDEX fact_lookup ON fact_observations
    (kb_version_id, statement_scope, company, metric_code, period_end);
CREATE INDEX fact_doc ON fact_observations (doc_id);
"""


def _stats(rows):
    counts = Counter(row["verification_status"] for row in rows)
    return {"observations": len(rows), **{status: counts[status] for status in _STATUSES
                                            if status != "not_listed_on_statement" or counts[status]}}


def connect_fact_store(path):
    """Open an existing snapshot database without write or recovery side effects."""
    path = Path(path).resolve(strict=True)
    connection = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def build_fact_store(path, *, kb_version_id, chunks, catalog):
    """Build the database exactly once in the unpublished snapshot staging directory."""
    path = Path(path)
    rows = sorted(extract_observations(kb_version_id=kb_version_id, chunks=chunks, catalog=catalog),
                  key=lambda row: row["observation_id"])
    # Claim a new file exclusively. SQLite must not reuse an old snapshot or
    # another writer's staged path.
    with path.open("xb"):
        pass
    columns = ", ".join(_COLUMNS)
    placeholders = ", ".join("?" for _ in _COLUMNS)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(f"PRAGMA user_version = {FACT_STORE_SCHEMA_VERSION}")
        connection.executescript(_CREATE)
        connection.executemany(f"INSERT INTO fact_observations ({columns}) VALUES ({placeholders})",
                               [tuple(row[column] for column in _COLUMNS) for row in rows])
    return _stats(rows)


def verify_fact_store(path, *, kb_version_id, chunks, catalog, relocated_documents=None):
    """Verify completeness, typed storage, and exact document/chunk/page provenance."""
    try:
        with closing(connect_fact_store(path)) as connection:
            if connection.execute("PRAGMA user_version").fetchone()[0] != FACT_STORE_SCHEMA_VERSION:
                raise ValueError("财务事实库 schema 版本无效")
            if connection.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("财务事实库 SQLite 完整性检查失败")
            definitions = tuple((column["name"], column["type"])
                                for column in connection.execute("PRAGMA table_info(fact_observations)"))
            integer_fields = {"version_rank", "physical_page", "col_index"}
            expected_types = tuple((name, "INTEGER" if name in integer_fields else "TEXT") for name in _COLUMNS)
            if definitions != expected_types:
                raise ValueError("财务事实库字段或类型不符")
            rows = [dict(row) for row in connection.execute("SELECT * FROM fact_observations ORDER BY observation_id")]
    except (sqlite3.Error, OSError) as error:
        raise ValueError("无法读取财务事实库") from error

    expected = sorted(extract_observations(kb_version_id=kb_version_id, chunks=chunks, catalog=catalog,
                                           relocated_documents=relocated_documents),
                      key=lambda row: row["observation_id"])
    if rows != expected:
        raise ValueError("财务事实库与当前快照文档、表格或物理页证据不一致")
    return _stats(rows)
