"""Build and verify an immutable, snapshot-local graph database."""

from __future__ import annotations

from collections import Counter
from contextlib import closing, contextmanager
from pathlib import Path
import sqlite3

from .. import access
from .builder import extract_financial_graph
from .schema import (
    CREATE_SCHEMA, EDGE_TYPES, GRAPH_MANIFEST_SCHEMA, GRAPH_STORE_NAME, GRAPH_STORE_SCHEMA_VERSION, NODE_TYPES,
)


_NODES = "graph_nodes"
_EDGES = "graph_edges"
_SCHEMA_SQL = {statement.strip() for statement in CREATE_SCHEMA.split(";") if statement.strip()}


def _stats(node_counts, edge_counts):
    return {
        "nodes": sum(node_counts.values()), "edges": sum(edge_counts.values()),
        "node_types": {kind: node_counts[kind] for kind in NODE_TYPES},
        "edge_types": {kind: edge_counts[kind] for kind in EDGE_TYPES},
    }


def _counts(nodes, edges):
    return _stats(Counter(row["node_type"] for row in nodes), Counter(row["edge_type"] for row in edges))


def connect_graph_store(path):
    """Open an existing artifact without SQLite write or recovery side effects."""
    path = Path(path).resolve(strict=True)
    connection = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def build_graph_store(path, *, kb_version_id, chunks, catalog=None) -> dict:
    """Claim a new artifact exclusively and populate it in structural ID order."""
    nodes, edges = extract_financial_graph(kb_version_id=kb_version_id, chunks=chunks, catalog=catalog)
    path = Path(path)
    with path.open("xb"):
        pass
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.executescript("BEGIN IMMEDIATE;\n" + CREATE_SCHEMA)
        connection.execute(f"PRAGMA user_version = {GRAPH_STORE_SCHEMA_VERSION}")
        for table, rows in ((_NODES, nodes), (_EDGES, edges)):
            if rows:
                columns = ", ".join(rows[0])
                parameters = ", ".join(f":{key}" for key in rows[0])
                connection.executemany(f"INSERT INTO {table} ({columns}) VALUES ({parameters})", rows)
    return _counts(nodes, edges)


def verify_graph_store(path, *, kb_version_id, chunks, catalog=None) -> dict:
    """Verify schema, SQLite integrity, and exact regenerated graph evidence."""
    try:
        with closing(connect_graph_store(path)) as connection:
            if connection.execute("PRAGMA user_version").fetchone()[0] != GRAPH_STORE_SCHEMA_VERSION:
                raise ValueError("财报知识图谱 schema 版本无效")
            if [row[0] for row in connection.execute("PRAGMA integrity_check")] != ["ok"]:
                raise ValueError("财报知识图谱 SQLite 完整性检查失败")
            definitions = {row[0] for row in connection.execute(
                "SELECT sql FROM sqlite_schema WHERE name NOT GLOB 'sqlite_*'")}
            if definitions != _SCHEMA_SQL:
                raise ValueError("财报知识图谱表结构或索引不符")
            nodes = [dict(row) for row in connection.execute("SELECT * FROM graph_nodes ORDER BY node_id")]
            edges = [dict(row) for row in connection.execute("SELECT * FROM graph_edges ORDER BY edge_id")]
    except (sqlite3.Error, OSError) as error:
        raise ValueError("无法读取财报知识图谱") from error

    if (nodes, edges) != extract_financial_graph(kb_version_id=kb_version_id, chunks=chunks, catalog=catalog):
        raise ValueError("财报知识图谱与当前快照文档、表格或物理页证据不一致")
    return _counts(nodes, edges)


@contextmanager
def scoped_graph_reader(path):
    with closing(connect_graph_store(path)) as connection:
        if access.companies() is not None:
            # Connection-local views also scope SQL roots and intermediate hops.
            connection.create_function("issuer_allowed", 1, access.permitted, deterministic=True)
            connection.execute("""CREATE TEMP VIEW graph_nodes AS SELECT * FROM main.graph_nodes
                                  WHERE node_type='metric' OR issuer_allowed(company)""")
            connection.execute("""CREATE TEMP VIEW graph_edges AS SELECT * FROM main.graph_edges
                                  WHERE issuer_allowed(company)""")
        yield connection

def read_graph_summary(path) -> dict:
    """Report counts and coverage from an immutable database without re-extraction."""
    with scoped_graph_reader(path) as connection:
        nodes = Counter(dict(connection.execute("SELECT node_type, COUNT(*) FROM graph_nodes GROUP BY node_type")))
        edges = Counter(dict(connection.execute("SELECT edge_type, COUNT(*) FROM graph_edges GROUP BY edge_type")))
        coverage = connection.execute(
            "SELECT COUNT(DISTINCT doc_id), COUNT(DISTINCT NULLIF(company, '')), MIN(kb_version_id) FROM graph_nodes"
        ).fetchone()
        years = [row[0] for row in connection.execute(
            "SELECT DISTINCT report_year FROM graph_nodes WHERE report_year IS NOT NULL ORDER BY report_year")]
    docs, companies, version = coverage
    return {**_stats(nodes, edges), "doc_count": docs, "company_count": companies, "years": years,
            "kb_version_id": version}
