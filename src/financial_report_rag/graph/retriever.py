"""Bounded structural expansion over an immutable graph store."""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import re
import unicodedata

from .. import access
from .schema import ACCOUNT_ALIASES, CANONICAL_METRIC_LINEAGE
from .store import connect_graph_store, scoped_graph_reader


_NOTE_INTENT = re.compile(r"附注|明细|构成|分解|原因|为何|为什么|变动说明|重分类|会计政策|占比|来源|怎么来的")
_ENTITY_INTENT = re.compile(r"子公司|参股|控股|合营|联营|关联方|关联交易|股权")
_ROLE_TERMS = {"subsidiary": "子公司", "joint_venture": "合营", "associate": "联营", "investee": "参股"}
_NOTE_ROUTE = ("CITES_NOTE", "NOTE_DETAIL_CHUNK")
_METRIC_ROUTE = ("METRIC_COMPONENT", "REPORTED_IN_ITEM")
_ENTITY_ROUTE = ("HAS_ENTITY_RELATION",)


def _query_text(query):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", query)).upper()


def _triggers(query):
    matches = [key for key in CANONICAL_METRIC_LINEAGE
               if (re.search(r"(?<![A-Z0-9])ROE(?![A-Z0-9])", query) if key == "ROE" else key in query)]
    metrics = [key for key in matches if not any(key != other and key in other for other in matches)]
    triggers = []
    if _NOTE_INTENT.search(query):
        triggers.append("note_detail")
    if metrics:
        triggers.append("metric_lineage")
    if _ENTITY_INTENT.search(query):
        triggers.append("entity_relation")
    return triggers, metrics


def _entities(connection, query):
    return connection.execute(
        "SELECT * FROM graph_nodes WHERE node_type = 'entity' AND instr(?, upper(substr(canonical_key, 8))) > 0",
        (query,))


def _scope(row):
    return json.loads(row["metadata_json"]).get("statement_scope", "unspecified")


def _allowed(row, allowed_doc_ids, preferred_scope):
    return (row["doc_id"] is None or (allowed_doc_ids is None or row["doc_id"] in allowed_doc_ids)
            and _scope(row) in (preferred_scope, "unspecified"))


def _display(row):
    page = row["physical_page"]
    label = row["canonical_key"] if row["node_type"] == "statement_item" else row["label"]
    return f"{label}(p.{page})" if page is not None else label


def _path(nodes, edges):
    last = edges[-1] if edges[-1]["edge_type"] == "NOTE_DETAIL_CHUNK" else nodes[-1]
    summary = _display(nodes[0])
    score = 1.0
    for edge, node in zip(edges, nodes[1:]):
        label = f"明细(p.{edge['physical_page']})" if edge["edge_type"] == "NOTE_DETAIL_CHUNK" else _display(node)
        summary += f" --{edge['edge_type']}--> {label}"
        score *= edge["weight"]
    hit = {
        "chunk_id": last["chunk_id"], "doc_id": last["doc_id"], "physical_page": last["physical_page"],
        "score": round(score * 0.95 ** (len(edges) - 1), 6), "hop_count": len(edges),
        "path_summary": summary, "edge_types": [edge["edge_type"] for edge in edges],
        "source_sha256": last["source_sha256"],
    }
    return hit, {"chunk_id": hit["chunk_id"], "path_summary": summary, "nodes": nodes, "edges": edges}


def _seed_nodes(connection, seed_chunks, permitted):
    seed_ids = {chunk["chunk_id"] for chunk in seed_chunks if chunk.get("chunk_id")}
    seed_rows = {}
    if seed_ids:
        for table in ("graph_nodes", "graph_edges"):
            rows = connection.execute(
                f"SELECT * FROM {table} WHERE chunk_id IN (SELECT value FROM json_each(?))",
                (json.dumps(sorted(seed_ids)),))
            for row in rows:
                if permitted(row):
                    seed_rows.setdefault(row["chunk_id"], set()).add(row["doc_id"])
    eligible = sorted({chunk["chunk_id"] for chunk in seed_chunks if chunk.get("chunk_id") in seed_rows
                       and (chunk.get("doc_id") is None or chunk["doc_id"] in seed_rows[chunk["chunk_id"]])})
    return seed_ids, eligible


class GraphRetriever:
    """Rank auditable chunk candidates. Each expansion pins one SQLite read handle."""

    def __init__(self, graph_db_path: Path):
        self.graph_db_path = Path(graph_db_path).resolve()
        with closing(connect_graph_store(self.graph_db_path)):
            pass

    def should_activate(self, query: str, *, question_type: str = "fact", mode: str = "auto") -> tuple[bool, list[str]]:
        if mode == "off":
            return False, []
        if mode == "on":
            return True, ["explicit_on"]
        if mode != "auto":
            raise ValueError(f"未知图谱检索模式：{mode}")
        query = _query_text(query)
        triggers, _ = _triggers(query)
        with scoped_graph_reader(self.graph_db_path) as connection:
            if _entities(connection, query).fetchone() is not None:
                triggers.append("entity_name")
        return bool(triggers), triggers

    def expand(self, query: str, *, seed_chunks: list[dict], allowed_doc_ids: set[str] | None,
               statement_scope: str = "consolidated_default", max_hops: int = 2, max_chunks: int = 4) -> dict:
        result = {"activated": False, "triggers": [], "candidate_chunks": [], "paths": [],
                  "hops_traversed": 0, "seed_chunk_ids": []}
        if allowed_doc_ids is not None and not allowed_doc_ids:
            return result
        preferred_scope = "parent" if statement_scope == "parent_explicit" else "consolidated"
        query = _query_text(query)
        triggers, metrics = _triggers(query)

        def permitted(row):
            if not access.permitted(row["company"]) and not ("node_type" in row.keys() and row["node_type"] == "metric"):
                return False
            return _allowed(row, allowed_doc_ids, preferred_scope)

        with scoped_graph_reader(self.graph_db_path) as connection:
            seed_ids, eligible = _seed_nodes(connection, seed_chunks, permitted)
            entities = {row["node_id"] for row in _entities(connection, query) if permitted(row)}
            if entities:
                triggers.append("entity_name")
            statement_seeds = self._statement_roots(connection, query, eligible, "note_detail" in triggers, permitted)
            roots = [(row, _NOTE_ROUTE) for row in statement_seeds]
            roots.extend((dict(row), _METRIC_ROUTE) for metric in metrics for row in connection.execute(
                "SELECT * FROM graph_nodes WHERE node_type = 'metric' AND canonical_key = ?", (metric,)))
            if entities or "entity_relation" in triggers:
                roots.extend((dict(row), _ENTITY_ROUTE) for row in connection.execute(
                    "SELECT * FROM graph_nodes WHERE node_type = 'company'"))
            result.update(activated=bool(triggers or roots), triggers=triggers, seed_chunk_ids=eligible)
            if max_hops > 0 and max_chunks > 0:
                hits, paths, depth = self._walk(connection, roots, permitted, preferred_scope, query,
                                                entities, seed_ids, min(max_hops, 2), max_chunks)
                result.update(candidate_chunks=hits, paths=paths, hops_traversed=depth)
        return result

    @staticmethod
    def _statement_roots(connection, query, eligible, note_intent, permitted):
        terms = [canonical for alias, canonical in ACCOUNT_ALIASES.items() if alias in query]
        caption_query = query + "|" + "|".join(terms) if note_intent else ""
        rows = connection.execute(
            """SELECT * FROM graph_nodes WHERE node_type = 'statement_item'
               AND (chunk_id IN (SELECT value FROM json_each(?)) OR instr(?, canonical_key) > 0)
               ORDER BY node_id""", (json.dumps(eligible), caption_query))
        return [dict(row) for row in rows if permitted(row)]

    @staticmethod
    def _walk(connection, roots, permitted, preferred_scope, query, entities, seeds, max_hops, max_chunks):
        best, cached_nodes = {}, {}
        deepest = 0
        for root, route in roots:
            if not permitted(root):
                continue
            matched_account = root["canonical_key"] in query or any(
                alias in query and canonical == root["canonical_key"] for alias, canonical in ACCOUNT_ALIASES.items())
            frontier = [([root], [])]
            for kind in route[:max_hops]:
                following = []
                for nodes, edges in frontier:
                    for record in connection.execute(
                            "SELECT * FROM graph_edges WHERE src_node_id = ? AND edge_type = ? ORDER BY edge_id",
                            (nodes[-1]["node_id"], kind)):
                        if not permitted(record):
                            continue
                        dst = record["dst_node_id"]
                        if dst not in cached_nodes:
                            row = connection.execute("SELECT * FROM graph_nodes WHERE node_id = ?", (dst,)).fetchone()
                            cached_nodes[dst] = dict(row) if row is not None and permitted(row) else None
                        target = cached_nodes[dst]
                        if target is None or target["kb_version_id"] != root["kb_version_id"]:
                            continue
                        if record["kb_version_id"] != root["kb_version_id"]:
                            continue
                        if len({doc for doc in (root["doc_id"], nodes[-1]["doc_id"], record["doc_id"],
                                               target["doc_id"]) if doc is not None}) > 1:
                            continue
                        if kind == "HAS_ENTITY_RELATION" and not GraphRetriever._entity_match(target, entities, query):
                            continue
                        path_nodes, path_edges = [*nodes, target], [*edges, dict(record)]
                        following.append((path_nodes, path_edges))
                        deepest = max(deepest, len(path_edges))
                        chunk_id = record["chunk_id"] if kind == "NOTE_DETAIL_CHUNK" else target["chunk_id"]
                        if not chunk_id or chunk_id in seeds:
                            continue
                        hit, path = _path(path_nodes, path_edges)
                        evidence = record if kind == "NOTE_DETAIL_CHUNK" else target
                        rank = (_scope(evidence) != preferred_scope, -hit["score"], not matched_account, hit["hop_count"],
                                hit["doc_id"], hit["physical_page"], chunk_id, hit["path_summary"])
                        if chunk_id not in best or rank < best[chunk_id][0]:
                            best[chunk_id] = rank, hit, path
                frontier = following
        selected = sorted(best.values(), key=lambda item: item[0])[:max_chunks]
        return [item[1] for item in selected], [item[2] for item in selected], deepest

    @staticmethod
    def _entity_match(target, entities, query):
        if entities:
            return target["node_id"] in entities
        roles = {role for role, term in _ROLE_TERMS.items() if term in query}
        return not roles or json.loads(target["metadata_json"]).get("role") in roles
