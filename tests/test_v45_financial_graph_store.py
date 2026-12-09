"""Graph extraction, isolation, and managed snapshot acceptance for V45-T1."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from financial_report_rag.graph.builder import extract_financial_graph
from financial_report_rag.graph.retriever import GraphRetriever
from financial_report_rag.graph.schema import normalize_account_label, parse_chinese_numeral
from financial_report_rag.graph.store import (
    GRAPH_MANIFEST_SCHEMA, GRAPH_STORE_NAME, build_graph_store, connect_graph_store,
    read_graph_summary, verify_graph_store,
)
from financial_report_rag.ingestion.kb_lifecycle import KnowledgeBase, verify_snapshot_consistency
from financial_report_rag.ingestion.kb_maintenance import backup_kb, restore_kb
from financial_report_rag.retrieval.index_identity import read_index_identity
from test_v40_m1_fact_layer import report_pdf


ROOT = Path(__file__).resolve().parents[1]
VERSION = "test-graph-v1"


def chunk(key, page, text, *, doc="a", scope="unspecified", year=2024):
    result = {
        "doc_id": doc, "company": f"车企{doc}", "chunk_id": f"{doc}:{key}", "pages": [page],
        "report_period": {"start": f"{year}-01-01", "end": f"{year}-12-31"},
        "source_sha256": sha256(doc.encode()).hexdigest(), "text": text,
    }
    if "|" in text:
        result.update(table_kind="data", statement_scope=scope)
    return result


def inline_example(doc="a"):
    return [
        chunk("statement", 10, "合并利润表\n|  | 附注七 | 本期 | 上期 |\n"
              "| 一、 | 营业收入 44 | 300 | 280 |\n|  | 减：营业成本 44 | 230 | 215 |\n"
              "|  | 研发费用 48 | 30 | 28 |", doc=doc),
        chunk("note", 20, "七、合并财务报表主要项目注释（续）\n44、营业收入和营业成本", doc=doc),
        chunk("detail", 20, "七、合并财务报表主要项目注释（续）\n44、营业收入和营业成本\n"
              "| 项目 | 本期 |\n| 主营业务 | 300 |", doc=doc),
        chunk("explanation", 21, "营业收入增长主要由于交付量增加。", doc=doc),
        chunk("next-note", 22, "48、研发费用", doc=doc),
        chunk("next-detail", 22, "| 项目 | 本期 |\n| 材料 | 30 |", doc=doc),
        chunk("out-of-window", 25, "| 项目 | 本期 |\n| 其他 | 30 |", doc=doc),
    ]


def parent_example(doc="a"):
    return [
        chunk("parent-statement", 12, "母公司利润表\n| 项目 | 附注 | 本期 |\n| 营业收入 | 4 | 30 |", doc=doc),
        chunk("parent-note", 30, "十九、母公司财务报表主要项目注释\n4、营业收入和营业成本", doc=doc),
        chunk("parent-detail", 31, "| 项目 | 本期 |\n| 主营业务 | 30 |", doc=doc),
    ]


class ExtractionTests(unittest.TestCase):
    def test_numerals_and_account_aliases(self):
        for token, number in (("48", 48), ("（四十九）", 49), ("十七", 17), ("一百零二", 102),
                              ("(九百九十九)、", 999), ("一", 1), ("一百一十", 110),
                              ("", None), ("一百零十", None), ("九十九百", None), ("一千", None),
                              ("一年度", None), ("0", None)):
            with self.subTest(token=token):
                self.assertEqual(parse_chinese_numeral(token), number)
        for raw, label in (("一、 营业总收入 44", "营业收入"), ("营业收入一、", "营业收入"),
                           ("减：营业成本", "营业成本"),
                           ("其中：归母净利润（四）", "归属于上市公司股东的净利润"),
                           ("研发支出", "研发费用")):
            self.assertEqual(normalize_account_label(raw), label)

    def test_three_statement_to_note_formats(self):
        samples = [
            (inline_example(), 7, 44, 1.0),
            ([
                chunk("statement", 10, "合并利润表\n| 项目 | 附注五 | 本期金额 | 上期金额 |\n"
                      "| 其中：营业收入 | （四十九） | 300 | 280 |"),
                chunk("section", 15, "五、\n合并财务报表项目注释\n（一）\n货币资金"),
                chunk("subheading", 18, "财务报表附注\n一、离职后福利\n二、辞退福利"),
                chunk("note", 20, "财务报表附注\n（四十九）营业收入和营业成本"),
            ], 5, 49, 1.0),
            ([
                chunk("statement", 10, "合并利润表\n| 项目 | 附注 | 本期 | 上期 |\n"
                      "| 营业收入 |  | 300 | 280 |\n| 营业成本 |  | 230 | 215 |"),
                chunk("note", 20, "七、合并财务报表项目注释\n63、\n营业收入和营业成本"),
            ], 7, 63, 0.85),
        ]
        for chunks, section, note, weight in samples:
            with self.subTest(note=note):
                nodes, edges = extract_financial_graph(kb_version_id=VERSION, chunks=chunks)
                by_id = {node["node_id"]: node for node in nodes}
                row = next(node for node in nodes if node["node_type"] == "statement_item"
                           and node["canonical_key"] == "营业收入")
                references = [edge for edge in edges if edge["edge_type"] == "CITES_NOTE"
                              and edge["src_node_id"] == row["node_id"]]
                self.assertEqual(len(references), 1)
                edge, = references
                target = by_id[edge["dst_node_id"]]
                metadata = json.loads(target["metadata_json"])
                self.assertEqual((metadata["section_num"], metadata["note_num"], metadata["statement_scope"]),
                                 (section, note, "consolidated"))
                self.assertEqual(edge["weight"], weight)
                self.assertIn("营业收入", edge["evidence_quote"])
                for field, expected in (("kb_version_id", VERSION), ("doc_id", "a"), ("company", "车企a"),
                                        ("report_year", 2024), ("physical_page", 10),
                                        ("source_sha256", chunks[0]["source_sha256"]), ("chunk_id", "a:statement")):
                    self.assertEqual(row[field], expected)
                    self.assertEqual(edge[field], expected)

    def test_note_detail_boundaries_and_shared_heading(self):
        nodes, edges = extract_financial_graph(kb_version_id=VERSION, chunks=inline_example() + parent_example())
        notes = {node["chunk_id"]: node for node in nodes if node["node_type"] == "note_section"}
        self.assertEqual(set(notes), {"a:note", "a:next-note", "a:parent-note"})
        for anchor, details in (("a:note", {"a:detail", "a:explanation"}),
                                ("a:next-note", {"a:next-detail"}), ("a:parent-note", {"a:parent-detail"})):
            self.assertEqual({edge["chunk_id"] for edge in edges if edge["edge_type"] == "NOTE_DETAIL_CHUNK"
                              and edge["src_node_id"] == notes[anchor]["node_id"]}, details)

    def test_continued_main_statement_uses_structured_parent_annotation(self):
        chunks = [
            chunk("header", 10, "合并现金流量表"),
            chunk("continued", 11, "| 项目 | 附注 | 本期 | 上期 |\n"
                  "| 经营活动产生的现金流量净额 |  | 100 | 99 |"),
        ]
        nodes, _ = extract_financial_graph(kb_version_id=VERSION, chunks=chunks)
        statement, = [node for node in nodes if node["node_type"] == "statement_item"]
        self.assertEqual(statement["chunk_id"], "a:continued")
        self.assertEqual(json.loads(statement["metadata_json"])["statement_scope"], "consolidated")

    def test_unscoped_dot_heading_with_inline_table_has_detail_provenance(self):
        chunks = [
            chunk("statement", 10, "合并资产负债表\n| 项目 | 附注 | 本期 |\n| 货币资金 | 1 | 100 |"),
            chunk("note-and-table", 20, "1. 货币资金\n| 项目 | 金额 |\n| 银行存款 | 100 |"),
        ]
        nodes, edges = extract_financial_graph(kb_version_id=VERSION, chunks=chunks)
        note, = [node for node in nodes if node["node_type"] == "note_section"]
        self.assertEqual(json.loads(note["metadata_json"])["statement_scope"], "unspecified")
        detail, = [edge for edge in edges if edge["edge_type"] == "NOTE_DETAIL_CHUNK"]
        self.assertEqual((detail["chunk_id"], detail["physical_page"]), ("a:note-and-table", 20))
        self.assertEqual(detail["source_sha256"], chunks[1]["source_sha256"])
        self.assertIn("| 银行存款 | 100 |", detail["evidence_quote"])

    def test_same_note_number_isolated_by_section_document_and_scope(self):
        chunks = [
            chunk("group-statement", 10, "合并利润表\n| 项目 | 附注五 | 本期 |\n| 营业收入 | 4 | 100 |"),
            chunk("parent-statement", 11, "母公司利润表\n| 项目 | 附注十八 | 本期 |\n"
                  "| 营业收入 | 4 | 9 |\n| 研发费用 |  | 3 |"),
            chunk("group-note", 20, "五、合并财务报表主要项目注释\n4、营业收入"),
            chunk("group-detail", 22, "| 项目 | 金额 |\n| 主营业务 | 100 |"),
            chunk("another-section", 30, "七、研发支出\n1、研发支出"),
            chunk("parent-note", 40, "十八、母公司财务报表主要项目注释\n4、营业收入"),
            chunk("foreign-note", 20, "五、合并财务报表主要项目注释\n4、营业收入", doc="b"),
        ]
        nodes, edges = extract_financial_graph(kb_version_id=VERSION, chunks=chunks)
        indexed = {node["node_id"]: node for node in nodes}
        cites = {(edge["chunk_id"], indexed[edge["dst_node_id"]]["chunk_id"]) for edge in edges
                 if edge["edge_type"] == "CITES_NOTE"}
        self.assertEqual(cites, {("a:group-statement", "a:group-note"), ("a:parent-statement", "a:parent-note")})
        self.assertEqual({edge["chunk_id"] for edge in edges if edge["edge_type"] == "NOTE_DETAIL_CHUNK"},
                         {"a:group-detail"})

    def test_entity_headers_business_roles_and_noise(self):
        chunks = [
            chunk("entities", 4, "九、主要控股参股公司分析\n"
                  "|  | 公司名称 |  | 公司类型 | 主要业务 | 注册资本 |\n"
                  "|  | 新能源实业 |  | 参股公司 | 电池 | 200 |\n"
                  "|  | 联合动力 |  | 合营企业 | 电机 | 50 |\n"
                  "|  | 合计 |  |  |  | 250 |\n|  | 小计 |  |  |  | 0 |\n"
                  "|  | 单位：元 |  |  |  | 0 |\n|  | 123.45 |  | 整车 |  | 0 |\n|  |  |  |  |  | 0 |"),
            chunk("group", 25, "企业集团的构成\n| 持股比例 | 子公司名称 | 业务性质 |\n| 80% | 汽车科技 | 研发 |"),
            chunk("investee", 26, "| 注册资本 | 公司名称 | 业务性质 |\n| 100 | 光电科技 | 制造 |"),
            chunk("shifted", 27, "|  | 公司名称 |  | 公司类型 | 主要业务 |\n"
                  "| 星辰科技 |  |  | 子公司 | 电机 |"),
            chunk("full-name-header", 28, "企业集团的构成\n| 子公司全称 | 业务性质 | 持股比例(%) |\n"
                  "| 通过设立或投资等方式取得的重要子公司 |  | 直接 |\n"
                  "| 非同一控制下企业合并取得的子公司 |  | 直接 |\n"
                  "| 正弦动力 | 制造 | 100% |\n| 主要经营指标 |  |  |\n| 注册资本 |  |  |"),
        ]
        nodes, edges = extract_financial_graph(kb_version_id=VERSION, chunks=chunks)
        entities = {node["label"]: json.loads(node["metadata_json"]) for node in nodes
                    if node["node_type"] == "entity"}
        self.assertEqual(set(entities), {"新能源实业", "联合动力", "汽车科技", "光电科技", "星辰科技", "正弦动力"})
        self.assertEqual(entities["新能源实业"]["role"], "investee")
        self.assertEqual(entities["联合动力"]["role"], "joint_venture")
        self.assertEqual(entities["汽车科技"]["role"], "subsidiary")
        self.assertEqual(entities["汽车科技"]["business"], "研发")
        self.assertEqual(entities["光电科技"]["table_chunk_id"], "a:investee")
        relations = [edge for edge in edges if edge["edge_type"] == "HAS_ENTITY_RELATION"]
        self.assertEqual(len(relations), 6)
        self.assertTrue(all(edge["doc_id"] == "a" and "|" in edge["evidence_quote"] for edge in relations))


class StoreAndRetrievalTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.db = self.root / GRAPH_STORE_NAME
        self.chunks = inline_example() + parent_example() + inline_example("b") + [
            chunk("entities", 5, "| 子公司名称 | 持股比例 |\n| 同名科技 | 40% |", doc="a"),
            chunk("entities", 5, "| 子公司名称 | 持股比例 |\n| 同名科技 | 90% |\n| 外部科技 | 80% |", doc="b"),
        ]
        self.counts = build_graph_store(self.db, kb_version_id=VERSION, chunks=self.chunks)

    def test_round_trip_file_is_read_only_and_build_is_reproducible(self):
        self.assertEqual(verify_graph_store(self.db, kb_version_id=VERSION, chunks=self.chunks), self.counts)
        summary = read_graph_summary(self.db)
        self.assertEqual(summary["kb_version_id"], VERSION)
        self.assertEqual(summary["doc_count"], 2)
        self.assertEqual(summary["company_count"], 2)
        self.assertEqual(summary["years"], [2024])
        self.assertEqual(summary["node_types"], self.counts["node_types"])
        other = self.root / "copy.sqlite"
        relocated = [{**row, "source": "/nonexistent/relocated.pdf"} for row in self.chunks]
        self.assertEqual(build_graph_store(other, kb_version_id=VERSION, chunks=relocated), self.counts)
        self.assertEqual(self.db.read_bytes(), other.read_bytes())
        with self.assertRaises(FileExistsError):
            build_graph_store(self.db, kb_version_id=VERSION, chunks=self.chunks)
        with closing(connect_graph_store(self.db)) as connection:
            with self.assertRaises(sqlite3.OperationalError):
                connection.execute("DELETE FROM graph_nodes")

    def test_data_and_schema_tamper(self):
        for name, sql in (
            ("row", "UPDATE graph_nodes SET label = '篡改' WHERE node_type = 'company'"),
            ("column", "ALTER TABLE graph_edges ADD COLUMN hidden TEXT"),
            ("index", "DROP INDEX graph_nodes_doc"),
            ("version", "PRAGMA user_version = 9"),
        ):
            with self.subTest(name=name):
                path = self.root / f"{name}.sqlite"
                path.write_bytes(self.db.read_bytes())
                with closing(sqlite3.connect(path)) as connection, connection:
                    connection.execute(sql)
                with self.assertRaises(ValueError):
                    verify_graph_store(path, kb_version_id=VERSION, chunks=self.chunks)

    def test_activation_and_bounded_metric_and_note_paths(self):
        graph = GraphRetriever(self.db)
        self.assertEqual(graph.should_activate("毛利率", mode="off"), (False, []))
        self.assertEqual(graph.should_activate("营业收入", mode="on"), (True, ["explicit_on"]))
        self.assertEqual(graph.should_activate("营业收入是多少"), (False, []))
        for query in ("营业收入明细", "为什么变动", "毛利率", "roe", "控股情况", "同名科技"):
            self.assertTrue(graph.should_activate(query)[0], query)
        result = graph.expand("毛利率", seed_chunks=[], allowed_doc_ids={"a"}, max_chunks=10)
        self.assertEqual(result["hops_traversed"], 2)
        self.assertTrue(any(item["edge_types"] == ["METRIC_COMPONENT", "REPORTED_IN_ITEM"]
                            and item["chunk_id"] == "a:note" for item in result["candidate_chunks"]))
        self.assertIn("a:statement", {item["chunk_id"] for item in result["candidate_chunks"]})
        result = graph.expand("营业收入明细", seed_chunks=[self.chunks[0]], allowed_doc_ids={"a"}, max_chunks=12)
        detail = next(item for item in result["candidate_chunks"] if item["chunk_id"] == "a:detail")
        self.assertEqual(detail["edge_types"], ["CITES_NOTE", "NOTE_DETAIL_CHUNK"])
        self.assertEqual(detail["hop_count"], 2)
        self.assertEqual(detail["physical_page"], 20)
        self.assertIn("营业收入(p.10)", detail["path_summary"])
        self.assertNotIn("a:statement", {item["chunk_id"] for item in result["candidate_chunks"]})
        one_hop = graph.expand("营业收入明细", seed_chunks=[], allowed_doc_ids={"a"}, max_hops=1, max_chunks=1)
        self.assertEqual([item["chunk_id"] for item in one_hop["candidate_chunks"]], ["a:note"])
        self.assertEqual(one_hop["hops_traversed"], 1)
        self.assertEqual(result, graph.expand("营业收入明细", seed_chunks=[self.chunks[0]],
                                             allowed_doc_ids={"a"}, max_chunks=12))

    def test_doc_scope_isolation_applies_to_seeds_and_every_path_step(self):
        graph = GraphRetriever(self.db)
        for query in ("毛利率", "营业收入明细", "同名科技子公司"):
            result = graph.expand(query, seed_chunks=[self.chunks[0], self.chunks[10]],
                                  allowed_doc_ids={"a"}, max_chunks=25)
            self.assertTrue(result["candidate_chunks"])
            self.assertEqual(result["seed_chunk_ids"], ["a:statement"])
            self.assertEqual({item["doc_id"] for item in result["candidate_chunks"]}, {"a"})
            for path in result["paths"]:
                for item in (*path["edges"], *path["nodes"]):
                    self.assertIn(item["doc_id"], (None, "a"))
                    self.assertNotIn("a:parent-", item["chunk_id"] or "")
        denied = graph.expand("外部科技", seed_chunks=[self.chunks[10]], allowed_doc_ids={"a"})
        self.assertEqual(denied["candidate_chunks"], [])
        empty = graph.expand("同名科技子公司及毛利率", seed_chunks=self.chunks, allowed_doc_ids=set())
        self.assertEqual((empty["candidate_chunks"], empty["paths"], empty["seed_chunk_ids"], empty["hops_traversed"]),
                         ([], [], [], 0))
        parent = graph.expand("母公司营业收入明细", seed_chunks=self.chunks, allowed_doc_ids={"a"},
                              statement_scope="parent_explicit")
        self.assertFalse(parent["candidate_chunks"])  # All matching chunks were already seeded.
        parent = graph.expand("母公司营业收入明细", seed_chunks=[], allowed_doc_ids={"a"},
                              statement_scope="parent_explicit")
        self.assertEqual({item["chunk_id"] for item in parent["candidate_chunks"]},
                         {"a:parent-note", "a:parent-detail"})

    def test_invalid_cross_document_target_cannot_be_used_as_a_path(self):
        with closing(sqlite3.connect(self.db)) as connection, connection:
            foreign = connection.execute(
                "SELECT node_id FROM graph_nodes WHERE node_type='note_section' AND chunk_id='b:note'").fetchone()[0]
            connection.execute("UPDATE graph_edges SET dst_node_id=? WHERE edge_type='CITES_NOTE' AND chunk_id=?",
                               (foreign, "a:statement"))
        graph = GraphRetriever(self.db)
        for allowed in ({"a"}, {"a", "b"}, None):
            with self.subTest(allowed=allowed):
                result = graph.expand("营业收入", seed_chunks=[self.chunks[0]], allowed_doc_ids=allowed)
                self.assertEqual(result["candidate_chunks"], [])
                self.assertEqual(result["paths"], [])


class SnapshotAndCLITests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def test_snapshot_add_correct_deprecate_and_relocated_restore(self):
        kb = KnowledgeBase(self.root / "kb")
        self.assertEqual(kb.init(vector_backend="bm25")["status"], "published")
        original = kb.add(report_pdf(self.root / "original.pdf"), filing_date="2025-04-01")
        self.assertEqual(original["status"], "published", original)
        original_identity = read_index_identity(kb.root)
        graph = Path(original_identity["financial_graph_path"])
        counts = original_identity["financial_graph"]["counts"]
        self.assertEqual(original_identity["financial_graph"]["schema"], GRAPH_MANIFEST_SCHEMA)
        self.assertGreater(counts["node_types"]["statement_item"], 0)
        self.assertEqual(original_identity["artifact_sha256"][GRAPH_STORE_NAME], sha256(graph.read_bytes()).hexdigest())
        self.assertEqual(verify_snapshot_consistency(graph.parent)["financial_graph"], counts)

        corrected = kb.correct(report_pdf(self.root / "updated.pdf", revenue="140"),
                               supersedes_doc_id=original["doc_id"], filing_date="2025-08-15")
        self.assertEqual(corrected["status"], "published", corrected)
        corrected_identity = read_index_identity(kb.root)
        corrected_graph = Path(corrected_identity["financial_graph_path"])
        self.assertNotEqual(corrected_graph, graph)
        self.assertEqual(read_graph_summary(graph)["doc_count"], 1)
        self.assertEqual(read_graph_summary(corrected_graph)["doc_count"], 2)
        self.assertEqual(read_graph_summary(corrected_graph)["kb_version_id"], corrected["kb_version_id"])

        dropped = kb.deprecate(corrected["doc_id"], reason="公告撤回")
        self.assertEqual(dropped["status"], "published", dropped)
        dropped_identity = read_index_identity(kb.root)
        with closing(connect_graph_store(dropped_identity["financial_graph_path"])) as connection:
            for table in ("graph_nodes", "graph_edges"):
                self.assertEqual(connection.execute(f"SELECT COUNT(*) FROM {table} WHERE doc_id=?",
                                                    (corrected["doc_id"],)).fetchone()[0], 0)
        self.assertEqual(read_graph_summary(corrected_graph)["doc_count"], 2)

        backup = self.root / "backup"
        restored = self.root / "restored"
        self.assertEqual(backup_kb(kb.root, backup)["status"], "backed_up")
        self.assertEqual(restore_kb(backup, restored)["status"], "restored")
        for former in (original_identity, corrected_identity, dropped_identity):
            after = read_index_identity(restored, kb_version=former["kb_version_id"])
            self.assertEqual(Path(after["financial_graph_path"]).read_bytes(),
                             Path(former["financial_graph_path"]).read_bytes())
            self.assertEqual(verify_snapshot_consistency(after["snapshot_dir"])["financial_graph"],
                             former["financial_graph"]["counts"])
        relocated_identity = read_index_identity(restored)
        catalog = json.loads((Path(relocated_identity["snapshot_dir"]) / "catalog.json").read_text())
        self.assertEqual(Path(catalog[original["doc_id"]]["stored_pdf"]).parent, restored / "documents")

    def test_snapshot_hash_registration_and_counts_are_enforced(self):
        kb = KnowledgeBase(self.root / "kb")
        self.assertEqual(kb.init(vector_backend="bm25")["status"], "published")
        identity = read_index_identity(kb.root)
        path = Path(identity["financial_graph_path"])
        receipt = path.parent / "index_manifest.json"
        manifest = json.loads(receipt.read_text())
        original = manifest.pop("financial_graph")
        receipt.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "未经登记"):
            read_index_identity(kb.root)
        manifest["financial_graph"] = {**original, "counts": {}}
        receipt.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "图谱计数"):
            verify_snapshot_consistency(path.parent)
        manifest["financial_graph"] = original
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("UPDATE graph_nodes SET label='篡改' WHERE canonical_key='营业收入'")
        receipt.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "graph.sqlite"):
            read_index_identity(kb.root)
        manifest["artifact_sha256"][GRAPH_STORE_NAME] = sha256(path.read_bytes()).hexdigest()
        receipt.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "图谱与当前快照"):
            verify_snapshot_consistency(path.parent)

    def legacy_index(self):
        index = self.root / "index"
        index.mkdir()
        chunks = inline_example()
        (index / "chunks_meta.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in chunks), encoding="utf-8")
        (index / "bm25.pkl").write_bytes(b"legacy-bm25")
        hashes = {name: sha256((index / name).read_bytes()).hexdigest() for name in ("chunks_meta.jsonl", "bm25.pkl")}
        manifest = {"schema": "financial.bm25_index.v1", "status": "complete", "index_mode": "bm25",
                    "chunk_count": 7, "table_chunk_count": 4, "prose_chunk_count": 3, "artifact_sha256": hashes}
        (index / "index_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return index, chunks, manifest

    def test_legacy_identity_is_exact(self):
        index, _, manifest = self.legacy_index()
        receipt = index / "index_manifest.json"
        # Capture the pre-graph identity payload for this legacy fixture, including its temporary paths.
        expected = {
            "index_dir": str(index), "index_type": "flat", "manifest_path": str(receipt),
            "manifest_sha256": sha256(receipt.read_bytes()).hexdigest(), "schema": "financial.bm25_index.v1",
            "status": "complete", "model": "bm25_only", "backend": "none", "model_digest": None,
            "dimension": None, "chunk_count": 7, "fact_chunk_count": 0,
            "bm25_path": str(index / "bm25.pkl"), "artifact_sha256": manifest["artifact_sha256"],
            "recorded_artifacts_verified": True, "evidence_manifest_path": None, "evidence_manifest_sha256": None,
            "index_mode": "bm25", "table_chunk_count": 4, "prose_chunk_count": 3,
        }
        expected["identity_id"] = sha256(json.dumps(expected, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        self.assertEqual(read_index_identity(index), expected)

    def test_cli_builds_and_verifies_without_source_mutation(self):
        index, chunks, _ = self.legacy_index()
        before = {path.name: path.read_bytes() for path in index.iterdir()}
        output = self.root / "separate" / GRAPH_STORE_NAME
        command = [sys.executable, "-B", str(ROOT / "scripts/retrieval/build_graph_index.py"),
                   "--index-dir", str(index), "--kb-version", VERSION, "--json", "--output"]
        receipt = subprocess.run([*command, str(output)], capture_output=True, text=True, timeout=15)
        self.assertEqual(receipt.returncode, 0, receipt.stderr)
        summary = json.loads(receipt.stdout)
        self.assertEqual(summary["counts"], verify_graph_store(output, kb_version_id=VERSION, chunks=chunks))
        for denied in (output, index / "subdirectory" / GRAPH_STORE_NAME):
            rejected = subprocess.run([*command, str(denied)], capture_output=True, text=True, timeout=15)
            self.assertNotEqual(rejected.returncode, 0, rejected.stdout)
        self.assertEqual({path.name: path.read_bytes() for path in index.iterdir()}, before)
