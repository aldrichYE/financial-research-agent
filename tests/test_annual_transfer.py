"""Frozen-rule transfer on a second real native table, with no model inference."""
import json
import os
from pathlib import Path
import unittest
from importlib.util import find_spec

if find_spec("docling_core") is None:
    raise unittest.SkipTest("Optional native tables require requirements-docling.txt")

from docling_core.types.doc.document import DoclingDocument
from financial_report_rag.parsing import native_tables as n
from financial_report_rag.processing import table_facts as f
from financial_report_rag.processing.table_pipeline import load_manifest
from financial_report_rag.retrieval.evidence import resolve_chunk_evidence


class RealAnnualTransfer(unittest.TestCase):
    def test_all_thirty_native_numeric_cells_and_full_readback(self):
        path=os.environ.get('FINANCIAL_RAG_ANNUAL_TRANSFER_MANIFEST')
        if not path:self.skipTest('Set frozen annual transfer manifest; no model calls')
        fixture=json.loads((Path(__file__).parent/'fixtures'/'byd_annual_transfer_cells.json').read_text())
        manifest=load_manifest(path)
        record=next(r for r in manifest['documents'] if r['doc_id']==fixture['doc_id'])
        doc=DoclingDocument.load_from_json(record['json_path'],allow_local_images=False)
        table=n._resolve(doc,fixture['table_ref'])
        assocs=manifest['associations'][record['doc_id']][table.self_ref]
        tokenizer=n.load_tokenizer(manifest['tokenizer_path'])
        adapted=n.adapt_table(doc,table,record,assocs,tokenizer)
        self.assertEqual(adapted['status'],'accepted',adapted)
        proof=f.company_proof_from_association(doc,record,next(a for a in assocs if a['kind']=='report_period'))
        facts=f.build_facts(doc,table,record,assocs,company_proof=proof)
        self.assertEqual(len(facts),30)
        self.assertEqual([(fact['source']['row_index'],fact['source']['column_index'],fact['metric_label_raw'],fact['value_raw']) for fact in facts],
                         [tuple(cell) for cell in fixture['numeric_cells']])
        chunks=[chunk for source in adapted['chunks'] for chunk in f.make_fact_chunks(facts,source,tokenizer)]
        self.assertEqual([fact['fact_id'] for chunk in chunks for fact in chunk['facts']],[fact['fact_id'] for fact in facts])
        self.assertTrue(all(chunk['token_count']<=512 and len(chunk['facts'])%3==0 for chunk in chunks))
        for fact in facts:
            self.assertEqual(fact['value_raw'],table.data.table_cells[fact['source']['value_cell']['cell_index']].text)
            self.assertEqual(fact['metric_period'],{1:'2025年',2:'2024年',3:'2025年相对2024年'}[fact['source']['column_index']])
            self.assertEqual(fact['unit_raw'],'元' if fact['source']['column_index']<3 else '%')
        resolver=n.EvidenceResolver(manifest['documents'],tokenizer,manifest['associations'])
        evidence=resolve_chunk_evidence(chunks[0],resolver,None,4096)
        self.assertTrue(evidence['ok'],evidence)
        self.assertEqual(evidence['evidence']['fact_ids'],[fact['fact_id'] for fact in facts])
        self.assertEqual(evidence['evidence']['chunk_ref']['row_indices'],list(range(1,11)))
        self.assertFalse(evidence['evidence']['chunk_ref']['logical_table_complete'])
        self.assertLessEqual(evidence['evidence']['tokens'],4096)
        scope={'doc_ids':[record['doc_id']],'split':record['split'],'allowed_pages':record['allowed_pages'],'mode':'rows'}
        rows=resolve_chunk_evidence(chunks[0],resolver,scope,512)
        self.assertTrue(rows['ok'],rows)
        self.assertEqual(rows['evidence']['fact_ids'],chunks[0]['fact_ids'])
        self.assertFalse(resolve_chunk_evidence(chunks[0],resolver,None,100)['ok'])
