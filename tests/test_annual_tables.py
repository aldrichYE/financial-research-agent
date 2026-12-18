"""Single-header annual native-segment rules; synthetic and frozen PDF fixtures.

Fixtures and retained temporary directories are never deleted. These tests do
not call Docling inference, embeddings, retrieval models, or generation models.
"""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
import uuid

import pypdfium2
from importlib.util import find_spec

if find_spec("docling_core") is None:
    raise unittest.SkipTest("Optional native tables require requirements-docling.txt")

from docling_core.types.doc.document import DoclingDocument, TableCell, TableData, ProvenanceItem
from docling_core.types.doc.base import BoundingBox, CoordOrigin, Size
from docling_core.types.doc.labels import DocItemLabel
from financial_report_rag.parsing import native_tables as n
from financial_report_rag.processing import table_facts as f
from financial_report_rag.retrieval.evidence import resolve_chunk_evidence


class AnnualRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=os.environ.get('FINANCIAL_RAG_TOKENIZER_DIR')
        if not path:raise unittest.SkipTest('Frozen tokenizer required')
        cls.tokenizer=n.load_tokenizer(path)
        cls.root=Path(tempfile.mkdtemp(prefix='financial_annual_rules_'))

    def fixture(self, *, matrix=None, omit_corner=True, mutation=None, extra_association=False, unit_text=None):
        matrix=matrix or [['项目','2025年','2024年','变动比例'],['员工数量（人）','120','100','20.00%']]
        doc=DoclingDocument(name='SYNTHETIC_ANNUAL_SOURCE')
        doc.add_page(page_no=1,size=Size(width=600,height=800))
        prov=ProvenanceItem(page_no=1,bbox=BoundingBox(l=0,t=790,r=580,b=600,coord_origin=CoordOrigin.BOTTOMLEFT),charspan=(0,0))
        header=doc.add_text(label=DocItemLabel.TEXT,text='示例公司2025年年度报告',prov=prov)
        title=doc.add_text(label=DocItemLabel.TEXT,text='员工情况',prov=prov)
        unit_source=doc.add_text(label=DocItemLabel.TEXT,text=unit_text,prov=prov) if unit_text else None
        cells=[TableCell(text=text,start_row_offset_idx=r,end_row_offset_idx=r+1,start_col_offset_idx=c,end_col_offset_idx=c+1,column_header=r==0)
               for r,row in enumerate(matrix) for c,text in enumerate(row) if not(omit_corner and r==c==0)]
        table=doc.add_table(data=TableData(num_rows=len(matrix),num_cols=4,table_cells=cells),prov=prov)
        if mutation:mutation(doc,table)
        directory=self.root/uuid.uuid4().hex; directory.mkdir()
        pdf_path=directory/'synthetic.pdf'; json_path=directory/'native.json'
        pdf=pypdfium2.PdfDocument.new(); page=pdf.new_page(600,800); page.close(); pdf.save(str(pdf_path)); pdf.close()
        json_path.write_text(json.dumps(doc.export_to_dict(),ensure_ascii=False))
        record=n.make_document_record(pdf_path,json_path,'synthetic-annual',company='示例公司',allowed_pages=[1])
        def assoc(kind,value,ref,quote,cell=None):
            return n.make_association(doc,record,table.self_ref,association_id=kind,kind=kind,value=value,source_ref=ref,source_quote=quote,cell_index=cell,reviewer='synthetic fixture author',note='Synthetic strict source association')
        assocs=[assoc('table_scope',n.ANNUAL_FAMILY,table.self_ref,matrix[1][0]),assoc('report_period','2025年年度报告',header.self_ref,'2025年年度报告'),assoc('title','员工情况',title.self_ref,'员工情况')]
        assocs[0]['logical_table_complete']=False
        for c,kind in enumerate(('current_period','prior_period','change_header'),1):
            indices=[i for i,cell in enumerate(table.data.table_cells) if cell.start_row_offset_idx==0 and cell.start_col_offset_idx==c]
            if indices:assocs.append(assoc(kind,matrix[0][c],table.self_ref,matrix[0][c],indices[0]))
        if omit_corner or not matrix[0][0]:
            corner=assoc('empty_header_corner','reviewed_empty',table.self_ref,matrix[0][1],0 if omit_corner else 1)
            corner['position']=[0,0]; assocs.append(corner)
        if extra_association:assocs.append(assoc('metric_period','2025年',header.self_ref,'2025年'))
        if unit_source:
            unit=assoc('row_unit',unit_text.removeprefix('单位：'),unit_source.self_ref,unit_text)
            unit['target_rows']=list(range(1,len(matrix))); assocs.append(unit)
        return doc,table,record,assocs

    def build(self,fixture,max_tokens=512):
        doc,table,record,assocs=fixture
        result=n.adapt_table(*fixture,self.tokenizer,max_tokens=max_tokens)
        self.assertEqual(result['status'],'accepted',result)
        proof=f.company_proof_from_association(doc,record,next(a for a in assocs if a['kind']=='report_period'))
        facts=f.build_facts(doc,table,record,assocs,company_proof=proof)
        chunks=[chunk for source in result['chunks'] for chunk in f.make_fact_chunks(facts,source,self.tokenizer,max_tokens)]
        return facts,chunks

    def test_main_shape_three_cells_and_explicit_prior_basis(self):
        fixture=self.fixture(); facts,chunks=self.build(fixture)
        self.assertEqual(len(facts),3); self.assertEqual(len(chunks),1)
        self.assertEqual([fact['metric_period'] for fact in facts],['2025年','2024年','2025年相对2024年'])
        self.assertEqual(facts[2]['comparison_basis']['value_raw'],'100')
        self.assertEqual(facts[0]['unit_dimension'],'person_count')
        self.assertEqual(chunks[0]['source_chunk_ref']['row_indices'],[1])
        self.assertFalse(chunks[0]['logical_table_complete'])
        resolver=n.EvidenceResolver([fixture[2]],self.tokenizer,{fixture[2]['doc_id']:{fixture[1].self_ref:fixture[3]}})
        result=resolve_chunk_evidence(chunks[0],resolver,None,4096)
        self.assertTrue(result['ok'],result); self.assertEqual(len(result['evidence']['facts']),3)

    def test_period_value_header_and_role_tampering_rejected_even_reidentified(self):
        facts,_=self.build(self.fixture())
        mutations=[lambda x:x['comparison_basis'].update(period='2023年'),
                   lambda x:x['comparison_basis'].update(value_raw='99'),
                   lambda x:x['comparison']['prior_header'].update(text='2023年'),
                   lambda x:x.update(fact_role='annual_value'),
                   lambda x:x.update(ratio_semantics='ordinary_ratio'),
                   lambda x:x['comparison']['prior_value_cell'].update(cell_index=999),
                   lambda x:x['comparison_basis'].update(unit_raw='%')]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                fact=copy.deepcopy(facts[2]); mutation(fact); fact['fact_id']=f.fact_identity(fact)
                with self.assertRaises(n.NativeTableError):f.require_releasable([fact])
        wrong=copy.deepcopy(facts[0]); wrong['metric_period']='2023年'; wrong['fact_id']=f.fact_identity(wrong)
        with self.assertRaises(n.NativeTableError):f.require_releasable([wrong])

    def test_missing_corner_requires_exact_review(self):
        fixture=self.fixture(); fixture[3][:]=[a for a in fixture[3] if a['kind']!='empty_header_corner']
        self.assertEqual(n.adapt_table(*fixture,self.tokenizer)['status'],'needs_review')

    def test_comparison_basis_unit_tampering_rejected_by_group_and_readback(self):
        fixture=self.fixture(); facts,chunks=self.build(fixture)
        wrong=copy.deepcopy(facts); wrong[2]['comparison_basis']['unit_raw']='元'
        wrong[2]['fact_id']=f.fact_identity(wrong[2])
        source=n.adapt_table(*fixture,self.tokenizer)['chunks'][0]
        with self.assertRaises(n.NativeTableError):f.make_fact_chunks(wrong,source,self.tokenizer)
        forged=copy.deepcopy(chunks[0]); forged['facts'][2]['comparison_basis']['unit_raw']='元'
        forged['facts'][2]['fact_id']=f.fact_identity(forged['facts'][2])
        forged['fact_ids']=[fact['fact_id'] for fact in forged['facts']]
        forged['chunk_ref']['fact_ids']=forged['fact_ids']
        text=f.render_sentences(forged['facts'])
        forged['embedding_text']=text
        forged['embedding_text_sha256']=n.text_hash(text)
        forged['chunk_ref']['embedding_text_sha256']=n.text_hash(text)
        resolver=n.EvidenceResolver([fixture[2]],self.tokenizer,{fixture[2]['doc_id']:{fixture[1].self_ref:fixture[3]}})
        self.assertFalse(resolve_chunk_evidence(forged,resolver,None,4096)['ok'])

    def test_invalid_numbers_missing_cells_and_merges_rejected(self):
        for value in ('','1,23','--','20%'):
            with self.subTest(value=value):
                fixture=self.fixture(matrix=[['项目','2025年','2024年','变动比例'],['员工数量（人）',value,'100','20%']])
                self.assertEqual(n.adapt_table(*fixture,self.tokenizer)['status'],'needs_review')
        for mutation in (lambda d,t:t.data.table_cells.pop(),lambda d,t:setattr(t.data.table_cells[-1],'row_span',2),lambda d,t:t.data.table_cells.append(copy.deepcopy(t.data.table_cells[-1]))):
            fixture=self.fixture(mutation=mutation)
            self.assertEqual(n.adapt_table(*fixture,self.tokenizer)['status'],'needs_review')

    def test_header_conflicts_multilevel_and_annual_ratio_rows_rejected(self):
        matrices=[ [['项目','2025年','2023年','变动比例'],['数量（人）','120','100','20%']],
                   [['项目','2025年第一季度','2024年','变动比例'],['数量（人）','120','100','20%']],
                   [['2025年','2025年','2024年','变动比例'],['数量（人）','120','100','20%']],
                   [['项目','2025年','2024年','变动比例'],['金额占收入比例（%）','6.97%','6.63%','0.34%']],
                   [['项目','2025年','2024年','变动比例'],['2025年数量（人）','120','100','20%']],
                   [['项目','2025年','2024年','变动比例'],['分层','本年','上年','变动'],['数量（人）','120','100','20%']] ]
        for matrix in matrices:
            with self.subTest(matrix=matrix):
                self.assertEqual(n.adapt_table(*self.fixture(matrix=matrix,omit_corner=False),self.tokenizer)['status'],'needs_review')
        self.assertEqual(n.adapt_table(*self.fixture(extra_association=True),self.tokenizer)['status'],'needs_review')

    def test_external_amount_units_and_compounds_preserve_strict_rules(self):
        for unit in ('万元','亿元'):
            facts,_=self.build(self.fixture(matrix=[['项目','2025年','2024年','同比增减'],['金额','120','100','20.00%']],unit_text='单位：'+unit,omit_corner=False))
            self.assertEqual(facts[0]['unit_raw'],unit)
        for unit in ('元/股','万元／人'):
            fixture=self.fixture(matrix=[['项目','2025年','2024年','变动比例'],['每单位金额（'+unit+'）','120','100','20%']],unit_text='单位：元')
            self.assertEqual(n.adapt_table(*fixture,self.tokenizer)['status'],'needs_review')

    def test_all_numeric_row_facts_are_atomic_under_budget(self):
        matrix=[['项目','2025年','2024年','同比增减']]+[[f'第{i}类员工数量（人）','120','100','20.00%'] for i in range(1,6)]
        fixture=self.fixture(matrix=matrix,omit_corner=False)
        facts,chunks=self.build(fixture)
        self.assertEqual(len(facts),15)
        self.assertEqual(sum(len(chunk['facts']) for chunk in chunks),15)
        self.assertTrue(all(len(chunk['facts'])%3==0 and chunk['token_count']<=512 for chunk in chunks))
        source=n.adapt_table(*fixture,self.tokenizer)['chunks'][0]
        with self.assertRaises(n.NativeTableError):f.make_fact_chunks(facts[1:],source,self.tokenizer)
        with self.assertRaises(n.NativeTableError):f.make_fact_chunks(facts,source,self.tokenizer,100)

    def test_mixed_registry_default_scope_uses_registered_hit_document(self):
        fixture=self.fixture(); _,chunks=self.build(fixture)
        other=dict(fixture[2],doc_id='other',split='temporal_holdout')
        resolver=n.EvidenceResolver([fixture[2],other],self.tokenizer,{fixture[2]['doc_id']:{fixture[1].self_ref:fixture[3]}})
        result=resolve_chunk_evidence(chunks[0],resolver,None,4096)
        self.assertTrue(result['ok'],result)
        self.assertEqual(result['evidence']['scope']['doc_ids'],[fixture[2]['doc_id']])
        badscope={'doc_ids':[fixture[2]['doc_id']],'split':'temporal_holdout','allowed_pages':[1],'mode':'table'}
        self.assertFalse(resolve_chunk_evidence(chunks[0],resolver,badscope,4096)['ok'])
        forged=copy.deepcopy(chunks[0]); forged['source_chunk_ref']['split']='temporal_holdout'
        self.assertFalse(resolve_chunk_evidence(forged,resolver,None,4096)['ok'])


class RealAnnualNativeSources(unittest.TestCase):
    def test_main_development_native_segment_all_three_facts(self):
        path=os.environ.get('FINANCIAL_RAG_ANNUAL_MAIN_MANIFEST')
        if not path:self.skipTest('Set real annual main manifest; no model calls')
        from financial_report_rag.processing.table_pipeline import load_manifest,build_native_tables
        manifest=load_manifest(path)
        result=build_native_tables(manifest)
        facts=[fact for fact in result['facts'] if fact.get('table_family')==n.ANNUAL_FAMILY]
        self.assertEqual(len(facts),3)
        self.assertEqual([fact['value_raw'] for fact in facts],['121,598','102,844','18.24%'])
        chunks=[chunk for chunk in result['chunks'] if chunk.get('table_family')==n.ANNUAL_FAMILY]
        self.assertEqual(len(chunks),1)
        self.assertEqual(chunks[0]['source_chunk_ref']['excluded_native_refs'],['#/tables/33'])
        self.assertEqual([fact['source']['column_index'] for fact in facts],[1,2,3])
        resolver=n.EvidenceResolver(manifest['documents'],n.load_tokenizer(manifest['tokenizer_path']),manifest['associations'])
        evidence=resolve_chunk_evidence(chunks[0],resolver,None,4096)
        self.assertTrue(evidence['ok'],evidence)
        self.assertEqual(len(evidence['evidence']['facts']),3)
