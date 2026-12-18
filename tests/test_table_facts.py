"""Strict fact regressions; real frozen source tests are labelled separately."""
from __future__ import annotations
import copy
import importlib
import json
import os
from pathlib import Path
import sys
import unittest
import uuid
import tempfile
from decimal import Decimal
import pypdfium2
from importlib.util import find_spec

if find_spec("docling_core") is None:
    raise unittest.SkipTest("Optional native tables require requirements-docling.txt")

from docling_core.types.doc.document import DoclingDocument, TableCell, TableData, ProvenanceItem
from docling_core.types.doc.base import BoundingBox, CoordOrigin, Size
from docling_core.types.doc.labels import DocItemLabel

from financial_report_rag.parsing import native_tables as m
from financial_report_rag.processing import table_facts

class SyntheticFixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tokenizer_path = os.environ.get("FINANCIAL_RAG_TOKENIZER_DIR")
        if not tokenizer_path:
            raise unittest.SkipTest("Set FINANCIAL_RAG_TOKENIZER_DIR for frozen real tokenizer tests")
        cls.tokenizer = m.load_tokenizer(tokenizer_path)
        cls.root = Path(tempfile.mkdtemp(prefix="financial_fact_test_"))

    def fixture(self, pairs=None, unit='万元', company='示例公司', header=None):
        pairs = pairs if pairs is not None else [('金额（元）','12,345.00'), ('销售金额占年度销售总额比例','18.12%'), ('关联方销售额占年度销售总额比例','0.00%')]
        doc = DoclingDocument(name='SYNTHETIC_NATIVE_FIXTURE')
        doc.add_page(page_no=1,size=Size(width=600,height=800))
        prov = ProvenanceItem(page_no=1,bbox=BoundingBox(l=0,t=790,r=580,b=600,coord_origin=CoordOrigin.BOTTOMLEFT),charspan=(0,0))
        source = doc.add_text(label=DocItemLabel.TEXT,text=header or f'{company}2025年年度报告；本表为2025年度；金额单位：{unit}',prov=prov)
        cells = [TableCell(text=value,start_row_offset_idx=r,end_row_offset_idx=r+1,start_col_offset_idx=c,end_col_offset_idx=c+1,column_header=r==0 and c==1) for r,pair in enumerate(pairs) for c,value in enumerate(pair)]
        table = doc.add_table(data=TableData(num_rows=len(pairs),num_cols=2,table_cells=cells),prov=prov)
        directory = self.root / uuid.uuid4().hex; directory.mkdir()
        pdf_path, json_path = directory/'synthetic.pdf', directory/'native.json'
        pdf = pypdfium2.PdfDocument.new(); page=pdf.new_page(600,800); page.close(); pdf.save(str(pdf_path)); pdf.close()
        json_path.write_text(json.dumps(doc.export_to_dict(),ensure_ascii=False),encoding='utf-8')
        record=m.make_document_record(pdf_path,json_path,'synthetic-native',company=company,allowed_pages=[1])
        def association(ident,kind,value,quote,ref):
            return m.make_association(doc,record,table.self_ref,association_id=ident,kind=kind,value=value,source_ref=ref,source_quote=quote,reviewer='synthetic fixture author',note='Synthetic explicit relationship; not real financial evidence')
        assocs=[association('scope','table_scope','standalone_simple_key_value',pairs[0][0],table.self_ref),association('report','report_period','2025年年度报告','2025年年度报告',source.self_ref),association('metric','metric_period','2025年度','本表为2025年度',source.self_ref)]
        return doc,table,record,assocs

    def adapt(self, fixture):
        return m.adapt_simple_table(*fixture,self.tokenizer)

class AdapterRegressionTests(SyntheticFixtures):
    def test_compound_source_units_cannot_downgrade_components(self):
        for unit in ('元/股','元／股','万元/人','元 / 股','元 ／ 股','万元 / 人'):
            for declared in unit.replace('／','/').replace(' ','').split('/'):
                for quote in ('金额单位：'+unit, declared):
                    with self.subTest(unit=unit,declared=declared,quote=quote):
                        f=self.fixture([('指标','1.15'),('另一个金额（元）','0')],unit=unit)
                        f[3].append(m.make_association(f[0],f[2],f[1].self_ref,association_id='unit',kind='row_unit',value=declared,source_ref='#/texts/0',source_quote=quote,reviewer='synthetic',note='Unsupported compound must never become a component unit',target_rows=[0]))
                        self.assertEqual(self.adapt(f)['status'],'needs_review')

    def test_compound_label_unit_cannot_be_overridden_by_separate_unit(self):
        for unit in ('元/股','元／股','万元/人','元 / 股','元 ／ 股','万元 / 人'):
            with self.subTest(unit=unit):
                f=self.fixture([(f'每股收益（{unit}）','1.15'),('另一个金额（元）','0')],unit='元')
                f[3].append(m.make_association(f[0],f[2],f[1].self_ref,association_id='unit',kind='row_unit',value='元',source_ref='#/texts/0',source_quote='金额单位：元',reviewer='synthetic',note='Separate source unit cannot override unsupported explicit row unit',target_rows=[0]))
                self.assertEqual(self.adapt(f)['status'],'needs_review')

    def test_complete_scoped_units_cannot_match_yuan_substring(self):
        for explicit in ('万元','亿元'):
            with self.subTest(unit=explicit):
                f=self.fixture([('金额','100'),('另一个金额（元）','0')],unit=explicit)
                f[3].append(m.make_association(f[0],f[2],f[1].self_ref,association_id='unit',kind='row_unit',value='元',source_ref='#/texts/0',source_quote='金额单位：'+explicit,reviewer='synthetic',note='Deliberately wrong substring binding',target_rows=[0]))
                self.assertEqual(self.adapt(f)['status'],'needs_review')

    def test_malformed_commas_rejected(self):
        for value in ('1,23','1,,000','12,34,567','1，234,567','1,000,'):
            with self.subTest(value=value):
                self.assertEqual(self.adapt(self.fixture([('金额（元）',value),('金额2（元）','0')]))['status'],'needs_review')

    def test_short_quote_cannot_hide_larger_source_unit(self):
        f=self.fixture([('金额','100'),('另一个金额（元）','0')],unit='万元')
        f[3].append(m.make_association(f[0],f[2],f[1].self_ref,association_id='unit',kind='row_unit',value='元',source_ref='#/texts/0',source_quote='元',reviewer='synthetic',note='Deliberately cut unit substring',target_rows=[0]))
        self.assertEqual(self.adapt(f)['status'],'needs_review')

    def test_conflicting_units_in_scoped_quote_fail(self):
        f=self.fixture([('金额','100'),('另一个金额（元）','0')],unit='万元；或元')
        f[3].append(m.make_association(f[0],f[2],f[1].self_ref,association_id='unit',kind='row_unit',value='元',source_ref='#/texts/0',source_quote='金额单位：万元；或元',reviewer='synthetic',note='Conflicting quote must not choose one',target_rows=[0]))
        self.assertEqual(self.adapt(f)['status'],'needs_review')

    def test_whole_unit_pp_and_percentage_are_distinct(self):
        self.assertEqual(self.adapt(self.fixture([('变动（百分点）','3.0'),('金额（元）','0')]))['status'],'accepted')
        self.assertEqual(self.adapt(self.fixture([('销售额占总额比例（百分比）','3.0%'),('金额（元）','0')]))['status'],'accepted')

    def test_amount_digits_are_not_years(self):
        result=self.adapt(self.fixture([('金额（元）','20242025.00'),('金额2（元）','0')]))
        self.assertEqual(result['status'],'accepted',result)

    def test_crossrow_years_and_metric_mismatch_remain_rejected(self):
        for pairs in ([('2024年金额（元）','100'),('2025年金额（元）','200')],[('2024年金额（元）','100'),('2024年金额2（元）','200')]):
            self.assertEqual(self.adapt(self.fixture(pairs))['status'],'needs_review')

    def test_percentage_points_never_percent(self):
        result=self.adapt(self.fixture([('变动（百分点）','3.0%'),('金额（元）','0')]))
        self.assertEqual(result['status'],'needs_review',result)

class FactContractTests(SyntheticFixtures):
    def setUp(self):
        self.facts=table_facts

    def build(self,f):
        proof=self.facts.company_proof_from_association(f[0],f[2],f[3][1])
        return self.facts.build_facts(*f,company_proof=proof)

    def test_raw_zero_and_decimal_semantics(self):
        values=[('0.00%',Decimal('0.00')),('0',Decimal('0')),('-1,234.00',Decimal('-1234.00')),('20242025.00',Decimal('20242025.00'))]
        for raw,expected in values:
            value=self.facts.parse_value(raw)
            self.assertEqual(value['value_raw'],raw)
            self.assertEqual(value['value_status'],'valid')
            self.assertIsInstance(value['value_decimal'],Decimal)
            self.assertEqual(value['value_decimal'],expected)
        for raw in ('','1,23','1,,000','NaN','12abc'):
            value=self.facts.parse_value(raw)
            self.assertIsNone(value['value_decimal'])
            self.assertNotEqual(value['value_status'],'valid')

    def test_unit_scale_currency_and_percent_point_distinct(self):
        for raw,scale,currency in [('元','1',None),('万元','10000',None),('亿元','100000000',None),('人民币元','1','CNY')]:
            unit=self.facts.unit_semantics(raw)
            self.assertEqual(unit['unit_scale'],scale)
            self.assertEqual(unit['currency'],currency)
        self.assertNotEqual(self.facts.unit_semantics('%')['unit_dimension'],self.facts.unit_semantics('百分点')['unit_dimension'])

    def test_facts_are_complete_and_source_bound(self):
        f=self.fixture(); facts=self.build(f)
        self.assertEqual(len(facts),3)
        self.assertEqual(facts[2]['value_raw'],'0.00%')
        self.assertEqual(facts[2]['denominator'],'年度销售总额')
        self.assertTrue(all(x['semantic_status']=='complete' and x['missing_fields']==[] for x in facts))
        self.assertEqual([x['fact_id'] for x in self.build(f)],[x['fact_id'] for x in facts])
        other=self.fixture([('金额（元）','12,346.00'),('销售金额占年度销售总额比例','18.12%'),('关联方销售额占年度销售总额比例','0.00%')])
        self.assertNotEqual(self.build(other)[0]['fact_id'],facts[0]['fact_id'])
        f[0].tables[0].data.table_cells[1].text='999'
        with self.assertRaises(m.D2Error): self.build(f)

    def test_missing_company_and_period_block_release(self):
        f=self.fixture()
        facts=self.facts.build_facts(*f,company_proof=None)
        self.assertIn('company',facts[0]['missing_fields'])
        with self.assertRaises(m.D2Error): self.facts.require_releasable(facts)
        f[3][:]=[a for a in f[3] if a['kind']!='metric_period']
        with self.assertRaises(m.D2Error): self.build(f)

    def test_fact_chunks_hold_exact_native_rows_and_budget(self):
        f=self.fixture(); facts=self.build(f); native=self.adapt(f)['chunks'][0]
        chunks=self.facts.make_fact_chunks(facts,native,self.tokenizer)
        self.assertEqual(len(chunks),1)
        chunk=chunks[0]
        self.assertEqual(chunk['fact_ids'],[x['fact_id'] for x in facts])
        self.assertEqual(chunk['bm25_text'],native['bm25_text'])
        self.assertEqual(chunk['source_chunk_ref'],native['chunk_ref'])
        self.assertEqual(chunk['facts'],self.facts._json_ready(facts))
        for fact in facts:
            self.assertIn(fact['metric_label_raw'],chunk['embedding_text'])
            self.assertIn(fact['value_raw'],chunk['embedding_text'])
            if fact['denominator']:self.assertIn(fact['denominator'],chunk['embedding_text'])
        self.assertLessEqual(chunk['token_count'],512)
        with self.assertRaises(m.D2Error):self.facts.make_fact_chunks(facts,native,self.tokenizer,max_tokens=1)

    def test_whole_fact_row_groups_roundtrip_native_source(self):
        f=self.fixture([(f'第{i}项独立金额（元）',str(i)+'.00') for i in range(40)])
        facts=self.build(f)
        native_chunks=self.adapt(f)['chunks']
        chunks=[c for native in native_chunks for c in self.facts.make_fact_chunks(facts,native,self.tokenizer)]
        self.assertGreater(len(chunks),1)
        self.assertEqual([fact_id for c in chunks for fact_id in c['fact_ids']],[x['fact_id'] for x in facts])
        resolver=m.EvidenceResolver([f[2]],self.tokenizer,{f[2]['doc_id']:{f[1].self_ref:f[3]}})
        scope={'doc_ids':[f[2]['doc_id']],'split':'development','allowed_pages':[1],'mode':'rows'}
        for c in chunks:
            result=resolver.resolve_evidence(c['source_chunk_ref'],scope,512)
            self.assertTrue(result['ok'],result)
            self.assertEqual(result['evidence']['chunk_ref']['row_indices'],[x['source']['row_index'] for x in c['facts']])
            self.assertLessEqual(c['token_count'],512)

    def test_fact_chunk_rejects_changed_source_or_membership(self):
        f=self.fixture(); facts=self.build(f); native=self.adapt(f)['chunks'][0]
        with self.assertRaises(m.D2Error):self.facts.make_fact_chunks(facts[:-1],native,self.tokenizer)
        changed=copy.deepcopy(native)
        changed['chunk_ref']['cells'][0]['cell_sha256'][1]='wrong'
        with self.assertRaises(m.D2Error):self.facts.make_fact_chunks(facts,changed,self.tokenizer)

    def test_recomputed_identity_does_not_approve_inconsistent_unit_or_value(self):
        facts=self.build(self.fixture())
        for field,value in [('unit_scale','10000'),('value_decimal','42'),('value_raw','42')]:
            with self.subTest(field=field):
                changed=copy.deepcopy(facts)
                changed[0][field]=value
                changed[0]['fact_id']=self.facts.fact_identity(changed[0])
                with self.assertRaises(m.D2Error):self.facts.require_releasable(changed)

class RealArtifactsTests(unittest.TestCase):
    def test_two_frozen_tables_have_six_source_verified_facts(self):
        fixture=Path(__file__).parent/'fixtures/byd_2025_native_tables.json'
        inputs=json.loads(fixture.read_text())
        record=inputs['record']
        if os.environ.get('FINANCIAL_RAG_NATIVE_MANIFEST'):
            manifest=json.loads(Path(os.environ['FINANCIAL_RAG_NATIVE_MANIFEST']).read_text())
            record=next(r for r in manifest['documents'] if r['doc_id']==record['doc_id'])
            inputs['associations']=manifest['associations'][record['doc_id']]
        if not all(Path(record[k]).is_file() for k in ('pdf_path','json_path')):
            self.skipTest('Frozen real PDF/native JSON unavailable; synthetic tests are not real acceptance')
        path=os.environ.get('FINANCIAL_RAG_TOKENIZER_DIR')
        if not path:self.skipTest('Set FINANCIAL_RAG_TOKENIZER_DIR')
        tokenizer=m.load_tokenizer(path)
        doc=DoclingDocument.load_from_json(record['json_path'],allow_local_images=False)
        facts=[];chunks=[]
        for ref in inputs['table_refs']:
            table=m._resolve(doc,ref)
            aa=inputs['associations'][ref]
            proof=table_facts.company_proof_from_association(doc,record,next(a for a in aa if a['kind']=='report_period'))
            fs=table_facts.build_facts(doc,table,record,aa,company_proof=proof)
            result=m.adapt_simple_table(doc,table,record,aa,tokenizer)
            self.assertEqual(result['status'],'accepted',result)
            facts.extend(fs)
            chunks.extend(c for source in result['chunks'] for c in table_facts.make_fact_chunks(fs,source,tokenizer))
        self.assertEqual(len(facts),6)
        self.assertEqual(len(chunks),2)
        self.assertEqual([x['value_raw'] for x in facts],inputs['expected_values'])
        self.assertEqual({x['company'] for x in facts},{'比亚迪股份有限公司'})
        self.assertEqual({x['metric_period'] for x in facts},{'2025年度'})
        self.assertTrue(all(x['semantic_status']=='complete' for x in facts))
        resolver=m.EvidenceResolver([record],tokenizer,{record['doc_id']:inputs['associations']})
        scope={'doc_ids':[record['doc_id']],'split':record['split'],'allowed_pages':record['allowed_pages'],'mode':'table'}
        for chunk in chunks:
            resolved=resolver.resolve_evidence(chunk['source_chunk_ref'],scope,512)
            self.assertTrue(resolved['ok'],resolved)
            self.assertEqual(resolved['evidence']['chunk_ref']['row_indices'],[0,1,2])

if __name__=='__main__': unittest.main(verbosity=2)
