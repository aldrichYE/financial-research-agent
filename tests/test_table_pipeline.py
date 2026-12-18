"""Mainline ingestion tests; synthetic/real-cache/CLI scopes are explicit.

No generated fixture cleanup is performed. These tests make no model requests.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from importlib.util import find_spec

if find_spec("docling_core") is None:
    raise unittest.SkipTest("Optional native ingestion requires requirements-docling.txt")

import test_native_tables as synthetic
from financial_report_rag.parsing import native_tables as native
from financial_report_rag.processing.table_pipeline import (
    build_native_tables, ingest_manifest, load_manifest, native_pages,
)
from financial_report_rag.processing.chunker import chunk_pages


class NativeIngestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path=os.environ.get('FINANCIAL_RAG_TOKENIZER_DIR')
        if not path:raise unittest.SkipTest('Set FINANCIAL_RAG_TOKENIZER_DIR')
        cls.tokenizer_path=str(Path(path).resolve())
        cls.tokenizer=native.load_tokenizer(path)
        cls.fixture_root=Path(tempfile.mkdtemp(prefix='financial_pipeline_test_'))

    def fixture(self, *args, **kwargs):
        return synthetic.NativeTableAdapterTests.fixture(self, *args, **kwargs)

    def manifest(self, fixture, *, associations=True):
        doc,table,record,aa=fixture
        return {'schema':'financial.native_ingestion.v1','documents':[record],
                'associations':{record['doc_id']:{table.self_ref:aa}} if associations else {},
                'tokenizer_path':self.tokenizer_path,'max_tokens':512}

    def write_manifest(self, value):
        directory=Path(tempfile.mkdtemp(prefix='financial_ingest_manifest_'))
        path=directory/'manifest.json'
        path.write_text(json.dumps(value,ensure_ascii=False),encoding='utf-8')
        return path

    def test_missing_associations_quarantine_and_prose_does_not_flatten_table(self):
        f=self.fixture()
        result=build_native_tables(self.manifest(f,associations=False))
        self.assertEqual(result['chunks'],[])
        self.assertEqual(result['facts'],[])
        self.assertEqual(result['reviews'][0]['reasons'][0]['code'],'source_associations_required')
        prose=list(native_pages(f[2]))
        self.assertTrue(all(page['tables']==[] for page in prose))
        self.assertIn('示例公司2025年年度报告',prose[0]['text'])
        self.assertNotIn('12,345.00','\n'.join(page['text'] for page in prose))
        built=list(chunk_pages(prose,512,100))
        self.assertTrue(built)
        self.assertTrue(all(not c['has_table'] for c in built))

    def test_blank_fact_blocks_entire_table_without_zero_or_prose_fallback(self):
        f=self.fixture([('金额（元）',''),('销售额占总额比例','0.00%')])
        result=build_native_tables(self.manifest(f))
        self.assertEqual(result['chunks'],[])
        self.assertEqual(result['facts'],[])
        self.assertEqual(result['reviews'][0]['reasons'][0]['code'],'incomplete_fact')
        self.assertNotIn('0.00%','\n'.join(page['text'] for page in native_pages(f[2])))

    def test_unsupported_actual_header_is_review_not_fact_or_prose(self):
        f=self.fixture([('项目','金额'),('收入（元）','123456')])
        result=build_native_tables(self.manifest(f))
        self.assertEqual(result['chunks'],[])
        self.assertEqual(result['reviews'][0]['reasons'][0]['code'],'non_numeric_or_header_requires_review')
        self.assertNotIn('123456','\n'.join(page['text'] for page in native_pages(f[2])))

    def test_changed_native_source_fails_before_ingestion(self):
        f=self.fixture()
        path=Path(f[2]['json_path'])
        path.write_text(path.read_text()+'\n')
        with self.assertRaises(native.NativeTableError):build_native_tables(self.manifest(f))
        with self.assertRaises(native.NativeTableError):list(native_pages(f[2]))

    def test_base_chunks_preserved_and_existing_prose_chunker_used(self):
        f=self.fixture();manifest=self.manifest(f)
        path=self.write_manifest(manifest)
        base={'chunk_id':'legacy-B','doc_id':'old','pages':[1],
              'text':'原文','embedding_text':'来源公司：旧公司\n原文'}
        result=ingest_manifest(path,base_chunks=[base],include_prose=True)
        self.assertEqual(result['chunks'][0],base)
        expected=list(chunk_pages(native_pages(f[2]),512,100))
        self.assertEqual(result['chunks'][1:1+len(expected)],expected)
        added=[c for c in result['chunks'] if c.get('chunk_type')=='table_fact']
        self.assertEqual(len(added),1)
        self.assertEqual(len(added[0]['facts']),3)
        self.assertEqual(added[0]['metadata']['table_strategy'],'native_facts')

    def test_company_missing_review_and_no_source_association_guess(self):
        f=self.fixture()
        f[2]['company']=''
        result=build_native_tables(self.manifest(f))
        self.assertEqual(result['chunks'],[])
        self.assertEqual(result['reviews'][0]['reasons'][0]['code'],'incomplete_fact')

    def test_formal_build_cli_writes_chunks_facts_and_reviews(self):
        f=self.fixture();path=self.write_manifest(self.manifest(f))
        output=path.parent/'chunks.jsonl'
        root=Path(__file__).resolve().parents[1]
        command=[sys.executable,'-B',str(root/'scripts/processing/build_chunks.py'),
                 '--table-strategy','native_facts','--native-manifest',str(path),
                 '--output',str(output)]
        process=subprocess.run(command,cwd=root,text=True,capture_output=True)
        self.assertEqual(process.returncode,0,process.stderr)
        chunks=[json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual(sum(c.get('chunk_type')=='table_fact' for c in chunks),1)
        self.assertEqual(len(json.loads((path.parent/'facts.json').read_text())),3)
        self.assertEqual(json.loads((path.parent/'table_reviews.json').read_text()),[])
        original=output.read_bytes()
        repeat=subprocess.run(command,cwd=root,text=True,capture_output=True)
        self.assertNotEqual(repeat.returncode,0)
        self.assertEqual(output.read_bytes(),original)

    def test_cached_parse_cli_runs_without_legacy_pdf_dependency_and_preserves_output(self):
        f=self.fixture();path=self.write_manifest(self.manifest(f))
        output=path.parent/'native_pages.jsonl'
        root=Path(__file__).resolve().parents[1]
        command=[sys.executable,'-B',str(root/'scripts/data/parse_pdfs.py'),
                 '--native-manifest',str(path),'--output',str(output)]
        process=subprocess.run(command,cwd=root,text=True,capture_output=True)
        self.assertEqual(process.returncode,0,process.stderr)
        pages=[json.loads(line) for line in output.read_text().splitlines()]
        self.assertEqual([page['page'] for page in pages],[1,2])
        self.assertTrue(all(page['tables']==[] for page in pages))
        original=output.read_bytes()
        repeat=subprocess.run(command,cwd=root,text=True,capture_output=True)
        self.assertNotEqual(repeat.returncode,0)
        self.assertEqual(output.read_bytes(),original)

    def test_existing_native_parse_stops_before_loading_model_assets(self):
        from financial_report_rag.parsing.docling_parser import parse_native_pdf
        f=self.fixture()
        original=Path(f[2]['json_path']).read_bytes()
        with self.assertRaises(FileExistsError):
            parse_native_pdf(f[2]['pdf_path'],f[2]['json_path'],'test',artifacts_path='/nonexistent-assets')
        self.assertEqual(Path(f[2]['json_path']).read_bytes(),original)

    @unittest.skipUnless(find_spec("docling"), "Requires full Docling parser")
    def test_parser_configuration_uses_validated_local_assets_and_no_remote_services(self):
        from financial_report_rag.parsing.docling_parser import configure_native_parser, LAYOUT_REVISION
        options=configure_native_parser(Path(self.tokenizer_path).parent)
        self.assertEqual(options.layout_options.model_spec.revision,LAYOUT_REVISION)
        self.assertFalse(options.enable_remote_services)
        self.assertFalse(options.allow_external_plugins)
        self.assertFalse(options.do_ocr)
        self.assertTrue(options.table_structure_options.do_cell_matching)
        self.assertEqual(options.accelerator_options.num_threads,4)


class RealCachedIngestionTests(unittest.TestCase):
    def test_formal_manifest_accepts_real_customer_supplier_six_facts(self):
        path=os.environ.get('FINANCIAL_RAG_NATIVE_MANIFEST')
        if not path:self.skipTest('Set FINANCIAL_RAG_NATIVE_MANIFEST for real cached source acceptance')
        result=build_native_tables(load_manifest(path))
        self.assertEqual(len(result['facts']),6)
        self.assertEqual(len(result['chunks']),2)
        self.assertEqual([f['value_raw'] for f in result['facts']],
                         ['145,648,095,000.00','18.12%','0.00%','98,700,166,000.00','15.31%','1.15%'])
        self.assertTrue(result['reviews'])
        self.assertTrue(all(item['status']=='needs_review' for item in result['reviews']))
        approved={chunk['source_chunk_ref']['object_ref'] for chunk in result['chunks']}
        self.assertEqual(approved,{'#/tables/21','#/tables/23'})
        self.assertFalse(approved & {item['table_ref'] for item in result['reviews']})


if __name__=='__main__':unittest.main(verbosity=2)
