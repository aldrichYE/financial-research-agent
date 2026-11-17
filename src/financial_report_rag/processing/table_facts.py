"""Source-backed financial facts and one deterministic complete-fact renderer.

Python values use Decimal only after strict parsing. JSON encodes Decimal as a
string preserving decimal places, with value_decimal_encoding made explicit.
A missing currency on a 元-denominated fact is unknown, never guessed as CNY.
"""
from __future__ import annotations
import copy
from decimal import Decimal, InvalidOperation
import re
from financial_report_rag.parsing import native_tables as d2

FACT_SCHEMA = 'financial.native_table_fact.v1'
VIEW_SCHEMA = 'financial.native_table_fact_chunk.v1'
RENDERER_VERSION = 'chinese_full_sentences_v1'


def parse_value(raw):
    """Keep source text byte-for-byte; missing is not zero; reject malformed groups."""
    result={'value_raw': raw, 'value_status':'invalid', 'value_decimal':None, 'value_decimal_encoding':'decimal_string_in_json'}
    if not isinstance(raw,str): return result
    if not raw.strip():
        result['value_status']='blank'
        return result
    if not d2.NUMBER.fullmatch(raw): return result
    normalized=raw.strip().rstrip('%％').strip().replace(',','').replace('，','').replace('−','-').replace('－','-')
    try: value=Decimal(normalized)
    except InvalidOperation: return result
    if value.is_finite():result.update(value_status='valid',value_decimal=value)
    return result


def unit_semantics(raw):
    """Describe an explicit unit; never multiply values or infer a currency."""
    d2.require(raw in d2.UNITS,'unknown_unit',str(raw))
    currency='CNY' if raw.startswith('人民币') else None
    unit=raw.removeprefix('人民币')
    if unit in ('%','％','百分比'):
        dimension,scale='ratio','0.01'
    elif unit=='百分点':
        dimension,scale='percentage_point','0.01'
    elif unit.endswith('元'):
        dimension='monetary_amount'
        scale={'元':'1','千元':'1000','万元':'10000','百万元':'1000000','亿元':'100000000'}[unit]
    else:
        dimension={'股':'share_count','人':'person_count','台':'item_count','吨':'mass_tonne','户':'household_count'}.get(unit.removeprefix('万'))
        scale='10000' if unit.startswith('万') else '1'
    return {'unit_raw':raw,'unit_dimension':dimension,'unit_scale':scale,'currency':currency,
            'currency_status':'explicit' if currency else ('not_specified_by_source' if dimension=='monetary_amount' else 'not_applicable')}


def company_proof_from_association(doc,record,association,source_review=None):
    """Use registered company only when explicitly present in reviewed native header.

    The source_review is supplied review metadata, retained as provenance.
    It is not rewritten into a claim that an independent expert checked company.
    """
    company=record.get('company','').strip()
    if not company:return None
    source=association.get('source',{})
    actual=d2.build_source_ref(doc,record,source.get('object_ref'),source.get('cell_index'))
    d2.require(source==actual,'company_source_changed',company)
    d2.require(association.get('kind')=='report_period' and association.get('review',{}).get('status')=='reviewed','company_review_required',company)
    # Exact company prefix followed by the reviewed report-period text.
    d2.require(actual['text'].startswith(company+association['value']),'company_not_explicit_in_header',company)
    d2.require(set(actual['physical_pages'])<=set(record['allowed_pages']),'company_page_scope',company)
    return {'company':company,'source_quote':company,'source':source,
            'basis':'exact_registered_company_prefix_in_reviewed_native_report_header',
            'association_ids':[association['id']], 'review':copy.deepcopy(association['review']),
            'source_review':copy.deepcopy(source_review)}


def _validate_company(doc,record,proof,associations):
    if not proof:return None
    company=proof.get('company')
    d2.require(bool(company) and company==record.get('company'),'company_identity',str(company))
    source=proof.get('source',{})
    actual=d2.build_source_ref(doc,record,source.get('object_ref'),source.get('cell_index'))
    d2.require(source==actual and proof.get('source_quote')==company and actual['text'].startswith(company),
               'company_source_changed',str(company))
    d2.require(proof.get('review',{}).get('status')=='reviewed','company_review_required',company)
    reports=[a for a in associations if a['kind']=='report_period' and a['id'] in proof.get('association_ids',[])]
    d2.require(len(reports)==1 and reports[0]['source']==actual and actual['text'].startswith(company+reports[0]['value']),
               'company_association_mismatch',company)
    return company


def calculate_missing_fields(fact):
    required=('company','company_proof','metric_period','metric_period_proof','metric_label_raw','unit_raw','unit_dimension','unit_scale','source','association_ids')
    missing=[key for key in required if fact.get(key) is None or fact.get(key)=='' or fact.get(key)==[]]
    if fact.get('value_status')!='valid' or fact.get('value_decimal') is None:missing.append('valid_numeric_value')
    if fact.get('unit_dimension')=='ratio' and not fact.get('denominator'):
        if fact.get('table_family') == d2.ANNUAL_FAMILY:
            try:
                _validate_annual_fact(fact)
            except (d2.NativeTableError, KeyError, TypeError, IndexError):
                missing.append('validated_annual_comparison_basis')
        else:
            missing.append('denominator')
    # Currency is explicitly allowed to remain unspecified when raw unit is 元.
    return missing


def _json_ready(value):
    if isinstance(value,Decimal):return str(value)
    if isinstance(value,dict):return {k:_json_ready(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [_json_ready(v) for v in value]
    return value


def fact_identity(fact):
    # Renderer, grouping and retrieval text deliberately do not participate.
    keys=('schema','company','metric_period','metric_label_raw','value_raw','unit_raw','unit_dimension','unit_scale','currency','denominator','source')
    if fact.get('table_family') == d2.ANNUAL_FAMILY:
        keys += ('table_family','fact_role','ratio_semantics','comparison_basis','comparison','metric_period_proof')
    return 'fact_'+d2.object_hash(_json_ready({key:fact.get(key) for key in keys}))


def build_facts(doc,table,record,associations,*,company_proof):
    """Revalidate registered files, full native document, table, all associations."""
    if any(a.get('kind') == 'table_scope' and a.get('value') == d2.ANNUAL_FAMILY for a in associations):
        return _build_annual_facts(doc,table,record,associations,company_proof=company_proof)
    rows,kinds=d2._prepare(doc,table,record,associations)
    company=_validate_company(doc,record,company_proof,associations)
    facts=[]
    for row in rows:
        relevant=[a['id'] for a in associations if a['kind'] not in ('row_unit','row_denominator') or row['row_index'] in a.get('target_rows',[])]
        fact={'schema':FACT_SCHEMA,'company':company,'company_proof':copy.deepcopy(company_proof),
              'metric_period':kinds['metric_period']['value'],'metric_period_proof':copy.deepcopy(kinds['metric_period']),
              'metric_label_raw':row['label'],**parse_value(row['value']),**unit_semantics(row['unit']['unit']),
              'unit_evidence':copy.deepcopy(row['unit']['evidence']),
              'denominator':row['unit']['denominator_text'],'denominator_evidence':copy.deepcopy(row['unit']['denominator_evidence']),
              'source':{'doc_id':record['doc_id'],'document_version':record['document_version'],
                        'pdf_sha256':record['pdf_sha256'],'parse_json_sha256':record['parse_json_sha256'],
                        'table_ref':table.self_ref,'table_sha256':d2.object_hash(d2._dump(table)),
                        'physical_pages':d2._pages(table),'row_index':row['row_index'],
                        'label_cell':d2.build_source_ref(doc,record,table.self_ref,row['label_cell_index']),
                        'value_cell':d2.build_source_ref(doc,record,table.self_ref,row['value_cell_index'])},
              'association_ids':relevant,
              'context':{key:kinds[key]['value'] for key in ('title','report_period','report_date') if key in kinds}}
        fact['missing_fields']=calculate_missing_fields(fact)
        fact['semantic_status']='complete' if not fact['missing_fields'] else 'needs_review'
        fact['fact_id']=fact_identity(fact)
        facts.append(fact)
    return facts


def require_releasable(facts):
    d2.require(bool(facts),'empty_facts','No facts supplied')
    for fact in facts:
        missing=calculate_missing_fields(fact)
        d2.require(not missing and fact.get('missing_fields')==missing and fact.get('semantic_status')=='complete',
                   'incomplete_fact',str({'fact_id':fact.get('fact_id'),'missing_fields':missing}))
        d2.require(fact.get('fact_id')==fact_identity(fact),'fact_identity_mismatch',str(fact.get('fact_id')))
        d2.require(_json_ready(parse_value(fact['value_raw']))=={key:_json_ready(fact.get(key)) for key in ('value_raw','value_status','value_decimal','value_decimal_encoding')},
                   'fact_numeric_mismatch',fact['fact_id'])
        semantics = unit_semantics(fact['unit_raw'])
        d2.require(all(fact.get(key) == value for key, value in semantics.items()),
                   'fact_unit_mismatch', fact['fact_id'])
        source = fact['source']
        d2.require(source.get('label_cell', {}).get('text') == fact['metric_label_raw'] and
                   source.get('value_cell', {}).get('text') == fact['value_raw'],
                   'fact_source_value_mismatch', fact['fact_id'])
        if fact.get('table_family') == d2.ANNUAL_FAMILY:
            _validate_annual_fact(fact)


def _shared_context(facts):
    f=facts[0]
    lines=[f"来源文档：{f['source']['doc_id']}",f"来源公司：{f['company']}",f"物理页：{','.join(map(str,f['source']['physical_pages']))}"]
    for key,label in (('title','表格主题'),('report_period','报告期'),('report_date','报告发布日期')):
        if f['context'].get(key):lines.append(f"{label}：{f['context'][key]}")
    if f.get('table_family') == d2.ANNUAL_FAMILY:
        lines.append('证据范围：原生表格片段；未声称逻辑整表完整')
    else:
        lines.append(f"指标期间：{f['metric_period']}")
    return '\n'.join(lines)


def render_sentences(facts):
    require_releasable(facts)
    lines=[]
    for fact in facts:
        if fact.get('table_family') == d2.ANNUAL_FAMILY:
            if fact['fact_role'] == 'annual_value':
                lines.append(f"{fact['metric_period']}指标“{fact['metric_label_raw']}”的披露值为{fact['value_raw']}（单位：{fact['unit_raw']}）。")
            else:
                comparison=fact['comparison']
                lines.append(f"指标“{fact['metric_label_raw']}”披露的{comparison['change_header']['text']}为{fact['value_raw']}（单位：{fact['unit_raw']}）；比较期间为{comparison['current_period']}相对{comparison['prior_period']}，比较基准为同一指标的{comparison['prior_period']}披露值{comparison['prior_value_cell']['text']}（单位：{fact['comparison_basis']['unit_raw']}）；保留原文变化率，未重算。")
        else:
            lines.append(f"指标“{fact['metric_label_raw']}”的披露值为{fact['value_raw']}（单位：{fact['unit_raw']}），分母为{fact['denominator'] or '不适用'}。")
    return _shared_context(facts)+'\n\n'+'\n'.join(lines)



def make_fact_chunks(facts, source_chunk, tokenizer, max_tokens=512):
    """Render complete facts in native order, splitting only between whole rows.

    The source adapter owns table shape and semantic/source validation. This
    renderer selects exactly its source rows, verifies the facts against their
    native cells, then carries a resolvable reference for each resulting group.
    """
    if source_chunk['chunk_ref'].get('schema') == d2.ANNUAL_SCHEMA:
        return _make_annual_fact_chunks(facts,source_chunk,tokenizer,max_tokens)
    require_releasable(facts)
    d2.require(type(max_tokens) is int and 0 < max_tokens <= 512,
               'invalid_chunk_budget', '1..512 required')
    native = source_chunk['chunk_ref']
    d2.require(native.get('schema') == d2.SCHEMA, 'source_chunk_mismatch', 'Native source required')
    first = facts[0]
    common = lambda f: (f['company'], f['metric_period'], f['source']['table_ref'],
                        f['source']['document_version'], f['context'])
    d2.require(all(common(f) == common(first) for f in facts),
               'group_context_mismatch', 'Facts must share table/period/context')
    d2.require(len({f['source']['row_index'] for f in facts}) == len(facts),
               'duplicate_fact_row', 'One fact per native row')
    by_row = {f['source']['row_index']: f for f in facts}
    d2.require(set(native['row_indices']) <= set(by_row), 'source_chunk_mismatch', 'Missing source rows')
    d2.require([cell['row_index'] for cell in native['cells']] == native['row_indices'],
               'source_chunk_mismatch', 'Missing or reordered native cell references')
    selected = [by_row[row] for row in native['row_indices']]
    for fact, cell in zip(selected, native['cells']):
        source = fact['source']
        d2.require(source['doc_id'] == native['doc_id'] and
                   source['table_ref'] == native['object_ref'] and
                   source['table_sha256'] == native['table_sha256'] and
                   source['document_version'] == native['document_version'] and
                   source['row_index'] == cell['row_index'] and
                   source['label_cell']['cell_index'] == cell['cell_indices'][0] and
                   source['value_cell']['cell_index'] == cell['cell_indices'][1] and
                   source['label_cell']['cell_sha256'] == cell['cell_sha256'][0] and
                   source['value_cell']['cell_sha256'] == cell['cell_sha256'][1] and
                   fact['metric_label_raw'] == cell['cells'][0]['text'] and
                   fact['value_raw'] == cell['cells'][1]['text'],
                   'source_chunk_mismatch', fact['fact_id'])
    groups, current = [], []
    for fact in selected:
        d2.require(d2.count_tokens(render_sentences([fact]), tokenizer) <= max_tokens,
                   'single_fact_over_budget', fact['fact_id'])
        if current and d2.count_tokens(render_sentences(current + [fact]), tokenizer) > max_tokens:
            groups.append(current)
            current = []
        current.append(fact)
    if current:
        groups.append(current)
    chunks = []
    for group in groups:
        source = d2.select_chunk_rows(source_chunk, [f['source']['row_index'] for f in group])
        text = render_sentences(group)
        fact_ids = [fact['fact_id'] for fact in group]
        group_id = 'group_' + d2.object_hash(fact_ids)
        ref = {'schema': VIEW_SCHEMA, 'renderer_version': RENDERER_VERSION,
               'group_id': group_id, 'fact_ids': fact_ids,
               'source_chunk_ref_sha256': d2.object_hash(source['chunk_ref']),
               'embedding_text_sha256': d2.text_hash(text),
               'bm25_text_sha256': d2.text_hash(source['bm25_text'])}
        chunk = copy.deepcopy(source)
        chunk.update(chunk_id='table_fact_' + d2.object_hash(ref), chunk_ref=ref,
                     source_chunk_ref=copy.deepcopy(source['chunk_ref']),
                     source_chunk_id=source['chunk_id'], strategy_version=d2.STRATEGY,
                     renderer_version=RENDERER_VERSION, facts=_json_ready(group),
                     fact_ids=fact_ids, group_id=group_id,
                     embedding_text=text, evidence_text=text,
                     embedding_text_sha256=d2.text_hash(text),
                     token_count=d2.count_tokens(text, tokenizer), cache_identity=d2.object_hash(ref))
        chunk['validation'] = {**chunk['validation'], 'facts_complete': True,
                               'whole_facts_no_truncation': True, 'final_local_token_budget': max_tokens}
        chunks.append(chunk)
    return chunks


def _validate_annual_fact(fact):
    """Check a disclosed comparison's own source bindings, independent of role.

    The resolver additionally rebuilds every record from trusted original files.
    A role marker or percent suffix alone never grants a denominator exception.
    """
    source=fact['source']; column=source.get('column_index')
    d2.require(column in (1,2,3),'annual_column_identity',str(column))
    row_cells=source['row_cells']; headers=source['header_cells']
    d2.require(len(row_cells)==4 and len(headers)==3,'annual_source_grid','Four data cells and three headers required')
    for index,entry in enumerate(row_cells+headers):
        is_header=index>=4; c=index-3 if is_header else index
        cell=entry['cell']; ref=entry['source']
        d2.require(entry['column_index']==c and cell['start_col_offset_idx']==c and cell['end_col_offset_idx']==c+1
                   and cell['start_row_offset_idx']==(0 if is_header else source['row_index'])
                   and cell['end_row_offset_idx']==(1 if is_header else source['row_index']+1)
                   and cell['row_span']==cell['col_span']==1,'annual_source_grid','Cell coordinate/span mismatch')
        d2.require(ref['cell_sha256']==d2.object_hash(cell) and ref['text']==cell['text']
                   and ref['text_sha256']==d2.text_hash(cell['text']) and ref['object_ref']==source['table_ref']
                   and ref['object_sha256']==source['table_sha256']
                   and ref['physical_pages']==source['physical_pages']
                   and all(ref[key]==source[key] for key in ('doc_id','document_version','pdf_sha256','parse_json_sha256')),
                   'annual_source_identity','Cell source binding differs')
    d2.require(len({e['source']['cell_index'] for e in row_cells+headers})==7,'annual_source_grid','Distinct native cells required')
    d2.require(source['label_cell']==row_cells[0]['source'] and source['value_cell']==row_cells[column]['source']
               and source['header_cell']==headers[column-1]['source'],'annual_source_binding','Selected source cell differs')
    current,prior,change=[entry['source'] for entry in headers]
    d2.require(re.fullmatch(r'(?:19|20)\d{2}年',current['text']) is not None
               and re.fullmatch(r'(?:19|20)\d{2}年',prior['text']) is not None
               and int(current['text'][:4])==int(prior['text'][:4])+1
               and change['text'] in ('变动比例','同比增减'),'annual_header_identity','Unsupported annual headers')
    if column<3:
        d2.require(fact.get('fact_role')=='annual_value' and fact.get('unit_dimension') not in ('ratio','percentage_point')
                   and fact['metric_period']==source['header_cell']['text']
                   and fact['metric_period_proof'].get('source')==source['header_cell']
                   and fact['metric_period_proof'].get('value')==fact['metric_period']
                   and not any(key in fact for key in ('comparison','comparison_basis','ratio_semantics')),
                   'annual_value_semantics','Period/value/role mismatch')
        return
    comparison=fact.get('comparison',{}); basis=fact.get('comparison_basis',{})
    expected={'current_period':current['text'],'prior_period':prior['text'],
              'current_header':current,'prior_header':prior,'change_header':change,
              'current_value_cell':row_cells[1]['source'],'prior_value_cell':row_cells[2]['source'],
              'label_cell':row_cells[0]['source'],'basis':'explicit_annual_headers_and_change_header'}
    d2.require(comparison==expected,'annual_comparison_binding','Comparison must bind both original headers and same-row values')
    d2.require(fact.get('fact_role')=='disclosed_comparison' and fact.get('ratio_semantics')=='disclosed_annual_change'
               and fact['unit_dimension']=='ratio' and fact['value_raw'].rstrip().endswith(('%','％'))
               and fact.get('denominator') is None and fact.get('denominator_evidence')==[]
               and fact['metric_period']==current['text']+'相对'+prior['text']
               and fact['metric_period_proof']=={'current_period':current,'prior_period':prior,'change_header':change},
               'annual_comparison_semantics','An explicit source comparison is required')
    d2.require(set(basis)=={'period','value_raw','value_decimal','unit_raw','label_cell','value_cell','header_cell'}
               and basis['period']==prior['text'] and basis['value_raw']==row_cells[2]['source']['text']
               and str(basis['value_decimal'])==str(parse_value(basis['value_raw'])['value_decimal'])
               and basis['label_cell']==source['label_cell'] and basis['value_cell']==row_cells[2]['source']
               and basis['header_cell']==prior and unit_semantics(basis['unit_raw'])['unit_dimension'] not in ('ratio','percentage_point'),
               'annual_comparison_basis','Prior-period same-row basis required')
    d2.require(all(parse_value(entry['source']['text'])['value_status']=='valid'
                   and not entry['source']['text'].rstrip().endswith(('%','％')) for entry in row_cells[1:3]),
               'annual_comparison_basis','Annual values must be numeric amounts or counts')


def _build_annual_facts(doc,table,record,associations,*,company_proof):
    rows,kinds=d2._prepare_annual(doc,table,record,associations)
    company=_validate_company(doc,record,company_proof,associations)
    facts=[]
    for row in rows:
        ref=lambda index:d2.build_source_ref(doc,record,table.self_ref,index)
        cells=[{'column_index':0,'cell':row['label_cell'],'source':ref(row['label_cell_index'])}]+[
            {'column_index':v['column_index'],'cell':v['cell'],'source':ref(v['value_cell_index'])} for v in row['values']]
        headers=[{'column_index':v['column_index'],'cell':v['header']['cell'],'source':v['header']['source']} for v in row['values']]
        for value in row['values']:
            column=value['column_index']
            source={'doc_id':record['doc_id'],'document_version':record['document_version'],
                    'pdf_sha256':record['pdf_sha256'],'parse_json_sha256':record['parse_json_sha256'],
                    'table_ref':table.self_ref,'table_sha256':d2.object_hash(d2._dump(table)),
                    'physical_pages':d2._pages(table),'row_index':row['row_index'],'column_index':column,
                    'label_cell':cells[0]['source'],'value_cell':cells[column]['source'],
                    'header_cell':headers[column-1]['source'],'row_cells':copy.deepcopy(cells),'header_cells':copy.deepcopy(headers)}
            fact={'schema':FACT_SCHEMA,'table_family':d2.ANNUAL_FAMILY,'company':company,'company_proof':copy.deepcopy(company_proof),
                  'fact_role':'annual_value' if column<3 else 'disclosed_comparison',
                  'metric_period':value['header']['source']['text'],
                  'metric_period_proof':copy.deepcopy(kinds['current_period' if column==1 else 'prior_period' if column==2 else 'change_header']),
                  'metric_label_raw':row['label'],**parse_value(value['value']),**unit_semantics(value['unit']['unit']),
                  'unit_evidence':copy.deepcopy(value['unit']['evidence']),'denominator':None,'denominator_evidence':[],
                  'source':source,'association_ids':[a['id'] for a in associations if a['kind'] not in ('row_unit','row_denominator') or row['row_index'] in a.get('target_rows',[])],
                  'context':{key:kinds[key]['value'] for key in ('title','report_period','report_date') if key in kinds}}
            if column==3:
                current,prior,change=[entry['source'] for entry in headers]
                fact.update(metric_period=current['text']+'相对'+prior['text'],
                    metric_period_proof={'current_period':current,'prior_period':prior,'change_header':change},
                    ratio_semantics='disclosed_annual_change',
                    comparison={'current_period':current['text'],'prior_period':prior['text'],'current_header':current,'prior_header':prior,
                                'change_header':change,'current_value_cell':cells[1]['source'],'prior_value_cell':cells[2]['source'],
                                'label_cell':cells[0]['source'],'basis':'explicit_annual_headers_and_change_header'},
                    comparison_basis={'period':prior['text'],'value_raw':cells[2]['source']['text'],
                        'value_decimal':parse_value(cells[2]['source']['text'])['value_decimal'],'unit_raw':row['values'][1]['unit']['unit'],
                        'label_cell':cells[0]['source'],'value_cell':cells[2]['source'],'header_cell':prior})
            fact['missing_fields']=calculate_missing_fields(fact)
            fact['semantic_status']='complete' if not fact['missing_fields'] else 'needs_review'
            fact['fact_id']=fact_identity(fact)
            facts.append(fact)
    return facts


def _make_annual_fact_chunks(facts,source_chunk,tokenizer,max_tokens):
    require_releasable(facts)
    d2.require(type(max_tokens) is int and 0<max_tokens<=512,'invalid_chunk_budget','1..512 required')
    native=source_chunk['chunk_ref']; by_row={}
    for fact in facts:
        d2.require(fact.get('table_family')==d2.ANNUAL_FAMILY,'group_context_mismatch','Annual facts required')
        by_row.setdefault(fact['source']['row_index'],[]).append(fact)
    common=lambda f:(f['company'],f['source']['table_ref'],f['source']['document_version'],f['context'])
    d2.require(all(common(f)==common(facts[0]) for f in facts),'group_context_mismatch','One source table required')
    d2.require([cell['row_index'] for cell in native['cells']]==native['row_indices'],'source_chunk_mismatch','Ordered native rows required')
    selected=[]
    for cell in native['cells']:
        group=by_row.get(cell['row_index'],[])
        d2.require([f['source']['column_index'] for f in group]==[1,2,3],'incomplete_native_row','All three numeric cells required once in native order')
        for fact in group:
            source=fact['source']; c=source['column_index']
            d2.require(all(source[key]==native[key] for key in ('doc_id','document_version','pdf_sha256','parse_json_sha256','table_sha256'))
                       and source['table_ref']==native['object_ref'] and source['physical_pages']==[native['physical_page']]
                       and source['header_cell']==native['headers'][c-1]['source']
                       and [e['cell'] for e in source['row_cells']]==cell['cells']
                       and [e['source']['cell_index'] for e in source['row_cells']]==cell['cell_indices']
                       and [e['source']['cell_sha256'] for e in source['row_cells']]==cell['cell_sha256']
                       and fact['unit_raw']==cell['units'][c-1]['unit'], 'source_chunk_mismatch',fact['fact_id'])
        d2.require(group[2]['comparison_basis']['unit_raw']==group[1]['unit_raw']==group[0]['unit_raw'],'annual_comparison_basis','Unit differs from compared values')
        selected.append(group)
    groups,current=[],[]
    for row in selected:
        d2.require(d2.count_tokens(render_sentences(row),tokenizer)<=max_tokens,'single_row_over_budget',str(row[0]['source']['row_index']))
        if current and d2.count_tokens(render_sentences(current+row),tokenizer)>max_tokens:
            groups.append(current); current=[]
        current.extend(row)
    if current:groups.append(current)
    chunks=[]
    for group in groups:
        source=d2.select_chunk_rows(source_chunk,sorted({f['source']['row_index'] for f in group}))
        text=render_sentences(group); ids=[f['fact_id'] for f in group]; group_id='group_'+d2.object_hash(ids)
        ref={'schema':VIEW_SCHEMA,'renderer_version':RENDERER_VERSION,'group_id':group_id,'fact_ids':ids,
             'source_chunk_ref_sha256':d2.object_hash(source['chunk_ref']),'embedding_text_sha256':d2.text_hash(text),'bm25_text_sha256':d2.text_hash(source['bm25_text'])}
        chunk=copy.deepcopy(source)
        chunk.update(chunk_id='table_fact_'+d2.object_hash(ref),chunk_ref=ref,source_chunk_ref=copy.deepcopy(source['chunk_ref']),
                     source_chunk_id=source['chunk_id'],renderer_version=RENDERER_VERSION,facts=_json_ready(group),fact_ids=ids,group_id=group_id,
                     embedding_text=text,evidence_text=text,embedding_text_sha256=d2.text_hash(text),
                     token_count=d2.count_tokens(text,tokenizer),cache_identity=d2.object_hash(ref))
        chunk['validation'].update(facts_complete=True,whole_facts_no_truncation=True,whole_native_rows=True,final_local_token_budget=max_tokens)
        chunks.append(chunk)
    return chunks
