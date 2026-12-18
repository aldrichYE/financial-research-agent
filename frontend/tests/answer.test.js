import { describe, expect, it, vi, afterEach } from 'vitest'
import { createApp, nextTick } from 'vue'
import { runtime, catalog, readAnswer, authenticate, needToken } from '../src/api'
import { formatted, pivot, uniqueRefs, excerpts, highlight, renderAnswer, unit } from '../src/answer'
import Answer from '../src/Answer.vue'
import Evidence from '../src/Evidence.vue'

const reference = { ref_id: '资料8', doc_id: 'issuer', chunk_id: 'block', pages: [40] }
const fact = {
  company: '甲',
  period: '2025',
  label: '收入',
  unit: '元',
  scope: '合并',
  currency: 'CNY',
  ref: 8,
  value: '1234.50',
  quote: '收入为1234.50元。',
}
const turn = { status: 'answered', turn_id: 't', kb_version_id: 'v1', references: [reference], facts: [fact] }

let app
function mount(component, props) {
  const container = document.createElement('div')
  app = createApp(component, props)
  app.mount(container)
  return container
}
afterEach(() => {
  app?.unmount()
  app = null
  vi.unstubAllGlobals()
  authenticate('')
})

describe('presentation', () => {
  it('never rounds financial strings', () => {
    expect(formatted('-123456789012345678901.60')).toBe('-123,456,789,012,345,678,901.60')
    expect(formatted('0.00')).toBe('0.00')
    expect(formatted('25%')).toBe('25%')
  })
  it('keeps conflicting values, missing years and scope, currency and unit boundaries', () => {
    const grid = pivot([
      fact,
      { ...fact, value: '0' },
      { ...fact, period: '2024', company: '乙' },
      { ...fact, scope: '母公司' },
      { ...fact, unit: '千元' },
      { ...fact, currency: 'HKD' },
    ])
    expect(grid.periods).toEqual(['2024', '2025'])
    expect(grid.rows).toHaveLength(5)
    expect(grid.rows[0].cells[0]).toEqual([])
    expect(grid.rows[0].cells[1].map((f) => f.value)).toEqual(['1234.50', '0'])
  })
  it('allows only unambiguous answer references, never retrieval candidates', () => {
    expect(uniqueRefs({ ...turn, references: [reference, reference] })).toEqual([])
    expect(uniqueRefs({ ...turn, status: 'not_found' })).toEqual([])
    expect(uniqueRefs({ ...turn, references: [], context_references: [reference] })).toEqual([])
    const result = renderAnswer(
      { ...turn, answer: '### 原文事实\n- 旧列表\n\n口径说明 [资料8][资料1]\n<img src=x> ![a](https://x)' },
      '资料8',
      true,
    )
    expect(result).toContain('data-id="资料8"')
    expect(result).toContain('口径说明')
    expect(result).not.toMatch(/旧列表|<img|<a |data-id="资料1"/)
  })
  it('pairs multiple exact quotations with their own source', () => {
    const row = { ...turn, analysis: [{ refs: [8, 1, 8], quotes: ['句一', '其他', '句三'] }] }
    expect(excerpts(row, '资料8').quotes).toEqual([fact.quote, '句一', '句三'])
    expect(highlight('开始句一结束', '句一')).toEqual(['开始', '句一', '结束'])
    expect(highlight('句一句一', '句一')).toBeNull()
    expect(highlight('段落', '错引')).toBeNull()
  })
  it('does not duplicate percentages or append placeholder labels', () => {
    expect(unit({ value: '4.6%', unit: '%' })).toBe('')
    expect(unit({ value: '交付增加', unit: '无' })).toBe('')
    expect(unit({ value: '123', unit: '人民币千元', currency: 'CNY' })).toBe('人民币千元')
  })
  it('selects the clicked quotation even if a fact cites the same document', () => {
    const onChoose = vi.fn()
    const analysis = [{ kind: 'source_fact', point: '原因', refs: [8], quotes: ['交付增加'] }]
    const root = mount(Answer, { turn: { ...turn, analysis }, onChoose })
    root.querySelector('.point .ref').click()
    expect(onChoose).toHaveBeenCalledWith('资料8', '交付增加')
    root.querySelector('.amount').click()
    expect(onChoose).toHaveBeenCalledWith('资料8', fact.quote)
  })
  it('shows gaps once, with an independent partial status', () => {
    const root = mount(Answer, {
      turn: { ...turn, status: 'partial', missing: ['未覆盖'], answer: '部分结论\n\n未覆盖' },
    })
    expect(root.querySelector('.status').textContent).toBe('部分回答')
    expect(root.textContent.match(/未覆盖/g)).toHaveLength(1)
    expect(root.textContent).toContain('1,234.50')
  })
  it('does not invent a trace or a quote on legacy history', () => {
    const root = mount(Answer, {
      turn: { status: 'answered', references: [reference], answer: '历史 [资料8]' },
    })
    expect(root.querySelector('.switch').disabled).toBe(true)
    expect(root.textContent).not.toContain('已核验')
    expect(root.querySelector('.prose button').textContent).toBe('[资料8]')
  })
  it('keeps a sentence when a different version returns', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => Response.json({ ...reference, text: '错版本', kb_version_id: 'v2' })),
    )
    const root = mount(Evidence, { turn, session: 's', id: reference.ref_id })
    await vi.waitFor(() => expect(root.textContent).toContain('暂不可用'))
    expect(root.textContent).toContain(fact.quote)
    expect(root.querySelector('details')).toBeNull()
  })
  it('shows only known source fields when the quote and page are absent', async () => {
    const root = mount(Evidence, {
      turn: { ...turn, facts: [], references: [{ ref_id: '资料8', doc_id: 'known' }] },
      session: 's',
      id: '资料8',
    })
    await nextTick()
    expect(root.textContent).toContain('known')
    expect(root.querySelector('.page, .excerpt, mark')).toBeNull()
  })
})

describe('service contract', () => {
  it('pins the catalog and sends credentials in headers only', async () => {
    const fetcher = vi
      .fn()
      .mockResolvedValueOnce(Response.json({ current: { kb_version_id: 'a/b' } }))
      .mockResolvedValueOnce(Response.json({ annual_catalog: { 甲: [2025, 2023] } }))
    vi.stubGlobal('fetch', fetcher)
    authenticate('local')
    expect(await catalog()).toEqual([{ company: '甲', years: [2023, 2025] }])
    expect(fetcher.mock.calls[1][0]).toBe('/v1/kb/status?catalog_version=a%2Fb')
    expect(fetcher.mock.calls[0][1].headers.Authorization).toBe('Bearer local')
  })
  it('requests credentials on 401', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => new Response('', { status: 401 })),
    )
    await expect(catalog()).rejects.toMatchObject({ status: 401 })
    expect(needToken.value).toBe(true)
  })
  function stream(text) {
    return new ReadableStream({
      start(controller) {
        for (const byte of new TextEncoder().encode(text)) controller.enqueue(Uint8Array.of(byte))
        controller.close()
      },
    })
  }
  it('parses split Chinese text, CRLF, keepalives and replaces the preview on final', async () => {
    const progress = vi.fn()
    const data =
      ': keepalive\r\n\r\nevent: stage\r\ndata: {"stage":"prepare"}\r\n\r\n' +
      'event: delta\ndata: {"text":"预览"}\n\nevent: final\ndata: {"answer":"完成","status":"answered"}\n\n'
    expect((await readAnswer(stream(data), progress)).answer).toEqual('完成')
    expect(progress.mock.calls).toEqual([
      ['stage', { stage: 'prepare' }],
      ['delta', { text: '预览' }],
    ])
  })
  it('refuses EOF or done without final, and accepts error followed by final', async () => {
    const data = 'event: error\ndata: {"error_code":"session_conflict"}\n\n'
    await expect(readAnswer(stream(''), vi.fn())).rejects.toThrow('interrupted')
    await expect(readAnswer(stream(data + 'event: done\ndata: {}\n\n'), vi.fn())).rejects.toThrow(
      'session_conflict',
    )
    expect(await readAnswer(stream(data + 'event: final\ndata: {"status":"error"}\n\n'), vi.fn())).toEqual({
      status: 'error',
    })
  })
})

describe('native research answers', () => {
  it('shows the plan and sends only the chosen option from the active card', async () => {
    const confirm = vi.fn()
    const card = { clarification_type: 'approach_choice', prompt: '确认范围', options: ['完整', '现金流'], plan_preview: ['盈利', '偿债'] }
    const props = { turn: { status: 'not_found', clarification: card, answer: card.prompt }, onConfirm: confirm }
    const view = mount(Answer, props)
    expect(view.querySelectorAll('.confirmation li')).toHaveLength(2)
    expect(view.textContent.match(/确认范围/g)).toHaveLength(1)
    view.querySelectorAll('.confirmation button')[1].click()
    expect(confirm).toHaveBeenCalledWith('现金流')
    app.unmount()
    mount(Answer, { ...props, inactive: true }).querySelector('.confirmation button').click()
    expect(confirm).toHaveBeenCalledTimes(1)
  })

  it('lets the ordered list number the outline without changing years or decimals', () => {
    const plan_preview = ['一、成长', '2. 收益', '（三）现金流', '2025年风险', '1.5倍杠杆', '模块六 偿债']
    const clarification = { clarification_type: 'approach_choice', options: [], plan_preview }
    const view = mount(Answer, { turn: { status: 'not_found', clarification } })
    expect(Array.from(view.querySelectorAll('.confirmation ol li'), li => li.textContent))
      .toEqual(['成长', '收益', '现金流', '2025年风险', '1.5倍杠杆', '偿债'])
  })

  it('shows signed rows once and keeps quote buttons for standalone analysis', () => {
    const choose = vi.fn()
    const row = { ...fact, scope: 'unspecified', sources: [{ ref_id: reference.ref_id,
      source_report_year: 2025, pages: [40, 41] }] }
    const view = mount(Answer, { turn: { ...turn, qa_mode: 'llm_native', narrative: '',
      calculations: [{ label: '差额', formula: '5 − 2 = 3' }], verified_table: { summary: [row], rows: [row] } } })
    expect(view.querySelectorAll('tbody tr')).toHaveLength(1)
    expect(view.textContent).toContain('口径未注明')
    expect(view.textContent).toContain('40、41 页')
    expect(view.textContent).toContain('5 − 2 = 3')
    app.unmount()
    const analysis = [{ kind: 'inference', point: '不能外推。', refs: [8], quotes: ['提前支付'] }]
    const panel = mount(Answer, { turn: { ...turn, facts: [], qa_mode: 'llm_native', narrative: '',
      verified_table: { summary: [], rows: [] }, answer: '不能外推。', analysis }, onChoose: choose })
    expect(panel.querySelector('.verified')).toBeNull()
    expect(panel.textContent.match(/不能外推/g)).toHaveLength(1)
    panel.querySelector('.point button').click()
    expect(choose).toHaveBeenCalledWith('资料8', '提前支付')
  })

  it('renders the summary once, expands detail rows and opens their exact sources', async () => {
    const choose = vi.fn()
    const row = { company: '甲', scope: 'consolidated', label: '营业收入', period: '2023',
      value: '123456789.01', amount_yi: '1.23', unit: '元',
      sources: [{ ref_id: reference.ref_id, source_report_year: 2024, physical_page: 40 }] }
    const view = mount(Answer, { turn: { ...turn, facts: [], narrative: '收入增加', answer: '重复表格',
      verified_table: { summary: [row], rows: [row, { ...row, label: '存货周转天数' }] } }, onChoose: choose })
    expect(view.textContent).toContain('123,456,789.01元')
    expect(view.textContent).toContain('1.23')
    expect(view.textContent).not.toMatch(/重复表格|存货周转天数/)
    const toggle = view.querySelector('.verified [aria-expanded]')
    toggle.click()
    await nextTick()
    expect(view.textContent).toContain('存货周转天数')
    const source = view.querySelector('.verified td button')
    expect(source.textContent).toContain('2024 年报 · 40 页')
    source.click()
    expect(choose).toHaveBeenCalledWith('资料8', undefined)
    toggle.click()
    await nextTick()
    expect(view.querySelectorAll('tbody tr')).toHaveLength(1)
  })
})

import ResearchPanel from '../src/ResearchPanel.vue'
import { cases, factCards } from '../src/answer'

describe('research workbench', () => {
  it('keeps both disclosure cutoffs on the same question', () => {
    expect(cases).toHaveLength(4)
    expect(cases[0].dates).toEqual(['2025-03-24', '2025-03-25'])
  })
  it('renders authorized evidence with its table header and zero-cost trace', () => {
    const node = mount(ResearchPanel, { turn: {
      ...turn, references: [{ ...reference, table_pages: [39, 40] }],
      execution_trace: { stages: { prepare: { elapsed_ms: 0, status: 'executed' } },
        elapsed_ms: 12.345, answer_status: 'answered', verification_status: 'unavailable',
        request_id: 'r1', token_usage: { total_tokens: 0 }, model_calls: 0, cost_usd: 0 },
    } })
    expect(node.textContent).toContain('p.39–40')
    expect(node.textContent).toContain(fact.quote)
    expect(node.textContent).toContain('0 ms')
    expect(node.textContent).toContain('总耗时 12.345 ms')
    expect(node.textContent).toContain('回答状态 answered')
    expect(node.textContent).toContain('核验状态 unavailable')
    expect(node.textContent).toContain('Tokens 0')
    expect(node.querySelector('details').open).toBe(false)
  })
  it('requires a real verdict even if the judge stage ran', () => {
    for (const [verification_status, label] of [['unavailable', '已回答'], ['answered', '已回答'],
      ['passed', '已核验'], ['failed', '核验失败']]) {
      const result = { ...turn, execution_trace: { verification_status },
        pipeline_trace_summary: { stages: { judge: 'executed' } } }
      expect(mount(Answer, { turn: result }).querySelector('.status').textContent).toBe(label)
      const verdict = verification_status === 'answered' ? 'unavailable' : verification_status
      expect(mount(ResearchPanel, { turn: result }).textContent).toContain('核验状态 ' + verdict)
    }
  })
  it('never attaches mismatched evidence to a fact or refusal', () => {
    expect(factCards({ ...turn, status: 'not_found' })).toEqual([])
    expect(factCards({ ...turn, references: [{ ...reference, company: '乙' }] })).toEqual([])
  })
})

async function workbench(allowed_companies) {
  runtime.value = null
  vi.stubGlobal('matchMedia', () => ({ matches: false, addEventListener() {}, removeEventListener() {} }))
  const requests = []
  vi.stubGlobal('fetch', async (path, options) => {
    if (path === '/v1/qa/stream') {
      requests.push(JSON.parse(options.body))
      return new Response('event: stage\ndata: {"stage":"prepare"}\n\nevent: final\ndata: {"status":"not_found","answer":"未覆盖该期间","execution_trace":{"request_id":"fixture-run"}}\n\n')
    }
    if (path === '/v1/sessions') return Response.json(options.method === 'POST' ? { session_id: 's' } : [])
    return Response.json({ public_demo_mode: true, allowed_companies })
  })
  const { default: App } = await import('../src/App.vue')
  const node = mount(App, {})
  await vi.waitFor(() => expect(node.textContent).toContain('离线 · 确定性'))
  return { node, requests }
}

it('preserves manual and explicit dates until reset and scopes defaults to one case', async () => {
  const { node, requests } = await workbench()
  const input = node.querySelector('.cutoff input')
  const buttons = node.querySelectorAll('.case-strip section > button')
  const pair = node.querySelectorAll('.date-pair button')
  async function submit(button, date) {
    const count = requests.length
    button.click()
    await nextTick()
    await vi.waitFor(() => {
      expect(requests).toHaveLength(count + 1)
      expect(button.disabled).toBe(false)
    })
    expect(requests.at(-1).as_of_date).toBe(date)
    expect(input.value).toBe(date || '')
  }
  await submit(buttons[0], '2025-03-25')
  await submit(buttons[1], null)
  input.value = '2025-03-24'
  input.dispatchEvent(new Event('input'))
  for (const button of buttons) await submit(button, '2025-03-24')
  await submit(pair[1], '2025-03-25')
  await submit(buttons[1], '2025-03-25')
  await submit(pair[0], '2025-03-24')
  node.querySelector('.titlebar button.qa-mode').click()
  await nextTick()
  expect(input.value).toBe('')
  await submit(buttons[1], null)
  await submit(buttons[0], '2025-03-25')
})

it('submits the selected disclosure date through the public streaming workbench', async () => {
  const { node, requests } = await workbench(['比亚迪股份有限公司'])
  expect(node.textContent).not.toContain('上汽集团')
  node.querySelector('.date-pair button').click()
  await vi.waitFor(() => expect(node.textContent).toContain('fixture-run'))
  expect(requests[0]).toMatchObject({ question: cases[0].question, as_of_date: '2025-03-24', dry_run: true })
  expect(node.textContent).toContain('未覆盖该期间')
})

it('shows short contiguous table spans and falls back to the observed physical page across gaps', () => {
  for (const [table_pages, page, expected] of [
    [[72, 73], 73, '72–73'],
    [[145, 158], 145, '145'],
    [[126, 140], 126, '126'],
    [[41, 42, 43], 42, '41–43'],
    [[41, 42, 43, 44], 42, '42'],
  ]) {
    const references = [{ ...reference, table_pages, pages: [page] }]
    expect(factCards({ ...turn, references })[0].pages).toBe(expected)
  }
})
