import MarkdownIt from 'markdown-it'

export const stages = {
  prepare: '准备资料',
  rewrite: '理解问题',
  classify: '识别问题类型',
  route: '选择检索路径',
  retrieval: '检索年报',
  rerank: '证据排序',
  boundary: '检查资料范围',
  truncation: '整理上下文',
  answer: '生成回答',
  judge: '核验答案',
  agent: '复查证据',
}

export function shortName(name) {
  return (
    {
      上海汽车集团股份有限公司: '上汽集团',
      重庆长安汽车股份有限公司: '长安汽车',
      比亚迪股份有限公司: '比亚迪',
    }[name] || name
  )
}

export function formatted(value) {
  const raw = String(value ?? '—')
  if (!/^[+-]?\d+(?:\.\d+)?$/.test(raw)) return raw
  const [whole, fraction] = raw.split('.')
  return whole.replace(/\B(?=(\d{3})+(?!\d))/g, ',') + (fraction == null ? '' : '.' + fraction)
}

export function refId(value) {
  return /^\d+$/.test(value) ? '资料' + value : value
}

const nonUnits = new Set(['原文短语', '短语', '文本', '无', '不适用'])

export function unit(fact) {
  const currency = fact.currency === 'CNY' ? '人民币' : fact.currency
  const suffix = (fact.unit || '').trim()
  if (nonUnits.has(suffix) || (suffix && String(fact.value).trim().endsWith(suffix))) return ''
  return currency && !suffix.includes(currency) ? currency + suffix : suffix
}

export function analysisQuotes(item, id) {
  const ids = (item.refs || []).map(refId)
  if (!ids.includes(id)) return []
  if (new Set(ids).size === 1) return item.quotes || []
  if (ids.length !== item.quotes?.length) return []
  return item.quotes.filter((_, i) => ids[i] === id)
}

export function uniqueRefs(turn) {
  if (!['answered', 'partial'].includes(turn.status)) return []
  const refs = turn.references || []
  return refs.filter(
    (r) => /^资料[1-9]\d*$/.test(r.ref_id) && refs.filter((other) => r.ref_id === other.ref_id).length === 1,
  )
}

// Keep the original fact objects. Collisions occupy multiple lines in a cell.
export function pivot(facts) {
  const groups = new Map()
  const periods = [...new Set(facts.map((f) => f.period || '期间未注明'))].sort()
  for (const fact of facts) {
    const key = JSON.stringify([fact.company, fact.label, fact.scope, fact.currency, fact.unit])
    if (!groups.has(key)) groups.set(key, { fact, cells: periods.map(() => []) })
    groups.get(key).cells[periods.indexOf(fact.period || '期间未注明')].push(fact)
  }
  return { rows: [...groups.values()], periods }
}

export function excerpts(turn, id) {
  const facts = (turn.facts || []).filter((f) => refId(f.ref) === id)
  const quotes = facts.map((f) => f.quote)
  for (const item of turn.analysis || []) {
    quotes.push(...analysisQuotes(item, id))
  }
  for (const calc of turn.calculations || []) {
    for (const op of calc.operands || []) {
      if (refId(op.ref) === id) quotes.push(op.quote || op.raw_row_quote)
    }
  }
  quotes.push(uniqueRefs(turn).find((r) => r.ref_id === id)?.quote)
  return { facts, quotes: [...new Set(quotes.filter((q) => typeof q === 'string' && q.trim()))] }
}

export function highlight(text, quote) {
  const index = text.indexOf(quote)
  if (!quote || index < 0 || index !== text.lastIndexOf(quote)) return null
  return [text.slice(0, index), quote, text.slice(index + quote.length)]
}

// Only markdown-it-generated markup and validated citation numbers reach v-html.
const markdown = new MarkdownIt({ html: false, breaks: true }).disable(['link', 'image', 'autolink'])
markdown.renderer.rules.text = (tokens, idx, options, env) =>
  markdown.utils
    .escapeHtml(tokens[idx].content)
    .replace(/\[(资料[1-9]\d*)\]/g, (label, id) =>
      env.refs.has(id)
        ? '<button class="ref" data-id="' +
          id +
          '" aria-pressed="' +
          (id === env.selected) +
          '">' +
          label +
          '</button>'
        : label,
    )

export function renderAnswer(turn, selected, showFacts, showAnalysis) {
  let text = turn.answer || ''
  if (turn.missing?.includes(text)) return ''
  // Replace only the corresponding standard service sections, leaving formulas and caveats intact.
  // Keep free-standing scope notes and amounts converted by the backend.
  const replaced = new Set()
  if (showFacts) replaced.add('### 原文事实').add('### 可追溯财务事实')
  if (showAnalysis) replaced.add('### 原文解释与分析').add('### 财报原文解释')
  if (turn.missing?.length) replaced.add('### 覆盖范围与缺口').add('### 证据缺口')
  let omitList = false
  text = text
    .split('\n')
    .filter((line) => {
      if (replaced.has(line.trim())) {
        omitList = true
        return false
      }
      if (omitList && /^- /.test(line)) return false
      if (line.trim()) omitList = false
      return !turn.missing?.includes(line)
    })
    .join('\n')
  return markdown.render(text, { refs: new Set(uniqueRefs(turn).map((r) => r.ref_id)), selected })
}

export const cases = [
  { issuer: '比亚迪', title: '追溯重述', question: '比亚迪 2023 年合并营业成本是多少？', dates: ['2025-03-24', '2025-03-25'] },
  { issuer: '上汽集团', title: '现金流口径', question: '上汽 2025 年投资活动现金流量净额，母公司和合并分别是多少元？' },
  { issuer: '比亚迪', title: '研发费用率', question: '比亚迪 2024 年研发费用率同比变化了多少个百分点？' },
  { issuer: '比亚迪', title: '报告期边界', question: '比亚迪 2026 Q1 营收多少？' },
]

export function physicalPages(source) {
  const pages = source.table_pages || []
  if (pages.length >= 2 && pages.length <= 3 &&
      pages.every((page, i) => Number.isInteger(page) && page === pages[0] + i) &&
      source.pages?.every(page => pages.includes(page))) {
    return pages[0] + '–' + pages.at(-1)
  }
  return (source.pages || []).join('、')
}

export function factCards(turn) {
  const refs = uniqueRefs(turn)
  return (turn.facts || []).flatMap(fact => {
    const source = refs.find(r => r.ref_id === refId(fact.ref))
    if (!source || (source.company && source.company !== fact.company)) return []
    return [{ fact, source, pages: physicalPages(source) }]
  })
}
