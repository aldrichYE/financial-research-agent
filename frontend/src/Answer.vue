<script setup>
import { computed, ref } from 'vue'
import { ChevronDown, CircleCheck, CornerDownRight, LoaderCircle } from '@lucide/vue'
import { analysisQuotes, formatted, pivot, refId, renderAnswer, shortName, stages, uniqueRefs, unit } from './answer'

const props = defineProps({ turn: Object, selected: String, inactive: Boolean })
const emit = defineEmits(['choose', 'fill', 'retry', 'confirm'])
const opened = ref(false)
const expanded = ref(false)
const card = computed(() => props.turn.clarification?.clarification_type && props.turn.clarification)
const valid = computed(() => ['answered', 'partial'].includes(props.turn.status))
const verified = computed(() => valid.value && props.turn.verified_table?.rows?.length ? props.turn.verified_table : null)
const rows = computed(() => expanded.value ? verified.value.rows : verified.value.summary)
const refs = computed(() => uniqueRefs(props.turn))
const cited = (id) => refs.value.some((r) => r.ref_id === refId(id))
const facts = computed(() => (valid.value && !verified.value ? props.turn.facts || [] : []))
const numbers = computed(() => facts.value.filter((f) => /^[+-]?[\d,.]+%?$/.test(String(f.value))))
const table = computed(() => pivot(numbers.value))
const analysis = computed(() => (valid.value ? props.turn.analysis || [] : []))
const structured = computed(() => verified.value || (props.turn.qa_mode === 'llm_native' && analysis.value.length))
const prose = computed(() =>
  renderAnswer(structured.value ? { ...props.turn, answer: props.turn.narrative } : props.turn,
    props.selected, facts.value.length, analysis.value.length),
)
const trace = computed(() => Object.entries(props.turn.pipeline_trace_summary?.stages || {}))
const badge = computed(
  () =>
    card.value ? '等待确认' : verified.value ? (props.turn.status === 'partial' ? '部分回答 · 表格已核验' : '表格已核验') : ({
      partial: '部分回答',
      not_found: '资料不足',
      error: '回答失败',
      interrupted: '未完成',
      answered: ['verified', 'passed'].includes(props.turn.execution_trace?.verification_status)
        ? '已核验' : props.turn.execution_trace?.verification_status === 'failed' ? '核验失败' : '已回答',
    })[props.turn.status] || '未核验',
)
// The ordered list supplies the number. Keep periods in years and decimals.
function moduleTitle(title) {
  const ordinal = /^(?:模块[一二三四五六七八九十\d]{1,3}(?:\s+|[：:、])|[（(][一二三四五六七八九十\d]{1,3}[）)]|[一二三四五六七八九十\d]{1,3}(?:[、）)]|[.．](?!\d)))\s*/
  return title.trim().replace(ordinal, '') || title
}
function rowSources(row) {
  return [...new Map(row.sources.map((src) => [src.ref_id, src])).values()]
}
function choose(id, quote) {
  if (cited(id)) emit('choose', refId(id), quote)
}
</script>
<template>
  <div v-if="turn.status === 'running'" role="status">
    <div class="fl active"><LoaderCircle class="spin" />{{ turn.stage }}…</div>
    <p class="preview">{{ turn.preview }}</p>
  </div>
  <template v-else>
    <button class="switch fl" :aria-expanded="opened" :disabled="!trace.length" @click="opened = !opened">
      <span class="status" :class="{ warn: turn.status !== 'answered' }">{{ badge }}</span>
      <template v-if="trace.length">· 执行轨迹 <ChevronDown /></template>
    </button>
    <div v-if="opened" class="pathlog">
      <div v-for="[key, state] in trace" :key="key" class="fl">
        <CircleCheck v-if="state === 'executed'" />{{ stages[key] || key }}
        <span v-if="state !== 'executed'">{{ state === 'skipped' ? '已跳过' : state }}</span>
      </div>
    </div>
    <p v-if="turn.session_rewrite?.rewritten && !turn.session_rewrite?.clarification_completed" class="mut">
      按「{{ turn.session_rewrite.standalone_query }}」理解
    </p>
    <div v-for="(item, i) in analysis" :key="i" class="point">
      <span class="kind">{{ item.kind === 'inference' ? '分析推断' : '原文披露' }}</span>{{ item.point }}
      <button
        v-for="id in new Set(item.refs)"
        :key="id"
        class="ref"
        :disabled="!cited(id)"
        :aria-pressed="selected === refId(id)"
        @click="choose(id, analysisQuotes(item, refId(id))[0])"
      >
        [{{ refId(id) }}]
      </button>
    </div>
    <div v-for="fact in facts.filter((f) => !numbers.includes(f))" :key="fact.ref + fact.label" class="point">
      <span class="mut">{{ [fact.company, fact.period, fact.scope].filter(Boolean).join(' · ') }}</span>
      <div>
        <strong v-if="fact.label !== fact.value">{{ fact.label }}　</strong>{{ fact.value }}{{ unit(fact) }}
        <button
          v-if="cited(fact.ref)"
          class="ref"
          :aria-pressed="selected === refId(fact.ref)"
          @click="choose(fact.ref, fact.quote)"
        >
          [{{ refId(fact.ref) }}]
        </button>
      </div>
    </div>
    <div v-if="numbers.length === 1" class="single" :class="{ linked: selected === refId(numbers[0].ref) }">
      <div class="mut">
        {{ [numbers[0].company, numbers[0].period, numbers[0].scope].filter(Boolean).join(' · ') }}
      </div>
      <strong>{{ numbers[0].label }}</strong>
      <div>
        <button class="amount" :disabled="!cited(numbers[0].ref)" @click="choose(numbers[0].ref, numbers[0].quote)">
          {{ formatted(numbers[0].value) }} <small>{{ unit(numbers[0]) }}</small>
        </button>
        <button
          v-if="cited(numbers[0].ref)"
          class="ref"
          :aria-pressed="selected === refId(numbers[0].ref)"
          @click="choose(numbers[0].ref, numbers[0].quote)"
        >
          [{{ refId(numbers[0].ref) }}]
        </button>
      </div>
    </div>
    <div v-else-if="numbers.length" class="grid">
      <table>
        <thead>
          <tr>
            <th>公司 / 指标</th>
            <th>口径 / 单位</th>
            <th v-for="period in table.periods" :key="period">{{ period }}</th>
          </tr>
        </thead>
        <tbody>
          <tr v-for="({ fact, cells }, i) in table.rows" :key="i">
            <th>
              <span class="mut">{{ shortName(fact.company) }}</span
              ><br />{{ fact.label }}
            </th>
            <td>{{ fact.scope || '—' }}<br />{{ unit(fact) || '—' }}</td>
            <td v-for="(cell, index) in cells" :key="index">
              <span v-if="!cell.length">—</span>
              <div v-for="(v, n) in cell" :key="n" :class="{ linked: selected === refId(v.ref) }">
                <button class="amount" :disabled="!cited(v.ref)" @click="choose(v.ref, v.quote)">
                  {{ formatted(v.value) }}
                </button>
                <button
                  v-if="cited(v.ref)"
                  class="ref"
                  :aria-pressed="selected === refId(v.ref)"
                  @click="choose(v.ref, v.quote)"
                >
                  [{{ refId(v.ref) }}]
                </button>
              </div>
            </td>
          </tr>
        </tbody>
      </table>
    </div>
    <div v-if="turn.execution_trace?.dag_node_count && turn.calculations?.length && valid" class="conclusion">
      {{ turn.calculations.at(-1).label }}
      <strong>{{ formatted(turn.calculations.at(-1).computed_value) }} {{ turn.calculations.at(-1).result_unit }}</strong>
    </div>
    <section v-if="card" class="confirmation">
      <strong>{{ card.prompt || card.question }}</strong>
      <ol v-if="card.plan_preview?.length">
        <li v-for="(module, i) in card.plan_preview" :key="i">{{ moduleTitle(module) }}</li>
      </ol>
      <button v-for="option in card.options" :key="option" :disabled="inactive"
              @click="emit('confirm', option)">{{ option }}</button>
    </section>
    <div v-else-if="prose" class="prose" @click="choose($event.target.dataset.id)" v-html="prose"></div>
    <section v-if="verified" class="verified">
      <div class="fl">
        <strong>{{ expanded ? '全部核验数据' : '已核验数据' }}</strong>
        <button v-if="verified.rows.length > verified.summary.length" class="ref" :aria-expanded="expanded"
                @click="expanded = !expanded">
          {{ expanded ? '收起明细' : '查看全部 ' + verified.rows.length + ' 项' }}
        </button>
      </div>
      <div class="grid">
        <table>
          <thead><tr><th>公司与指标</th><th>年度</th><th>原值</th><th>约合亿元</th><th>来源 · 物理页</th></tr></thead>
          <tbody>
            <tr v-for="(row, index) in rows" :key="index">
              <th><span class="mut">{{ shortName(row.company) }} · {{ row.scope === 'parent' ? '母公司' : row.scope === 'consolidated' ? '合并' : '口径未注明' }}</span>
                <br />{{ row.label }}</th>
              <td>{{ row.period }}</td>
              <td>{{ formatted(row.value) }}{{ row.unit }}</td>
              <td>{{ row.amount_yi == null ? '—' : formatted(row.amount_yi) }}</td>
              <td><button v-for="src in rowSources(row)" :key="src.ref_id" class="ref" :disabled="!cited(src.ref_id)"
                :aria-pressed="selected === src.ref_id" @click="choose(src.ref_id)">
                {{ src.source_report_year }} 年报 · {{ src.pages?.join('、') || src.physical_page }} 页
              </button></td>
            </tr>
          </tbody>
        </table>
      </div>
      <p v-for="(calc, i) in turn.calculations" :key="i" class="mut">{{ calc.label }}计算式：{{ calc.formula }}</p>
    </section>
    <div v-for="gap in turn.missing" :key="gap" class="gap">{{ gap }}</div>
    <div v-if="refs.length && !verified" class="sources fl">
      参考资料<button
        v-for="r in refs"
        :key="r.ref_id"
        class="ref"
        :aria-pressed="selected === r.ref_id"
        @click="choose(r.ref_id)"
      >
        [{{ r.ref_id }}]
      </button>
    </div>
    <button v-if="['interrupted', 'error'].includes(turn.status)" class="again" @click="emit('retry')">
      重新提问
    </button>
    <button
      v-for="query in turn.follow_up_suggestions"
      :key="query"
      class="suggestion fl"
      @click="emit('fill', query)"
    >
      <CornerDownRight />{{ query }}
    </button>
  </template>
</template>
