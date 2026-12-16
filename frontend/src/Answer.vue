<script setup>
import { computed, ref } from 'vue'
import { ChevronDown, CircleCheck, CornerDownRight, LoaderCircle } from '@lucide/vue'
import { analysisQuotes, formatted, pivot, refId, renderAnswer, shortName, stages, uniqueRefs, unit } from './answer'

const props = defineProps({ turn: Object, selected: String })
const emit = defineEmits(['choose', 'fill', 'retry'])
const opened = ref(false)
const refs = computed(() => uniqueRefs(props.turn))
const cited = (id) => refs.value.some((r) => r.ref_id === refId(id))
const valid = computed(() => ['answered', 'partial'].includes(props.turn.status))
const facts = computed(() => (valid.value ? props.turn.facts || [] : []))
const numbers = computed(() => facts.value.filter((f) => /^[+-]?[\d,.]+%?$/.test(String(f.value))))
const table = computed(() => pivot(numbers.value))
const analysis = computed(() => (valid.value ? props.turn.analysis || [] : []))
const prose = computed(() =>
  renderAnswer(props.turn, props.selected, facts.value.length, analysis.value.length),
)
const trace = computed(() => Object.entries(props.turn.pipeline_trace_summary?.stages || {}))
const badge = computed(
  () =>
    ({
      partial: '部分回答',
      not_found: '资料不足',
      error: '回答失败',
      interrupted: '未完成',
      answered: props.turn.pipeline_trace_summary?.stages?.judge === 'executed' ? '已核验' : '无核验记录',
    })[props.turn.status] || '未核验',
)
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
    <p v-if="turn.session_rewrite?.rewritten" class="mut">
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
    <div v-if="prose" class="prose" @click="choose($event.target.dataset.id)" v-html="prose"></div>
    <div v-for="gap in turn.missing" :key="gap" class="gap">{{ gap }}</div>
    <div v-if="refs.length" class="sources fl">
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
