<script setup>
import { computed, ref, nextTick, watch } from 'vue'
import {
  ArrowUp,
  ArrowUpLeft,
  ChartNoAxesColumn,
  ChevronDown,
  Library,
  RefreshCw,
  Scale,
  TextSearch,
  X,
} from '@lucide/vue'
import { shortName } from './answer'

const props = defineProps({ documents: Array, home: Boolean, busy: Boolean })
const draft = defineModel()
const emit = defineEmits(['send'])
const input = ref(null)
const show = ref(false)
const page = ref(0)
const examples = computed(() => {
  const rows = props.documents
  if (!rows.length) return []
  const { company, years } = rows[page.value % rows.length]
  const name = shortName(company)
  const current = years.at(-1)
  const prior = years.at(-2)
  const other = rows.find((r) => r.company !== company && r.years.includes(current))
  const queries = [
    name + (prior || current) + '年营业收入是多少？',
    prior
      ? name + prior + '年和' + current + '年合并营业收入分别是多少元？'
      : name + current + '年合并营业收入和净利润分别是多少？',
    name + current + '年经营现金流变动的原因是什么？',
  ]
  if (page.value % 2)
    return [
      name + current + '年合并净利润是多少？',
      other ? name + '和' + shortName(other.company) + current + '年营业收入分别是多少？' : queries[1],
      name + current + '年营业收入同比增长多少？',
    ]
  return queries
})
const span = computed(() => {
  const rows = props.documents
  if (!rows.length) return ''
  const years = rows[0].years
  if (rows.some((r) => r.years.join() !== years.join())) return '年度报告'
  if (years.length > 1 && years.at(-1) - years[0] === years.length - 1)
    return years[0] + '–' + years.at(-1) + ' 年报'
  return years.length <= 3 ? years.join('、') + ' 年报' : '年度报告'
})
function submit() {
  if (!props.busy && draft.value.trim()) {
    show.value = false
    emit('send')
  }
}
function enter(event) {
  if (event.isComposing || event.keyCode === 229 || event.shiftKey) return
  event.preventDefault()
  submit()
}
function focus() {
  nextTick(() => input.value.focus())
}
function pick(query) {
  draft.value = query
  focus()
}
defineExpose({ focus })
watch(
  [draft, () => props.home],
  () => {
    const field = input.value
    field.style.height = 'auto'
    field.style.height = field.scrollHeight + 'px'
  },
  { flush: 'post' },
)
</script>
<template>
  <div
    class="box"
    @keydown.esc.prevent="show = false"
    @focusout="!$event.currentTarget.contains($event.relatedTarget) && (show = false)"
  >
    <textarea
      ref="input"
      v-model="draft"
      :rows="home ? 2 : 1"
      maxlength="4000"
      :disabled="busy"
      aria-label="财报问题"
      :placeholder="home ? '输入公司、年份或财务问题…' : '继续追问…'"
      @keydown.enter="enter"
      @focus="show = false"
    ></textarea>
    <div class="fl apart">
      <button v-if="documents.length" class="catalog fl" :aria-expanded="show" @click="show = !show">
        <Library />已收录
        <span class="company"
          >{{
            documents.length > 3
              ? documents.length + ' 家公司'
              : documents.map((row) => shortName(row.company)).join('、')
          }}
          ·</span
        >
        {{ span }}<ChevronDown />
      </button>
      <span v-else class="mut">收录范围暂不可用</span>
      <button class="send" aria-label="发送问题" :disabled="busy || !draft.trim()" @click="submit">
        <ArrowUp />
      </button>
    </div>
    <div v-if="show" class="pop">
      <div class="fl apart">
        <b>当前收录财报范围</b
        ><button class="square" aria-label="关闭收录范围" @click="show = false"><X /></button>
      </div>
      <div v-for="doc in documents" :key="doc.company" class="issuer fl apart">
        {{ shortName(doc.company) }}<span>{{ doc.years.join('、') }}</span>
      </div>
    </div>
  </div>
  <div v-if="home && examples.length" class="examples">
    <div class="fl apart mut">
      试试这样问<button class="fl rotate" @click="page++"><RefreshCw />换一组</button>
    </div>
    <button
      v-for="(query, i) in examples"
      :key="query"
      class="fl question"
      @click="pick(query)"
    >
      <component :is="[ChartNoAxesColumn, Scale, TextSearch][i]" />{{ query }}<ArrowUpLeft />
    </button>
  </div>
</template>
