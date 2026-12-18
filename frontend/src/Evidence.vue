<script setup>
import { computed, ref, watch } from 'vue'
import { FileText, X } from '@lucide/vue'
import { json } from './api'
import { physicalPages, excerpts, formatted, highlight, refId, uniqueRefs, unit } from './answer'

const props = defineProps({ turn: Object, id: String, session: String, preferred: String })
defineEmits(['close', 'choose'])
const chunk = ref(null)
const state = ref('')
const quote = ref('')
const content = ref(null)
const refs = computed(() => uniqueRefs(props.turn))
const source = computed(() => refs.value.find((r) => r.ref_id === props.id))
const hit = computed(() => excerpts(props.turn, props.id))
const table = computed(
  () => chunk.value?.is_table || source.value?.table_title || quote.value.trim().startsWith('|'),
)
const marks = computed(() => highlight(chunk.value?.text || '', quote.value))
const formulas = computed(() =>
  (props.turn.calculations || []).filter(
    (c) => c.formula && c.status === 'verified' && c.operands?.some((op) => refId(op.ref) === props.id),
  ),
)
const title = computed(
  () =>
    source.value.table_title ||
    chunk.value?.table_context?.split('\n')[0] ||
    source.value.section_title ||
    chunk.value?.section_title ||
    (table.value ? '表格摘录' : '正文摘录'),
)

watch(
  [hit, () => props.preferred],
  () => {
    quote.value = props.preferred || hit.value.quotes[0] || ''
    if (content.value) content.value.scrollTop = 0
  },
  { immediate: true },
)
watch(
  [source, () => props.turn],
  async ([r], _, cleanup) => {
    chunk.value = null
    const turn = props.turn
    state.value = '无法读取完整原文块'
    if (!turn.turn_id || !turn.kb_version_id || !r?.chunk_id || !r.doc_id) return
    const controller = new AbortController()
    cleanup(() => controller.abort())
    state.value = '正在读取来源…'
    try {
      const query = new URLSearchParams({ ref_id: r.ref_id, chunk_id: r.chunk_id })
      const data = await json(
        '/sessions/' + props.session + '/turns/' + turn.turn_id + '/evidence?' + query,
        { signal: controller.signal },
      )
      if (controller.signal.aborted) return
      if (
        data.doc_id !== r.doc_id ||
        data.chunk_id !== r.chunk_id ||
        data.ref_id !== r.ref_id ||
        data.kb_version_id !== turn.kb_version_id ||
        !data.text
      )
        throw new Error('mismatch')
      chunk.value = data
      state.value = ''
    } catch {
      if (!controller.signal.aborted) state.value = '完整原文暂不可用，已保留本轮来源。'
    }
  },
  { immediate: true },
)
</script>
<template>
  <aside v-if="source" class="evidence" aria-label="原文证据">
    <div class="fl apart">
      <strong class="fl"><FileText />原文证据</strong>
      <button class="square" aria-label="关闭证据" @click="$emit('close')"><X /></button>
    </div>
    <div class="tabs fl">
      <button
        v-for="r in refs"
        :key="r.ref_id"
        :aria-pressed="r === source"
        @click="$emit('choose', r.ref_id)"
      >
        [{{ r.ref_id }}]
      </button>
    </div>
    <div ref="content" class="econtent">
      <div class="document">
        {{
          chunk?.document_title ||
          source.document_title ||
          source.company ||
          source.source?.split(/[/\\]/).at(-1) ||
          source.doc_id
        }}
      </div>
      <span v-if="source.pages?.length" class="page">物理页 {{ physicalPages(source) }}</span>
      <h3>{{ title }}</h3>
      <div v-if="source.col_header" class="mut">原表列名　{{ source.col_header }}</div>
      <div v-for="(f, index) in hit.facts" :key="index" class="mut">
        {{ [f.period, f.scope, f.label, formatted(f.value) + unit(f)].filter(Boolean).join(' · ') }}
      </div>
      <section v-if="hit.quotes.length">
        <h4>{{ table ? '命中行' : '命中原句' }}</h4>
        <button
          v-for="q in hit.quotes"
          :key="q"
          class="excerpt"
          :aria-pressed="quote === q"
          @click="quote = q"
        >
          {{ q }}
        </button>
      </section>
      <p v-else class="mut">本轮没有保存摘录。</p>
      <details v-if="chunk" :key="id" class="context">
        <summary>查看完整原文块</summary>
        <p v-if="!marks && quote" class="mut">未找到唯一匹配，保留原文供核对。</p>
        <div class="original">
          <template v-if="marks"
            >{{ marks[0] }}<mark>{{ marks[1] }}</mark
            >{{ marks[2] }}</template
          ><template v-else>{{ chunk.text }}</template>
        </div>
      </details>
      <p v-if="state" class="mut">{{ state }}</p>
      <section v-if="formulas.length">
        <h4>计算过程</h4>
        <p v-for="calc in formulas" :key="calc.formula">{{ calc.label }} {{ calc.formula }}</p>
      </section>
    </div>
  </aside>
</template>
