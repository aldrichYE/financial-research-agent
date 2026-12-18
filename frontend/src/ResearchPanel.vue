<script setup>
import { computed } from 'vue'
import { factCards, formatted, stages } from './answer'

const props = defineProps({ turn: Object })
const trace = computed(() => props.turn.execution_trace)
// Older sessions copied the answer status into the verification field.
const verdict = computed(() => ['passed', 'verified', 'failed'].includes(trace.value?.verification_status)
  ? trace.value.verification_status : 'unavailable')
const cards = computed(() => factCards(props.turn))
defineEmits(['choose'])
</script>

<template>
  <aside class="research" aria-label="原表与执行记录">
    <h3>原表证据 <small>{{ cards.length }} 项</small></h3>
    <p v-if="!cards.length" class="mut">{{ turn.status === 'not_found' ? '未找到可核验的原表数据' : '暂无原表事实' }}</p>
    <button v-for="{ fact, source, pages } in cards" :key="source.ref_id + fact.label" class="fact-card"
            @click="$emit('choose', source.ref_id, fact.quote)">
      <span class="mut">{{ fact.company }} · {{ fact.period }} · {{ fact.scope }}</span>
      <b>{{ fact.label }}　{{ formatted(fact.value) }} {{ fact.unit }}</b>
      <span class="page-link">{{ source.document_title || source.source }} · p.{{ pages }}</span>
      <span class="excerpt">{{ fact.quote }}</span>
    </button>
    <details v-for="item in turn.restatements" :key="item.revised.chunk_id" open>
      <summary>版本对照 · {{ formatted(item.delta) }} {{ item.unit }}</summary>
      <p>原报 p.{{ item.original.physical_page }} · {{ item.original.quote }}</p>
      <p>重述 p.{{ item.revised.physical_page }} · {{ item.revised.quote }}</p>
      <template v-if="item.note">
        <b>会计政策附注 · p.{{ item.note.pages.join('–') }}</b>
        <p class="excerpt">{{ item.note.quote }}</p>
      </template>
    </details>
    <details v-if="trace" class="execution">
      <summary>Execution Trace · 执行记录</summary>
      <p>{{ trace.qa_mode }} / {{ trace.branch }} · 总耗时 {{ typeof trace.elapsed_ms === 'number' ? trace.elapsed_ms + ' ms' : 'unavailable' }}</p>
      <p>回答状态 {{ trace.answer_status ?? turn.status ?? 'unavailable' }} · 核验状态 {{ verdict }}</p>
      <p>截止日 {{ trace.as_of_date || '不限' }} · {{ trace.kb_version_id }}</p>
      <div v-for="(step, key) in trace.stages" :key="key" class="fl apart">
        <span>{{ stages[key] || key }} · {{ step.status }}</span>
        <code>{{ typeof step.elapsed_ms === 'number' ? step.elapsed_ms + ' ms' : 'unavailable' }}</code>
      </div>
      <p>SQL 命中 {{ trace.sql_hits }} · DAG 节点 {{ trace.dag_node_count }} · 引用 {{ trace.citation_count }}</p>
      <p>{{ trace.retrieval_mode }} · 检索 {{ trace.retrieval_calls }} 次 · 上下文 {{ trace.context_count }} 块</p>
      <p>正文 {{ trace.retrieval_hits?.prose ?? 'unavailable' }} · 表格 {{ trace.retrieval_hits?.table ?? 'unavailable' }}</p>
      <p v-for="(calc, i) in trace.calculations" :key="i">{{ calc.formula }}</p>
      <p>模型调用 {{ trace.model_calls }} · Tokens {{ trace.token_usage?.total_tokens ?? 'unavailable' }} · USD {{ trace.cost_usd }}</p>
      <code>{{ trace.request_id }}</code>
    </details>
  </aside>
</template>
