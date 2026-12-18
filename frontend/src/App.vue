<script setup>
import { computed, nextTick, onMounted, onUnmounted, reactive, ref } from 'vue'
import { Library, PanelLeft, Pencil, Plus, X } from '@lucide/vue'
import { runtime, authenticate, catalog, json, needToken, readAnswer, request } from './api'
import ResearchPanel from './ResearchPanel.vue'
import { cases, shortName, stages } from './answer'
import Composer from './Composer.vue'
import Answer from './Answer.vue'
import Evidence from './Evidence.vue'

const narrow = window.matchMedia('(max-width: 800px)')
const sidebar = ref(!narrow.matches)
const documents = ref([])
const sessions = ref([])
const chat = ref({ turns: [], draft: '' })
const editor = ref(null)
const pending = new Map()
const drafts = new Map()
const selection = ref(null)
const token = ref('')
const notice = ref('')
const composer = ref(null)
const timeline = ref(null)
const qaMode = ref('legacy')
const customDate = ref('')
const caseDate = ref('')
const cutoff = computed({
  get: () => customDate.value || caseDate.value,
  set(date) {
    customDate.value = date
    caseDate.value = ''
  },
})
const availableCases = computed(() => cases.filter(item => !runtime.value?.allowed_companies ||
  runtime.value.allowed_companies.some(name => shortName(name) === item.issuer)))
function tryCase(item, date) {
  if (date) cutoff.value = date
  else caseDate.value = item.dates?.at(-1) || ''
  qaMode.value = 'legacy'
  send(null, null, item.question)
}
const home = computed(() => !chat.value.turns.length && !chat.value.loading)
let requestNumber = 0
const groups = computed(() => {
  const today = new Date().setHours(0, 0, 0, 0)
  const result = { 今天: [], '过去 7 天': [], 更早: [] }
  for (const session of sessions.value) {
    const age = today - Date.parse(session.created_at)
    result[age <= 0 ? '今天' : age <= 7 * 86400000 ? '过去 7 天' : '更早'].push(session)
  }
  return Object.entries(result).filter(([, items]) => items.length)
})

async function refresh() {
  const order = ++requestNumber
  try {
    const data = await json('/sessions')
    if (order === requestNumber) sessions.value = data
  } catch {
    if (order === requestNumber) notice.value = '暂时无法读取会话列表。'
  }
}
function connect() {
  notice.value = ''
  if (token.value) authenticate(token.value)
  token.value = ''
  refresh()
  catalog()
    .then((rows) => {
      documents.value = rows
    })
    .catch(() => {
      documents.value = []
      notice.value = '无法读取知识库状态。'
    })
}
function edit(session) {
  editor.value = { ...session }
  nextTick(() => document.querySelector('.edit-title')?.select())
}
async function rename() {
  const item = editor.value
  if (!item?.title.trim() || item.saving) return
  item.saving = true
  try {
    await json('/sessions/' + item.session_id + '/title', { method: 'PUT', body: { title: item.title } })
    if (editor.value === item) editor.value = null
    await refresh()
  } catch {
    item.saving = false
    notice.value = '标题未保存，请重新提交。'
  }
}
async function scrollEnd() {
  await nextTick()
  if (timeline.value) timeline.value.scrollTop = timeline.value.scrollHeight
}
async function openSession(id) {
  if (narrow.matches) sidebar.value = false
  if (id && id === chat.value.id && chat.value.busy) return
  if (chat.value.id) drafts.set(chat.value.id, chat.value.draft)
  editor.value = selection.value = null
  notice.value = ''
  const current = pending.get(id) || reactive({ id, turns: [], draft: drafts.get(id) || '' })
  chat.value = current
  if (!id) return
  if (!pending.has(id)) {
    current.loading = true
    try {
      current.turns = (await json('/sessions/' + id)).turns
      if (chat.value === current) qaMode.value = current.turns.at(-1)?.qa_mode || 'legacy'
    } catch {
      if (chat.value === current) {
        notice.value = '无法打开该会话，请从历史列表重试。'
        current.id = null
        current.draft = ''
      }
    } finally {
      current.loading = false
    }
  }
  if (chat.value === current) scrollEnd()
}

function fill(question) {
  chat.value.draft = question
  composer.value?.focus()
}
async function reconcile(current, turn, previousId) {
  // A disconnect after persistence can lose the final event. Reuse a saved
  // result before offering to repeat a relative question such as 上一年.
  const { turns } = await json('/sessions/' + current.id)
  if ((turns.at(-1)?.turn_id ?? null) === previousId) return
  const next = previousId ? turns.findIndex((entry) => entry.turn_id === previousId) + 1 : 0
  const recovered = (!previousId || next > 0) && turns[next]?.original_query === turn.original_query
  if (!recovered) {
    turn.answer = '会话已更新。请核对最新回答后再提问。'
    turns.push(turn)
  }
  current.turns = turns
  if (chat.value === current) {
    selection.value = null
    scrollEnd()
  }
}
async function send(retry, selectionTurn, choice) {
  const current = chat.value
  if (selectionTurn && current.turns.at(-1) !== selectionTurn) return
  const question = choice || retry?.original_query || current.draft.trim()
  const mode = selectionTurn ? 'llm_native' : retry?.qa_mode || qaMode.value
  const pin = selectionTurn
    ? { kb_version: selectionTurn.kb_version_id, as_of_date: selectionTurn.effective_as_of_date || selectionTurn.as_of_date }
    : retry?.pin || { as_of_date: cutoff.value || null }
  if (selectionTurn) qaMode.value = mode
  if (!question || current.busy || current.loading) return
  const turn = reactive({ original_query: question, qa_mode: mode, pin, status: 'running', preview: '', stage: '准备提问' })
  const previousId = current.turns.findLast((entry) => entry.turn_id)?.turn_id ?? null
  if (retry?.status === 'interrupted') current.turns.splice(current.turns.indexOf(retry), 1)
  if (!retry && !selectionTurn) current.draft = ''
  current.turns.push(turn)
  current.busy = true
  selection.value = null
  scrollEnd()
  try {
    if (!current.id) {
      const created = await json('/sessions', { method: 'POST' })
      current.id = created.session_id
      pending.set(current.id, current)
      refresh()
    } else pending.set(current.id, current)
    const response = await request('/qa/stream', {
      method: 'POST',
      body: {
        session_id: current.id, question, context_mode: 'session_working', expected_latest_turn_id: previousId,
        qa_mode: mode, ...pin,
        ...(runtime.value?.public_demo_mode ? { dry_run: true } : {}),
      },
    })
    const final = await readAnswer(response.body, (event, data) => {
      if (event === 'delta') turn.preview += data.text
      else turn.stage = stages[data.stage] || data.stage
    })
    Object.assign(turn, final, { preview: '', original_query: question })
  } catch (err) {
    turn.status = 'interrupted'
    turn.preview = ''
    turn.answer =
      err.status === 403 ? '当前权限或安全策略不允许此操作。' :
      err.message === 'timeout' ? '本次查询超时，请稍后重试。' :
      err.status === 429
        ? '请求较多，请稍后重试。'
        : err.message === 'session_conflict'
          ? '会话已更新，请重新打开历史后再提问。'
          : '连接中断，未收到完整回答。'
    if (current.id && !err.status) {
      try {
        await reconcile(current, turn, previousId)
      } catch {
        turn.answer = '连接中断，暂时无法确认回答是否保存。重新连接后可从历史查看。'
      }
    }
  } finally {
    current.busy = false
    pending.delete(current.id)
    refresh()
  }
}

function selectEvidence(turn, id, quote) {
  // Keep the selected turn at the same viewport offset across text reflow.
  const row = timeline.value?.children[chat.value.turns.indexOf(turn)]
  const offset = row?.getBoundingClientRect().top
  selection.value = id ? { turn, id, quote } : null
  nextTick(() => {
    if (row && timeline.value) timeline.value.scrollTop += row.getBoundingClientRect().top - offset
  })
}
function closeEvidence() {
  if (selection.value) selectEvidence(selection.value.turn, null)
}
function resize() {
  sidebar.value = !narrow.matches
}
function escape(event) {
  if (event.key !== 'Escape' || event.defaultPrevented) return
  if (selection.value) closeEvidence()
  else if (narrow.matches) sidebar.value = false
}
onMounted(() => {
  connect()
  narrow.addEventListener('change', resize)
  window.addEventListener('keydown', escape)
})
onUnmounted(() => {
  narrow.removeEventListener('change', resize)
  window.removeEventListener('keydown', escape)
})
</script>

<template>
  <div class="shell" :class="{ reading: selection }">
    <button v-if="sidebar" class="veil" aria-label="关闭导航" @click="sidebar = false"></button>
    <aside v-if="sidebar" class="rail">
      <div class="bar fl apart">
        <div class="brand fl">
          <svg width="27" height="27" viewBox="0 0 27 27" fill="currentColor" aria-hidden="true">
            <path d="M1 20 9 4h5L4 24zM7 24 17 4h5L12 24zM15 24 23 8l3 5-6 11z" /></svg
          >观澜
        </div>
        <button class="square" aria-label="收起侧栏" @click="sidebar = false"><PanelLeft /></button>
      </div>
      <button class="new fl" @click="openSession()"><Plus />新建对话</button>
      <nav aria-label="历史对话">
        <template v-for="[group, items] in groups" :key="group">
          <div class="group">{{ group }}</div>
          <div
            v-for="item in items"
            :key="item.session_id"
            class="history fl"
            :class="{ on: chat.id === item.session_id }"
          >
            <form v-if="editor?.session_id === item.session_id" @submit.prevent="rename">
              <input
                v-model="editor.title"
                maxlength="160"
                aria-label="对话标题"
                class="edit-title"
                @keydown.esc.prevent="editor = null"
                @blur="editor?.title.trim() ? rename() : (editor = null)"
              />
            </form>
            <template v-else>
              <button class="name" :title="item.title" @click="openSession(item.session_id)">
                {{ item.title }}
              </button>
              <button class="rename" :aria-label="'重命名 ' + item.title" @click="edit(item)">
                <Pencil />
              </button>
            </template>
          </div>
        </template>
      </nav>
      <div class="tail fl">
        <Library />{{ documents.length ? documents.length + ' 家公司 · 年度报告' : '年度报告' }}
      </div>
    </aside>
    <main class="desk" :class="{ answering: !home }">
      <header class="titlebar fl">
        <button v-if="!sidebar" class="square" aria-label="展开侧栏" @click="sidebar = true">
          <PanelLeft />
        </button>
        <strong>观澜 · 财报投研</strong>
        <span class="mode-badge">{{ !runtime ? (notice ? '连接异常' : '读取状态中') : runtime.public_demo_mode ? '离线 · 确定性' : runtime.llm_configured ? '在线 · 已配置模型' : '未配置模型' }}</span>
        <label class="cutoff">披露截止日 <input type="date" v-model="cutoff" :disabled="chat.busy" /></label>
        <button class="qa-mode" :disabled="chat.busy || !cutoff" @click="cutoff = ''">恢复默认</button>
        <select v-if="!runtime?.public_demo_mode" v-model="qaMode" class="qa-mode" aria-label="问答模式" :disabled="chat.busy || chat.loading">
          <option value="legacy">标准问答</option>
          <option value="llm_native">研究助手</option>
        </select>
      </header>
      <nav class="case-strip" aria-label="投研案例" v-if="availableCases.length">
        <section v-for="item in availableCases" :key="item.title">
          <button :disabled="chat.busy || chat.loading" :title="item.question" @click="tryCase(item)">
            <small>{{ item.issuer }}</small>{{ item.title }}
          </button>
          <div v-if="item.dates" class="date-pair">
            <button v-for="date in item.dates" :key="date" :disabled="chat.busy || chat.loading"
                    :aria-pressed="cutoff === date" @click="tryCase(item, date)">{{ date.slice(5) }}</button>
          </div>
        </section>
      </nav>
      <div v-if="notice" class="notice fl" role="alert">
        {{ notice }}<button @click="connect">重新连接</button>
      </div>
      <div v-if="chat.loading" class="loading">正在读取对话…</div>
      <div v-else-if="!home" ref="timeline" class="timeline">
        <article v-for="(turn, i) in chat.turns" :key="turn.turn_id || i" class="conversation">
          <div class="result-column">
          <div class="bubble">{{ turn.original_query }}</div>
          <Answer
            :turn="turn"
            :inactive="i !== chat.turns.length - 1 || chat.busy"
            @confirm="send(null, turn, $event)"
            :selected="selection?.turn === turn ? selection.id : null"
            @choose="(id, quote) => selectEvidence(turn, id, quote)"
            @fill="fill"
            @retry="send(turn)"
          />
          </div>
          <ResearchPanel v-if="turn.execution_trace" :turn="turn"
                         @choose="(id, quote) => selectEvidence(turn, id, quote)" />
        </article>
      </div>
      <div class="body">
        <div v-if="home" class="welcome"><h2>想查哪家公司的财报？</h2></div>
        <Composer
          ref="composer"
          v-model="chat.draft"
          :home="home"
          :documents="documents"
          :busy="chat.busy || chat.loading"
          @send="send()"
        />
      </div>
      <footer class="tip">重要数据请以财报原文为准</footer>
    </main>
    <template v-if="selection">
      <button class="shade" aria-label="返回回答" @click="closeEvidence"></button>
      <Evidence
        :turn="selection.turn"
        :id="selection.id"
        :preferred="selection.quote"
        :session="chat.id"
        @close="closeEvidence"
        @choose="selectEvidence(selection.turn, $event)"
      />
    </template>
    <div v-if="needToken" class="overlay">
      <form class="login" @submit.prevent="connect">
        <h3>连接财报服务</h3>
        <label>服务访问令牌<input v-model="token" type="password" autocomplete="off" required /></label>
        <p class="mut">仅用于本页请求，刷新后需重新输入。</p>
        <button class="new">连接</button>
      </form>
    </div>
  </div>
</template>
