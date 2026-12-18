import { ref } from 'vue'

export const needToken = ref(false)
let bearer = ''
export function authenticate(value) {
  bearer = value.trim()
  needToken.value = false
}

export async function request(path, { body, method = 'GET', signal } = {}) {
  const headers = {}
  if (body) headers['Content-Type'] = 'application/json'
  if (bearer) headers.Authorization = 'Bearer ' + bearer
  const response = await fetch('/v1' + path, {
    method,
    signal,
    headers,
    body: JSON.stringify(body),
    redirect: 'error',
    cache: 'no-store',
  })
  if (response.status === 401) needToken.value = true
  if (!response.ok) {
    const error = new Error('HTTP ' + response.status)
    error.status = response.status
    throw error
  }
  return response
}

export async function json(path, options) {
  return (await request(path, options)).json()
}

// POST streams can split UTF-8 characters, CRLF and event boundaries across reads.
export async function readAnswer(stream, progress) {
  const reader = stream.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let failure
  try {
    while (true) {
      const { value, done } = await reader.read()
      buffer += decoder.decode(value, { stream: !done })
      const blocks = buffer.split(/\r?\n\r?\n/)
      buffer = blocks.pop()
      for (const block of blocks) {
        const event = /^event: *(.*)$/m.exec(block)?.[1]
        if (!event) continue
        if (event === 'done') throw new Error(failure || 'interrupted')
        const data = JSON.parse([...block.matchAll(/^data: ?(.*)$/gm)].map((m) => m[1]).join('\n'))
        if (event === 'final' && data.status) return data
        if (event === 'error') failure = data.error_code || data.code
        if (event === 'stage' || event === 'delta') progress(event, data)
      }
      if (done) throw new Error(failure || 'interrupted')
    }
  } finally {
    await reader.cancel().catch(() => {})
  }
}

export const runtime = ref(null)

export async function catalog() {
  const status = await json('/kb/status')
  runtime.value = status
  const version = status.current?.kb_version_id
  if (!version) return []
  const snapshot = await json('/kb/status?catalog_version=' + encodeURIComponent(version))
  return Object.entries(snapshot.annual_catalog || {})
    .map(([company, values]) => ({
      company,
      years: [...new Set(values.filter(Number.isInteger))].sort((a, b) => a - b),
    }))
    .filter((row) => row.years.length)
}
