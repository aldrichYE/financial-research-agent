// Run from frontend after starting the offline service. No model-enabled targets.
import { chromium, expect } from '@playwright/test'
import { readFileSync } from 'node:fs'
import { mkdir, mkdtemp } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { spawnSync, execFileSync } from 'node:child_process'
import assert from 'node:assert/strict'

const output = process.env.CAPTURE_GIF_DIR || fileURLToPath(new URL('../../docs/assets/', import.meta.url))
const captureDir = process.env.CAPTURE_PNG_DIR || await mkdtemp(join(tmpdir(), 'fra-demo-'))
await mkdir(captureDir, { recursive: true })
console.log('Capture directory:', captureDir)
const url = process.env.DEMO_URL || 'http://127.0.0.1:8000'
const frames = []
const recordVideo = process.env.RECORD_VIDEO === '1'
const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH })
async function capture(name, width, height) {
  const viewport = { width, height }
  const options = { viewport }
  if (recordVideo) options.recordVideo = { dir: captureDir, size: viewport }
  const context = await browser.newContext(options)
  const page = await context.newPage()
  const errors = []
  page.on('pageerror', e => errors.push(e.message))
  page.on('console', e => { if (e.type() === 'error') errors.push(e.text()) })
  page.setDefaultTimeout(15000)
  async function shot(label, include = true) {
    const overflow = await page.evaluate(() => [document.documentElement,
      ...document.querySelectorAll('.shell, .timeline, .conversation, .research, .case-strip, .evidence')]
      .filter(el => el.scrollWidth > el.clientWidth + 1).map(el => el.className || el.tagName))
    assert.deepEqual(overflow, [], label)
    const path = join(captureDir, name + '-' + label + '.png')
    await page.screenshot({ path, animations: 'disabled' })
    if (include && name === 'desktop') frames.push(path)
  }
  try {
    await page.goto(url)
    await expect(page.locator('.mode-badge')).toContainText('离线 · 确定性')
    const cutoff = page.locator('.cutoff input')
    async function reset() {
      await page.getByRole('button', { name: '恢复默认' }).click()
      await expect(cutoff).toHaveValue('')
    }
    const probes = [
      ['2025-03-24', '追溯重述', ['480,558,350', 'p.140']],
      ['2026-04-01', '现金流口径', ['尚未披露']],
      ['2026-04-02', '现金流口径', ['合并', '-27,561,161,950.79', '母公司', '13,562,876,417.14']],
    ]
    for (const [i, [date, title, values]] of probes.entries()) {
      await cutoff.fill(date)
      const request = page.waitForRequest(r => r.method() === 'POST' && new URL(r.url()).pathname === '/v1/qa/stream')
      await page.locator('.case-strip').getByRole('button', { name: title }).click()
      assert.equal((await request).postDataJSON().as_of_date, date)
      const turn = page.locator('.conversation').nth(i)
      await turn.locator('.execution').waitFor()
      for (const value of values) await expect(turn).toContainText(value)
      if (date === '2026-04-01') {
        await expect(turn.locator('.fact-card')).toHaveCount(0)
        await expect(turn.locator('.execution')).toContainText('回答状态 not_found')
      }
    }
    await reset()
    await page.reload()
    const steps = [
      ['追溯重述', 'start', ['490,398,945']],
      ['03-24', 'original', ['480,558,350', 'p.140']],
      ['03-25', 'revised', ['490,398,945', 'p.145', '9,840,595', 'p.184', '保证类质量保证']],
      ['现金流口径', 'scope', ['合并', '-27,561,161,950.79', 'p.72–73', '母公司', '13,562,876,417.14', 'p.74']],
      ['研发费用率', 'ratio', ['0.27']],
      ['报告期边界', 'missing', ['未覆盖']],
    ]
    for (const [i, [title, label, checks]] of steps.entries()) {
      if (label === 'scope') await reset()
      await page.locator('.case-strip').getByRole('button', { name: title }).click()
      const turn = page.locator('.conversation').nth(i)
      const trace = turn.locator('.execution')
      await trace.waitFor()
      for (const value of checks) await expect(turn).toContainText(value)
      if (title.startsWith('03')) await expect(page.locator('.cutoff input')).toHaveValue('2025-' + title)
      const cards = turn.locator('.fact-card')
      if (label === 'missing') await expect(cards).toHaveCount(0)
      const focus = label === 'ratio' ? turn.locator('.conclusion') :
        label === 'missing' ? turn.locator('.bubble') : cards.first()
      await focus.evaluate(el => el.scrollIntoView({ block: 'center' }))
      await shot(label)
      if (['revised', 'scope', 'ratio'].includes(label)) {
        await cards.first().click()
        await page.locator('.evidence .context summary').click()
        await expect(page.locator('.evidence .original')).toHaveText(/\S/)
        await shot(label + '-source', label !== 'ratio')
        await page.getByRole('button', { name: '关闭证据' }).click()
      }
      await trace.locator('summary').click()
      await expect(trace).toContainText('模型调用 0')
      if (label === 'ratio') {
        for (const value of ['DAG 节点 7', '6.5705%', '6.8453%', '未舍入']) await expect(trace).toContainText(value)
      }
      if (label === 'missing') await expect(trace).toContainText('上下文 0 块')
      await trace.evaluate(el => el.scrollIntoView({ block: 'end' }))
      await shot(label + '-trace', label === 'missing')
    }
    assert.deepEqual(errors, [])
  } finally {
    await context.close()
    if (recordVideo) await page.video().saveAs(join(captureDir, name + '.webm'))
  }
}

try {
  await capture('desktop', 1440, 900)
  await capture('mobile', 390, 844)
} finally {
  await browser.close()
}
// Nine five-second stills make the same length walkthrough on slow and fast hosts.
assert.equal(frames.length, 9)
if (spawnSync('ffmpeg', ['-version']).status === 0) {
  await mkdir(output, { recursive: true })
  execFileSync('ffmpeg', ['-loglevel', 'error', '-y', '-f', 'image2pipe', '-framerate', '1/5',
    '-vcodec', 'png', '-i', '-', '-vf', 'scale=1008:-2:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse',
    '-loop', '0', '-final_delay', '500', join(output, 'demo.gif')],
  { input: Buffer.concat(frames.map(path => readFileSync(path))) })
} else console.warn('Install ffmpeg for demo.gif. Saved PNG screenshots.')
