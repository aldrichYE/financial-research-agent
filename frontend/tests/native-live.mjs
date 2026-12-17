// Real generation, opt in explicitly and point at an isolated session DB.
import { chromium, expect } from '@playwright/test'
import { writeFile } from 'node:fs/promises'

const base = process.env.QA_WEB_URL
if (!base || process.env.QA_GENERATE !== '1') throw new Error('Set QA_WEB_URL and QA_GENERATE=1')
const browser = await chromium.launch({ channel: process.env.QA_BROWSER || 'chrome' })
const page = await browser.newPage({ viewport: { width: 1360, height: 900 } })
const requests = []
page.on('request', (req) => {
  if (req.url().endsWith('/v1/qa/stream')) requests.push(req.postDataJSON())
})
page.on('pageerror', (err) => console.error(err))
const article = page.locator('article')
const record = async (name) => {
  if (process.env.QA_SHOTS) await page.screenshot({ path: process.env.QA_SHOTS + '/' + name + '.png' })
}
try {
  await page.goto(base)
  const mode = page.getByLabel('问答模式')
  await expect(mode).toHaveValue('legacy')
  await mode.selectOption('llm_native')
  const input = page.getByLabel('财报问题')
  await input.fill('帮我做一份比亚迪的深度财务分析，先说你要怎么拆。')
  await input.press('Enter')
  const card = article.first().locator('.confirmation')
  await expect(card.locator('li').first()).toBeVisible({ timeout: 90000 })
  await record('plan')
  const option = card.locator('button').first()
  const selected = await option.innerText()
  await option.click()
  await expect(article).toHaveCount(2)
  await expect(article.last().locator('.status')).toBeVisible({ timeout: 120000 })
  expect(requests).toHaveLength(2)
  expect(requests[1].question).toBe(selected)
  expect(requests[1].qa_mode).toBe('llm_native')
  const history = await (await page.request.get(base + '/v1/sessions/' + requests[1].session_id)).json()
  if (process.env.QA_SHOTS) {
    await writeFile(process.env.QA_SHOTS + '/confirm.json', JSON.stringify({ requests, history }, null, 2))
  }
  const [first, next] = history.turns
  console.log(first.run_id, next.run_id, next.status, next.verified_table?.rows.length, next.answer.slice(0, 150))
  expect(first.clarification.clarification_type).toBe('approach_choice')
  expect(next.session_rewrite.clarification_completed).toBe(true)
  expect(next.kb_version_id).toBe(first.kb_version_id)
  expect(requests[1].expected_latest_turn_id).toBe(first.turn_id)
  await expect(option).toBeDisabled()
  const panel = article.last().locator('.verified')
  const rows = panel.locator('tbody tr')
  await expect(rows).toHaveCount(next.verified_table.summary.length)
  if (next.verified_table.rows.length > next.verified_table.summary.length) {
    await panel.getByRole('button', { name: /查看全部/ }).click()
    await expect(rows).toHaveCount(next.verified_table.rows.length)
    await panel.getByRole('button', { name: '收起明细' }).click()
  }
  await panel.scrollIntoViewIfNeeded()
  await record('table')
  const response = page.waitForResponse((r) => r.url().includes('/evidence?'))
  await rows.first().locator('td button').first().click()
  expect((await response).status()).toBe(200)
} finally {
  await browser.close()
}
