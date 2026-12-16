import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

const proxy = { '/v1': process.env.FINANCIAL_RAG_API_URL || 'http://127.0.0.1:8000' }
export default defineConfig({
  plugins: [vue()],
  server: { proxy },
  preview: { proxy },
  test: { environment: 'jsdom' },
})
