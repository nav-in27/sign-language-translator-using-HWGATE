import { defineConfig } from 'vite'
import { cpSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import react from '@vitejs/plugin-react'

for (const name of ['camera_utils','drawing_utils','holistic']) {
  const local = path => fileURLToPath(new URL(path, import.meta.url))
  cpSync(local(`node_modules/@mediapipe/${name}`), local(`public/mediapipe/${name}`), { recursive: true })
}

export default defineConfig({
  plugins: [react()],
})
