import {defineConfig} from 'vite'

export default defineConfig({
  server: {
    watch: {ignored: ['**/src-tauri/**', '**/laboratory/**', '**/.venv/**']},
    fs: {deny: ['.env', '.env.*', '*.{crt,pem}', '**/.git/**', '**/laboratory/**', '**/.venv/**']}
  }
})
