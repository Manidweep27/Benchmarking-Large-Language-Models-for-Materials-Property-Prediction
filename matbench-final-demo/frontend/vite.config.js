import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Requests to /api and /samples are forwarded to the Flask backend (app.py).
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:5000',
      '/samples': 'http://127.0.0.1:5000',
      '/download': 'http://127.0.0.1:5000',
    },
  },
})
