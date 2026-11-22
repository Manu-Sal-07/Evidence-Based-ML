import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The dev-server proxy is what lets the browser treat the API as same-origin
// during development. That matters for exactly one reason: ADR-008 puts the
// refresh token in an `httpOnly; SameSite=Lax` cookie, and a cross-origin
// dev setup (Vite on :5173, FastAPI on :8000) would need CORS plus
// `credentials: 'include'` on every request just to carry that cookie at
// all — real complexity bought for nothing, since production serves the
// built SPA and the API from the *same* origin behind Caddy anyway
// (deploy/Caddyfile routes `/api/*` to the api container on the same host).
// The proxy makes dev match that shape instead of inventing a second one.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      '/api': {
        // 127.0.0.1, not localhost: Node resolves "localhost" to the IPv6
        // loopback (::1) first on many setups, but uvicorn here only binds
        // the IPv4 wildcard (0.0.0.0) — so "localhost" intermittently
        // proxies to a closed port depending on the resolver, while the
        // literal IPv4 address always reaches the same socket uvicorn opened.
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
})
