/// <reference types="vitest/config" />
import { defineConfig } from 'vite';
import { VitePWA } from 'vite-plugin-pwa';

// Dashboard for ADR-092 — Vite + Lit + WASM in a Web Worker.
// Hosted at /RuView/nvsim/ on GitHub Pages; base path is configurable
// via NVSIM_BASE so local dev (npm run dev) stays at "/".
const env = (globalThis as { process?: { env?: Record<string, string | undefined> } }).process?.env ?? {};
const base = env.NVSIM_BASE ?? '/';

// WeView: the sensing server sends no CORS headers, so the dashboard posts
// camera hints to its own origin and the dev/preview server forwards that
// one path to the sensing server's HTTP port. Only this path: with
// `vite --host`, a wider proxy would hand LAN clients every /api/v1
// endpoint of a loopback-only server. changeOrigin rewrites Host to the
// target, which the server's Host allowlist accepts.
const sensingProxy = {
  '/api/v1/camera-hint': { target: env.SENSING_HTTP ?? 'http://localhost:8080', changeOrigin: true },
};

export default defineConfig({
  base,
  publicDir: 'public',
  worker: {
    format: 'es',
  },
  plugins: [
    VitePWA({
      registerType: 'autoUpdate',
      includeAssets: [
        'nvsim-pkg/nvsim.js',
        'nvsim-pkg/nvsim_bg.wasm',
      ],
      manifest: {
        name: 'nvsim — NV-Diamond Magnetometer Simulator',
        short_name: 'nvsim',
        description: 'Deterministic forward simulator for NV-diamond magnetometry. WASM-backed CW-ODMR pipeline with witness-grade SHA-256 proofs.',
        theme_color: '#0d1117',
        background_color: '#0d1117',
        display: 'standalone',
        scope: base,
        start_url: base,
        icons: [
          {
            src: 'icon-192.svg',
            sizes: '192x192',
            type: 'image/svg+xml',
            purpose: 'any maskable',
          },
          {
            src: 'icon-512.svg',
            sizes: '512x512',
            type: 'image/svg+xml',
            purpose: 'any maskable',
          },
        ],
      },
      workbox: {
        globPatterns: ['**/*.{js,css,html,svg,wasm,woff,woff2}'],
        // WASM is large; bump the precache size budget so workbox doesn't
        // skip nvsim_bg.wasm.
        maximumFileSizeToCacheInBytes: 8 * 1024 * 1024,
      },
      devOptions: {
        enabled: false,
      },
    }),
  ],
  build: {
    target: 'es2022',
    sourcemap: true,
    rollupOptions: {
      output: {
        // Function form: Vite 8 (Rolldown) no longer accepts the object form.
        manualChunks(id: string) {
          if (/[\\/]node_modules[\\/](lit|lit-html|lit-element|@lit)[\\/]/.test(id)) return 'lit';
          if (/[\\/]node_modules[\\/]@preact[\\/]signals-core[\\/]/.test(id)) return 'signals';
          return undefined;
        },
      },
    },
  },
  test: {
    // tests/ holds Playwright specs (run via `npm run test:e2e`), not Vitest.
    exclude: ['**/node_modules/**', '**/dist/**', 'tests/**'],
    passWithNoTests: true,
  },
  preview: {
    proxy: sensingProxy,
  },
  server: {
    port: 5173,
    strictPort: true,
    proxy: sensingProxy,
    fs: {
      allow: ['..', '.'],
    },
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
});
