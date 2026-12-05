// DermXplain build config. Adapted from the Figma Make export: Figma-only plugins removed,
// PWA (offline service worker + install manifest) and LiteRT.js WASM copying added.
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { VitePWA } from "vite-plugin-pwa";
import { viteStaticCopy } from "vite-plugin-static-copy";
import path from "node:path";

export default defineConfig({
  // GitHub Pages serves the app from /dermxplain/; local dev uses /
  base: process.env.GITHUB_PAGES ? "/dermxplain/" : "/",
  plugins: [
    react(),
    tailwindcss(),
    // LiteRT.js runtime files are served from our own origin so inference works offline
    viteStaticCopy({
      targets: [{ src: "node_modules/@litertjs/core/wasm/*", dest: "litert-wasm" }],
    }),
    VitePWA({
      // "prompt": a new version waits until the user taps Update, so an assessment in progress is never reloaded away
      registerType: "prompt",
      // public files are already matched by globPatterns below; listing them here too duplicated
      // assets/demo-lesion.png in the precache list, which made Workbox abort precaching silently
      includeAssets: [],
      manifest: {
        name: "DermXplain Clinical Decision Support",
        short_name: "DermXplain Clinical Decision Support",
        description: "Offline-capable, explainable skin assessment and triage support for rural healthcare workers.",
        theme_color: "#102f43",
        background_color: "#e9f3f8",
        display: "standalone",
        orientation: "any",
        icons: [
          { src: "icons/icon-192.png", sizes: "192x192", type: "image/png" },
          { src: "icons/icon-512.png", sizes: "512x512", type: "image/png" },
          { src: "icons/icon-maskable-512.png", sizes: "512x512", type: "image/png", purpose: "maskable" },
        ],
      },
      workbox: {
        // cache the app shell, the model and the WASM runtime at install: everything works offline afterwards
        globPatterns: ["**/*.{js,css,html,png,jpg,svg,woff2,json,tflite}"],
        globIgnores: ["litert-wasm/**"],
        maximumFileSizeToCacheInBytes: 30 * 1024 * 1024,
        clientsClaim: true, // control the page on first install, so the WASM fetch below is cached
        // LiteRT.js ships 4 WASM builds (~11 MB each); the browser picks one at startup.
        // Cache only that one, the first time it loads (the app preloads it on launch).
        runtimeCaching: [
          {
            urlPattern: ({ url }) => url.pathname.includes("/litert-wasm/"),
            handler: "CacheFirst",
            options: { cacheName: "litert-wasm", expiration: { maxEntries: 8 } },
          },
        ],
      },
    }),
  ],
  resolve: { alias: { "@": path.resolve(import.meta.dirname, "./src") } },
  server: { port: 5173 },
});
