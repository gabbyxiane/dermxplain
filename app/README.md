# DermXplain app (offline PWA)

Built from the Figma Make prototype (React + Vite + Tailwind). Adds:
- `vite-plugin-pwa`: service worker + install manifest, so the app works offline after the first visit
- `@litertjs/core`: runs the INT8 `.tflite` model in the browser (WASM CPU, WebGPU when available)
- `src/ml/gradcampp.js`: on-device Grad-CAM++ (closed form, no gradients needed)
- `src/ml/triage.js`: four-tier triage rules (proposal Table 10)

## Run it (VS Code terminal, inside `app/`)

```
npm install        # first time only
npm run dev        # open http://localhost:5173
npm test           # JS vs Python parity checks
npm run build      # production build in dist/
npm run preview    # serve the production build (service worker active)
```
