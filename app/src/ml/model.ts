// DermXplain on-device inference: LiteRT.js (TFLite in the browser) + Grad-CAM++ + triage.
// Nothing here sends data anywhere: the image is read into a canvas, analysed, and dropped.
import { loadLiteRt, loadAndCompile, Tensor, type CompiledModel } from "@litertjs/core";
import { gradCamPlusPlus } from "./gradcampp.js";
import { calibratedProbs, topK, triage, CLASSES } from "./triage.js";

const BASE = import.meta.env.BASE_URL;
// fp16 is the shipped model: full-INT8 lost most of its accuracy in the Dec 5 run (see log).
const MODEL_URL = `${BASE}model/dermxplain_fp16.tflite`;
const META_URL = `${BASE}model/model_meta.json`;
const WASM_DIR = `${BASE}litert-wasm/`;

export type ClassId = (typeof CLASSES)[number];

export interface ModelMeta {
  classes: ClassId[];
  temperature: number;
  img_size: number;
  feature_shape: [number, number, number]; // H, W, K of the last conv feature map
  dense_weights: number[][]; // K x C
  dense_bias: number[];
  version?: string;
  nevus_malignant_refer?: number; // tuned on validation for this model (v2+); v1 uses the triage.js default
}

export interface Analysis {
  probs: number[]; // calibrated, CLASSES order
  top3: { cls: ClassId; index: number; p: number }[];
  tier: "self_manageable" | "prompt_rhu" | "urgent_referral" | "emergency_referral";
  reason: string;
  uncertain: boolean;
  cam: Float32Array; // H*W, values 0..1
  camH: number;
  camW: number;
  cropUrl: string; // the exact square the model saw, for aligning the heatmap
  inferenceMs: number;
  totalMs: number;
  modelVersion: string;
  createdAt: Date;
}

let modelPromise: Promise<{ model: CompiledModel; meta: ModelMeta }> | null = null;

/** Load the runtime, model and head weights once; later calls reuse them (and work offline once cached). */
export function ensureModel() {
  if (!modelPromise) {
    modelPromise = (async () => {
      const [meta] = await Promise.all([
        fetch(META_URL).then((r) => {
          if (!r.ok) throw new Error(`model_meta.json: HTTP ${r.status}`);
          return r.json() as Promise<ModelMeta>;
        }),
        loadLiteRt(WASM_DIR),
      ]);
      // Runs on XNNPACK (WASM CPU); this is the path the latency benchmark measures.
      const model = await loadAndCompile(MODEL_URL, { accelerator: "wasm" });
      return { model, meta };
    })();
    modelPromise.catch(() => {
      modelPromise = null; // allow a retry after a failed load
    });
  }
  return modelPromise;
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not read the image"));
    img.src = src;
  });
}

/** Centre square crop, resized to `size` with bilinear (high-quality) smoothing. */
function centreCrop(img: HTMLImageElement, size: number): HTMLCanvasElement {
  const side = Math.min(img.naturalWidth, img.naturalHeight);
  const sx = (img.naturalWidth - side) / 2;
  const sy = (img.naturalHeight - side) / 2;
  const canvas = document.createElement("canvas");
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, sx, sy, side, side, 0, 0, size, size);
  return canvas;
}

export interface QualityReport {
  ok: boolean;
  brightness: number; // mean luminance 0..255
  sharpness: number; // variance of the Laplacian on a 224 px grey image
  minSide: number;
  skinFraction: number; // share of pixels with a skin-like colour (any skin tone), 0..1
  problems: ("too_dark" | "too_bright" | "blurry" | "too_small" | "not_skin")[];
}

/**
 * Simple capture-quality gate. Thresholds are first guesses, to be tuned on real phone photos.
 * Blur: variance of the Laplacian (Pech-Pacheco et al., 2000). Exposure: mean luminance.
 */
export async function checkQuality(src: string): Promise<QualityReport> {
  const img = await loadImage(src);
  const n = 224;
  const data = centreCrop(img, n).getContext("2d")!.getImageData(0, 0, n, n).data;
  const grey = new Float32Array(n * n);
  let sum = 0;
  let skin = 0;
  for (let i = 0; i < n * n; i++) {
    const r = data[i * 4], gr = data[i * 4 + 1], b = data[i * 4 + 2];
    const g = 0.299 * r + 0.587 * gr + 0.114 * b;
    grey[i] = g;
    sum += g;
    // Skin-colour test on chroma only (YCrCb, as OpenCV), so it works across skin tones. Widened from
    // Chai & Ngan (1999) and checked on DDI: 4 of 656 photos (all skin tones) fall below the cut-off,
    // while grey, green, blue and dark non-skin photos fall below it.
    const cr = (r - g) * 0.713 + 128;
    const cb = (b - g) * 0.564 + 128;
    if (cr >= 132 && cr <= 180 && cb >= 70 && cb <= 128) skin++;
  }
  const skinFraction = skin / (n * n);
  const brightness = sum / (n * n);
  let lsum = 0;
  let lsq = 0;
  let count = 0;
  for (let y = 1; y < n - 1; y++) {
    for (let x = 1; x < n - 1; x++) {
      const i = y * n + x;
      const l = grey[i - n] + grey[i + n] + grey[i - 1] + grey[i + 1] - 4 * grey[i];
      lsum += l;
      lsq += l * l;
      count++;
    }
  }
  const sharpness = lsq / count - (lsum / count) ** 2;
  const minSide = Math.min(img.naturalWidth, img.naturalHeight);
  const problems: QualityReport["problems"] = [];
  if (brightness < 45) problems.push("too_dark");
  if (brightness > 225) problems.push("too_bright");
  if (sharpness < 20) problems.push("blurry");
  if (minSide < 224) problems.push("too_small");
  if (skinFraction < 0.15) problems.push("not_skin");
  return { ok: problems.length === 0, brightness, sharpness, minSide, skinFraction, problems };
}

/** Run the full on-device pipeline on one image. */
export async function analyze(src: string): Promise<Analysis> {
  const t0 = performance.now();
  const { model, meta } = await ensureModel();
  const img = await loadImage(src);
  const size = meta.img_size;
  const crop = centreCrop(img, size);
  const rgba = crop.getContext("2d")!.getImageData(0, 0, size, size).data;

  // NHWC RGB, raw 0-255: the Keras MobileNetV3 preprocessing layer inside the model does the scaling.
  const input = model.getInputDetails()[0];
  const n = size * size * 3;
  const pixels = input.dtype === "uint8" ? new Uint8Array(n) : new Float32Array(n);
  for (let i = 0, j = 0; i < size * size; i++) {
    pixels[j++] = rgba[i * 4];
    pixels[j++] = rgba[i * 4 + 1];
    pixels[j++] = rgba[i * 4 + 2];
  }
  const inputTensor = new Tensor(pixels, [1, size, size, 3]);

  const t1 = performance.now();
  const outputs = await model.run(inputTensor);
  const inferenceMs = performance.now() - t1;
  inputTensor.delete();

  // Two outputs: the 4-D feature map (for Grad-CAM++) and the 2-D logits.
  const details = model.getOutputDetails();
  let feats: Float32Array | null = null;
  let logits: Float32Array | null = null;
  for (let i = 0; i < outputs.length; i++) {
    const cpu = await outputs[i].moveTo("wasm");
    const arr = Float32Array.from(cpu.toTypedArray() as ArrayLike<number>);
    if (details[i].shape.length === 4) feats = arr;
    else logits = arr;
    cpu.delete();
    outputs[i].delete();
  }
  if (!feats || !logits) throw new Error("Unexpected model outputs");

  const probs = calibratedProbs(logits, meta.temperature);
  const top3 = topK(probs, 3) as Analysis["top3"];
  const decision = triage(probs, meta.nevus_malignant_refer);
  const [camH, camW, K] = meta.feature_shape;
  const cam = gradCamPlusPlus(feats, camH, camW, K, meta.dense_weights, top3[0].index);

  return {
    probs,
    top3,
    tier: decision.tier as Analysis["tier"],
    reason: decision.reason,
    uncertain: decision.uncertain,
    cam,
    camH,
    camW,
    cropUrl: crop.toDataURL("image/jpeg", 0.92),
    inferenceMs,
    totalMs: performance.now() - t0,
    modelVersion: meta.version ?? "unversioned",
    createdAt: new Date(),
  };
}
