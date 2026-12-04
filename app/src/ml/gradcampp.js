// DermXplain on-device Grad-CAM++ (Chattopadhay et al., 2018), closed form for a GAP -> Dense head.
//
// The TFLite model has two outputs: the last conv feature map A (H x W x K, NHWC) and the logits.
// Because logits S_c = sum_k w[k][c] * mean_ij(A_ij^k) + b_c, the gradient dS_c/dA_ij^k = w[k][c] / Z
// at every cell (Z = H*W). With the exponential score, Grad-CAM++'s alpha becomes
//   alpha_k = 1 / (2 + g_k * sum_ab A_ab^k),   g_k = w[k][c] / Z
// and the map is ReLU(sum_k alpha_k * ReLU(g_k) * A^k). No backpropagation is needed on the phone.
// Checked against TensorFlow autodiff Grad-CAM++: max abs difference < 1e-6 on all six classes.

/**
 * @param {Float32Array} feats  feature map, length H*W*K, NHWC order
 * @param {number} H
 * @param {number} W
 * @param {number} K
 * @param {number[][]} dense    dense weights, shape [K][C] (model_meta.json dense_weights)
 * @param {number} c            class index to explain
 * @returns {Float32Array}      H*W map scaled to [0, 1]
 */
export function gradCamPlusPlus(feats, H, W, K, dense, c) {
  const Z = H * W;
  const sumA = new Float64Array(K);
  for (let i = 0; i < Z; i++) {
    const o = i * K;
    for (let k = 0; k < K; k++) sumA[k] += feats[o + k];
  }
  const weight = new Float64Array(K);
  for (let k = 0; k < K; k++) {
    const g = dense[k][c] / Z;
    const denom = 2 + g * sumA[k];
    const alpha = Math.abs(denom) > 1e-8 ? 1 / denom : 0;
    weight[k] = alpha * Math.max(g, 0);
  }
  const cam = new Float32Array(Z);
  let max = 0;
  for (let i = 0; i < Z; i++) {
    const o = i * K;
    let s = 0;
    for (let k = 0; k < K; k++) s += weight[k] * feats[o + k];
    cam[i] = s > 0 ? s : 0;
    if (cam[i] > max) max = cam[i];
  }
  if (max > 0) for (let i = 0; i < Z; i++) cam[i] /= max;
  return cam;
}

// Jet colormap, as in OpenCV COLORMAP_JET, so app heatmaps match the thesis figures.
function jet(v) {
  const r = Math.min(Math.max(1.5 - Math.abs(4 * v - 3), 0), 1);
  const g = Math.min(Math.max(1.5 - Math.abs(4 * v - 2), 0), 1);
  const b = Math.min(Math.max(1.5 - Math.abs(4 * v - 1), 0), 1);
  return [r * 255, g * 255, b * 255];
}

/**
 * Draw the image with the heatmap on top. Bilinear upsampling of the H x W map is done by the canvas.
 * @param {HTMLCanvasElement} canvas  target, already holding the 224x224 input image
 * @param {Float32Array} cam
 * @param {number} H
 * @param {number} W
 * @param {number} opacity  0..1
 */
export function drawOverlay(canvas, cam, H, W, opacity = 0.45) {
  const small = document.createElement("canvas");
  small.width = W; small.height = H;
  const sctx = small.getContext("2d");
  const img = sctx.createImageData(W, H);
  for (let i = 0; i < H * W; i++) {
    const [r, g, b] = jet(cam[i]);
    img.data[i * 4] = r; img.data[i * 4 + 1] = g; img.data[i * 4 + 2] = b; img.data[i * 4 + 3] = 255;
  }
  sctx.putImageData(img, 0, 0);
  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.globalAlpha = opacity;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(small, 0, 0, canvas.width, canvas.height);
  ctx.restore();
}
