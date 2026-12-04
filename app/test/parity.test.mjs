import { readFileSync } from "node:fs";
import { gradCamPlusPlus } from "../src/ml/gradcampp.js";
import { triage } from "../src/ml/triage.js";
const d = JSON.parse(readFileSync(process.argv[2], "utf8"));
const feats = Float32Array.from(d.feats);
let maxDiff = 0;
for (let c = 0; c < 6; c++) {
  const cam = gradCamPlusPlus(feats, 7, 7, 960, d.dense, c);
  for (let i = 0; i < 49; i++) maxDiff = Math.max(maxDiff, Math.abs(cam[i] - d.cams[c][i]));
}
const mism = d.cases.filter((k) => triage(k.p).tier !== k.tier).length;
console.log(`Grad-CAM++ JS vs Python max diff: ${maxDiff.toExponential(2)}; triage mismatches: ${mism}/${d.cases.length}`);
if (maxDiff > 1e-4 || mism) process.exit(1);
