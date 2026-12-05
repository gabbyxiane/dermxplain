// DermXplain four-tier triage (proposal Table 10), safety-biased toward over-referral.
// Must stay identical to `triage()` in training/dermxplain_pipeline.py.
//
// Table 10 leaves two cases open; both are filled toward the safer tier and flagged for the
// RHU-doctor consultation cycle:
//   (a) melanocytic nevus at 50-70% confidence  -> Prompt RHU Consultation
//   (b) infectious/inflammatory class at 50-70%  -> Prompt RHU Consultation
//
// Safety rule added Dec 5, 2026 (training/triage_tuning.py): a confident nevus prediction is NOT
// self-manageable when P(suspicious_malignant) >= NEVUS_MALIGNANT_REFER; it goes to Prompt RHU
// Consultation instead. The threshold is the largest value that left at most 2% of malignant
// VALIDATION cases self-manageable for the shipped model (seed 0): 0.165. On the test set it cut
// malignant cases triaged self-manageable from 67/805 (8.3%) to 21/805 (2.6%).

export const CLASSES = ["scabies", "tinea", "atopic_dermatitis", "psoriasis",
                        "melanocytic_nevus", "suspicious_malignant"];
export const TIERS = ["self_manageable", "prompt_rhu", "urgent_referral", "emergency_referral"];

export const THRESHOLDS = { confident: 0.70, minimum: 0.50, margin: 0.10 };
export const NEVUS_MALIGNANT_REFER = 0.165;
const MALIGNANT = CLASSES.indexOf("suspicious_malignant");

/** Softmax with temperature scaling (Guo et al., 2017). */
export function calibratedProbs(logits, T) {
  const z = Array.from(logits, (v) => v / T);
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

/** Top-k list of {cls, index, p}, highest first. */
export function topK(probs, k = 3) {
  return probs.map((p, index) => ({ cls: CLASSES[index], index, p }))
    .sort((a, b) => b.p - a.p).slice(0, k);
}

/**
 * @param {number[]} probs calibrated probabilities in CLASSES order
 * @param {number} [nevusMalignantRefer] safety-rule threshold; a model's meta file may carry its own
 * @returns {{tier: string, reason: string, uncertain: boolean}}
 */
export function triage(probs, nevusMalignantRefer = NEVUS_MALIGNANT_REFER) {
  const [first, second] = topK(probs, 2);
  const t = THRESHOLDS;
  if (first.p < t.minimum || first.p - second.p < t.margin) {
    return { tier: "urgent_referral", reason: "uncertain", uncertain: true };
  }
  if (first.cls === "suspicious_malignant") {
    return first.p >= t.confident
      ? { tier: "emergency_referral", reason: "malignant_high", uncertain: false }
      : { tier: "urgent_referral", reason: "malignant_moderate", uncertain: false };
  }
  if (first.cls === "melanocytic_nevus") {
    if (probs[MALIGNANT] >= nevusMalignantRefer) {
      return { tier: "prompt_rhu", reason: "nevus_malignant_signal", uncertain: false };   // safety rule
    }
    return first.p >= t.confident
      ? { tier: "self_manageable", reason: "nevus_high", uncertain: false }
      : { tier: "prompt_rhu", reason: "nevus_moderate", uncertain: false };   // gap (a)
  }
  return { tier: "prompt_rhu", reason: "inflammatory", uncertain: false };      // includes gap (b)
}
