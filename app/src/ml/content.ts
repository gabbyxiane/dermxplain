// Display text for model classes and triage tiers. Tier wording follows proposal Table 10 and the
// tier cards in the Condition guide. Timeframes are drafts to confirm with the partner RHU physician.
import type { Analysis, ClassId } from "./model";

export const CLASS_INFO: Record<ClassId, { name: string; subtitle?: string; pattern: string }> = {
  scabies: {
    name: "Scabies",
    pattern: "a contagious mite infestation that often causes intense itching and small bumps or burrows",
  },
  tinea: {
    name: "Tinea",
    subtitle: "dermatophytosis",
    pattern: "a superficial fungal skin infection, often with a ring-shaped or scaly border",
  },
  atopic_dermatitis: {
    name: "Atopic dermatitis",
    subtitle: "eczema",
    pattern: "a chronic inflammatory condition with dry, itchy, irritated skin",
  },
  psoriasis: {
    name: "Psoriasis",
    pattern: "a chronic immune-mediated condition with well-defined scaly plaques",
  },
  melanocytic_nevus: {
    name: "Melanocytic nevus",
    subtitle: "common mole",
    pattern: "a usually harmless growth of pigment-producing skin cells",
  },
  suspicious_malignant: {
    name: "Suspicious lesion",
    subtitle: "possible skin cancer",
    pattern: "lesions that may need urgent specialist evaluation, such as melanoma or carcinoma",
  },
};

export const TIER_INFO: Record<
  Analysis["tier"],
  {
    title: string;
    tone: "self" | "consult" | "urgent" | "emergency";
    summary: string;
    timeframe: string;
    steps: string[];
  }
> = {
  self_manageable: {
    title: "Self-manageable",
    tone: "self",
    summary:
      "Provide education and monitoring advice. The patient should return if the lesion changes in size, shape, or colour, bleeds, or becomes painful.",
    timeframe: "Routine monitoring; recheck if it changes",
    steps: [
      "Explain the ABCDE warning signs",
      "Advise a photo check every few months",
      "Return to the RHU if anything changes",
    ],
  },
  prompt_rhu: {
    title: "Prompt RHU consultation",
    tone: "consult",
    summary:
      "The patient should be assessed at the Rural Health Unit for confirmation and appropriate first-line management.",
    timeframe: "Within the next 2–3 days",
    steps: [
      "Review symptoms and exposure history",
      "Confirm with clinical examination",
      "Use an NTSP teleconsult if uncertain",
    ],
  },
  urgent_referral: {
    title: "Urgent referral",
    tone: "urgent",
    summary:
      "Arrange dermatology review at the next available specialist appointment, or an NTSP teleconsult.",
    timeframe: "As soon as practically available",
    steps: [
      "Document the lesion and its history",
      "Request an NTSP teleconsult or referral",
      "Advise the patient not to delay the visit",
    ],
  },
  emergency_referral: {
    title: "Emergency referral",
    tone: "emergency",
    summary:
      "Expedite specialist consultation and consider biopsy. Features suggest a possibly malignant lesion.",
    timeframe: "Expedited — arrange today",
    steps: [
      "Arrange expedited specialist referral",
      "Flag for biopsy consideration",
      "Ensure the patient understands the urgency",
    ],
  },
};

export function className(cls: ClassId) {
  const info = CLASS_INFO[cls];
  return info.subtitle ? `${info.name} (${info.subtitle})` : info.name;
}
