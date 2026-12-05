// Case history kept on this device only. Per the proposal's privacy design, the photo is never
// stored: each record holds the result alone (class, confidence, tier, date, body site).
import type { Analysis, ClassId } from "./model";

export interface CaseRecord {
  id: string; // e.g. DX-0003
  createdAt: string; // ISO date
  top1: ClassId;
  confidence: number; // 0..1, calibrated
  top3: { cls: ClassId; p: number }[];
  tier: Analysis["tier"];
  uncertain: boolean;
  location: string;
  duration: string;
  modelVersion: string;
}

const KEY = "dermxplain-cases-v1";
const MAX_CASES = 20;

export function loadCases(): CaseRecord[] {
  try {
    return JSON.parse(localStorage.getItem(KEY) ?? "[]") as CaseRecord[];
  } catch {
    return [];
  }
}

export function nextCaseId(): string {
  const n = loadCases().reduce((m, c) => Math.max(m, Number(c.id.split("-")[1]) || 0), 0) + 1;
  return `DX-${String(n).padStart(4, "0")}`;
}

export function saveCase(id: string, a: Analysis, location: string, duration: string): CaseRecord {
  const record: CaseRecord = {
    id,
    createdAt: a.createdAt.toISOString(),
    top1: a.top3[0].cls,
    confidence: a.top3[0].p,
    top3: a.top3.map(({ cls, p }) => ({ cls, p })),
    tier: a.tier,
    uncertain: a.uncertain,
    location,
    duration,
    modelVersion: a.modelVersion,
  };
  const cases = [record, ...loadCases().filter((c) => c.id !== id)].slice(0, MAX_CASES);
  try {
    localStorage.setItem(KEY, JSON.stringify(cases));
  } catch {
    // storage full or blocked (private mode): the result is still shown, just not kept
  }
  return record;
}

export function deleteCase(id: string): CaseRecord[] {
  const cases = loadCases().filter((c) => c.id !== id);
  try {
    localStorage.setItem(KEY, JSON.stringify(cases));
  } catch {
    /* ignore */
  }
  return cases;
}

export function clearCases(): CaseRecord[] {
  try {
    localStorage.removeItem(KEY);
  } catch {
    /* ignore */
  }
  return [];
}

export const CASE_LIMIT = MAX_CASES;
