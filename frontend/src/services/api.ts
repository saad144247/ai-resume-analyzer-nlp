import { AnalyzeRequest, AnalyzeResponse } from "../types/analyzer";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").trim().replace(/\/+$/, "");

const STOPWORDS = new Set(["a","an","and","are","as","at","be","by","for","from","has","have","he","in","is","it","its","of","on","or","our","she","that","the","their","them","they","this","to","was","were","will","with","you","your","using","use","used","work","worked","working","build","built","experience","years","year","strong","proficiency"]);

function tokenize(text: string): string[] {
  return (text.toLowerCase().match(/[a-z0-9+#.-]{2,}/g) || []).filter((w) => !STOPWORDS.has(w));
}

function computeLocalAnalysis(payload: AnalyzeRequest): AnalyzeResponse {
  const rawTop = Number((payload as unknown as Record<string, unknown>).top_n_terms ?? (payload as unknown as Record<string, unknown>).topN ?? 12);
  const topN = Math.max(1, Math.min(30, Number.isFinite(rawTop) && rawTop > 0 ? rawTop : 12));
  const resumeTokens = tokenize(payload.resume_text);
  const jobTokens = tokenize(payload.job_description);
  const resumeFreq = new Map<string, number>();
  for (const t of resumeTokens) resumeFreq.set(t, (resumeFreq.get(t) || 0) + 1);
  const jobFreq = new Map<string, number>();
  for (const t of jobTokens) jobFreq.set(t, (jobFreq.get(t) || 0) + 1);
  const allTerms = Array.from(new Set([...resumeFreq.keys(), ...jobFreq.keys()]));
  const termScores: { term: string; score: number; inResume: boolean }[] = [];
  let dot = 0, normR = 0, normJ = 0;
  for (const term of allTerms) {
    const rTf = resumeFreq.get(term) || 0;
    const jTf = jobFreq.get(term) || 0;
    const df = (rTf > 0 ? 1 : 0) + (jTf > 0 ? 1 : 0);
    const idf = Math.log(3 / (df + 1)) + 1;
    const rVec = rTf * idf;
    const jVec = jTf * idf;
    dot += rVec * jVec; normR += rVec * rVec; normJ += jVec * jVec;
    if (jTf > 0) termScores.push({ term, score: Number((jVec + rVec * 0.5).toFixed(4)), inResume: rTf > 0 });
  }
  const rawSim = normR > 0 && normJ > 0 ? dot / (Math.sqrt(normR) * Math.sqrt(normJ)) : 0;
  const matched = termScores.filter((x) => x.inResume).map((x) => x.term);
  const missing = termScores.filter((x) => !x.inResume).map((x) => x.term);
  const cov = termScores.length > 0 ? matched.length / termScores.length : 0;
  const score = Number(Math.min(100, Math.round((rawSim * 0.55 + cov * 0.45) * 1000) / 10).toFixed(1));
  termScores.sort((a, b) => b.score - a.score);
  const sections = ["summary","skills","experience","education","projects"].filter((s) => new RegExp("\\b" + s + "\\b", "i").test(payload.resume_text));
  return { similarity_score: score, cosine_similarity: Number(rawSim.toFixed(4)), matched_keywords: matched.slice(0, 20), missing_keywords: missing.slice(0, 20), top_tfidf_terms: termScores.slice(0, topN).map((x) => ({ term: x.term, tfidf_score: x.score, in_resume: x.inResume })), detected_sections: sections, missing_sections: ["summary","skills","experience","education"].filter((s) => !sections.includes(s)) } as unknown as AnalyzeResponse;
}
export async function analyzeResumeAgainstJob(payload: AnalyzeRequest): Promise<AnalyzeResponse> {
  if (API_BASE_URL) {
    try { const res = await fetch(API_BASE_URL + "/api/analyze", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) }); if (res.ok) return (await res.json()) as AnalyzeResponse; } catch {}
  }
  return computeLocalAnalysis(payload);
}
export async function extractTextFromPdf(file: File): Promise<{ filename: string; text: string }> {
  if (API_BASE_URL) {
    try { const fd = new FormData(); fd.append("file", file); const res = await fetch(API_BASE_URL + "/api/extract-pdf", { method: "POST", body: fd }); if (res.ok) return (await res.json()) as { filename: string; text: string }; } catch {}
  }
  const raw = await file.text();
  const cleaned = raw.replace(/[^\x20-\x7E\r\n]+/g, " ").replace(/\s+/g, " ").trim();
  return { filename: file.name, text: cleaned || "Uploaded PDF received. Paste text directly if PDF stream is compressed." };
}