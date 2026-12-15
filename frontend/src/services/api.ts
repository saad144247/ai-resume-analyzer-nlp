import { AnalyzeRequest, AnalyzeResponse, KeywordWeight, ParsedSections, RecommendationItem } from "../types/analyzer";

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || "").trim().replace(/\/+$/, "");

const STOPWORDS = new Set(["a","an","and","are","as","at","be","by","for","from","has","have","he","in","is","it","its","of","on","or","our","she","that","the","their","them","they","this","to","was","were","will","with","you","your","using","use","used","work","worked","working","build","built","experience","years","year","strong","proficiency"]);

const TECH_KEYWORDS = ["python","fastapi","django","flask","node","nodejs","typescript","javascript","react","nextjs","sql","postgresql","postgres","mysql","redis","mongodb","docker","kubernetes","aws","gcp","azure","git","ci/cd","cicd","nlp","tfidf","cosine","similarity","scikit-learn","sklearn","nltk","spacy","pytorch","tensorflow","llm","rag","api","rest","microservices","linux"];

function tokenize(text: string): string[] {
  return (text.toLowerCase().match(/[a-z0-9+#./-]{2,}/g) || []).map((w) => w.replace(/^[./-]+|[./-]+$/g, "")).filter((w) => w.length >= 2 && !STOPWORDS.has(w));
}

function extractSections(text: string): ParsedSections {
  const linesArr = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  const parsed: ParsedSections = { experience: [], skills: [], education: [], other: [] };
  let current: keyof ParsedSections = "other";
  for (const line of linesArr) {
    const lower = line.toLowerCase();
    if (/^(experience|work experience|employment)/.test(lower)) { current = "experience"; continue; }
    if (/^(skills|technical skills|core skills|technologies)/.test(lower)) { current = "skills"; continue; }
    if (/^(education|academic|qualification)/.test(lower)) { current = "education"; continue; }
    parsed[current].push(line.replace(/^[-*•]\s*/, ""));
  }
  if (parsed.other.length === 0 && linesArr.length > 0) {
    parsed.other.push(linesArr[0]);
  }
  return parsed;
}

function computeLocalAnalysis(payload: AnalyzeRequest): AnalyzeResponse {
  const topN = Math.max(5, Math.min(30, Number(payload.top_n) || 12));
  const resumeTokens = tokenize(payload.resume_text);
  const jobTokens = tokenize(payload.job_description);
  const resumeFreq = new Map<string, number>();
  for (const t of resumeTokens) resumeFreq.set(t, (resumeFreq.get(t) || 0) + 1);
  const jobFreq = new Map<string, number>();
  for (const t of jobTokens) jobFreq.set(t, (jobFreq.get(t) || 0) + 1);
  const allTerms = Array.from(new Set([...resumeFreq.keys(), ...jobFreq.keys()]));
  const keywordWeights: KeywordWeight[] = [];
  let dot = 0, normR = 0, normJ = 0;
  for (const term of allTerms) {
    const rTf = resumeFreq.get(term) || 0;
    const jTf = jobFreq.get(term) || 0;
    const df = (rTf > 0 ? 1 : 0) + (jTf > 0 ? 1 : 0);
    const idf = Math.log(3 / (df + 1)) + 1;
    const rW = Number((rTf * idf).toFixed(4));
    const jW = Number((jTf * idf).toFixed(4));
    dot += rW * jW; normR += rW * rW; normJ += jW * jW;
    if (jTf > 0) {
      keywordWeights.push({ term, resume_weight: rW, job_weight: jW, present_in_resume: rTf > 0 });
    }
  }
  keywordWeights.sort((a, b) => b.job_weight - a.job_weight);
  const topKeywords = keywordWeights.slice(0, topN);
  const rawSim = normR > 0 && normJ > 0 ? dot / (Math.sqrt(normR) * Math.sqrt(normJ)) : 0;
  const matchedTerms = keywordWeights.filter((k) => k.present_in_resume).map((k) => k.term).slice(0, 15);
  const missingTerms = keywordWeights.filter((k) => !k.present_in_resume).map((k) => k.term).slice(0, 15);
  const coverageRatio = keywordWeights.length > 0 ? keywordWeights.filter((k) => k.present_in_resume).length / keywordWeights.length : 0;
  const alignmentScore = Number(Math.min(100, Math.round((rawSim * 0.6 + coverageRatio * 0.4) * 1000) / 10).toFixed(1));
  const combinedLower = (payload.resume_text + " " + payload.job_description).toLowerCase();
  const entities = TECH_KEYWORDS.filter((kw) => combinedLower.includes(kw));
  const recommendations: RecommendationItem[] = missingTerms.slice(0, 6).map((term, idx) => ({
    term,
    job_weight: Number((keywordWeights.find((k) => k.term === term)?.job_weight ?? 1.5).toFixed(2)),
    target_section: idx % 2 === 0 ? "skills" : "experience",
    suggestion: "Add concrete " + term + " usage or project impact in your " + (idx % 2 === 0 ? "Skills" : "Experience") + " section.",
  }));
  return {
    alignment_score: alignmentScore,
    cosine_similarity: Number(rawSim.toFixed(4)),
    sections: extractSections(payload.resume_text),
    extracted_technical_entities: entities.length > 0 ? entities : matchedTerms.slice(0, 6),
    matched_terms: matchedTerms,
    missing_high_weight_terms: missingTerms,
    keyword_weights: topKeywords,
    recommendations,
    preprocessed_resume_tokens: resumeTokens.slice(0, 40),
    preprocessed_job_tokens: jobTokens.slice(0, 40),
  };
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