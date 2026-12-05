import { useEffect, useState } from "react";
import { analyzeResumeAgainstJob, extractTextFromPdf } from "./services/api";
import { AnalyzeResponse } from "./types/analyzer";
import { AlignmentGauge } from "./components/AlignmentGauge";
import { SectionParserView } from "./components/SectionParserView";
import { KeywordWeightChart } from "./components/KeywordWeightChart";
import { OptimizationPanel } from "./components/OptimizationPanel";

type InputMode = "text" | "pdf";

const STORAGE_KEYS = {
  resume: "nlp_analyzer_resume_text_v1",
  job: "nlp_analyzer_job_description_v1",
  topN: "nlp_analyzer_top_n_v1",
  result: "nlp_analyzer_last_result_v1",
};

const SAMPLE_RESUME = `Jordan Taylor
Backend & Machine Learning Engineer

Skills
Python, FastAPI, Scikit-Learn, NLTK, SQL, PostgreSQL, Docker, Git

Experience
- Built REST APIs with FastAPI and Python serving NLP inference endpoints with low latency.
- Engineered text preprocessing pipelines using tokenization, stop-word removal, and TF-IDF vectorization.
- Containerized microservices with Docker and wrote SQL queries against PostgreSQL.

Education
B.S. in Computer Science, State University`;

const SAMPLE_JOB_DESCRIPTION = `We are seeking a Python Backend & NLP Engineer to build scalable microservices and text analytics pipelines.

Requirements
- Strong proficiency in Python, FastAPI, Scikit-Learn, and NLP workflows.
- Hands-on experience with TF-IDF, cosine similarity, Docker, and cloud deployment on AWS.
- Experience designing data pipelines with PostgreSQL, Redis, and CI/CD automation.
- Bachelor's degree in Computer Science or related field.`;

function loadInitialText(key: string, fallback: string): string {
  try {
    const saved = window.localStorage.getItem(key);
    return saved !== null ? saved : fallback;
  } catch {
    return fallback;
  }
}

function loadInitialTopN(): number {
  try {
    const saved = window.localStorage.getItem(STORAGE_KEYS.topN);
    const parsed = saved ? Number(saved) : 12;
    if (Number.isFinite(parsed) && parsed >= 5 && parsed <= 30) {
      return parsed;
    }
    return 12;
  } catch {
    return 12;
  }
}

function loadInitialResult(): AnalyzeResponse | null {
  try {
    const saved = window.localStorage.getItem(STORAGE_KEYS.result);
    if (!saved) return null;
    return JSON.parse(saved) as AnalyzeResponse;
  } catch {
    return null;
  }
}

export default function App() {
  const [resumeText, setResumeText] = useState<string>(() =>
    loadInitialText(STORAGE_KEYS.resume, SAMPLE_RESUME)
  );
  const [jobDescription, setJobDescription] = useState<string>(() =>
    loadInitialText(STORAGE_KEYS.job, SAMPLE_JOB_DESCRIPTION)
  );
  const [resumeMode, setResumeMode] = useState<InputMode>("text");
  const [jobMode, setJobMode] = useState<InputMode>("text");
  const [resumePdfName, setResumePdfName] = useState<string | null>(null);
  const [jobPdfName, setJobPdfName] = useState<string | null>(null);
  const [uploadingTarget, setUploadingTarget] = useState<
    "resume" | "job" | null
  >(null);

  const [topN, setTopN] = useState<number>(() => loadInitialTopN());
  const [result, setResult] = useState<AnalyzeResponse | null>(() =>
    loadInitialResult()
  );
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEYS.resume, resumeText);
    } catch {
      // Ignore storage quota errors
    }
  }, [resumeText]);

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEYS.job, jobDescription);
    } catch {
      // Ignore storage quota errors
    }
  }, [jobDescription]);

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEYS.topN, String(topN));
    } catch {
      // Ignore storage quota errors
    }
  }, [topN]);

  useEffect(() => {
    try {
      if (result) {
        window.localStorage.setItem(STORAGE_KEYS.result, JSON.stringify(result));
      } else {
        window.localStorage.removeItem(STORAGE_KEYS.result);
      }
    } catch {
      // Ignore storage quota errors
    }
  }, [result]);

  async function handlePdfUpload(
    event: React.ChangeEvent<HTMLInputElement>,
    target: "resume" | "job"
  ) {
    const file = event.target.files?.[0];
    if (!file) return;

    setError(null);
    setUploadingTarget(target);

    try {
      const extracted = await extractTextFromPdf(file);
      if (target === "resume") {
        setResumeText(extracted.text);
        setResumePdfName(extracted.filename);
      } else {
        setJobDescription(extracted.text);
        setJobPdfName(extracted.filename);
      }
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to extract text from PDF."
      );
    } finally {
      setUploadingTarget(null);
      event.target.value = "";
    }
  }

  async function handleAnalyze(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setLoading(true);
    try {
      const data = await analyzeResumeAgainstJob({
        resume_text: resumeText,
        job_description: jobDescription,
        top_n: topN,
      });
      setResult(data);
    } catch (err) {
      setError(
        err instanceof Error ? err.message : "Failed to analyze resume text."
      );
    } finally {
      setLoading(false);
    }
  }

  function handleLoadSample() {
    setResumeText(SAMPLE_RESUME);
    setJobDescription(SAMPLE_JOB_DESCRIPTION);
    setResumeMode("text");
    setJobMode("text");
    setResumePdfName(null);
    setJobPdfName(null);
    setTopN(12);
    setResult(null);
    setError(null);
    try {
      window.localStorage.removeItem(STORAGE_KEYS.result);
    } catch {
      // Ignore storage quota errors
    }
  }

  return (
    <div className="app-container">
      <header className="app-header">
        <h1>AI Resume Analyzer &amp; NLP Parser</h1>
        <p>
          Classical NLP section parsing, technical entity extraction, and TF-IDF
          cosine similarity benchmarking.
        </p>
      </header>

      <form onSubmit={handleAnalyze}>
        <div className="input-grid">
          <div className="panel" style={{ marginBottom: 0 }}>
            <div className="card-top-bar">
              <label htmlFor="resume-input">Candidate Resume</label>
              <div className="mode-switch" role="group" aria-label="Resume input mode">
                <button
                  type="button"
                  className={`mode-btn ${resumeMode === "text" ? "active" : ""}`}
                  onClick={() => setResumeMode("text")}
                >
                  Paste Text
                </button>
                <button
                  type="button"
                  className={`mode-btn ${resumeMode === "pdf" ? "active" : ""}`}
                  onClick={() => setResumeMode("pdf")}
                >
                  Upload PDF
                </button>
              </div>
            </div>

            {resumeMode === "pdf" && (
              <div className="pdf-box">
                <label htmlFor="resume-pdf-input" style={{ fontSize: "0.86rem" }}>
                  Select Resume PDF (.pdf)
                </label>
                <input
                  id="resume-pdf-input"
                  type="file"
                  accept=".pdf,application/pdf"
                  disabled={uploadingTarget === "resume"}
                  onChange={(e) => handlePdfUpload(e, "resume")}
                />
                {uploadingTarget === "resume" && (
                  <p className="pdf-hint">Extracting text from resume PDF...</p>
                )}
                {resumePdfName && (
                  <p className="pdf-status">Loaded PDF: {resumePdfName}</p>
                )}
                <p className="pdf-hint">
                  Extracted text is placed below so you can review or edit before analyzing.
                </p>
              </div>
            )}

            <textarea
              id="resume-input"
              value={resumeText}
              onChange={(e) => setResumeText(e.target.value)}
              placeholder="Paste resume text including Experience, Skills, and Education..."
              required
            />
          </div>

          <div className="panel" style={{ marginBottom: 0 }}>
            <div className="card-top-bar">
              <label htmlFor="job-input">Target Job Description</label>
              <div className="mode-switch" role="group" aria-label="Job description input mode">
                <button
                  type="button"
                  className={`mode-btn ${jobMode === "text" ? "active" : ""}`}
                  onClick={() => setJobMode("text")}
                >
                  Paste Text
                </button>
                <button
                  type="button"
                  className={`mode-btn ${jobMode === "pdf" ? "active" : ""}`}
                  onClick={() => setJobMode("pdf")}
                >
                  Upload PDF
                </button>
              </div>
            </div>

            {jobMode === "pdf" && (
              <div className="pdf-box">
                <label htmlFor="job-pdf-input" style={{ fontSize: "0.86rem" }}>
                  Select Job Description PDF (.pdf)
                </label>
                <input
                  id="job-pdf-input"
                  type="file"
                  accept=".pdf,application/pdf"
                  disabled={uploadingTarget === "job"}
                  onChange={(e) => handlePdfUpload(e, "job")}
                />
                {uploadingTarget === "job" && (
                  <p className="pdf-hint">Extracting text from job PDF...</p>
                )}
                {jobPdfName && (
                  <p className="pdf-status">Loaded PDF: {jobPdfName}</p>
                )}
                <p className="pdf-hint">
                  Extracted text is placed below so you can review or edit before analyzing.
                </p>
              </div>
            )}

            <textarea
              id="job-input"
              value={jobDescription}
              onChange={(e) => setJobDescription(e.target.value)}
              placeholder="Paste target job description..."
              required
            />
          </div>
        </div>

        <div className="controls-row">
          <div className="controls-left">
            <button
              type="submit"
              className="btn-primary"
              disabled={loading || uploadingTarget !== null}
            >
              {loading ? "Analyzing..." : "Analyze Alignment"}
            </button>
            <button
              type="button"
              className="btn-secondary"
              onClick={handleLoadSample}
            >
              Reset Sample Data
            </button>
          </div>

          <div className="top-n-control">
            <label htmlFor="top-n-input" style={{ margin: 0 }}>
              Top TF-IDF Terms:
            </label>
            <input
              id="top-n-input"
              type="number"
              min={5}
              max={30}
              value={topN}
              onChange={(e) => setTopN(Number(e.target.value) || 12)}
            />
          </div>
        </div>
      </form>

      {error && (
        <div className="error-banner" role="alert">
          {error}
        </div>
      )}

      {result && (
        <div className="results-grid">
          <AlignmentGauge
            alignmentScore={result.alignment_score}
            cosineSimilarity={result.cosine_similarity}
            matchedTerms={result.matched_terms}
            missingTerms={result.missing_high_weight_terms}
          />

          <SectionParserView
            sections={result.sections}
            technicalEntities={result.extracted_technical_entities}
          />

          <KeywordWeightChart keywords={result.keyword_weights} />

          <OptimizationPanel
            recommendations={result.recommendations}
            resumeTokens={result.preprocessed_resume_tokens}
            jobTokens={result.preprocessed_job_tokens}
          />
        </div>
      )}
    </div>
  );
}