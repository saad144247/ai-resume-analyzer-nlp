# AI Resume Analyzer & NLP Parser Web Application

A classical Natural Language Processing (NLP) web application built with **Python**, **NLTK**, **Scikit-Learn**, **FastAPI**, **React**, and **TypeScript**. It parses unstructured resume text into standard sections (**Experience**, **Skills**, **Education**), extracts key technical entities, computes TF-IDF unigram/bigram weights with cosine similarity against a target job description, and generates actionable resume optimization recommendations.

---

## Architecture & Modules

### Backend (`backend/`)
- **`app/main.py`**: FastAPI application entrypoint, CORS middleware configuration, health endpoint (`GET /health`), and analysis endpoint (`POST /api/analyze`).
- **`app/models.py`**: Pydantic request and response schemas (`AnalyzeRequest`, `AnalyzeResponse`, `ParsedSections`, `KeywordWeight`, `RecommendationItem`).
- **`app/nlp_pipeline.py`**: `ResumeNLPPipeline` implementing section segmentation, technical entity extraction, NLTK tokenization/stop-word removal/lemmatization, Scikit-Learn `TfidfVectorizer` (`ngram_range=(1, 2)`, `sublinear_tf=True`), cosine similarity scoring, and section-aware optimization suggestions.

### Frontend (`frontend/`)
- **`src/App.tsx`**: Main application workflow for entering/editing resume text and job descriptions, adjusting top-N keyword count, and rendering analysis panels.
- **`src/services/api.ts`**: Typed HTTP client communicating with `POST /api/analyze`.
- **`src/types/analyzer.ts`**: TypeScript interfaces mirroring backend Pydantic models.
- **`src/components/AlignmentGauge.tsx`**: Displays the role-alignment percentage gauge, cosine similarity score, matched job terms, and missing high-weight terms.
- **`src/components/SectionParserView.tsx`**: Displays extracted technical entities and parsed resume lines for Experience, Skills, and Education.
- **`src/components/KeywordWeightChart.tsx`**: Visualizes side-by-side TF-IDF weights for target job descriptions versus candidate resumes.
- **`src/components/OptimizationPanel.tsx`**: Provides actionable suggestions for missing high-weight terms mapped to resume sections alongside sample preprocessed tokens.

---

## Tech Stack

- **Backend**: Python 3.10+, FastAPI, Uvicorn, Pydantic v2
- **Classical NLP & ML**: NLTK (`word_tokenize`, `stopwords`, `WordNetLemmatizer`), Scikit-Learn (`TfidfVectorizer`, `cosine_similarity`)
- **Frontend**: React 18, TypeScript, Vite

---

## How the NLP Pipeline Works

1. **Section Parsing**: Scans non-empty lines for recognized section headings (e.g., *Experience*, *Skills*, *Education*) and groups subsequent lines accordingly.
2. **Technical Entity Extraction**: Matches known technical skills/tools via regex boundary rules and parses items from explicit skills lines.
3. **Text Preprocessing**: Lowercases text, normalizes tokens such as `c++`, `c#`, `node.js`, `react.js`, `next.js`, and `tf-idf`, tokenizes with NLTK `word_tokenize`, filters English and domain stop words, and lemmatizes tokens with `WordNetLemmatizer`.
4. **TF-IDF & Cosine Similarity**: Fits `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)` across the preprocessed resume and job description documents, computes `cosine_similarity`, converts it to an alignment percentage (`similarity * 100`), and ranks terms by job description weight to surface matches, gaps, and section-targeted recommendations.

---

## Local Setup & Running

### 1. Start the Backend (FastAPI)

```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000