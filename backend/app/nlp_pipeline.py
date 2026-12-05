import re
from typing import Dict, List, Tuple
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.models import (
    AnalyzeResponse,
    KeywordWeight,
    ParsedSections,
    RecommendationItem,
)

TECHNICAL_ENTITIES_CATALOG = {
    # Programming languages
    "python", "java", "javascript", "typescript", "c++", "c#", "c", "go", "golang",
    "rust", "scala", "r", "kotlin", "swift", "php", "ruby", "bash", "shell", "sql",
    # Data science, ML & NLP
    "machine learning", "deep learning", "nlp", "natural language processing",
    "scikit-learn", "sklearn", "pandas", "numpy", "scipy", "nltk", "spacy",
    "tensorflow", "pytorch", "keras", "xgboost", "lightgbm", "catboost",
    "computer vision", "transformers", "bert", "llm", "llms", "rag",
    "feature engineering", "tf-idf", "tfidf", "cosine similarity", "word2vec",
    "statistical modeling", "a/b testing", "time series", "data mining",
    # Databases & data engineering
    "postgresql", "postgres", "mysql", "sqlite", "mongodb", "redis", "elasticsearch",
    "snowflake", "bigquery", "redshift", "databricks", "apache spark", "spark",
    "kafka", "airflow", "dbt", "etl", "elt", "data warehouse", "data lake",
    # Web frameworks, APIs & backend
    "fastapi", "django", "flask", "spring boot", "node.js", "nodejs", "express",
    "react", "reactjs", "angular", "vue", "nextjs", "next.js", "html", "css",
    "tailwind", "rest api", "restful", "graphql", "grpc", "microservices",
    # Cloud, DevOps & tools
    "aws", "amazon web services", "gcp", "google cloud", "azure", "docker",
    "kubernetes", "k8s", "terraform", "ci/cd", "github actions", "gitlab ci",
    "jenkins", "linux", "git", "github", "prometheus", "grafana", "nginx",
    # Analytics & BI
    "tableau", "power bi", "looker", "excel", "matplotlib", "seaborn", "plotly",
}

SECTION_PATTERNS: Dict[str, List[str]] = {
    "experience": [
        r"^(?:work\s+)?experience$",
        r"^employment(?:\s+history)?$",
        r"^professional\s+experience$",
        r"^career\s+history$",
        r"^work\s+history$",
        r"^projects?$",
    ],
    "skills": [
        r"^(?:technical\s+)?skills?(?:\s+and\s+tools)?$",
        r"^core\s+competencies$",
        r"^technologies?(?:\s+stack)?$",
        r"^tech\s+stack$",
        r"^tools?(?:\s+and\s+technologies)?$",
    ],
    "education": [
        r"^education(?:al\s+background)?(?:\s*[&,]\s*.*)?$",
        r"^academic\s+(?:background|qualifications)$",
        r"^degrees?$",
        r"^certifications?(?:\s+and\s+education)?$",
    ],
}

DOMAIN_STOPWORDS = {
    "resume", "cv", "curriculum", "vitae", "experience", "experiences",
    "education", "skill", "skills", "project", "projects", "work", "worked",
    "working", "responsible", "responsibilities", "duty", "duties", "role",
    "roles", "team", "teams", "using", "used", "use", "strong", "knowledge",
    "ability", "proficient", "proficiency", "year", "years", "including",
    "across", "within", "support", "supporting", "develop", "developed",
    "developing", "build", "built", "building", "design", "designed",
    "designing", "implement", "implemented", "implementing", "candidate",
    "requirements", "requirement", "preferred", "qualifications", "qualification",
    "job", "description", "company", "organization", "summary", "objective",
    "profile", "references",
    # Generic English words that add noise in ATS keyword gaps
    "field", "related", "hand", "hands", "learn", "learning", "degree",
    "bachelor", "master", "seeking", "page", "of",
}

MEANINGFUL_BIGRAMS = {
    "machine learning", "deep learning", "natural language", "language processing",
    "computer vision", "rest api", "restful api", "data pipeline", "data pipelines",
    "analytics pipeline", "ci cd", "cosine similarity", "feature engineering",
    "data warehouse", "data lake", "time series", "statistical modeling",
    "spring boot", "node js", "react js", "next js", "power bi", "amazon web",
    "web services", "google cloud", "github actions", "gitlab ci", "low latency",
    "text preprocessing", "tf idf", "cloud deployment",
}


class ResumeNLPPipeline:
    """Classical NLP pipeline using NLTK preprocessing and Scikit-Learn TF-IDF."""

    def __init__(self) -> None:
        self._ensure_nltk_resources()
        base_stops = set(stopwords.words("english"))
        keep_words = {"no", "not", "nor", "only", "own", "same", "over", "under"}
        self.stop_words = (base_stops - keep_words) | DOMAIN_STOPWORDS
        self.lemmatizer = WordNetLemmatizer()

    @staticmethod
    def _ensure_nltk_resources() -> None:
        nltk_dir = "/tmp/nltk_data"
        if nltk_dir not in nltk.data.path:
            nltk.data.path.insert(0, nltk_dir)

        resources = [
            ("tokenizers/punkt", "punkt"),
            ("tokenizers/punkt_tab", "punkt_tab"),
            ("corpora/stopwords", "stopwords"),
            ("corpora/wordnet", "wordnet"),
            ("corpora/omw-1.4", "omw-1.4"),
        ]
        for path, package in resources:
            try:
                nltk.data.find(path)
            except LookupError:
                nltk.download(package, download_dir=nltk_dir, quiet=True)

    @staticmethod
    def _match_section_heading(line: str) -> str | None:
        cleaned = re.sub(r"[:\-–—_=*#]+$", "", line.strip()).strip().lower()
        cleaned = re.sub(r"\s+", " ", cleaned)
        if not cleaned or len(cleaned) > 65:
            return None
        for section_name, patterns in SECTION_PATTERNS.items():
            for pat in patterns:
                if re.match(pat, cleaned):
                    return section_name
        return None

    def parse_sections(self, resume_text: str) -> ParsedSections:
        """Split resume text into experience, skills, education, and other lines."""
        sections: Dict[str, List[str]] = {
            "experience": [],
            "skills": [],
            "education": [],
            "other": [],
        }
        current_section = "other"

        for raw_line in resume_text.splitlines():
            line = raw_line.strip()
            if not line:
                continue

            matched_heading = self._match_section_heading(line)
            if matched_heading is not None:
                current_section = matched_heading
                continue

            normalized_line = re.sub(r"^[\s•●▪◦\-*►▪▸]+", "", line).strip()
            normalized_line = re.sub(r"\s+", " ", normalized_line)
            if not normalized_line:
                continue

            # If a line inside another section explicitly starts with Education: or Skills:
            lower_line = normalized_line.lower()
            if lower_line.startswith("education:") and current_section != "education":
                sections["education"].append(normalized_line.split(":", 1)[1].strip())
                continue
            if lower_line.startswith(("skills:", "technical skills:")) and current_section != "skills":
                sections["skills"].append(normalized_line.split(":", 1)[1].strip())
                continue

            sections[current_section].append(normalized_line)

        return ParsedSections(**sections)

    def extract_technical_entities(
        self, resume_text: str, parsed_sections: ParsedSections
    ) -> List[str]:
        """Extract recognized technical skills/entities from resume and skills section."""
        lower_text = resume_text.lower()
        found: set[str] = set()

        for entity in TECHNICAL_ENTITIES_CATALOG:
            escaped = re.escape(entity)
            if entity.endswith(("+", "#")):
                pattern = rf"(?<![a-z0-9_]){escaped}(?![a-z0-9_+])"
            else:
                pattern = rf"(?<![a-z0-9_+#]){escaped}(?![a-z0-9_+#])"
            if re.search(pattern, lower_text):
                found.add(entity)

        for skill_line in parsed_sections.skills:
            parts = re.split(r"[,|;/•·]+", skill_line)
            for part in parts:
                token = re.sub(r"[\(\)\[\]]", "", part).strip().lower()
                token = re.sub(r"\s+", " ", token)
                if 1 < len(token) <= 32 and not token.isdigit():
                    if token not in self.stop_words and not re.match(
                        r"^(and|or|with|for|the|in|of|to)$", token
                    ):
                        if len(token.split()) <= 3:
                            found.add(token)

        return sorted(found)

    def preprocess_text(self, text: str) -> List[str]:
        """Tokenize, normalize, remove stop words, and lemmatize text."""
        lowered = text.lower()
        lowered = re.sub(r"\bc\+\+\b", "cplusplus", lowered)
        lowered = re.sub(r"\bc#\b", "csharp", lowered)
        lowered = re.sub(r"\bnode\.js\b", "nodejs", lowered)
        lowered = re.sub(r"\breact\.js\b", "reactjs", lowered)
        lowered = re.sub(r"\bnext\.js\b", "nextjs", lowered)
        lowered = re.sub(r"\btf-idf\b", "tfidf", lowered)
        lowered = re.sub(r"[^a-z0-9\s\-]", " ", lowered)
        lowered = re.sub(r"\s+", " ", lowered).strip()

        raw_tokens = word_tokenize(lowered)
        cleaned_tokens: List[str] = []

        for tok in raw_tokens:
            tok = tok.strip("-")
            if len(tok) < 2 and tok not in {"r", "c"}:
                continue
            if tok.isdigit():
                continue
            lemma = self.lemmatizer.lemmatize(tok)
            if lemma in self.stop_words or tok in self.stop_words:
                continue
            cleaned_tokens.append(lemma)

        return cleaned_tokens

    @staticmethod
    def _display_term(term: str) -> str:
        mapping = {
            "cplusplus": "c++",
            "csharp": "c#",
            "nodejs": "node.js",
            "reactjs": "react.js",
            "nextjs": "next.js",
            "tfidf": "tf-idf",
        }
        parts = []
        for word in term.split(" "):
            parts.append(mapping.get(word, word))
        return " ".join(parts)

    def _is_clean_feature(self, term: str) -> bool:
        words = term.split(" ")
        if len(words) == 1:
            word = words[0]
            if word in self.stop_words:
                return False
            return len(word) >= 2
        if len(words) == 2:
            if term in MEANINGFUL_BIGRAMS:
                return True
            if (
                words[0] in TECHNICAL_ENTITIES_CATALOG
                and words[1] in TECHNICAL_ENTITIES_CATALOG
                and words[0] != words[1]
            ):
                return True
            return False
        return False

    def _infer_target_section(
        self, term: str, parsed_sections: ParsedSections
    ) -> Tuple[str, str]:
        display = self._display_term(term)
        if term in TECHNICAL_ENTITIES_CATALOG or any(
            w in TECHNICAL_ENTITIES_CATALOG for w in term.split()
        ):
            return (
                "Skills",
                f"Add '{display}' to your Technical Skills section and pair it with a concrete implementation in Experience.",
            )
        if any(
            kw in term
            for kw in ("pipeline", "model", "system", "api", "service", "deploy", "scale", "optimi")
        ):
            return (
                "Experience",
                f"Highlight how you applied '{display}' in a recent role or project with measurable outcomes.",
            )
        if any(
            kw in term
            for kw in ("degree", "bachelor", "master", "certification", "certified", "university", "bs", "ms")
        ):
            return (
                "Education",
                f"Include '{display}' under your Education or Certifications section if applicable.",
            )
        if not parsed_sections.skills:
            return (
                "Skills",
                f"Create a dedicated Skills section and incorporate '{display}' where accurate.",
            )
        return (
            "Experience",
            f"Weave '{display}' naturally into your experience bullet points where relevant to your work.",
        )

    def analyze(
        self, resume_text: str, job_description: str, top_n: int = 12
    ) -> AnalyzeResponse:
        sections = self.parse_sections(resume_text)
        entities = self.extract_technical_entities(resume_text, sections)

        resume_tokens = self.preprocess_text(resume_text)
        job_tokens = self.preprocess_text(job_description)

        resume_corpus = " ".join(resume_tokens)
        job_corpus = " ".join(job_tokens)

        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
        )
        tfidf_matrix = vectorizer.fit_transform([resume_corpus, job_corpus])
        feature_names = vectorizer.get_feature_names_out()

        resume_vec = tfidf_matrix[0].toarray()[0]
        job_vec = tfidf_matrix[1].toarray()[0]

        similarity = float(cosine_similarity(tfidf_matrix[0], tfidf_matrix[1])[0][0])
        similarity = max(0.0, min(1.0, similarity))
        alignment_score = round(similarity * 100.0, 2)

        indexed_terms: List[Tuple[int, str, float, float]] = []
        for idx, term in enumerate(feature_names):
            if not self._is_clean_feature(term):
                continue
            r_w = float(resume_vec[idx])
            j_w = float(job_vec[idx])
            if r_w > 0.0 or j_w > 0.0:
                indexed_terms.append((idx, term, r_w, j_w))

        indexed_terms.sort(key=lambda item: (item[3], item[2]), reverse=True)

        keyword_weights: List[KeywordWeight] = []
        matched_terms: List[str] = []
        missing_high_weight_terms: List[str] = []
        recommendations: List[RecommendationItem] = []

        for _, term, r_w, j_w in indexed_terms:
            present = r_w > 0.0
            pretty_term = self._display_term(term)

            if j_w > 0.0 and present:
                matched_terms.append(pretty_term)
            elif j_w > 0.0 and not present:
                missing_high_weight_terms.append(pretty_term)

            if len(keyword_weights) < top_n:
                keyword_weights.append(
                    KeywordWeight(
                        term=pretty_term,
                        resume_weight=round(r_w, 4),
                        job_weight=round(j_w, 4),
                        present_in_resume=present,
                    )
                )

        missing_ranked = [
            (term, r_w, j_w)
            for _, term, r_w, j_w in indexed_terms
            if j_w > 0.0 and r_w == 0.0
        ]
        for term, _, j_w in missing_ranked[: min(8, top_n)]:
            target_sec, suggestion = self._infer_target_section(term, sections)
            recommendations.append(
                RecommendationItem(
                    term=self._display_term(term),
                    job_weight=round(j_w, 4),
                    target_section=target_sec,
                    suggestion=suggestion,
                )
            )

        return AnalyzeResponse(
            alignment_score=alignment_score,
            cosine_similarity=round(similarity, 4),
            sections=sections,
            extracted_technical_entities=entities,
            matched_terms=matched_terms[:top_n],
            missing_high_weight_terms=missing_high_weight_terms[:top_n],
            keyword_weights=keyword_weights,
            recommendations=recommendations,
            preprocessed_resume_tokens=resume_tokens[:60],
            preprocessed_job_tokens=job_tokens[:60],
        )