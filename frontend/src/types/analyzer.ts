export interface AnalyzeRequest {
  resume_text: string;
  job_description: string;
  top_n: number;
}

export interface ParsedSections {
  experience: string[];
  skills: string[];
  education: string[];
  other: string[];
}

export interface KeywordWeight {
  term: string;
  resume_weight: number;
  job_weight: number;
  present_in_resume: boolean;
}

export interface RecommendationItem {
  term: string;
  job_weight: number;
  target_section: string;
  suggestion: string;
}

export interface AnalyzeResponse {
  alignment_score: number;
  cosine_similarity: number;
  sections: ParsedSections;
  extracted_technical_entities: string[];
  matched_terms: string[];
  missing_high_weight_terms: string[];
  keyword_weights: KeywordWeight[];
  recommendations: RecommendationItem[];
  preprocessed_resume_tokens: string[];
  preprocessed_job_tokens: string[];
}