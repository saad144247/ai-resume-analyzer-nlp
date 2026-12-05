from typing import Dict, List
from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    resume_text: str = Field(
        ...,
        min_length=20,
        description="Raw or structured plain text of the candidate resume.",
    )
    job_description: str = Field(
        ...,
        min_length=20,
        description="Target job description text for alignment benchmarking.",
    )
    top_n: int = Field(
        default=12,
        ge=5,
        le=30,
        description="Number of top TF-IDF terms to return for visualization and gap analysis.",
    )


class ParsedSections(BaseModel):
    experience: List[str] = Field(default_factory=list)
    skills: List[str] = Field(default_factory=list)
    education: List[str] = Field(default_factory=list)
    other: List[str] = Field(default_factory=list)


class KeywordWeight(BaseModel):
    term: str
    resume_weight: float
    job_weight: float
    present_in_resume: bool


class RecommendationItem(BaseModel):
    term: str
    job_weight: float
    target_section: str
    suggestion: str


class AnalyzeResponse(BaseModel):
    alignment_score: float = Field(
        ...,
        ge=0.0,
        le=100.0,
        description="Role-alignment percentage computed from cosine similarity.",
    )
    cosine_similarity: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Raw cosine similarity between TF-IDF resume and job vectors.",
    )
    sections: ParsedSections
    extracted_technical_entities: List[str]
    matched_terms: List[str]
    missing_high_weight_terms: List[str]
    keyword_weights: List[KeywordWeight]
    recommendations: List[RecommendationItem]
    preprocessed_resume_tokens: List[str]
    preprocessed_job_tokens: List[str]