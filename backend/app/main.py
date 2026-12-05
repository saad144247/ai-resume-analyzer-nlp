from io import BytesIO

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pypdf import PdfReader

from app.models import AnalyzeRequest, AnalyzeResponse
from app.nlp_pipeline import ResumeNLPPipeline

app = FastAPI(
    title="AI Resume Analyzer & NLP Parser API",
    description="Classical NLP resume parser, technical entity extractor, and TF-IDF + cosine similarity job benchmark service.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = ResumeNLPPipeline()


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "ai-resume-analyzer-nlp"}


@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze_resume(payload: AnalyzeRequest) -> AnalyzeResponse:
    if not payload.resume_text.strip() or not payload.job_description.strip():
        raise HTTPException(
            status_code=400,
            detail="Both resume_text and job_description must contain non-whitespace text.",
        )
    return pipeline.analyze(
        resume_text=payload.resume_text,
        job_description=payload.job_description,
        top_n=payload.top_n,
    )


@app.post("/api/extract-pdf")
async def extract_pdf_text(file: UploadFile = File(...)) -> dict[str, str]:
    filename = (file.filename or "").lower()
    if not filename.endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid .pdf file.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded PDF file is empty.",
        )

    try:
        reader = PdfReader(BytesIO(content))
        pages_text: list[str] = []
        for page in reader.pages:
            extracted = page.extract_text() or ""
            if extracted.strip():
                pages_text.append(extracted.strip())
        combined_text = "\n\n".join(pages_text).strip()
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read text from PDF: {exc}",
        ) from exc

    if not combined_text:
        raise HTTPException(
            status_code=400,
            detail="No selectable text found in this PDF. If it is a scanned image PDF, please paste text manually.",
        )

    return {
        "filename": file.filename or "resume.pdf",
        "text": combined_text,
    }