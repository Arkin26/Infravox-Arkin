from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from agents import MODEL_NAME, ping_groq
from graph import run_review_pipeline
from models import HealthResponse, ReviewReport, ReviewRequest, ReviewSummary

app = FastAPI(title="AI Code Reviewer", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

reviews_store: dict[str, ReviewReport] = {}


@app.post("/review", response_model=ReviewReport, status_code=201)
def create_review(request: ReviewRequest) -> ReviewReport:
    try:
        report = run_review_pipeline(
            diff=request.diff,
            language=request.language,
            context=request.context,
        )
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Review pipeline failed: {exc}") from exc

    reviews_store[report.review_id] = report
    return report


@app.get("/review/{review_id}", response_model=ReviewReport)
def get_review(review_id: str) -> ReviewReport:
    report = reviews_store.get(review_id)
    if report is None:
        raise HTTPException(status_code=404, detail=f"Review {review_id} not found")
    return report


@app.get("/reviews", response_model=list[ReviewSummary])
def list_reviews() -> list[ReviewSummary]:
    return [
        ReviewSummary(
            review_id=report.review_id,
            pr_summary=report.pr_summary,
            verdict=report.verdict,
            overall_severity=report.overall_severity,
            created_at=report.created_at,
        )
        for report in reviews_store.values()
    ]


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    groq_connected = ping_groq()
    return HealthResponse(
        status="ok",
        model=MODEL_NAME,
        groq_connected=groq_connected,
    )
