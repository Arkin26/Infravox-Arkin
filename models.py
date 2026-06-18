from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class Finding(BaseModel):
    id: str
    line: int
    line_content: str
    category: Literal["security", "performance", "correctness", "style", "test_coverage"]
    severity: Literal["critical", "high", "medium", "low"]
    title: str
    description: str
    suggestion: str


class ReviewReport(BaseModel):
    review_id: str
    pr_summary: str
    verdict: Literal["approve", "request_changes", "needs_discussion"]
    verdict_reason: str
    overall_severity: Literal["critical", "high", "medium", "low", "clean"]
    findings: List[Finding]
    positive_observations: List[str] = Field(min_length=2)
    missing_tests: List[str]
    agent_findings_count: Dict[str, int]
    processing_time_ms: int
    created_at: str


class ReviewRequest(BaseModel):
    diff: str
    language: str
    context: str = ""


class ReviewSummary(BaseModel):
    review_id: str
    pr_summary: str
    verdict: Literal["approve", "request_changes", "needs_discussion"]
    overall_severity: Literal["critical", "high", "medium", "low", "clean"]
    created_at: str


class HealthResponse(BaseModel):
    status: str
    model: str
    groq_connected: bool


class AgentFindingRaw(BaseModel):
    line: int
    line_content: str
    severity: Literal["critical", "high", "medium", "low"]
    title: str
    description: str
    suggestion: str


class AgentResponse(BaseModel):
    findings: List[AgentFindingRaw] = []
