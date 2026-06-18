import re
import time
import uuid
from datetime import datetime, timezone
from typing import List, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from agents import (
    correctness_reviewer,
    performance_reviewer,
    security_reviewer,
    style_reviewer,
    test_coverage_reviewer,
)
from models import AgentFindingRaw, Finding, ReviewReport

SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3, "clean": 4}

CATEGORY_KEYS = ["security", "performance", "correctness", "style", "test_coverage"]


class ReviewState(TypedDict):
    diff: str
    language: str
    context: str
    security_findings: List[AgentFindingRaw]
    performance_findings: List[AgentFindingRaw]
    correctness_findings: List[AgentFindingRaw]
    style_findings: List[AgentFindingRaw]
    test_coverage_findings: List[AgentFindingRaw]
    final_report: Optional[ReviewReport]
    start_time: float


def _run_security(state: ReviewState) -> dict:
    findings = security_reviewer(state["diff"], state["language"], state["context"])
    return {"security_findings": findings}


def _run_performance(state: ReviewState) -> dict:
    findings = performance_reviewer(state["diff"], state["language"], state["context"])
    return {"performance_findings": findings}


def _run_correctness(state: ReviewState) -> dict:
    findings = correctness_reviewer(state["diff"], state["language"], state["context"])
    return {"correctness_findings": findings}


def _run_style(state: ReviewState) -> dict:
    findings = style_reviewer(state["diff"], state["language"], state["context"])
    return {"style_findings": findings}


def _run_test_coverage(state: ReviewState) -> dict:
    findings = test_coverage_reviewer(state["diff"], state["language"], state["context"])
    return {"test_coverage_findings": findings}


def _normalize_title(title: str) -> str:
    return re.sub(r"\s+", " ", title.lower().strip())


def _dedupe_key(finding: AgentFindingRaw, category: str) -> tuple:
    return (finding.line, category, _normalize_title(finding.title))


def _deduplicate_findings(
    categorized: List[tuple[str, AgentFindingRaw]],
) -> List[tuple[str, AgentFindingRaw]]:
    seen: set[tuple] = set()
    unique: List[tuple[str, AgentFindingRaw]] = []
    for category, finding in categorized:
        key = _dedupe_key(finding, category)
        if key in seen:
            continue
        seen.add(key)
        unique.append((category, finding))
    unique.sort(key=lambda item: (item[1].line, SEVERITY_ORDER.get(item[1].severity, 99)))
    return unique


def _highest_severity(findings: List[Finding]) -> str:
    if not findings:
        return "clean"
    return min(findings, key=lambda f: SEVERITY_ORDER[f.severity]).severity


def _determine_verdict(findings: List[Finding], overall_severity: str) -> tuple[str, str]:
    if overall_severity == "clean":
        return "approve", "No significant issues found across all review dimensions."

    critical_or_high = [f for f in findings if f.severity in ("critical", "high")]
    security_critical = [f for f in critical_or_high if f.category == "security"]

    if security_critical:
        return (
            "request_changes",
            f"Found {len(security_critical)} critical/high security issue(s) that must be resolved before merge.",
        )
    if overall_severity == "critical":
        return (
            "request_changes",
            "Critical issues detected that would cause production failures or data loss.",
        )
    if overall_severity == "high":
        return (
            "request_changes",
            "High-severity issues require fixes before this change can be safely merged.",
        )
    if overall_severity == "medium":
        return (
            "needs_discussion",
            "Medium-severity findings should be discussed and likely addressed before merge.",
        )
    return (
        "approve",
        "Only low-severity findings remain; acceptable to merge with minor follow-up.",
    )


def _generate_pr_summary(diff: str, language: str, findings: List[Finding]) -> str:
    first_line = diff.strip().split("\n")[0] if diff.strip() else "Code change"
    issue_count = len(findings)
    return (
        f"{language.capitalize()} PR review of '{first_line[:80]}': "
        f"{issue_count} finding(s) across security, performance, correctness, style, and test coverage."
    )


def _positive_observations(language: str, findings: List[Finding]) -> List[str]:
    observations = [
        f"The diff uses {language}, enabling targeted static analysis by specialist reviewers.",
        "Parallel multi-agent review provides broad coverage across security, performance, and correctness dimensions.",
    ]
    if not any(f.category == "security" and f.severity in ("critical", "high") for f in findings):
        observations.append("No critical or high-severity security vulnerabilities were identified in the automated review.")
    else:
        observations.append("The review pipeline successfully surfaced security concerns for remediation before deployment.")
    return observations[:3] if len(observations) > 2 else observations


def _extract_missing_tests(test_findings: List[AgentFindingRaw]) -> List[str]:
    missing: List[str] = []
    for finding in test_findings:
        missing.append(f"{finding.title}: {finding.suggestion}")
    return missing


def _to_raw(finding: AgentFindingRaw | dict) -> AgentFindingRaw:
    if isinstance(finding, AgentFindingRaw):
        return finding
    return AgentFindingRaw.model_validate(finding)


def merge_node(state: ReviewState) -> dict:
    categorized: List[tuple[str, AgentFindingRaw]] = []
    agent_counts = {
        "security": len(state.get("security_findings", [])),
        "performance": len(state.get("performance_findings", [])),
        "correctness": len(state.get("correctness_findings", [])),
        "style": len(state.get("style_findings", [])),
        "test_coverage": len(state.get("test_coverage_findings", [])),
    }

    for category in CATEGORY_KEYS:
        key = f"{category}_findings"
        for raw in state.get(key, []):
            categorized.append((category, _to_raw(raw)))

    deduped = _deduplicate_findings(categorized)

    findings: List[Finding] = []
    for idx, (category, raw) in enumerate(deduped, start=1):
        findings.append(
            Finding(
                id=f"F-{idx:03d}",
                line=raw.line,
                line_content=raw.line_content,
                category=category,  # type: ignore[arg-type]
                severity=raw.severity,
                title=raw.title,
                description=raw.description,
                suggestion=raw.suggestion,
            )
        )

    overall_severity = _highest_severity(findings)
    verdict, verdict_reason = _determine_verdict(findings, overall_severity)
    elapsed_ms = int((time.time() - state["start_time"]) * 1000)

    report = ReviewReport(
        review_id=str(uuid.uuid4()),
        pr_summary=_generate_pr_summary(state["diff"], state["language"], findings),
        verdict=verdict,  # type: ignore[arg-type]
        verdict_reason=verdict_reason,
        overall_severity=overall_severity,  # type: ignore[arg-type]
        findings=findings,
        positive_observations=_positive_observations(state["language"], findings),
        missing_tests=_extract_missing_tests(
            [_to_raw(f) for f in state.get("test_coverage_findings", [])]
        ),
        agent_findings_count=agent_counts,
        processing_time_ms=elapsed_ms,
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    return {"final_report": report}


def build_review_graph():
    graph = StateGraph(ReviewState)

    graph.add_node("security", _run_security)
    graph.add_node("performance", _run_performance)
    graph.add_node("correctness", _run_correctness)
    graph.add_node("style", _run_style)
    graph.add_node("test_coverage", _run_test_coverage)
    graph.add_node("merge", merge_node)

    for agent in ["security", "performance", "correctness", "style", "test_coverage"]:
        graph.add_edge(START, agent)
        graph.add_edge(agent, "merge")

    graph.add_edge("merge", END)
    return graph.compile()


review_graph = build_review_graph()


def run_review_pipeline(diff: str, language: str, context: str = "") -> ReviewReport:
    initial_state: ReviewState = {
        "diff": diff,
        "language": language,
        "context": context,
        "security_findings": [],
        "performance_findings": [],
        "correctness_findings": [],
        "style_findings": [],
        "test_coverage_findings": [],
        "final_report": None,
        "start_time": time.time(),
    }
    result = review_graph.invoke(initial_state)
    report = result.get("final_report")
    if report is None:
        raise RuntimeError("Review pipeline did not produce a final report")
    return report
