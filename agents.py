import json
import os
import re
import time
from typing import List

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from models import AgentFindingRaw, AgentResponse

load_dotenv()

MODEL_NAME = "llama-3.3-70b-versatile"
TEMPERATURE = 0

AGENT_OUTPUT_FORMAT = """Respond with ONLY valid JSON in this exact format (no markdown, no explanation):
{
  "findings": [
    {
      "line": 42,
      "line_content": "exact line of code from the diff",
      "severity": "critical",
      "title": "Short label e.g. SQL Injection via string interpolation",
      "description": "Clear explanation of the issue and why it matters",
      "suggestion": "Concrete fix with corrected code snippet"
    }
  ]
}
If no issues are found, return: {"findings": []}"""

SYSTEM_PROMPTS = {
    "security": (
        "You are a paranoid security expert reviewing a code diff. "
        "Find ALL security vulnerabilities including: SQL injection (string interpolation into queries), "
        "hardcoded credentials/API keys/secrets committed to code, unsafe deserialization, "
        "unvalidated/unsanitised user inputs, IDOR risks (no ownership checks), XSS vectors, exposed secrets. "
        "For EVERY finding output the exact line number, the exact line of code, severity (critical/high/medium/low), "
        "a plain-English description of the vulnerability and why it is exploitable, and a concrete fix with corrected code. "
        "Miss nothing. Be paranoid."
    ),
    "performance": (
        "You are a performance engineering expert reviewing a code diff. "
        "Find: N+1 query patterns (looping DB calls that should be a single query with IN clause), "
        "missing indexes implied by query patterns, synchronous calls that should be async, memory leaks, "
        "repeated expensive operations that should be cached, sequential async operations that should be parallel (Promise.all), "
        "infinite loops with no timeout or retry limit. Focus on issues that would hurt at scale. "
        "Output exact line numbers and fixes."
    ),
    "correctness": (
        "You are a correctness and bug-finding expert reviewing a code diff. "
        "Find: missing null/undefined checks after DB calls (code that crashes if result is None/null), "
        "off-by-one errors, incorrect error handling (swallowed exceptions, wrong status codes), race conditions, "
        "missing input validation (no check that required fields exist), incorrect boolean logic, "
        "file handles never closed (resource leaks), silent failures that return wrong data (NaN, undefined). "
        "These must be bugs that will cause failures in production, not style issues."
    ),
    "style": (
        "You are a code quality expert reviewing a code diff. "
        "Find ONLY issues that genuinely hurt readability or maintainability: functions that are too long and should be split, "
        "unclear/misleading variable names, missing or incorrect docstrings on public functions, dead code, "
        "magic numbers that should be named constants, duplicated logic that should be extracted, "
        "type annotations typed as 'any' when a specific type is known (TypeScript). "
        "Do NOT flag personal preferences. Only real maintainability problems."
    ),
    "test_coverage": (
        "You are a test coverage expert reviewing a code diff. "
        "Analyse what the diff adds or changes. Identify what is NOT tested: new code paths with no corresponding test, "
        "edge cases the existing tests miss (null inputs, empty arrays, missing fields), "
        "error paths that are not covered (what happens when the DB call fails, when the external service throws), "
        "mocked dependencies that mask real integration issues, double-action cases (e.g. cancelling an already-cancelled order). "
        "Output specific, concrete suggestions for tests that should be written."
    ),
}


def _get_llm() -> ChatGroq:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not set in environment")
    return ChatGroq(model=MODEL_NAME, temperature=TEMPERATURE, groq_api_key=api_key)


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def _parse_agent_response(raw: str) -> List[AgentFindingRaw]:
    try:
        data = _extract_json(raw)
        parsed = AgentResponse.model_validate(data)
        return parsed.findings
    except (json.JSONDecodeError, ValueError, TypeError):
        return []


def _build_user_message(diff: str, language: str, context: str) -> str:
    parts = [
        f"Language: {language}",
        f"Context: {context or 'No additional context provided.'}",
        "",
        "Code diff to review:",
        diff,
    ]
    return "\n".join(parts)


def _is_rate_limit_error(exc: Exception) -> bool:
    err = str(exc).lower()
    return "rate_limit" in err or "429" in err


def _run_agent(category: str, diff: str, language: str, context: str) -> List[AgentFindingRaw]:
    llm = _get_llm()
    system_prompt = SYSTEM_PROMPTS[category] + "\n\n" + AGENT_OUTPUT_FORMAT
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=_build_user_message(diff, language, context)),
    ]
    for attempt in range(5):
        try:
            response = llm.invoke(messages)
            content = response.content if isinstance(response.content, str) else str(response.content)
            return _parse_agent_response(content)
        except Exception as exc:
            if _is_rate_limit_error(exc) and attempt < 4:
                time.sleep(8 + attempt * 3)
                continue
            raise
    return []


def security_reviewer(diff: str, language: str, context: str) -> List[AgentFindingRaw]:
    return _run_agent("security", diff, language, context)


def performance_reviewer(diff: str, language: str, context: str) -> List[AgentFindingRaw]:
    return _run_agent("performance", diff, language, context)


def correctness_reviewer(diff: str, language: str, context: str) -> List[AgentFindingRaw]:
    return _run_agent("correctness", diff, language, context)


def style_reviewer(diff: str, language: str, context: str) -> List[AgentFindingRaw]:
    return _run_agent("style", diff, language, context)


def test_coverage_reviewer(diff: str, language: str, context: str) -> List[AgentFindingRaw]:
    return _run_agent("test_coverage", diff, language, context)


def ping_groq() -> bool:
    try:
        llm = _get_llm()
        response = llm.invoke([HumanMessage(content="Reply with exactly: ok")])
        content = response.content if isinstance(response.content, str) else str(response.content)
        return bool(content)
    except Exception:
        return False
