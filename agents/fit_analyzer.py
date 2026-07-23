"""
Fit Analyzer Agent — uses an LLM to score how well the candidate
profile matches a job description. Returns a fit_score (1-10) and
fit_reasoning explaining the assessment.
"""

import json
import os
import re

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage


def _get_llm() -> ChatOpenAI:
    """Create an LLM client configured for OpenRouter."""
    return ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct:free"),
        openai_api_key=os.getenv("OPENROUTER_API_KEY", ""),
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.3,
    )


def analyze_fit(job_description: str, candidate_profile: dict) -> tuple[int, str]:
    """
    Analyze the fit between a job description and a candidate profile.

    Args:
        job_description: Full text of the job posting.
        candidate_profile: Dict with candidate info (name, skills, experience, etc.).

    Returns:
        Tuple of (fit_score: int 1-10, fit_reasoning: str).
    """
    llm = _get_llm()

    profile_text = json.dumps(candidate_profile, indent=2, ensure_ascii=False)

    system_msg = SystemMessage(
        content=(
            "You are an expert recruiter and career advisor. "
            "Analyze how well a candidate's profile matches a job description. "
            "Respond with a JSON object containing two keys:\n"
            '  "fit_score": an integer from 1 to 10 (10 = perfect fit),\n'
            '  "fit_reasoning": a brief explanation of the score.\n'
            "Respond ONLY with valid JSON. No markdown, no code fences."
        )
    )

    human_msg = HumanMessage(
        content=(
            f"## Job Description\n{job_description}\n\n"
            f"## Candidate Profile\n{profile_text}\n\n"
            "Analyze the fit and respond as JSON."
        )
    )

    response = llm.invoke([system_msg, human_msg])
    content = response.content.strip()

    # Extract JSON from the response (handles markdown fences if present)
    json_match = re.search(r"\{.*\}", content, re.DOTALL)
    if json_match:
        try:
            result = json.loads(json_match.group())
            score = int(result.get("fit_score", 5))
            score = max(1, min(10, score))  # clamp 1-10
            reasoning = result.get("fit_reasoning", "No reasoning provided.")
            return score, reasoning
        except (json.JSONDecodeError, ValueError):
            pass

    # Fallback if parsing fails
    return 5, f"Could not parse LLM response. Raw response: {content[:500]}"


def run(state: dict) -> dict:
    """
    LangGraph node function: analyze fit between the job description
    and the candidate profile stored in state.
    """
    job_description = state["job_description"]
    candidate_profile = state["candidate_profile"]

    score, reasoning = analyze_fit(job_description, candidate_profile)

    return {"fit_score": score, "fit_reasoning": reasoning}
