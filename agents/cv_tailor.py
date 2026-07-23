"""
CV Tailor Agent — uses an LLM to tailor the candidate's CV for a
specific job, highlighting relevant experience and skills.
"""

import json
import os

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage


def _get_llm() -> ChatOpenAI:
    """Create an LLM client configured for OpenRouter."""
    return ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct:free"),
        openai_api_key=os.getenv("OPENROUTER_API_KEY", ""),
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.5,
    )


def tailor_cv(job_description: str, candidate_profile: dict, fit_reasoning: str) -> str:
    """
    Generate a tailored CV for the specific job.

    Args:
        job_description: Full text of the job posting.
        candidate_profile: Dict with candidate info.
        fit_reasoning: Explanation of why the candidate is a good fit.

    Returns:
        A tailored CV as formatted text.
    """
    llm = _get_llm()

    profile_text = json.dumps(candidate_profile, indent=2, ensure_ascii=False)

    system_msg = SystemMessage(
        content=(
            "You are an expert CV writer and career coach. "
            "Tailor the candidate's CV for the specific job posting. "
            "Highlight relevant experience, skills, and achievements. "
            "Reorder and emphasize sections that match the job requirements. "
            "Format the CV in clean Markdown with clear sections:\n"
            "- Header (name, title, contact)\n"
            "- Professional Summary\n"
            "- Experience\n"
            "- Skills\n"
            "- Education\n"
            "- Languages\n"
            "Do NOT invent new experience. Only reframe and reorganize existing data."
        )
    )

    human_msg = HumanMessage(
        content=(
            f"## Job Description\n{job_description}\n\n"
            f"## Candidate Profile\n{profile_text}\n\n"
            f"## Fit Analysis\n{fit_reasoning}\n\n"
            "Write a tailored CV for this job."
        )
    )

    response = llm.invoke([system_msg, human_msg])
    return response.content.strip()


def run(state: dict) -> dict:
    """
    LangGraph node function: tailor the CV based on the job description,
    candidate profile, and fit reasoning.
    """
    tailored = tailor_cv(
        job_description=state["job_description"],
        candidate_profile=state["candidate_profile"],
        fit_reasoning=state["fit_reasoning"],
    )

    return {"tailored_cv": tailored}
