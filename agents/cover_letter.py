"""
Cover Letter Writer Agent — uses an LLM to draft a personalized
cover letter based on the job description, tailored CV, and fit reasoning.
"""

import os

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage


def _get_llm() -> ChatOpenAI:
    """Create an LLM client configured for OpenRouter."""
    return ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct:free"),
        openai_api_key=os.getenv("OPENROUTER_API_KEY", ""),
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.6,
    )


def write_cover_letter(
    job_description: str,
    tailored_cv: str,
    fit_reasoning: str,
) -> str:
    """
    Draft a personalized cover letter for the job.

    Args:
        job_description: Full text of the job posting.
        tailored_cv: The tailored CV text.
        fit_reasoning: Explanation of why the candidate is a good fit.

    Returns:
        A cover letter as formatted text.
    """
    llm = _get_llm()

    system_msg = SystemMessage(
        content=(
            "You are an expert cover letter writer. "
            "Write a compelling, personalized cover letter that:\n"
            "1. Opens with a strong hook referencing the role and company.\n"
            "2. Highlights 2-3 key achievements relevant to the job.\n"
            "3. Shows enthusiasm and cultural fit.\n"
            "4. Closes with a call to action.\n"
            "Keep it concise (250-350 words). Use professional but natural tone. "
            "Do NOT use placeholders like [Your Name] — use the candidate's real name from the CV."
        )
    )

    human_msg = HumanMessage(
        content=(
            f"## Job Description\n{job_description}\n\n"
            f"## Tailored CV\n{tailored_cv}\n\n"
            f"## Fit Analysis\n{fit_reasoning}\n\n"
            "Write a personalized cover letter for this job."
        )
    )

    response = llm.invoke([system_msg, human_msg])
    return response.content.strip()


def run(state: dict) -> dict:
    """
    LangGraph node function: draft a cover letter based on the job
    description, tailored CV, and fit reasoning.
    """
    letter = write_cover_letter(
        job_description=state["job_description"],
        tailored_cv=state["tailored_cv"],
        fit_reasoning=state["fit_reasoning"],
    )

    return {"cover_letter": letter}
