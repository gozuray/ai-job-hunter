"""Tests for CV tailor and cover letter agents (LLM calls mocked)."""

from unittest.mock import MagicMock, patch

import agents.cover_letter as cover_letter
import agents.cv_tailor as cv_tailor

JOB_DESCRIPTION = "Title: AI Engineer\nBuild LLM-powered products with Python."
PROFILE = {"name": "Test Candidate", "skills": ["Python", "LangChain"]}
FIT_REASONING = "Strong match on Python and LLM orchestration."


def make_llm(content: str) -> MagicMock:
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content=content)
    return llm


def test_tailor_cv_returns_llm_content_stripped():
    with patch(
        "agents.cv_tailor._get_llm",
        return_value=make_llm("\n# Tailored CV\n\nSome content.\n"),
    ):
        result = cv_tailor.tailor_cv(JOB_DESCRIPTION, PROFILE, FIT_REASONING)

    assert result == "# Tailored CV\n\nSome content."


def test_tailor_cv_prompt_forbids_inventing_experience():
    llm = make_llm("# CV")
    with patch("agents.cv_tailor._get_llm", return_value=llm):
        cv_tailor.tailor_cv(JOB_DESCRIPTION, PROFILE, FIT_REASONING)

    system_msg = llm.invoke.call_args[0][0][0]
    human_msg = llm.invoke.call_args[0][0][1]
    assert "Do NOT invent new experience" in system_msg.content
    assert "Test Candidate" in human_msg.content
    assert FIT_REASONING in human_msg.content


def test_cv_tailor_run_node():
    state = {
        "job_description": JOB_DESCRIPTION,
        "candidate_profile": PROFILE,
        "fit_reasoning": FIT_REASONING,
    }
    with patch(
        "agents.cv_tailor._get_llm", return_value=make_llm("# Tailored CV")
    ):
        update = cv_tailor.run(state)

    assert update == {"tailored_cv": "# Tailored CV"}


def test_write_cover_letter_returns_llm_content_stripped():
    with patch(
        "agents.cover_letter._get_llm",
        return_value=make_llm("\nDear Hiring Manager,\n...\n"),
    ):
        result = cover_letter.write_cover_letter(
            JOB_DESCRIPTION, "# Tailored CV", FIT_REASONING
        )

    assert result == "Dear Hiring Manager,\n..."


def test_cover_letter_prompt_constraints():
    llm = make_llm("Dear Hiring Manager,")
    with patch("agents.cover_letter._get_llm", return_value=llm):
        cover_letter.write_cover_letter(JOB_DESCRIPTION, "# CV", FIT_REASONING)

    system_msg = llm.invoke.call_args[0][0][0]
    assert "250-350 words" in system_msg.content
    assert "Do NOT use placeholders" in system_msg.content


def test_cover_letter_run_node():
    state = {
        "job_description": JOB_DESCRIPTION,
        "tailored_cv": "# Tailored CV",
        "fit_reasoning": FIT_REASONING,
    }
    with patch(
        "agents.cover_letter._get_llm", return_value=make_llm("Dear team,")
    ):
        update = cover_letter.run(state)

    assert update == {"cover_letter": "Dear team,"}
