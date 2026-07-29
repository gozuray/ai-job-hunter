"""Tests for the fit analyzer agent (LLM call mocked, no API key needed)."""

from unittest.mock import MagicMock, patch

from agents.fit_analyzer import analyze_fit, run

JOB_DESCRIPTION = "Title: AI Engineer\nWe need Python and LangChain experience."
PROFILE = {"name": "Test Candidate", "skills": ["Python", "LangChain"]}


def make_llm(content: str) -> MagicMock:
    llm = MagicMock()
    llm.invoke.return_value = MagicMock(content=content)
    return llm


def test_analyze_fit_parses_clean_json():
    with patch(
        "agents.fit_analyzer._get_llm",
        return_value=make_llm('{"fit_score": 8, "fit_reasoning": "Strong match."}'),
    ):
        score, reasoning = analyze_fit(JOB_DESCRIPTION, PROFILE)

    assert score == 8
    assert reasoning == "Strong match."


def test_analyze_fit_strips_markdown_fences():
    content = '```json\n{"fit_score": 7, "fit_reasoning": "Good fit."}\n```'
    with patch("agents.fit_analyzer._get_llm", return_value=make_llm(content)):
        score, reasoning = analyze_fit(JOB_DESCRIPTION, PROFILE)

    assert score == 7
    assert reasoning == "Good fit."


def test_analyze_fit_clamps_score_to_valid_range():
    with patch(
        "agents.fit_analyzer._get_llm",
        return_value=make_llm('{"fit_score": 42, "fit_reasoning": "Overrated."}'),
    ):
        score, _ = analyze_fit(JOB_DESCRIPTION, PROFILE)
    assert score == 10

    with patch(
        "agents.fit_analyzer._get_llm",
        return_value=make_llm('{"fit_score": -3, "fit_reasoning": "Underrated."}'),
    ):
        score, _ = analyze_fit(JOB_DESCRIPTION, PROFILE)
    assert score == 1


def test_analyze_fit_fallback_on_unparseable_response():
    with patch(
        "agents.fit_analyzer._get_llm",
        return_value=make_llm("I cannot score this candidate."),
    ):
        score, reasoning = analyze_fit(JOB_DESCRIPTION, PROFILE)

    assert score == 5
    assert "Could not parse" in reasoning


def test_analyze_fit_fallback_on_invalid_json_types():
    with patch(
        "agents.fit_analyzer._get_llm",
        return_value=make_llm('{"fit_score": "not-a-number"}'),
    ):
        score, reasoning = analyze_fit(JOB_DESCRIPTION, PROFILE)

    assert score == 5
    assert "Could not parse" in reasoning


def test_run_node_returns_state_update():
    state = {"job_description": JOB_DESCRIPTION, "candidate_profile": PROFILE}
    with patch(
        "agents.fit_analyzer._get_llm",
        return_value=make_llm('{"fit_score": 9, "fit_reasoning": "Excellent."}'),
    ):
        update = run(state)

    assert update == {"fit_score": 9, "fit_reasoning": "Excellent."}
