"""Tests for the job scraper agent (HTML parsing only, no network)."""

from pathlib import Path

from bs4 import BeautifulSoup

from agents.job_scraper import _extract_text, parse_job_html

FIXTURE = Path(__file__).parent / "fixtures" / "sample_job.html"


def load_fixture() -> str:
    return FIXTURE.read_text(encoding="utf-8")


def test_parse_job_html_extracts_all_fields():
    job = parse_job_html(load_fixture())

    assert isinstance(job, dict)
    assert job["title"] == "AI Engineer"
    assert job["company"] == "Nexa Labs"
    assert "LLM-powered products" in job["description"]
    assert "multi-agent workflows" in job["description"]
    assert "LangGraph" in job["requirements"]
    assert "Nice to have" in job["requirements"]


def test_parse_job_html_requirements_fallback_to_description():
    """If no dedicated requirements section exists, fall back to description."""
    html = """
    <html><body>
      <h1>Data Analyst</h1>
      <div class="company-name">Acme Corp</div>
      <div class="job-description">
        Analyze data and build dashboards. Must know SQL and Python.
      </div>
    </body></html>
    """
    job = parse_job_html(html)

    assert job["requirements"] == job["description"]
    assert "SQL and Python" in job["requirements"]


def test_parse_job_html_missing_fields_use_placeholders():
    job = parse_job_html("<html><body><p>Nothing relevant here.</p></body></html>")

    assert job["title"] == "Unknown Title"
    assert job["company"] == "Unknown Company"
    assert job["description"] == "No description found."
    assert job["requirements"] == "No requirements found."


def test_extract_text_tries_selectors_in_order():
    soup = BeautifulSoup(
        '<h1 class="topcard__title">First</h1><h1>Second</h1>', "html.parser"
    )
    assert _extract_text(soup, ["h1.topcard__title", "h1"]) == "First"


def test_extract_text_returns_empty_when_no_match():
    soup = BeautifulSoup("<div>hello</div>", "html.parser")
    assert _extract_text(soup, ["h1", ".missing"]) == ""


def test_extract_text_skips_empty_elements():
    soup = BeautifulSoup(
        "<h1 class='a'>  </h1><h1 class='b'>Real</h1>", "html.parser"
    )
    assert _extract_text(soup, ["h1.a", "h1.b"]) == "Real"
