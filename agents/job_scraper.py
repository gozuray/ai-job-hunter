"""
Job Scraper Agent — fetches job postings and extracts structured data.
Uses httpx + BeautifulSoup for static scraping. For JavaScript-heavy
sites (LinkedIn, Indeed), consider using Playwright as a fallback.
"""

import httpx
from bs4 import BeautifulSoup
from typing import TypedDict


class JobData(TypedDict):
    title: str
    company: str
    description: str
    requirements: str


def _extract_text(soup: BeautifulSoup, selectors: list[str]) -> str:
    """Try multiple CSS selectors and return the first match's text."""
    for selector in selectors:
        element = soup.select_one(selector)
        if element and element.get_text(strip=True):
            return element.get_text(separator="\n", strip=True)
    return ""


def parse_job_html(html: str) -> JobData:
    """
    Parse raw job-posting HTML and extract structured fields.

    Args:
        html: Raw HTML of a job posting page.

    Returns:
        JobData dict with title, company, description, and requirements.
    """
    soup = BeautifulSoup(html, "html.parser")

    # Try common selectors used by LinkedIn, Indeed, and generic job boards
    title = _extract_text(soup, [
        "h1.topcard__title",
        "h1.jobsearch-JobInfoHeader-title",
        "h1",
        "[data-testid='job-title']",
    ])

    company = _extract_text(soup, [
        "a.topcard__org-name-link",
        ".jobsearch-CompanyInfoContainer a",
        ".company-name",
        "[data-testid='company-name']",
    ])

    description = _extract_text(soup, [
        "div.description__text",
        "#jobDescriptionText",
        ".job-description",
        "[data-testid='job-description']",
    ])

    # Requirements are often part of the description; try to isolate them
    requirements = _extract_text(soup, [
        "div.description__job-requirements-list",
        ".job-requirements",
        "[data-testid='job-requirements']",
    ])

    # Fallback: if requirements section not found, use the description
    if not requirements:
        requirements = description

    return JobData(
        title=title or "Unknown Title",
        company=company or "Unknown Company",
        description=description or "No description found.",
        requirements=requirements or "No requirements found.",
    )


def scrape_job(url: str) -> JobData:
    """
    Fetch a job posting from the given URL and extract structured fields.

    Args:
        url: URL of the job posting (LinkedIn, Indeed, or any job board).

    Returns:
        JobData dict with title, company, description, and requirements.
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }

    response = httpx.get(url, headers=headers, follow_redirects=True, timeout=30)
    response.raise_for_status()

    return parse_job_html(response.text)


def run(state: dict) -> dict:
    """
    LangGraph node function: scrape the job posting from state['job_url']
    and return the job description for downstream agents.
    """
    url = state["job_url"]
    job_data = scrape_job(url)

    job_description = (
        f"Title: {job_data['title']}\n"
        f"Company: {job_data['company']}\n\n"
        f"Description:\n{job_data['description']}\n\n"
        f"Requirements:\n{job_data['requirements']}"
    )

    return {"job_description": job_description}
