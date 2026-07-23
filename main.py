"""
AI Job Hunter — Multi-Agent Job Application System

Orchestrates a LangGraph pipeline that scrapes job postings, analyzes
candidate fit, tailors the CV, and writes a personalized cover letter.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import TypedDict

from dotenv import load_dotenv
from langgraph.graph import StateGraph, END

from agents.job_scraper import run as run_scraper
from agents.fit_analyzer import run as run_analyzer
from agents.cv_tailor import run as run_tailor
from agents.cover_letter import run as run_writer


# ---------------------------------------------------------------------------
# State definition
# ---------------------------------------------------------------------------

class JobHunterState(TypedDict, total=False):
    job_url: str
    job_description: str
    candidate_profile: dict
    fit_score: int
    fit_reasoning: str
    tailored_cv: str
    cover_letter: str


# ---------------------------------------------------------------------------
# Routing logic
# ---------------------------------------------------------------------------

def should_continue_after_fit(state: JobHunterState) -> str:
    """
    Conditional edge: if fit_score < 5, skip CV tailoring and
    cover letter writing. Otherwise, proceed to CV tailoring.
    """
    if state.get("fit_score", 0) < 5:
        return END
    return "cv_tailor"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph():
    """Build and compile the LangGraph multi-agent graph."""
    graph = StateGraph(JobHunterState)

    # Register nodes
    graph.add_node("job_scraper", run_scraper)
    graph.add_node("fit_analyzer", run_analyzer)
    graph.add_node("cv_tailor", run_tailor)
    graph.add_node("cover_letter_writer", run_writer)

    # Linear edges: scraper → analyzer
    graph.add_edge("job_scraper", "fit_analyzer")

    # Conditional edge: analyzer → tailor OR END
    graph.add_conditional_edges(
        "fit_analyzer",
        should_continue_after_fit,
        {
            "cv_tailor": "cv_tailor",
            END: END,
        },
    )

    # Final edge: tailor → writer
    graph.add_edge("cv_tailor", "cover_letter_writer")
    graph.add_edge("cover_letter_writer", END)

    # Set entry point
    graph.set_entry_point("job_scraper")

    return graph.compile()


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def load_profile(profile_path: str = "profile.json") -> dict:
    """Load the candidate profile from a JSON file."""
    path = Path(profile_path)
    if not path.exists():
        print(f"Error: Profile file '{profile_path}' not found.", file=sys.stderr)
        sys.exit(1)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="AI Job Hunter — multi-agent job application assistant."
    )
    parser.add_argument(
        "--url", required=True, help="URL of the job posting to analyze."
    )
    parser.add_argument(
        "--profile", default="profile.json", help="Path to candidate profile JSON."
    )
    args = parser.parse_args()

    # Verify API key
    if not os.getenv("OPENROUTER_API_KEY"):
        print(
            "Error: OPENROUTER_API_KEY not set. "
            "Copy .env.example to .env and add your key.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Load candidate profile
    candidate_profile = load_profile(args.profile)

    # Build and run the graph
    app = build_graph()

    initial_state: JobHunterState = {
        "job_url": args.url,
        "candidate_profile": candidate_profile,
    }

    print(f"\n{'='*60}")
    print(f"  AI Job Hunter")
    print(f"{'='*60}")
    print(f"  Job URL: {args.url}")
    print(f"  Candidate: {candidate_profile.get('name', 'Unknown')}")
    print(f"{'='*60}\n")

    result = app.invoke(initial_state)

    # Display results
    print(f"\n{'─'*60}")
    print("  FIT ANALYSIS")
    print(f"{'─'*60}")
    print(f"  Score: {result.get('fit_score', 'N/A')}/10")
    print(f"  Reasoning: {result.get('fit_reasoning', 'N/A')}")

    if result.get("fit_score", 0) >= 5:
        print(f"\n{'─'*60}")
        print("  TAILORED CV")
        print(f"{'─'*60}")
        print(result.get("tailored_cv", "N/A"))

        print(f"\n{'─'*60}")
        print("  COVER LETTER")
        print(f"{'─'*60}")
        print(result.get("cover_letter", "N/A"))
    else:
        print(f"\n  ⚠ Fit score below 5 — skipping CV and cover letter generation.")

    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    main()
