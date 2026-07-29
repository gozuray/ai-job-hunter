"""Tests for graph routing logic and profile loading in main.py."""

import json

import pytest
from langgraph.graph import END

from main import load_profile, should_continue_after_fit


def test_low_fit_score_short_circuits_to_end():
    assert should_continue_after_fit({"fit_score": 4}) == END
    assert should_continue_after_fit({"fit_score": 0}) == END
    assert should_continue_after_fit({}) == END  # missing score defaults to 0


def test_high_fit_score_routes_to_cv_tailor():
    assert should_continue_after_fit({"fit_score": 5}) == "cv_tailor"
    assert should_continue_after_fit({"fit_score": 10}) == "cv_tailor"


def test_load_profile_reads_json(tmp_path):
    profile = {"name": "Test Candidate", "skills": ["Python"]}
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile), encoding="utf-8")

    assert load_profile(str(path)) == profile


def test_load_profile_exits_when_missing(tmp_path):
    with pytest.raises(SystemExit):
        load_profile(str(tmp_path / "does_not_exist.json"))


def test_repo_profile_is_valid_and_has_expected_shape():
    profile = load_profile("profile.json")

    assert profile["name"]
    assert profile["title"]
    assert isinstance(profile["experience"], list) and len(profile["experience"]) >= 2
    assert isinstance(profile["skills"], list)
    for job in profile["experience"]:
        assert {"company", "role", "duration", "description"} <= set(job)
