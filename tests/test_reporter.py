"""Tests for report number verification and HTML export."""

from app.tools.reporting import markdown_to_simple_html, verify_report_numbers


def test_verify_report_numbers_passes_grounded_numbers():
    sources = {"best_test_score": 0.8742, "baseline_test_score": 0.50, "cv_std": 0.0213}
    md = "Best model scored 0.8742 on test vs 0.5000 baseline (std 0.0213)."
    res = verify_report_numbers(md, sources)
    assert res["ok"] is True
    assert res["unmatched"] == []


def test_verify_report_numbers_catches_invented_number():
    sources = {"best_test_score": 0.8742}
    md = "Best model scored 0.9912 on test."
    res = verify_report_numbers(md, sources)
    assert res["ok"] is False
    assert "0.9912" in res["unmatched"]


def test_markdown_to_simple_html():
    html_out = markdown_to_simple_html("# Title\n\n| A | B |\n| --- | --- |\n| 1 | 2 |\n")
    assert "<h1>Title</h1>" in html_out
    assert "<table>" in html_out
    assert "<td>1</td>" in html_out
