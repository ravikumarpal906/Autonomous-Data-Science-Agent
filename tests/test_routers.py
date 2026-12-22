"""Unit tests for Supervisor routing logic and hard loop limits in app/graph.py."""

from app.graph import (
    MAX_FIXES,
    MAX_REPLANS,
    route_after_critic,
    route_after_human_gate,
    route_after_safety,
    route_after_sandbox,
)


def test_route_after_human_gate():
    assert route_after_human_gate({"needs_human": True}) == "pause"
    assert route_after_human_gate({"needs_human": False}) == "continue"


def test_route_after_safety():
    assert route_after_safety({"last_run_ok": True, "fix_count": 0}) == "run_sandbox"
    assert route_after_safety({"last_run_ok": False, "fix_count": 1}) == "fix"
    assert route_after_safety({"last_run_ok": False, "fix_count": MAX_FIXES}) == "ask_human"


def test_route_after_sandbox_success_progression():
    assert route_after_sandbox({"last_run_ok": True, "current_stage": "prepare", "current_step": 0, "plan": {"steps": ["s1", "s2"]}}) == "next_step"
    assert route_after_sandbox({"last_run_ok": True, "current_stage": "prepare", "current_step": 1, "plan": {"steps": ["s1", "s2"]}}) == "start_modeling"
    assert route_after_sandbox({"last_run_ok": True, "current_stage": "model", "current_step": 0, "plan": {"steps": ["s1"]}}) == "to_critic"


def test_route_after_sandbox_retries_and_limit():
    assert route_after_sandbox({"last_run_ok": False, "fix_count": 0}) == "fix"
    assert route_after_sandbox({"last_run_ok": False, "fix_count": MAX_FIXES - 1}) == "fix"
    assert route_after_sandbox({"last_run_ok": False, "fix_count": MAX_FIXES}) == "ask_human"


def test_route_after_critic_verdicts_and_limit():
    assert route_after_critic({"critic_report": {"verdict": "PASS"}, "replan_count": 0}) == "to_reporter"
    assert route_after_critic({"critic_report": {"verdict": "WARN"}, "replan_count": 0}) == "to_reporter"
    assert route_after_critic({"critic_report": {"verdict": "FAIL"}, "replan_count": 0}) == "replan"
    assert route_after_critic({"critic_report": {"verdict": "FAIL"}, "replan_count": MAX_REPLANS}) == "ask_human"
