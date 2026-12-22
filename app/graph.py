"""LangGraph supervisor wiring all 6 agents, safety scan, sandbox, and loop limits.

All routing and loop limits are plain Python if/else functions (never LLM decisions),
matching Part 6.1, Part 7.5, and Appendix A.6.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict

from langgraph.graph import END, StateGraph

from app.agents.coder import coder_node
from app.agents.critic import critic_node
from app.agents.planner import planner_node
from app.agents.profiler import profiler_node
from app.agents.reporter import reporter_node
from app.config import (
    DEFAULT_SEED,
    LARGE_DATASET_ROWS,
    MAX_COST_USD,
    MAX_FIXES,
    MAX_LLM_CALLS,
    MAX_REPLANS,
    MAX_RUN_MINUTES,
)
from app.state import RunState
from app.tools.data import get_run_dirs, load_dataset
from app.tools.run_store import append_log, save_state
from app.tools.safety import check_code_safety
from app.tools.sandbox import run_in_sandbox


def _budget_exceeded(state: RunState) -> str:
    """Return reason string if any safety/cost/time limit is exceeded, else empty string."""
    if int(state.get("llm_calls", 0)) > MAX_LLM_CALLS:
        return f"LLM call limit exceeded ({state.get('llm_calls')} > {MAX_LLM_CALLS})"
    if float(state.get("cost_so_far", 0.0)) > MAX_COST_USD:
        return f"Cost limit exceeded (${state.get('cost_so_far', 0.0):.4f} > ${MAX_COST_USD:.2f})"
    started = state.get("started_at")
    if started and (time.time() - float(started)) / 60.0 > MAX_RUN_MINUTES:
        return f"Time limit exceeded ({MAX_RUN_MINUTES} minutes)"
    return ""


def human_gate_node(state: RunState) -> Dict[str, Any]:
    """Pause for human approval before dropping columns or running on large datasets."""
    run_id = state["run_id"]
    plan = state.get("plan") or {}
    profile = state.get("data_profile") or {}
    drop_cols = plan.get("drop_columns") or []
    rows = int(profile.get("rows", 0))

    # If user already answered, respect their decision
    answer = (state.get("human_answer") or "").strip().lower()
    if answer:
        approved = answer in ("yes", "y", "approve", "ok", "true")
        append_log(run_id, f"Human gate resolved: approved_drop_columns={approved} (answer='{answer}').")
        return {
            "needs_human": False,
            "human_question": "",
            "human_answer": "",
            "approved_drop_columns": approved,
            "status": "running",
        }

    # On re-plan triggered by Critic leakage FAIL, or when auto_approve=True, proceed cleanly
    if state.get("auto_approve", False) or int(state.get("replan_count", 0)) > 0:
        return {"needs_human": False, "approved_drop_columns": True, "status": "running"}

    reasons = []
    if drop_cols:
        reasons.append(f"drop column(s): {', '.join(drop_cols)}")
    if rows >= LARGE_DATASET_ROWS:
        reasons.append(f"train on a large dataset ({rows} rows)")

    if reasons:
        question = f"The plan wants to {' and '.join(reasons)}. Allow?"
        append_log(run_id, f"Human approval required: {question}")
        return {
            "needs_human": True,
            "human_question": question,
            "status": "waiting_human",
        }

    return {"needs_human": False, "approved_drop_columns": True, "status": "running"}


def safety_node(state: RunState) -> Dict[str, Any]:
    run_id = state["run_id"]
    history = list(state.get("code_history", []))
    latest = history[-1] if history else {}
    code = latest.get("code", "")

    res = check_code_safety(code)
    if res["safe"]:
        append_log(run_id, f"Safety scan PASSED for {latest.get('script_name', 'script')}.")
        return {"last_run_ok": True, "last_error": ""}

    reasons = "; ".join(res.get("reasons", []))
    fix_count = int(state.get("fix_count", 0)) + 1
    append_log(run_id, f"Safety scan BLOCKED {latest.get('script_name', 'script')}: {reasons}")
    if history:
        history[-1]["ok"] = False
        history[-1]["error"] = f"SAFETY BLOCKED: {reasons}"
    return {
        "last_run_ok": False,
        "last_error": f"SAFETY BLOCKED: {reasons}",
        "fix_count": fix_count,
        "code_history": history,
    }


def sandbox_node(state: RunState) -> Dict[str, Any]:
    run_id = state["run_id"]
    # If safety scan already failed, skip execution
    if not state.get("last_run_ok", True):
        return {}

    budget_err = _budget_exceeded(state)
    if budget_err:
        append_log(run_id, f"Budget stop: {budget_err}")
        return {"last_run_ok": False, "last_error": budget_err, "fix_count": MAX_FIXES}

    history = list(state.get("code_history", []))
    latest = history[-1] if history else {}
    script_name = latest.get("script_name", "")
    dirs = get_run_dirs(run_id)

    res = run_in_sandbox(dirs["work_dir"], dirs["data_dir"], script_name)
    ok = bool(res.get("ok"))
    stderr = str(res.get("stderr", ""))
    stdout = str(res.get("stdout", ""))

    if history:
        history[-1]["ok"] = ok
        history[-1]["stdout"] = stdout
        history[-1]["error"] = "" if ok else stderr

    updates: Dict[str, Any] = {
        "last_run_ok": ok,
        "last_error": "" if ok else stderr,
        "code_history": history,
        "sandbox_mode_used": str(res.get("mode", "")),
    }

    if ok:
        append_log(run_id, f"Sandbox OK: {script_name} ({res.get('mode')})")
        # Load saved model_results.json when modeling finishes
        if state.get("current_stage") == "model":
            mr_path = dirs["work_dir"] / "model_results.json"
            if mr_path.exists():
                mr = json.loads(mr_path.read_text(encoding="utf-8"))
                updates["model_results"] = mr
                updates["baseline_score"] = mr.get("baseline_test_score", mr.get("baseline_cv_score"))
                updates["model_path"] = str(dirs["work_dir"] / "best_model.joblib")
        else:
            updates["cleaned_train_path"] = str(dirs["work_dir"] / "train_clean.csv")
            updates["cleaned_test_path"] = str(dirs["work_dir"] / "test_clean.csv")
    else:
        fix_count = int(state.get("fix_count", 0)) + 1
        updates["fix_count"] = fix_count
        short_err = stderr.strip().splitlines()[-1] if stderr.strip() else "unknown error"
        append_log(run_id, f"Sandbox FAILED ({script_name}, fix {fix_count}/{MAX_FIXES}): {short_err[:180]}")

    return updates


def advance_to_modeling_node(state: RunState) -> Dict[str, Any]:
    return {"current_stage": "model", "current_step": 0, "fix_count": 0, "last_error": ""}


def advance_step_node(state: RunState) -> Dict[str, Any]:
    return {"current_step": int(state.get("current_step", 0)) + 1, "fix_count": 0, "last_error": ""}


def prepare_replan_node(state: RunState) -> Dict[str, Any]:
    nxt = int(state.get("replan_count", 0)) + 1
    append_log(state["run_id"], f"Supervisor routing back to Planner (re-plan {nxt}/{MAX_REPLANS})...")
    return {"replan_count": nxt, "fix_count": 0, "last_error": "", "current_stage": "prepare", "current_step": 0}


def ask_human_node(state: RunState) -> Dict[str, Any]:
    run_id = state["run_id"]
    question = state.get("human_question") or (
        f"Run paused after reaching retry/re-plan limit. Last error: {state.get('last_error', '')[:300]}"
    )
    if state.get("critic_report", {}).get("verdict") == "FAIL" and int(state.get("replan_count", 0)) >= MAX_REPLANS:
        question = (
            f"Critic still reports FAIL after {MAX_REPLANS} re-plans "
            f"(flags: {state['critic_report'].get('suspected_columns', [])}). Review and decide how to proceed."
        )
    append_log(run_id, f"Stopped and asking human: {question}")
    return {
        "needs_human": True,
        "human_question": question,
        "status": "waiting_human",
        "elapsed_seconds": round(max(0.0, time.time() - float(state.get("started_at", time.time()))), 2),
    }


# ---------- Pure routing functions (easy to unit test!) ----------

def route_after_human_gate(state: RunState) -> str:
    if state.get("needs_human"):
        return "pause"
    return "continue"


def route_after_safety(state: RunState) -> str:
    if state.get("last_run_ok", True):
        return "run_sandbox"
    if int(state.get("fix_count", 0)) < MAX_FIXES:
        return "fix"
    return "ask_human"


def route_after_sandbox(state: RunState) -> str:
    if state.get("last_run_ok", False):
        if state.get("current_stage", "prepare") == "prepare":
            steps = (state.get("plan") or {}).get("steps") or ["prepare"]
            if int(state.get("current_step", 0)) + 1 < len(steps):
                return "next_step"
            return "start_modeling"
        return "to_critic"
    if int(state.get("fix_count", 0)) < MAX_FIXES:
        return "fix"
    return "ask_human"


def route_after_critic(state: RunState) -> str:
    verdict = (state.get("critic_report") or {}).get("verdict", "PASS")
    if verdict in ("PASS", "WARN"):
        return "to_reporter"
    if int(state.get("replan_count", 0)) < MAX_REPLANS:
        return "replan"
    return "ask_human"


def build_graph():
    """Compile the full LangGraph supervisor workflow."""
    g = StateGraph(RunState)

    g.add_node("profiler", profiler_node)
    g.add_node("planner", planner_node)
    g.add_node("human_gate", human_gate_node)
    g.add_node("coder", coder_node)
    g.add_node("safety", safety_node)
    g.add_node("sandbox", sandbox_node)
    g.add_node("next_step", advance_step_node)
    g.add_node("start_modeling", advance_to_modeling_node)
    g.add_node("critic", critic_node)
    g.add_node("prepare_replan", prepare_replan_node)
    g.add_node("reporter", reporter_node)
    g.add_node("ask_human", ask_human_node)

    g.set_entry_point("profiler")
    g.add_edge("profiler", "planner")
    g.add_edge("planner", "human_gate")

    g.add_conditional_edges(
        "human_gate",
        route_after_human_gate,
        {"continue": "coder", "pause": "ask_human"},
    )
    g.add_edge("coder", "safety")
    g.add_conditional_edges(
        "safety",
        route_after_safety,
        {"run_sandbox": "sandbox", "fix": "coder", "ask_human": "ask_human"},
    )
    g.add_conditional_edges(
        "sandbox",
        route_after_sandbox,
        {
            "next_step": "next_step",
            "start_modeling": "start_modeling",
            "to_critic": "critic",
            "fix": "coder",
            "ask_human": "ask_human",
        },
    )
    g.add_edge("next_step", "coder")
    g.add_edge("start_modeling", "coder")
    g.add_conditional_edges(
        "critic",
        route_after_critic,
        {"to_reporter": "reporter", "replan": "prepare_replan", "ask_human": "ask_human"},
    )
    g.add_edge("prepare_replan", "planner")
    g.add_edge("reporter", END)
    g.add_edge("ask_human", END)

    return g.compile()


graph = build_graph()


def run_pipeline(
    csv_path: str,
    goal: str,
    requested_metric: str = "auto",
    seed: int = DEFAULT_SEED,
    critic_enabled: bool = True,
    auto_approve: bool = True,
    run_id: str | None = None,
    target_column: str | None = None,
) -> RunState:
    """Load dataset into a reproducible run folder and execute the full agent graph."""
    meta = load_dataset(csv_path, run_id=run_id, seed=seed)
    rid = meta["run_id"]
    append_log(rid, f"Run started: {meta['source_filename']} ({meta['rows']}x{meta['cols']}), hash={meta['data_hash'][:12]}, seed={seed}.")

    init_state: RunState = {
        "run_id": rid,
        "goal": goal,
        "csv_path": meta["csv_path"],
        "requested_metric": requested_metric,
        "seed": seed,
        "data_hash": meta["data_hash"],
        "critic_enabled": critic_enabled,
        "auto_approve": auto_approve,
        "current_stage": "prepare",
        "current_step": 0,
        "code_history": [],
        "fix_count": 0,
        "replan_count": 0,
        "llm_calls": 0,
        "tokens_in": 0,
        "tokens_out": 0,
        "cost_so_far": 0.0,
        "started_at": time.time(),
        "status": "running",
        "needs_human": False,
        "dropped_columns": [],
    }
    if target_column:
        init_state["target_column"] = target_column

    save_state(rid, dict(init_state))
    final_state = graph.invoke(init_state, config={"recursion_limit": 60})
    save_state(rid, dict(final_state))
    return final_state
