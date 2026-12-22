"""Critic agent: runs 6 deterministic leakage checks + optional LLM review."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import pandas as pd

from app.config import PROMPTS_DIR, resolve_llm_provider
from app.llm import ask_llm_json
from app.state import RunState
from app.tools.data import get_run_dirs
from app.tools.leakage import run_all_leakage_checks
from app.tools.run_store import append_log
from app.tools.schemas import CriticReview


def critic_node(state: RunState) -> Dict[str, Any]:
    run_id = state["run_id"]

    # Allow clean A/B benchmarking (with vs without Critic, Part 10.3)
    if not state.get("critic_enabled", True):
        append_log(run_id, "Critic SKIPPED (critic_enabled=False).")
        return {
            "critic_report": {
                "verdict": "PASS",
                "flags": [],
                "major_count": 0,
                "minor_count": 0,
                "suspected_columns": [],
                "notes": ["Critic was disabled for this run."],
                "fixes_for_planner": [],
                "drop_columns": [],
                "skipped": True,
            }
        }

    append_log(run_id, "Critic started: running 6 deterministic leakage checks...")
    dirs = get_run_dirs(run_id)
    work_dir = dirs["work_dir"]
    data_dir = dirs["data_dir"]

    # Inspect the ACTIVE feature set (post-cleaning train+test combined) AND raw data order/names
    train_path = work_dir / "train_clean.csv"
    test_path = work_dir / "test_clean.csv"
    train_df = pd.read_csv(train_path) if train_path.exists() else None
    test_df = pd.read_csv(test_path) if test_path.exists() else None

    if train_df is not None and test_df is not None:
        active_df = pd.concat([train_df, test_df], ignore_index=True)
    else:
        active_df = pd.read_csv(data_dir / "input.csv")

    target = state.get("target_column", "")
    task_type = state.get("task_type", "classification")
    mr = state.get("model_results") or {}
    scripts = [entry.get("code", "") for entry in (state.get("code_history") or [])]

    scan = run_all_leakage_checks(
        df=active_df,
        target=target,
        task_type=task_type,
        train_df=train_df,
        test_df=test_df,
        scripts=scripts,
        best_score=mr.get("best_test_score"),
        baseline_score=mr.get("baseline_test_score", state.get("baseline_score")),
        metric=mr.get("metric", ""),
        seed=int(state.get("seed", 42)),
    )

    notes: List[str] = [f["why"] for f in scan["flags"]]
    fixes_for_planner: List[str] = []
    drop_cols: List[str] = list(scan["suspected_columns"])

    if drop_cols:
        fixes_for_planner.append(f"Drop suspected leaking column(s): {', '.join(drop_cols)} and re-run.")
    if any(f["check"] == "duplicates_across_split" and f["severity"] == "major" for f in scan["flags"]):
        fixes_for_planner.append("Remove exact duplicate rows before splitting train and test.")
    if any(f["check"] == "order_of_operations" and f["severity"] == "major" for f in scan["flags"]):
        fixes_for_planner.append("Split train and test strictly before fitting any imputer, scaler, or encoder.")

    llm_calls = int(state.get("llm_calls", 0))
    tokens_in = int(state.get("tokens_in", 0))
    tokens_out = int(state.get("tokens_out", 0))
    cost_so_far = float(state.get("cost_so_far", 0.0))

    # Optional LLM explanation pass (NEVER overwrites deterministic major/FAIL findings!)
    if resolve_llm_provider() != "mock":
        system_prompt = (PROMPTS_DIR / "critic.txt").read_text(encoding="utf-8")
        user_msg = (
            f"Deterministic flags:\n{json.dumps(scan['flags'], indent=2)}\n\n"
            f"Scripts count: {len(scripts)}\n"
            f"Latest script snippet:\n{(scripts[-1][:3000] if scripts else '')}"
        )
        parsed, stats = ask_llm_json(system_prompt, user_msg, CriticReview, max_tokens=1000, temperature=0.0, fast=True)
        llm_calls += stats["llm_calls"]
        tokens_in += stats["tokens_in"]
        tokens_out += stats["tokens_out"]
        cost_so_far = round(cost_so_far + stats["cost_usd"], 6)
        if parsed is not None:
            if parsed.notes:
                notes = parsed.notes
            for fx in parsed.fixes_for_planner:
                if fx not in fixes_for_planner:
                    fixes_for_planner.append(fx)
            for dc in parsed.drop_columns:
                if dc in active_df.columns and dc != target and dc not in drop_cols:
                    drop_cols.append(dc)

    report = {
        "verdict": scan["verdict"],
        "flags": scan["flags"],
        "major_count": scan["major_count"],
        "minor_count": scan["minor_count"],
        "suspected_columns": scan["suspected_columns"],
        "notes": notes,
        "fixes_for_planner": fixes_for_planner,
        "drop_columns": drop_cols,
        "skipped": False,
    }
    (work_dir / "critic_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    replan_count = int(state.get("replan_count", 0))
    if report["verdict"] == "FAIL":
        append_log(
            run_id,
            f"Critic verdict: FAIL ({report['major_count']} major, {report['minor_count']} minor). "
            f"Flagged columns: {drop_cols}",
        )
    elif report["verdict"] == "WARN":
        append_log(run_id, f"Critic verdict: WARN ({report['minor_count']} minor warnings).")
    else:
        append_log(run_id, "Critic verdict: PASS (no leakage flags).")

    return {
        "critic_report": report,
        "skip_planner_notes": fixes_for_planner,
        "replan_count": replan_count,
        "llm_calls": llm_calls,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_so_far": cost_so_far,
    }
