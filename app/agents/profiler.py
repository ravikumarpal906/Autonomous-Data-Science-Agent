"""Profiler agent: runs deterministic pandas profiling in sandbox + optional LLM wording."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from app.config import PROMPTS_DIR, resolve_llm_provider
from app.llm import ask_llm_detailed
from app.state import RunState
from app.tools.data import get_run_dirs, make_profiling_script, profile_dataframe
from app.tools.run_store import append_log
from app.tools.sandbox import run_in_sandbox


def profiler_node(state: RunState) -> Dict[str, Any]:
    run_id = state["run_id"]
    append_log(run_id, "Profiler started: inspecting dataset in sandbox...")

    dirs = get_run_dirs(run_id)
    work_dir = dirs["work_dir"]
    data_dir = dirs["data_dir"]
    work_dir.mkdir(parents=True, exist_ok=True)

    # Write and execute standard pandas profiling script inside the sandbox
    script_name = "step_00_profile.py"
    (work_dir / script_name).write_text(make_profiling_script(), encoding="utf-8")
    sandbox_res = run_in_sandbox(work_dir, data_dir, script_name)

    # Compute structured profile from real CSV via pandas (zero LLM-invented numbers)
    df = pd.read_csv(data_dir / "input.csv")
    profile = profile_dataframe(
        df,
        goal=state.get("goal", ""),
        target_override=state.get("target_column") or None,
    )
    profile["sandbox_profile_ok"] = bool(sandbox_res.get("ok"))

    llm_calls = int(state.get("llm_calls", 0))
    tokens_in = int(state.get("tokens_in", 0))
    tokens_out = int(state.get("tokens_out", 0))
    cost_so_far = float(state.get("cost_so_far", 0.0))

    # Optional LLM wording of warnings (uses cheaper fast model per Part 13.1)
    if resolve_llm_provider() != "mock":
        try:
            prompt = (PROMPTS_DIR / "profiler.txt").read_text(encoding="utf-8")
            compact = {k: v for k, v in profile.items() if k != "columns"}
            compact["column_summaries"] = {
                c: {k: info.get(k) for k in ("dtype", "missing", "missing_pct", "nunique", "min", "max", "skew")}
                for c, info in list(profile["columns"].items())[:30]
            }
            user_msg = f"Goal: {state.get('goal', '')}\nProfile JSON:\n{json.dumps(compact, indent=2)}"
            res = ask_llm_detailed(prompt, user_msg, max_tokens=500, temperature=0.0, fast=True)
            llm_calls += 1
            tokens_in += res.tokens_in
            tokens_out += res.tokens_out
            cost_so_far = round(cost_so_far + res.cost_usd, 6)
            profile["summary_notes"] = [ln.lstrip("-* ").strip() for ln in res.text.splitlines() if ln.strip()]
        except Exception as exc:
            profile["summary_notes"] = profile["warnings"][:6]
            append_log(run_id, f"Profiler LLM note fallback used: {exc}")
    else:
        profile["summary_notes"] = profile["warnings"][:6] or [
            f"Loaded {profile['rows']} rows and {profile['cols']} columns with no major missing-value issues."
        ]

    (work_dir / "data_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")

    append_log(
        run_id,
        f"Profiler done: {profile['rows']} rows x {profile['cols']} cols, "
        f"target='{profile['target_column']}' ({profile['task_type']}), "
        f"{len(profile['warnings'])} warnings.",
    )
    return {
        "data_profile": profile,
        "target_column": profile["target_column"],
        "task_type": profile["task_type"],
        "sandbox_mode_used": str(sandbox_res.get("mode", "")),
        "llm_calls": llm_calls,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_so_far": cost_so_far,
    }
