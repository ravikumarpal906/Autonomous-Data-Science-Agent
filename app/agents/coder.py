"""Coder agent: writes clean train/test preparation script (and dispatches Modeler in stage='model')."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from app.agents.modeler import build_modeling_script
from app.config import PROMPTS_DIR, resolve_llm_provider
from app.llm import ask_llm_detailed
from app.state import RunState
from app.tools.data import get_run_dirs
from app.tools.run_store import append_log


def _strip_python_fences(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def build_prepare_script(
    target_column: str,
    task_type: str,
    drop_columns: List[str],
    split_type: str = "random",
    dedupe_before_split: bool = False,
    seed: int = 42,
) -> str:
    """Build a leakage-safe data preparation script that splits FIRST."""
    return f'''import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = {int(seed)}
TARGET = {json.dumps(target_column)}
TASK_TYPE = {json.dumps(task_type)}
DROP_COLS = {json.dumps(drop_columns)}
SPLIT_TYPE = {json.dumps(split_type)}
DEDUPE_BEFORE_SPLIT = {repr(bool(dedupe_before_split))}

df = pd.read_csv("/data/input.csv")
print(f"Loaded raw data: {{df.shape[0]}} rows x {{df.shape[1]}} cols")

# Drop rows with missing target
before = len(df)
df = df.dropna(subset=[TARGET]).copy()
if len(df) < before:
    print(f"Dropped {{before - len(df)}} rows with missing target.")

# Drop exact duplicate rows BEFORE splitting if flagged (prevents train/test overlap)
if DEDUPE_BEFORE_SPLIT:
    before = len(df)
    df = df.drop_duplicates().copy()
    if len(df) < before:
        print(f"Dropped {{before - len(df)}} exact duplicate rows before splitting.")

# Drop approved ID / constant / Critic-flagged columns
cols_to_drop = [c for c in DROP_COLS if c in df.columns and c != TARGET]
if cols_to_drop:
    df = df.drop(columns=cols_to_drop)
    print(f"Dropped columns: {{cols_to_drop}}")

# Handle any date-like string columns safely (extract year/month/day or drop)
for col in list(df.columns):
    if col == TARGET:
        continue
    if df[col].dtype == "object" or str(df[col].dtype).startswith("str"):
        cl = str(col).lower()
        if any(k in cl for k in ("date", "timestamp", "datetime")):
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().mean() >= 0.7:
                df[f"{{col}}_year"] = parsed.dt.year
                df[f"{{col}}_month"] = parsed.dt.month
                df[f"{{col}}_day"] = parsed.dt.day
                df = df.drop(columns=[col])
                print(f"Expanded date column '{{col}}' into year/month/day.")

# For classification, drop ultra-rare single-row classes so stratified split succeeds cleanly
if TASK_TYPE == "classification":
    vc = df[TARGET].value_counts()
    rare = vc[vc < 3].index.tolist()
    if rare and len(vc) - len(rare) >= 2:
        df = df[~df[TARGET].isin(rare)].copy()
        print(f"Removed ultra-rare classes with <3 rows: {{rare}}")

# Split train and test FIRST (imputers/scalers/encoders are fitted ONLY inside modeling Pipeline!)
if SPLIT_TYPE == "time":
    cutoff = int(len(df) * 0.8)
    train_df = df.iloc[:cutoff].copy()
    test_df = df.iloc[cutoff:].copy()
    print("Used chronological 80/20 split.")
else:
    stratify = df[TARGET] if (TASK_TYPE == "classification" and df[TARGET].nunique() >= 2 and df[TARGET].value_counts().min() >= 2) else None
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=SEED, stratify=stratify)
    print("Used random 80/20 split (stratified for classification).")

train_df.to_csv("/work/train_clean.csv", index=False)
test_df.to_csv("/work/test_clean.csv", index=False)
print(f"Saved /work/train_clean.csv ({{train_df.shape}}) and /work/test_clean.csv ({{test_df.shape}}).")
'''


def coder_node(state: RunState) -> Dict[str, Any]:
    run_id = state["run_id"]
    stage = state.get("current_stage", "prepare")
    step_idx = int(state.get("current_step", 0))
    fix_count = int(state.get("fix_count", 0))
    last_error = state.get("last_error", "")
    plan = state.get("plan", {})
    seed = int(state.get("seed", 42))

    # Drop columns only if approved (or if auto_approve / no human rejection)
    approved = state.get("approved_drop_columns", True)
    drop_cols = list(plan.get("drop_columns", [])) if approved else []

    llm_calls = int(state.get("llm_calls", 0))
    tokens_in = int(state.get("tokens_in", 0))
    tokens_out = int(state.get("tokens_out", 0))
    cost_so_far = float(state.get("cost_so_far", 0.0))

    dirs = get_run_dirs(run_id)
    work_dir = dirs["work_dir"]
    work_dir.mkdir(parents=True, exist_ok=True)

    replan = int(state.get("replan_count", 0))
    if stage == "prepare":
        script_name = f"step_{replan:02d}_prepare_try{fix_count}.py"
        append_log(run_id, f"Coder started (prepare step {step_idx + 1}, try {fix_count + 1})...")
        code = ""
        if resolve_llm_provider() != "mock" and fix_count > 0:
            # Use LLM to fix errors when retrying
            system_prompt = (PROMPTS_DIR / "coder.txt").read_text(encoding="utf-8")
            prev_script = (state.get("code_history") or [{}])[-1].get("code", "")
            user_msg = (
                f"Plan: {json.dumps(plan)}\n"
                f"Previous script failed with error:\n{last_error}\n"
                f"Previous script:\n{prev_script}\n"
                f"Return ONLY the fixed full Python script."
            )
            res = ask_llm_detailed(system_prompt, user_msg, max_tokens=2500, temperature=0.0)
            llm_calls += 1
            tokens_in += res.tokens_in
            tokens_out += res.tokens_out
            cost_so_far = round(cost_so_far + res.cost_usd, 6)
            code = _strip_python_fences(res.text)
        if not code:
            code = build_prepare_script(
                target_column=plan.get("target_column", state.get("target_column", "")),
                task_type=plan.get("task_type", state.get("task_type", "classification")),
                drop_columns=drop_cols,
                split_type=plan.get("split", "random"),
                dedupe_before_split=bool(plan.get("dedupe_before_split", False)),
                seed=seed,
            )
    else:
        script_name = f"step_{replan:02d}_model_try{fix_count}.py"
        append_log(run_id, f"Modeler started (try {fix_count + 1})...")
        code = build_modeling_script(
            target_column=plan.get("target_column", state.get("target_column", "")),
            task_type=plan.get("task_type", state.get("task_type", "classification")),
            metric=plan.get("metric", "roc_auc" if state.get("task_type") == "classification" else "rmse"),
            seed=seed,
        )
        if resolve_llm_provider() != "mock" and fix_count > 0:
            system_prompt = (PROMPTS_DIR / "modeler.txt").read_text(encoding="utf-8")
            prev_script = (state.get("code_history") or [{}])[-1].get("code", "")
            user_msg = (
                f"Previous modeling script failed with:\n{last_error}\n"
                f"Previous script:\n{prev_script}\n"
                "Return ONLY the fixed full Python script."
            )
            res = ask_llm_detailed(system_prompt, user_msg, max_tokens=3000, temperature=0.0)
            llm_calls += 1
            tokens_in += res.tokens_in
            tokens_out += res.tokens_out
            cost_so_far = round(cost_so_far + res.cost_usd, 6)
            fixed = _strip_python_fences(res.text)
            if fixed:
                code = fixed

    (work_dir / script_name).write_text(code, encoding="utf-8")
    history = list(state.get("code_history", []))
    history.append(
        {
            "stage": stage,
            "step": step_idx,
            "try": fix_count + 1,
            "script_name": script_name,
            "code": code,
            "ok": None,
            "error": "",
        }
    )
    return {
        "code_history": history,
        "dropped_columns": drop_cols,
        "llm_calls": llm_calls,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_so_far": cost_so_far,
    }
