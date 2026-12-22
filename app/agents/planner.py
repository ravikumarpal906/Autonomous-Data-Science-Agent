"""Planner agent: converts data profile, goal, and Critic notes into a validated JSON plan."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from app.config import PROMPTS_DIR, resolve_llm_provider
from app.llm import ask_llm_json
from app.state import RunState
from app.tools.data import get_run_dirs
from app.tools.run_store import append_log
from app.tools.schemas import Plan


def _default_metric(task_type: str, requested: str, profile: Dict[str, Any]) -> str:
    req = (requested or "").strip().lower()
    if req and req not in ("auto", "let the agent choose", "default"):
        return req
    if task_type == "classification":
        bal = profile.get("class_balance_pct") or {}
        if bal and min(bal.values()) < 10.0:
            return "f1"
        return "roc_auc"
    return "rmse"


def _build_deterministic_plan(
    profile: Dict[str, Any],
    goal: str,
    requested_metric: str,
    critic_notes: List[str],
    extra_drop_cols: List[str],
) -> Plan:
    target = profile["target_column"]
    task_type = profile["task_type"]
    metric = _default_metric(task_type, requested_metric, profile)
    all_cols = set(profile.get("column_names", []))

    drop_cols: List[str] = []
    for c in profile.get("id_columns", []) + profile.get("constant_columns", []) + extra_drop_cols:
        if c in all_cols and c != target and c not in drop_cols:
            drop_cols.append(c)

    dedupe_before_split = any("duplicate" in n.lower() for n in critic_notes) or int(profile.get("duplicate_rows", 0)) > 0

    cleaning_steps: List[str] = []
    if dedupe_before_split:
        cleaning_steps.append("Remove exact duplicate rows before splitting to avoid train/test overlap.")
    if drop_cols:
        cleaning_steps.append(f"Drop non-predictive/flagged columns: {', '.join(drop_cols)}.")
    if profile.get("missing_columns"):
        cleaning_steps.append(
            f"Impute missing values inside Pipeline after split (median for numeric, most_frequent for categorical) for: {', '.join(profile['missing_columns'][:10])}."
        )
    else:
        cleaning_steps.append("Add defensive median/most_frequent imputers inside Pipeline after split.")

    feature_steps = [
        "Split train and test FIRST (stratified for classification, fixed seed 42).",
        "Scale numeric features with StandardScaler and one-hot encode low-cardinality categoricals inside ColumnTransformer.",
    ]
    if profile.get("date_columns"):
        feature_steps.append(f"Parse simple calendar features or drop raw date strings: {', '.join(profile['date_columns'])}.")
    bal = profile.get("class_balance_pct") or {}
    if task_type == "classification" and bal and min(bal.values()) < 15.0:
        feature_steps.append("Handle class imbalance inside CV/training only via class_weight='balanced', scale_pos_weight, and SMOTE resampling.")

    split_type = "time" if (profile.get("date_columns") and "time" in (goal or "").lower()) else "random"
    if task_type == "classification":
        models = ["DummyClassifier (baseline)", "LogisticRegression", "RandomForestClassifier", "HistGradientBoostingClassifier", "XGBClassifier", "LGBMClassifier"]
    else:
        models = ["DummyRegressor (baseline)", "Ridge", "RandomForestRegressor", "HistGradientBoostingRegressor", "XGBRegressor", "LGBMRegressor"]

    cautions = list(profile.get("warnings", [])[:8])
    if critic_notes:
        cautions.extend([f"Critic feedback addressed: {n}" for n in critic_notes[:6]])

    return Plan(
        target_column=target,
        task_type=task_type,
        metric=metric,
        cleaning_steps=cleaning_steps,
        feature_steps=feature_steps,
        split=split_type,
        models=models,
        cautions=cautions,
        drop_columns=drop_cols,
        steps=["Prepare clean train/test splits following the plan"],
    )


def planner_node(state: RunState) -> Dict[str, Any]:
    run_id = state["run_id"]
    replan_count = int(state.get("replan_count", 0))
    label = f"re-plan #{replan_count}" if replan_count > 0 else "initial plan"
    append_log(run_id, f"Planner started ({label})...")

    profile = state.get("data_profile", {})
    goal = state.get("goal", "")
    requested_metric = state.get("requested_metric", "auto")
    critic_report = state.get("critic_report") or {}
    critic_notes = list(state.get("skip_planner_notes", []) or critic_report.get("fixes_for_planner", []) or critic_report.get("notes", []))

    # Columns explicitly flagged for removal by the Critic (only on re-plan)
    extra_drop_cols: List[str] = []
    if replan_count > 0:
        for c in critic_report.get("drop_columns", []) or critic_report.get("suspected_columns", []):
            if c and c not in extra_drop_cols:
                extra_drop_cols.append(c)

    # Also keep previously dropped columns across re-plans
    for c in state.get("dropped_columns", []) or []:
        if c and c not in extra_drop_cols:
            extra_drop_cols.append(c)

    llm_calls = int(state.get("llm_calls", 0))
    tokens_in = int(state.get("tokens_in", 0))
    tokens_out = int(state.get("tokens_out", 0))
    cost_so_far = float(state.get("cost_so_far", 0.0))

    plan: Plan | None = None
    if resolve_llm_provider() != "mock":
        system_prompt = (PROMPTS_DIR / "planner.txt").read_text(encoding="utf-8")
        compact_profile = {k: v for k, v in profile.items() if k != "columns"}
        compact_profile["columns"] = {
            c: {k: info.get(k) for k in ("dtype", "missing_pct", "nunique", "skew")}
            for c, info in list(profile.get("columns", {}).items())[:40]
        }
        user_msg = (
            f"Goal: {goal}\n"
            f"Requested metric: {requested_metric}\n"
            f"Critic notes from prior run: {json.dumps(critic_notes)}\n"
            f"Columns to drop (must include): {json.dumps(extra_drop_cols)}\n"
            f"Profile:\n{json.dumps(compact_profile, indent=2)}"
        )
        parsed, stats = ask_llm_json(system_prompt, user_msg, Plan, max_tokens=1500, temperature=0.0, max_retries=2)
        llm_calls += stats["llm_calls"]
        tokens_in += stats["tokens_in"]
        tokens_out += stats["tokens_out"]
        cost_so_far = round(cost_so_far + stats["cost_usd"], 6)
        if parsed is not None:
            # Enforce real columns only and keep Critic-flagged drops
            valid_cols = set(profile.get("column_names", []))
            if parsed.target_column not in valid_cols:
                parsed.target_column = profile["target_column"]
            merged_drops = list(dict.fromkeys([c for c in list(parsed.drop_columns) + extra_drop_cols if c in valid_cols and c != parsed.target_column]))
            parsed.drop_columns = merged_drops
            parsed.task_type = profile["task_type"]
            if not parsed.steps:
                parsed.steps = ["Prepare clean train/test splits following the plan"]
            if requested_metric and requested_metric.lower() not in ("auto", "let the agent choose", "default"):
                parsed.metric = requested_metric.lower()
            plan = parsed

    if plan is None:
        plan = _build_deterministic_plan(profile, goal, requested_metric, critic_notes, extra_drop_cols)

    # Guarantee one clean preparation step for deterministic graph stepping
    plan_dict = plan.model_dump()
    if not plan_dict.get("steps"):
        plan_dict["steps"] = ["Prepare clean train/test splits following the plan"]

    # Remember dedupe directive on re-plan
    plan_dict["dedupe_before_split"] = (
        int(profile.get("duplicate_rows", 0)) > 0
        or any("duplicate" in n.lower() for n in critic_notes)
    )

    dirs = get_run_dirs(run_id)
    dirs["work_dir"].mkdir(parents=True, exist_ok=True)
    (dirs["work_dir"] / "plan.json").write_text(json.dumps(plan_dict, indent=2), encoding="utf-8")

    append_log(
        run_id,
        f"Planner done: target='{plan_dict['target_column']}', metric='{plan_dict['metric']}', "
        f"drop_columns={plan_dict['drop_columns']}, models={len(plan_dict['models'])}.",
    )
    return {
        "plan": plan_dict,
        "target_column": plan_dict["target_column"],
        "task_type": plan_dict["task_type"],
        "current_stage": "prepare",
        "current_step": 0,
        "fix_count": 0,
        "last_error": "",
        "dropped_columns": plan_dict["drop_columns"],
        "llm_calls": llm_calls,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_so_far": cost_so_far,
    }
