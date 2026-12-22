"""Reporter agent: builds charts, SHAP explanation, markdown + HTML report, number check, MLflow log."""

from __future__ import annotations

import json
import platform
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import sklearn

from app.config import PROMPTS_DIR, resolve_llm_provider
from app.llm import ask_llm_detailed
from app.state import RunState
from app.tools.data import get_run_dirs
from app.tools.reporting import (
    compute_shap_chart,
    markdown_to_simple_html,
    plot_model_comparison,
    verify_report_numbers,
)
from app.tools.run_store import append_log
from app.tools.tracking import log_run_to_mlflow


def _build_grounded_markdown(
    state: RunState,
    model_results: Dict[str, Any],
    shap_top: List[Dict[str, Any]],
    has_model_chart: bool,
    has_shap_chart: bool,
) -> str:
    profile = state.get("data_profile") or {}
    plan = state.get("plan") or {}
    critic = state.get("critic_report") or {}
    metric = model_results.get("metric", "score")

    lines: List[str] = []
    lines.append("# Autonomous Data Science Report")
    lines.append("")
    lines.append("## 1. Goal and Data Summary")
    lines.append(f"- **Goal:** {state.get('goal', 'N/A')}")
    lines.append(f"- **Target column:** `{state.get('target_column', '')}` (`{state.get('task_type', '')}`)")
    lines.append(f"- **Dataset size:** {profile.get('rows', 0)} rows x {profile.get('cols', 0)} columns")
    lines.append(f"- **Duplicate rows in raw file:** {profile.get('duplicate_rows', 0)}")
    lines.append(f"- **Missing-value columns:** {len(profile.get('missing_columns', []))}")
    if profile.get("class_balance_pct"):
        bal = ", ".join(f"{k}: {v}%" for k, v in list(profile["class_balance_pct"].items())[:6])
        lines.append(f"- **Class balance:** {bal}")
    lines.append("")

    lines.append("## 2. What Was Cleaned and Why")
    for step in plan.get("cleaning_steps", []):
        lines.append(f"- {step}")
    for step in plan.get("feature_steps", []):
        lines.append(f"- {step}")
    dropped = state.get("dropped_columns") or []
    if dropped:
        lines.append(f"- **Columns dropped:** {', '.join(f'`{c}`' for c in dropped)}")
    lines.append("")

    lines.append("## 3. Model Comparison")
    lines.append(f"Primary metric: **`{metric}`** (evaluated with cross-validation on train split only).")
    lines.append("")
    lines.append(f"| Model | CV {metric} (mean) | CV std | Tuned |")
    lines.append("| --- | ---: | ---: | :---: |")
    for row in model_results.get("table", []):
        tuned_str = "Yes" if row.get("tuned") else "No"
        lines.append(f"| {row['model']} | {float(row['cv_mean']):.4f} | {float(row['cv_std']):.4f} | {tuned_str} |")
    lines.append("")
    if has_model_chart:
        lines.append("![Model Comparison](model_comparison.png)")
        lines.append("")

    lines.append("## 4. Best Model and Baseline Comparison")
    best_model = model_results.get("best_model", "N/A")
    best_cv = model_results.get("best_cv_score")
    best_test = model_results.get("best_test_score")
    base_test = model_results.get("baseline_test_score")
    lines.append(f"- **Best model:** **{best_model}**")
    if best_cv is not None:
        lines.append(f"- **Best CV `{metric}`:** {float(best_cv):.4f}")
    if best_test is not None:
        lines.append(f"- **Untouched test `{metric}`:** {float(best_test):.4f}")
    if base_test is not None:
        lines.append(f"- **Simple baseline test `{metric}`:** {float(base_test):.4f}")
    extra = model_results.get("extra_metrics") or {}
    if extra:
        extras_fmt = ", ".join(f"`{k}` = {float(v):.4f}" for k, v in extra.items())
        lines.append(f"- **Additional test metrics:** {extras_fmt}")
    lines.append("")

    lines.append("## 5. What Mattered Most (SHAP)")
    if shap_top:
        lines.append("| Rank | Feature | Importance | Method |")
        lines.append("| ---: | --- | ---: | --- |")
        for idx, item in enumerate(shap_top[:10], start=1):
            lines.append(f"| {idx} | `{item['feature']}` | {float(item['importance']):.5f} | {item['method']} |")
        lines.append("")
        if has_shap_chart:
            lines.append("![SHAP Summary](shap_summary.png)")
            lines.append("")
    else:
        lines.append("Feature importance chart could not be computed for this estimator.")
        lines.append("")

    lines.append("## 6. Critic Warnings and Leakage Checks")
    lines.append(f"- **Verdict:** **`{critic.get('verdict', 'UNKNOWN')}`**")
    lines.append(f"- **Major flags:** {critic.get('major_count', 0)}")
    lines.append(f"- **Minor flags:** {critic.get('minor_count', 0)}")
    lines.append(f"- **Re-plans triggered:** {state.get('replan_count', 0)}")
    flags = critic.get("flags") or []
    if flags:
        for fl in flags:
            lines.append(f"- [{fl.get('severity', 'info').upper()}] `{fl.get('check', '')}`: {fl.get('why', '')}")
    else:
        lines.append("- No leakage or data-quality flags were raised.")
    lines.append("")

    lines.append("## 7. What I Could Not Verify")
    lines.append("- Whether every remaining feature is genuinely available at real-world prediction time (business domain knowledge required).")
    lines.append("- Whether hidden temporal ordering or entity grouping exists when no explicit date or group ID column was declared.")
    lines.append("- Whether the public dataset is representative of future production traffic or free of collection bias.")
    if state.get("sandbox_mode_used") == "local_unsafe":
        lines.append("- Code ran in `local_unsafe` development mode because Docker was not active in this environment. Use `SANDBOX_MODE=docker` in production.")
    lines.append("")

    lines.append("## 8. How to Reproduce This Run")
    lines.append(f"- **Run ID:** `{state.get('run_id', '')}`")
    lines.append(f"- **Random seed:** `{state.get('seed', 42)}`")
    lines.append(f"- **Input CSV SHA-256:** `{state.get('data_hash', '')}`")
    lines.append(f"- **Saved artifacts folder:** `runs/{state.get('run_id', '')}/work/`")
    lines.append(f"- **Environment:** Python `{platform.python_version()}`, pandas `{pd.__version__}`, numpy `{np.__version__}`, scikit-learn `{sklearn.__version__}`")
    return "\n".join(lines) + "\n"


def reporter_node(state: RunState) -> Dict[str, Any]:
    run_id = state["run_id"]
    append_log(run_id, "Reporter started: generating charts, SHAP, and final report...")

    dirs = get_run_dirs(run_id)
    work_dir = dirs["work_dir"]
    model_results = state.get("model_results") or {}

    # 1. Model comparison chart
    model_chart_path = plot_model_comparison(model_results, work_dir / "model_comparison.png")

    # 2. SHAP explanation chart
    shap_chart_path, shap_top = compute_shap_chart(
        model_path=work_dir / "best_model.joblib",
        cleaned_train_path=work_dir / "train_clean.csv",
        target_column=state.get("target_column", ""),
        output_path=work_dir / "shap_summary.png",
    )

    # 3. Grounded markdown report (guaranteed real numbers from saved artifacts)
    report_md = _build_grounded_markdown(
        state=state,
        model_results=model_results,
        shap_top=shap_top,
        has_model_chart=bool(model_chart_path),
        has_shap_chart=bool(shap_chart_path),
    )

    llm_calls = int(state.get("llm_calls", 0))
    tokens_in = int(state.get("tokens_in", 0))
    tokens_out = int(state.get("tokens_out", 0))
    cost_so_far = float(state.get("cost_so_far", 0.0))

    # Optional LLM executive summary (verified strictly against saved numbers)
    if resolve_llm_provider() != "mock":
        try:
            prompt = (PROMPTS_DIR / "reporter.txt").read_text(encoding="utf-8")
            user_msg = (
                "Write a short 3-sentence plain-English executive summary ONLY using numbers below:\n"
                f"Model results: {json.dumps(model_results)}\n"
                f"Critic verdict: {(state.get('critic_report') or {}).get('verdict')}"
            )
            res = ask_llm_detailed(prompt, user_msg, max_tokens=300, temperature=0.0, fast=True)
            llm_calls += 1
            tokens_in += res.tokens_in
            tokens_out += res.tokens_out
            cost_so_far = round(cost_so_far + res.cost_usd, 6)
            check = verify_report_numbers(res.text, {"model_results": model_results, "profile": state.get("data_profile")})
            if check["ok"] and res.text.strip():
                report_md = report_md.replace(
                    "## 1. Goal and Data Summary",
                    f"> **Executive Summary:** {res.text.strip()}\n\n## 1. Goal and Data Summary",
                )
        except Exception as exc:
            append_log(run_id, f"Reporter LLM summary skipped: {exc}")

    # 4. Verify EVERY number in final report matches saved results
    number_check = verify_report_numbers(
        report_md,
        {
            "model_results": model_results,
            "data_profile": state.get("data_profile"),
            "critic_report": state.get("critic_report"),
            "shap_top": shap_top,
        },
    )

    report_md_path = work_dir / "report.md"
    report_html_path = work_dir / "report.html"
    report_md_path.write_text(report_md, encoding="utf-8")
    report_html_path.write_text(markdown_to_simple_html(report_md, title=f"Report - {run_id}"), encoding="utf-8")

    elapsed = round(max(0.0, time.time() - float(state.get("started_at", time.time()))), 2)

    # 5. Log to MLflow
    snapshot = dict(state)
    snapshot["elapsed_seconds"] = elapsed
    snapshot["cost_so_far"] = cost_so_far
    mlflow_info = log_run_to_mlflow(run_id, snapshot, work_dir=work_dir)

    append_log(
        run_id,
        f"Reporter done: saved report.md & report.html (number check ok={number_check['ok']}, "
        f"checked={number_check['checked_count']}).",
    )
    return {
        "final_report_path": str(report_md_path),
        "report_html_path": str(report_html_path),
        "model_chart_path": model_chart_path or "",
        "shap_chart_path": shap_chart_path or "",
        "shap_top_features": shap_top,
        "number_check": number_check,
        "elapsed_seconds": elapsed,
        "mlflow_run_id": mlflow_info.get("mlflow_run_id") or "",
        "mlflow_url": mlflow_info.get("mlflow_url") or "",
        "status": "completed",
        "needs_human": False,
        "llm_calls": llm_calls,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "cost_so_far": cost_so_far,
    }
