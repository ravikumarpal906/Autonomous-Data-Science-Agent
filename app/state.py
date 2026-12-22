"""Shared state (RunState) passed through the LangGraph supervisor."""

from __future__ import annotations

from typing import Any, Dict, List, TypedDict


class RunState(TypedDict, total=False):
    # Core identifiers & input (Part 5.2 / Appendix A.5)
    run_id: str
    goal: str
    csv_path: str
    requested_metric: str
    target_column: str
    task_type: str  # "classification" or "regression"

    # Profiling & planning
    data_profile: Dict[str, Any]
    plan: Dict[str, Any]

    # Execution state
    current_stage: str  # "prepare" or "model"
    current_step: int
    code_history: List[Dict[str, Any]]
    last_run_ok: bool
    last_error: str
    fix_count: int
    replan_count: int

    # Modeling & evaluation
    model_results: Dict[str, Any]
    baseline_score: float
    model_path: str
    cleaned_train_path: str
    cleaned_test_path: str

    # Critic & reporting
    critic_enabled: bool
    critic_report: Dict[str, Any]
    final_report_path: str
    report_html_path: str
    shap_chart_path: str
    model_chart_path: str
    shap_top_features: List[Dict[str, Any]]
    number_check: Dict[str, Any]

    # Human-in-the-loop
    needs_human: bool
    human_question: str
    human_answer: str
    approved_drop_columns: bool
    dropped_columns: List[str]
    auto_approve: bool

    # Tracking, reproducibility, budget
    status: str  # "running", "waiting_human", "completed", "failed"
    log_lines: List[str]
    llm_calls: int
    tokens_in: int
    tokens_out: int
    cost_so_far: float
    seed: int
    data_hash: str
    started_at: float
    elapsed_seconds: float
    mlflow_run_id: str
    mlflow_url: str
    sandbox_mode_used: str
    error_message: str
    skip_planner_notes: List[str]
