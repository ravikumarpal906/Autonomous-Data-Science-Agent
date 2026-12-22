"""MLflow experiment tracking helper."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

from app.config import MLFLOW_TRACKING_URI, MLRUNS_DIR


def log_run_to_mlflow(
    run_id: str,
    state: Dict[str, Any],
    work_dir: Optional[str | Path] = None,
    experiment_name: str = "autonomous-ds-agent",
) -> Dict[str, Optional[str]]:
    """Log parameters, metrics, and saved artifacts to MLflow safely."""
    try:
        import mlflow  # type: ignore

        uri = MLFLOW_TRACKING_URI
        if not uri:
            MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
            uri = f"file:///{MLRUNS_DIR.resolve().as_posix()}"
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(experiment_name)

        with mlflow.start_run(run_name=run_id) as mrun:
            params = {
                "run_id": run_id,
                "goal": str(state.get("goal", ""))[:250],
                "target_column": str(state.get("target_column", "")),
                "task_type": str(state.get("task_type", "")),
                "seed": str(state.get("seed", 42)),
                "data_hash": str(state.get("data_hash", ""))[:16],
                "critic_enabled": str(state.get("critic_enabled", True)),
                "critic_verdict": str((state.get("critic_report") or {}).get("verdict", "")),
                "best_model": str((state.get("model_results") or {}).get("best_model", "")),
                "metric": str((state.get("model_results") or {}).get("metric", "")),
                "sandbox_mode": str(state.get("sandbox_mode_used", "")),
            }
            mlflow.log_params(params)

            mr = state.get("model_results") or {}
            metrics: Dict[str, float] = {}
            if mr.get("best_test_score") is not None:
                metrics["best_test_score"] = float(mr["best_test_score"])
            if mr.get("best_cv_score") is not None:
                metrics["best_cv_score"] = float(mr["best_cv_score"])
            if state.get("baseline_score") is not None:
                metrics["baseline_score"] = float(state["baseline_score"])
            if state.get("cost_so_far") is not None:
                metrics["cost_usd"] = float(state["cost_so_far"])
            if state.get("elapsed_seconds") is not None:
                metrics["elapsed_seconds"] = float(state["elapsed_seconds"])
            if state.get("fix_count") is not None:
                metrics["fix_count"] = float(state["fix_count"])
            if state.get("replan_count") is not None:
                metrics["replan_count"] = float(state["replan_count"])
            if metrics:
                mlflow.log_metrics(metrics)

            if work_dir:
                wp = Path(work_dir)
                for fname in (
                    "model_results.json",
                    "report.md",
                    "report.html",
                    "model_comparison.png",
                    "shap_summary.png",
                    "best_model.joblib",
                ):
                    fpath = wp / fname
                    if fpath.exists():
                        mlflow.log_artifact(str(fpath))

            return {"mlflow_run_id": mrun.info.run_id, "mlflow_url": uri}
    except Exception as exc:
        return {"mlflow_run_id": None, "mlflow_url": f"mlflow_unavailable: {exc}"}
