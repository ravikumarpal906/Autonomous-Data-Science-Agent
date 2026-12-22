"""MCP tool server exposing the 11 data science tools (Part 8.2 / Appendix A.8).

Run as a standalone stdio MCP server:
    python -m app.tools.mcp_server
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import pandas as pd

from app.tools.data import get_run_dirs, load_dataset as _load_dataset, profile_dataframe
from app.tools.leakage import run_all_leakage_checks
from app.tools.reporting import compute_shap_chart
from app.tools.run_store import append_log, load_state, save_state
from app.tools.safety import check_code_safety as _check_code_safety
from app.tools.sandbox import run_in_sandbox
from app.tools.tracking import log_run_to_mlflow

try:
    from mcp.server.fastmcp import FastMCP  # type: ignore

    mcp = FastMCP("ds-tools")
except Exception:
    try:
        from mcp.server.mcpserver import MCPServer  # type: ignore

        mcp = MCPServer("ds-tools")
    except Exception:
        class _DummyMCP:
            def tool(self):
                def decorator(fn):
                    return fn
                return decorator

            def run(self):
                raise RuntimeError("MCP server library is not available.")

        mcp = _DummyMCP()


@mcp.tool()
def load_dataset(file_path: str) -> Dict[str, Any]:
    """Copy a CSV into a new run folder, check size limit, and compute its SHA-256 hash."""
    return _load_dataset(file_path)


@mcp.tool()
def profile_data(run_id: str) -> Dict[str, Any]:
    """Run deterministic pandas profiling on the run's input CSV."""
    dirs = get_run_dirs(run_id)
    csv_path = dirs["data_dir"] / "input.csv"
    df = pd.read_csv(csv_path)
    state = load_state(run_id)
    profile = profile_dataframe(df, goal=state.get("goal", ""))
    (dirs["work_dir"] / "data_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile


@mcp.tool()
def run_code(run_id: str, script_name: str) -> Dict[str, Any]:
    """Run a script inside the sandbox with safety limits."""
    dirs = get_run_dirs(run_id)
    return run_in_sandbox(dirs["work_dir"], dirs["data_dir"], script_name)


@mcp.tool()
def check_code_safety(script_text: str) -> Dict[str, Any]:
    """Scan a generated Python script for dangerous imports or operations."""
    return _check_code_safety(script_text)


@mcp.tool()
def train_baseline(run_id: str) -> Dict[str, Any]:
    """Train a simple Dummy baseline model and return its cross-validation score."""
    from sklearn.dummy import DummyClassifier, DummyRegressor
    from sklearn.model_selection import cross_val_score

    dirs = get_run_dirs(run_id)
    state = load_state(run_id)
    df = pd.read_csv(dirs["data_dir"] / "input.csv")
    target = state.get("target_column") or profile_dataframe(df)["target_column"]
    task_type = state.get("task_type") or profile_dataframe(df)["task_type"]
    valid = df[target].notna()
    X = pd.DataFrame({"_dummy": [0] * int(valid.sum())})
    y = df.loc[valid, target]

    if task_type == "classification":
        model = DummyClassifier(strategy="most_frequent")
        scoring = "roc_auc" if y.nunique() == 2 else "roc_auc_ovr"
        score = float(cross_val_score(model, X, y, cv=3, scoring=scoring).mean())
    else:
        model = DummyRegressor(strategy="mean")
        score = float(-cross_val_score(model, X, y, cv=3, scoring="neg_root_mean_squared_error").mean())
    return {"run_id": run_id, "baseline_score": round(score, 4), "task_type": task_type}


@mcp.tool()
def get_metrics(run_id: str) -> Dict[str, Any]:
    """Read the saved model score table for a run."""
    dirs = get_run_dirs(run_id)
    path = dirs["work_dir"] / "model_results.json"
    if not path.exists():
        return {"error": "model_results.json not found for this run"}
    return json.loads(path.read_text(encoding="utf-8"))


@mcp.tool()
def leakage_scan(run_id: str) -> Dict[str, Any]:
    """Run all six deterministic Critic leakage checks on a run."""
    dirs = get_run_dirs(run_id)
    state = load_state(run_id)
    df = pd.read_csv(dirs["data_dir"] / "input.csv")
    target = state.get("target_column") or profile_dataframe(df)["target_column"]
    task_type = state.get("task_type") or profile_dataframe(df)["task_type"]

    train_path = dirs["work_dir"] / "train_clean.csv"
    test_path = dirs["work_dir"] / "test_clean.csv"
    train_df = pd.read_csv(train_path) if train_path.exists() else None
    test_df = pd.read_csv(test_path) if test_path.exists() else None

    scripts = [p.read_text(encoding="utf-8") for p in sorted(dirs["work_dir"].glob("*.py"))]
    mr = state.get("model_results") or {}
    return run_all_leakage_checks(
        df=df,
        target=target,
        task_type=task_type,
        train_df=train_df,
        test_df=test_df,
        scripts=scripts,
        best_score=mr.get("best_test_score"),
        baseline_score=state.get("baseline_score"),
        metric=mr.get("metric", ""),
        seed=int(state.get("seed", 42)),
    )


@mcp.tool()
def compute_shap(run_id: str) -> Dict[str, Any]:
    """Generate SHAP summary chart and return top feature importances."""
    dirs = get_run_dirs(run_id)
    state = load_state(run_id)
    chart_path, top_features = compute_shap_chart(
        model_path=dirs["work_dir"] / "best_model.joblib",
        cleaned_train_path=dirs["work_dir"] / "train_clean.csv",
        target_column=state.get("target_column", ""),
        output_path=dirs["work_dir"] / "shap_summary.png",
    )
    return {"chart_path": chart_path, "top_features": top_features}


@mcp.tool()
def log_to_mlflow(run_id: str) -> Dict[str, Any]:
    """Log scores, parameters, and artifacts for a run to MLflow."""
    dirs = get_run_dirs(run_id)
    state = load_state(run_id)
    return log_run_to_mlflow(run_id, state, work_dir=dirs["work_dir"])


@mcp.tool()
def save_artifact(run_id: str, name: str, content: str) -> Dict[str, Any]:
    """Save a text artifact inside the run's work directory."""
    safe_name = Path(name).name
    dirs = get_run_dirs(run_id)
    dirs["work_dir"].mkdir(parents=True, exist_ok=True)
    out = dirs["work_dir"] / safe_name
    out.write_text(content, encoding="utf-8")
    return {"saved_path": str(out)}


@mcp.tool()
def ask_human(run_id: str, question: str) -> Dict[str, Any]:
    """Record a pending human-in-the-loop question for the UI."""
    state = load_state(run_id)
    state["needs_human"] = True
    state["status"] = "waiting_human"
    state["human_question"] = question
    save_state(run_id, state)
    append_log(run_id, f"WAITING FOR HUMAN: {question}")
    return {"status": "waiting_human", "question": question}


if __name__ == "__main__":
    mcp.run()
