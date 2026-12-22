"""Benchmark runner: evaluates our Agent vs AutoML rival vs Baseline on 12 datasets (Part 10).

Uses the EXACT same train/test split and seed=42 for both Agent and AutoML rival.
Saves benchmark/results/benchmark_results.csv and benchmark/results/benchmark_comparison.png.

Usage:
    python -m benchmark.run_benchmark
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from app.config import DATASETS_DIR, PROJECT_ROOT, RESULTS_DIR
from app.graph import run_pipeline
from benchmark.prepare_datasets import build_all_datasets

SEED = 42


def _run_automl_rival(csv_path: Path, target: str, task_type: str, drop_cols: List[str], seed: int = SEED) -> Dict[str, Any]:
    """Run FLAML if installed, otherwise a fair RandomizedSearchCV AutoML rival on the exact same split."""
    df = pd.read_csv(csv_path).dropna(subset=[target]).copy()
    to_drop = [c for c in drop_cols if c in df.columns and c != target]
    if to_drop:
        df = df.drop(columns=to_drop)

    X = df.drop(columns=[target])
    if task_type == "classification":
        le = LabelEncoder()
        y = le.fit_transform(df[target].astype(str))
        strat = y if pd.Series(y).value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed, stratify=strat)
        n_classes = len(le.classes_)
    else:
        y = pd.to_numeric(df[target], errors="coerce").to_numpy(dtype=float)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=seed)
        n_classes = 0

    num_cols = X_train.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    cat_cols = [c for c in X_train.columns if c not in num_cols]
    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols))
    prep = ColumnTransformer(transformers=transformers, remainder="drop")

    # Try real FLAML if installed
    try:
        from flaml import AutoML  # type: ignore

        X_tr = prep.fit_transform(X_train)
        X_te = prep.transform(X_test)
        automl = AutoML()
        settings = {
            "time_budget": 15,
            "task": task_type,
            "metric": "roc_auc" if (task_type == "classification" and n_classes == 2) else ("roc_auc_ovr" if task_type == "classification" else "rmse"),
            "seed": seed,
            "verbose": 0,
        }
        automl.fit(X_train=X_tr, y_train=y_train, **settings)
        if task_type == "classification":
            proba = automl.predict_proba(X_te)
            score = float(roc_auc_score(y_test, proba[:, 1]) if n_classes == 2 else roc_auc_score(y_test, proba, multi_class="ovr"))
        else:
            score = float(np.sqrt(mean_squared_error(y_test, automl.predict(X_te))))
        return {"automl_score": round(score, 4), "automl_engine": "FLAML"}
    except Exception:
        pass

    # Fallback: scikit-learn AutoML-style search across HGB + RF on exact same split
    best_score = None
    if task_type == "classification":
        scoring = "roc_auc" if n_classes == 2 else "roc_auc_ovr"
        for est, grid in [
            (HistGradientBoostingClassifier(random_state=seed), {"model__max_depth": [3, 5, 8], "model__learning_rate": [0.03, 0.08, 0.12]}),
            (RandomForestClassifier(n_estimators=150, random_state=seed), {"model__max_depth": [None, 8, 14]}),
        ]:
            pipe = Pipeline([("prep", prep), ("model", est)])
            search = RandomizedSearchCV(pipe, grid, n_iter=3, cv=3, scoring=scoring, random_state=seed, n_jobs=1)
            search.fit(X_train, y_train)
            proba = search.best_estimator_.predict_proba(X_test)
            sc = float(roc_auc_score(y_test, proba[:, 1]) if n_classes == 2 else roc_auc_score(y_test, proba, multi_class="ovr"))
            if best_score is None or sc > best_score:
                best_score = sc
    else:
        for est, grid in [
            (HistGradientBoostingRegressor(random_state=seed), {"model__max_depth": [3, 5, 8], "model__learning_rate": [0.03, 0.08, 0.12]}),
            (RandomForestRegressor(n_estimators=150, random_state=seed), {"model__max_depth": [None, 10, 16]}),
        ]:
            pipe = Pipeline([("prep", prep), ("model", est)])
            search = RandomizedSearchCV(pipe, grid, n_iter=3, cv=3, scoring="neg_root_mean_squared_error", random_state=seed, n_jobs=1)
            search.fit(X_train, y_train)
            sc = float(np.sqrt(mean_squared_error(y_test, search.best_estimator_.predict(X_test))))
            if best_score is None or sc < best_score:
                best_score = sc

    return {"automl_score": round(float(best_score or 0.0), 4), "automl_engine": "sklearn_AutoML_RandomizedSearch"}


def plot_benchmark(df: pd.DataFrame, out_path: Path) -> None:
    clf = df[df["task_type"] == "classification"].copy()
    if clf.empty:
        return
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    x = np.arange(len(clf))
    w = 0.27
    ax.bar(x - w, clf["agent_score"], width=w, label="Agent", color="#4f46e5")
    ax.bar(x, clf["automl_score"], width=w, label="AutoML rival", color="#0ea5e9")
    ax.bar(x + w, clf["baseline_score"], width=w, label="Baseline", color="#94a3b8")
    ax.set_xticks(x)
    ax.set_xticklabels(clf["dataset"], rotation=20, ha="right")
    ax.set_ylabel("Test ROC-AUC (higher is better)")
    ax.set_ylim(0.4, 1.05)
    ax.set_title("Classification Benchmark: Agent vs AutoML Rival vs Baseline")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def run_benchmark() -> pd.DataFrame:
    manifest_path = DATASETS_DIR / "manifest.json"
    if not manifest_path.exists():
        build_all_datasets(download=False)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    for item in manifest:
        csv_path = PROJECT_ROOT / item["path"]
        name = item["name"]
        target = item["target"]
        task = item["task_type"]
        metric = item["metric"]
        print(f"Running benchmark on {name} ({task}, {metric})...")

        t0 = time.time()
        try:
            state = run_pipeline(
                csv_path=str(csv_path),
                goal=item["goal"],
                requested_metric=metric,
                seed=SEED,
                critic_enabled=True,
                auto_approve=True,
                target_column=target,
            )
            elapsed_min = round((time.time() - t0) / 60.0, 3)
            mr = state.get("model_results") or {}
            dropped = state.get("dropped_columns") or []
            automl = _run_automl_rival(csv_path, target, task, dropped, seed=SEED)

            agent_score = mr.get("best_test_score")
            base_score = mr.get("baseline_test_score")
            automl_score = automl["automl_score"]
            diff = round(float(agent_score) - float(automl_score), 4) if agent_score is not None else None

            rows.append(
                {
                    "dataset": name,
                    "task_type": task,
                    "metric": metric,
                    "held_out": item.get("held_out", False),
                    "source": item.get("source", ""),
                    "status": state.get("status", "unknown"),
                    "agent_score": agent_score,
                    "automl_score": automl_score,
                    "baseline_score": base_score,
                    "agent_minus_automl": diff,
                    "automl_engine": automl["automl_engine"],
                    "best_model": mr.get("best_model", ""),
                    "minutes": elapsed_min,
                    "cost_usd": round(float(state.get("cost_so_far", 0.0)), 6),
                    "fixes": int(state.get("fix_count", 0)),
                    "replans": int(state.get("replan_count", 0)),
                    "critic_result": (state.get("critic_report") or {}).get("verdict", ""),
                    "number_check_ok": (state.get("number_check") or {}).get("ok", False),
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "dataset": name,
                    "task_type": task,
                    "metric": metric,
                    "held_out": item.get("held_out", False),
                    "source": item.get("source", ""),
                    "status": f"failed: {exc}",
                    "agent_score": None,
                    "automl_score": None,
                    "baseline_score": None,
                    "agent_minus_automl": None,
                    "automl_engine": "",
                    "best_model": "",
                    "minutes": round((time.time() - t0) / 60.0, 3),
                    "cost_usd": 0.0,
                    "fixes": 0,
                    "replans": 0,
                    "critic_result": "ERROR",
                    "number_check_ok": False,
                }
            )

    out_df = pd.DataFrame(rows)
    csv_out = RESULTS_DIR / "benchmark_results.csv"
    out_df.to_csv(csv_out, index=False)
    plot_benchmark(out_df, RESULTS_DIR / "benchmark_comparison.png")
    print(f"\nSaved benchmark results to {csv_out}")
    print(out_df[["dataset", "task_type", "agent_score", "automl_score", "baseline_score", "critic_result", "status"]].to_string(index=False))
    return out_df


if __name__ == "__main__":
    run_benchmark()
