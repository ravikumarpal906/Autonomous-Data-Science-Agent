"""Tests for imbalanced dataset handling (class_weight, scale_pos_weight, CV resampling)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.agents.modeler import build_modeling_script
from app.tools.safety import check_code_safety


def test_modeling_script_passes_safety_scan():
    script = build_modeling_script("target", "classification", "f1", seed=42)
    res = check_code_safety(script)
    assert res["safe"], f"Safety scan blocked modeling script: {res['reasons']}"


def test_imbalanced_classification_enables_weighting_and_smote(tmp_path: Path):
    rng = np.random.RandomState(42)
    n_train, n_test = 120, 30
    X_tr = rng.randn(n_train, 4)
    y_tr = np.array([0] * 110 + [1] * 10)  # ~8.3% minority (< 15%)
    rng.shuffle(y_tr)

    X_te = rng.randn(n_test, 4)
    y_te = np.array([0] * 27 + [1] * 3)

    cols = ["f1", "f2", "f3", "f4"]
    train_df = pd.DataFrame(X_tr, columns=cols)
    train_df["target"] = y_tr
    test_df = pd.DataFrame(X_te, columns=cols)
    test_df["target"] = y_te

    train_path = tmp_path / "train_clean.csv"
    test_path = tmp_path / "test_clean.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    script = build_modeling_script("target", "classification", "f1", seed=42)
    # Redirect /work paths to tmp_path for local unit test execution
    local_script = script.replace('"/work/', f'"{tmp_path.as_posix()}/')
    ns: dict = {}
    exec(compile(local_script, "<test_modeler>", "exec"), ns, ns)

    results = json.loads((tmp_path / "model_results.json").read_text(encoding="utf-8"))
    assert results["imbalance_handled"] is True
    assert results["resample_strategy"] == "smote"
    assert results["min_class_pct"] < 15.0
    model_names = [row["model"] for row in results["table"]]
    assert "SMOTE + LogisticRegression" in model_names
    assert "SMOTE + RandomForestClassifier" in model_names
