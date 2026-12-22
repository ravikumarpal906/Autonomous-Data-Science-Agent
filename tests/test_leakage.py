"""Tests for all 6 deterministic Critic leakage checks in app/tools/leakage.py."""

import numpy as np
import pandas as pd
from app.tools.leakage import (
    check_duplicates_across_split,
    check_future_looking_names,
    check_id_and_copy_columns,
    check_order_of_operations,
    check_single_column_power,
    check_too_good_to_be_true,
    run_all_leakage_checks,
)


def _clean_clf_df(n=200, seed=42):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    prob = 1.0 / (1.0 + np.exp(-(x1 * 1.1 + x2 * 0.6)))
    y = (rng.random(n) < prob).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "noise": rng.normal(size=n), "target": y})


def test_clean_dataset_passes():
    df = _clean_clf_df()
    res = run_all_leakage_checks(
        df=df,
        target="target",
        task_type="classification",
        train_df=df.iloc[:160],
        test_df=df.iloc[160:],
        scripts=["X_tr, X_te = train_test_split(df)\nsc = StandardScaler()\nsc.fit(X_tr)"],
        best_score=0.78,
        baseline_score=0.50,
        metric="roc_auc",
    )
    assert res["verdict"] == "PASS"
    assert res["major_count"] == 0


def test_check1_single_column_power_catches_copy():
    df = _clean_clf_df()
    df["secret_proxy"] = df["target"]
    flags = check_single_column_power(df, "target", "classification")
    assert any(f["column"] == "secret_proxy" and f["severity"] == "major" for f in flags)


def test_check2_catches_exact_copy_and_noisy_copy():
    df = _clean_clf_df()
    df["copy_col"] = df["target"]
    rng = np.random.default_rng(7)
    flip = rng.random(len(df)) < 0.01
    df["noisy_copy"] = np.where(flip, 1 - df["target"], df["target"])
    flags = check_id_and_copy_columns(df, "target", "classification")
    flagged = {f["column"] for f in flags if f["severity"] == "major"}
    assert "copy_col" in flagged
    assert "noisy_copy" in flagged


def test_check2_catches_sorted_id_leak():
    df = _clean_clf_df()
    order = np.argsort(df["target"].to_numpy(), kind="mergesort")
    rank = np.empty(len(df), dtype=int)
    rank[order] = np.arange(1, len(df) + 1)
    df["record_id"] = rank
    flags = check_id_and_copy_columns(df, "target", "classification")
    assert any(f["column"] == "record_id" and f["severity"] == "major" for f in flags)


def test_check3_future_looking_names():
    cols = ["age", "fare", "outcome_status", "cancelled_date", "target"]
    flags = check_future_looking_names(cols, "target")
    names = {f["column"] for f in flags}
    assert "outcome_status" in names
    assert "cancelled_date" in names
    assert "age" not in names
    assert all(f["severity"] == "minor" for f in flags)


def test_check4_duplicates_across_split():
    df = _clean_clf_df(100)
    train_df = df.iloc[:80]
    test_df = pd.concat([df.iloc[80:], df.iloc[:10]], ignore_index=True)
    flags = check_duplicates_across_split(train_df, test_df, target="target")
    assert len(flags) == 1
    assert flags[0]["count"] == 10
    assert flags[0]["severity"] == "major"


def test_check5_order_of_operations():
    bad_script = """
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[['x1', 'x2']])
X_tr, X_te = train_test_split(X_scaled, test_size=0.2)
"""
    good_script = """
X_tr, X_te = train_test_split(df[['x1', 'x2']], test_size=0.2)
scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
"""
    assert len(check_order_of_operations([bad_script])) == 1
    assert len(check_order_of_operations([good_script])) == 0


def test_check6_too_good_to_be_true():
    flags = check_too_good_to_be_true(0.999, 0.50, "classification", "roc_auc")
    assert len(flags) == 1
    assert flags[0]["severity"] == "major"
    assert check_too_good_to_be_true(0.84, 0.50, "classification", "roc_auc") == []
