"""Day 7 hand-made reference pipeline (no agents).

Serves as a clean, transparent 'known good answer' baseline to compare against the agents.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def run_hand_pipeline(csv_path: str, target_col: str = "Survived", drop_cols=("PassengerId",), seed: int = 42):
    df = pd.read_csv(csv_path).dropna(subset=[target_col]).copy()
    to_drop = [c for c in drop_cols if c in df.columns]
    if to_drop:
        df = df.drop(columns=to_drop)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Split FIRST before fitting any imputer, scaler, or encoder
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )

    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X_train.columns if c not in num_cols]

    prep = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
        ]
    )

    base = Pipeline([("prep", prep), ("model", DummyClassifier(strategy="most_frequent"))])
    rf = Pipeline([("prep", prep), ("model", RandomForestClassifier(n_estimators=200, random_state=seed))])

    base_cv = float(cross_val_score(base, X_train, y_train, cv=5, scoring="roc_auc").mean())
    rf_cv = float(cross_val_score(rf, X_train, y_train, cv=5, scoring="roc_auc").mean())

    rf.fit(X_train, y_train)
    rf_test_auc = float(roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1]))
    base.fit(X_train, y_train)
    base_test_auc = float(roc_auc_score(y_test, base.predict_proba(X_test)[:, 1]))

    print(f"Baseline CV AUC={base_cv:.4f} | Test AUC={base_test_auc:.4f}")
    print(f"Hand RF  CV AUC={rf_cv:.4f} | Test AUC={rf_test_auc:.4f}")
    return {"baseline_test_auc": base_test_auc, "rf_cv_auc": rf_cv, "rf_test_auc": rf_test_auc}


if __name__ == "__main__":
    import sys

    path = sys.argv[1] if len(sys.argv) > 1 else "benchmark/datasets/titanic.csv"
    target = sys.argv[2] if len(sys.argv) > 2 else "Survived"
    run_hand_pipeline(path, target_col=target)
