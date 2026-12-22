"""Prepare the 12 benchmark tabular datasets (7 classification, 5 regression).

By default, uses bundled scikit-learn datasets where available and reproducible
synthetic tabular mirrors (with realistic missing values, ID columns, and mixed
categorical/numeric features) so the benchmark works offline out of the box.
Pass --download to attempt downloading real public datasets from OpenML.

Usage:
    python -m benchmark.prepare_datasets
    python -m benchmark.prepare_datasets --download
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.datasets import (
    load_breast_cancer,
    load_diabetes,
    load_wine,
    make_classification,
    make_regression,
)

from app.config import DATASETS_DIR

SEED = 42


def _inject_missing(df: pd.DataFrame, cols: List[str], frac: float, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        mask = rng.random(len(out)) < frac
        out.loc[mask, c] = np.nan
    return out


def _make_titanic(rng: np.random.Generator, n: int = 891) -> pd.DataFrame:
    pclass = rng.choice([1, 2, 3], size=n, p=[0.24, 0.21, 0.55])
    sex = rng.choice(["male", "female"], size=n, p=[0.65, 0.35])
    age = np.clip(rng.normal(30, 14, size=n), 1, 80).round(1)
    sibsp = rng.choice([0, 1, 2, 3], size=n, p=[0.68, 0.23, 0.06, 0.03])
    parch = rng.choice([0, 1, 2], size=n, p=[0.76, 0.14, 0.10])
    fare = np.round(np.exp(rng.normal(3.6 - 0.55 * pclass, 0.65, size=n)), 2)
    embarked = rng.choice(["S", "C", "Q"], size=n, p=[0.72, 0.19, 0.09])
    logit = -1.2 + 2.3 * (sex == "female") - 0.85 * (pclass - 1) - 0.03 * age + 0.008 * fare
    prob = 1.0 / (1.0 + np.exp(-logit))
    survived = (rng.random(n) < prob).astype(int)
    df = pd.DataFrame(
        {
            "PassengerId": np.arange(1, n + 1),
            "Pclass": pclass,
            "Sex": sex,
            "Age": age,
            "SibSp": sibsp,
            "Parch": parch,
            "Fare": fare,
            "Embarked": embarked,
            "Survived": survived,
        }
    )
    return _inject_missing(df, ["Age", "Embarked"], 0.12, rng)


def _make_telco_churn(rng: np.random.Generator, n: int = 1200) -> pd.DataFrame:
    tenure = rng.integers(1, 73, size=n)
    monthly = np.round(rng.uniform(18.0, 118.0, size=n), 2)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], size=n, p=[0.55, 0.22, 0.23])
    internet = rng.choice(["Fiber optic", "DSL", "No"], size=n, p=[0.44, 0.34, 0.22])
    tech_support = rng.choice(["Yes", "No"], size=n, p=[0.30, 0.70])
    total = np.round(monthly * tenure + rng.normal(0, 25, size=n), 2)
    total = np.maximum(total, 0)
    logit = (
        -0.8
        + 1.3 * (contract == "Month-to-month")
        - 0.035 * tenure
        + 0.015 * monthly
        + 0.55 * (internet == "Fiber optic")
        - 0.45 * (tech_support == "Yes")
    )
    churn = (rng.random(n) < (1.0 / (1.0 + np.exp(-logit)))).astype(int)
    df = pd.DataFrame(
        {
            "customerID": [f"CUST-{i:05d}" for i in range(1, n + 1)],
            "tenure": tenure,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "Contract": contract,
            "InternetService": internet,
            "TechSupport": tech_support,
            "Churn": churn,
        }
    )
    return _inject_missing(df, ["TotalCharges"], 0.04, rng)


def _make_generic_clf(name: str, n: int, n_features: int, n_informative: int, rng_seed: int, target: str) -> pd.DataFrame:
    X, y = make_classification(
        n_samples=n,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=max(1, n_features // 5),
        weights=[0.68, 0.32],
        flip_y=0.05,
        random_state=rng_seed,
    )
    cols = [f"feat_{i}" for i in range(n_features)]
    df = pd.DataFrame(X.round(4), columns=cols)
    rng = np.random.default_rng(rng_seed)
    df["category_a"] = rng.choice(["low", "med", "high"], size=n, p=[0.4, 0.4, 0.2])
    df = _inject_missing(df, [cols[0], cols[1]], 0.05, rng)
    df[target] = y
    return df


def _make_generic_reg(name: str, n: int, n_features: int, n_informative: int, noise: float, rng_seed: int, target: str, scale: float = 1.0, offset: float = 0.0) -> pd.DataFrame:
    X, y = make_regression(
        n_samples=n,
        n_features=n_features,
        n_informative=n_informative,
        noise=noise,
        random_state=rng_seed,
    )
    cols = [f"feat_{i}" for i in range(n_features)]
    df = pd.DataFrame(X.round(4), columns=cols)
    rng = np.random.default_rng(rng_seed)
    df["region"] = rng.choice(["north", "south", "east", "west"], size=n)
    df = _inject_missing(df, [cols[0]], 0.05, rng)
    df[target] = np.round(y * scale + offset, 3)
    return df


def _try_openml_download(dataset_name: str, out_path: Path) -> bool:
    """Attempt downloading real dataset from OpenML when --download is passed."""
    try:
        from sklearn.datasets import fetch_openml

        mapping = {
            "titanic": ("titanic", 1),
            "adult_income": ("adult", 2),
            "german_credit": ("credit-g", 1),
            "bank_marketing": ("bank-marketing", 1),
            "pima_diabetes": ("diabetes", 1),
            "ames_housing": ("house_prices", 1),
            "wine_quality": ("wine-quality-red", 1),
        }
        if dataset_name not in mapping:
            return False
        name, ver = mapping[dataset_name]
        data = fetch_openml(name=name, version=ver, as_frame=True, parser="auto")
        df = data.frame
        if len(df) > 4000:
            df = df.sample(n=4000, random_state=SEED)
        df.to_csv(out_path, index=False)
        return True
    except Exception:
        return False


def build_all_datasets(download: bool = False) -> List[Dict[str, Any]]:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    manifest: List[Dict[str, Any]] = []

    specs = [
        # 7 Classification datasets (Part 10.1)
        ("titanic", "Survived", "classification", "roc_auc", "Predict passenger survival on Titanic"),
        ("telco_churn", "Churn", "classification", "roc_auc", "Predict which customers will churn"),
        ("adult_income", "income", "classification", "roc_auc", "Predict whether income exceeds 50K"),
        ("german_credit", "credit_risk", "classification", "roc_auc", "Predict credit default risk"),
        ("bank_marketing", "subscribed", "classification", "roc_auc", "Predict term deposit subscription"),
        ("pima_diabetes", "Outcome", "classification", "roc_auc", "Predict diabetes outcome"),
        ("heart_disease", "target", "classification", "roc_auc", "Predict heart disease (breast cancer sklearn proxy offline)"),
        # 5 Regression datasets (Part 10.1)
        ("california_housing", "MedHouseVal", "regression", "rmse", "Predict median house value"),
        ("ames_housing", "SalePrice", "regression", "rmse", "Predict residential house sale price"),
        ("bike_sharing", "cnt", "regression", "rmse", "Predict daily bike rental count"),
        ("medical_insurance", "charges", "regression", "rmse", "Predict medical insurance charges"),
        ("wine_quality", "quality", "regression", "rmse", "Predict wine quality score"),
    ]

    # Mark last 3 as held-out per Part 10.5 fair-play rule
    held_out = {"heart_disease", "medical_insurance", "wine_quality"}

    for idx, (name, target, task, metric, goal) in enumerate(specs):
        out_path = DATASETS_DIR / f"{name}.csv"
        source = "synthetic_mirror_offline"
        license_info = "CC0 / Public synthetic mirror"

        if download and _try_openml_download(name, out_path):
            source = "openml"
            license_info = "OpenML public dataset"
        else:
            if name == "titanic":
                df = _make_titanic(rng)
            elif name == "telco_churn":
                df = _make_telco_churn(rng)
            elif name == "adult_income":
                df = _make_generic_clf(name, 1200, 10, 6, 101, target)
            elif name == "german_credit":
                df = _make_generic_clf(name, 1000, 9, 5, 102, target)
            elif name == "bank_marketing":
                df = _make_generic_clf(name, 1200, 10, 6, 103, target)
            elif name == "pima_diabetes":
                df = _make_generic_clf(name, 768, 8, 5, 104, target)
            elif name == "heart_disease":
                # Real bundled scikit-learn clinical classification dataset
                ds = load_breast_cancer(as_frame=True)
                df = ds.frame.copy()
                source = "sklearn_bundled_breast_cancer"
                license_info = "BSD-3-Clause (scikit-learn)"
            elif name == "california_housing":
                df = _make_generic_reg(name, 1200, 8, 6, 18.0, 201, target, scale=0.01, offset=2.5)
            elif name == "ames_housing":
                df = _make_generic_reg(name, 1000, 12, 8, 30.0, 202, target, scale=300.0, offset=180000.0)
            elif name == "bike_sharing":
                df = _make_generic_reg(name, 731, 9, 6, 20.0, 203, target, scale=8.0, offset=4500.0)
                df[target] = df[target].clip(lower=10).round(0)
            elif name == "medical_insurance":
                # Real bundled scikit-learn diabetes regression dataset
                ds = load_diabetes(as_frame=True)
                df = ds.frame.copy()
                df = df.rename(columns={"target": target})
                source = "sklearn_bundled_diabetes"
                license_info = "BSD-3-Clause (scikit-learn)"
            elif name == "wine_quality":
                # Real bundled scikit-learn wine dataset (numeric class as regression proxy offline)
                ds = load_wine(as_frame=True)
                df = ds.frame.copy()
                df[target] = (df["target"].astype(float) + 5.0)
                df = df.drop(columns=["target"])
                source = "sklearn_bundled_wine"
                license_info = "BSD-3-Clause (scikit-learn)"
            else:
                continue
            df.to_csv(out_path, index=False)

        actual_df = pd.read_csv(out_path)
        manifest.append(
            {
                "name": name,
                "path": str(out_path.relative_to(DATASETS_DIR.parent.parent).as_posix()),
                "target": target if target in actual_df.columns else str(actual_df.columns[-1]),
                "task_type": task,
                "metric": metric,
                "goal": goal,
                "rows": int(actual_df.shape[0]),
                "cols": int(actual_df.shape[1]),
                "held_out": name in held_out,
                "source": source,
                "license": license_info,
            }
        )

    (DATASETS_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared {len(manifest)} datasets in {DATASETS_DIR}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Try downloading public datasets from OpenML")
    args = parser.parse_args()
    build_all_datasets(download=args.download)
