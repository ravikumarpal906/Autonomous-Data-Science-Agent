"""Deterministic Critic leakage checks (plain Python, NO LLM).

Implements all 6 checks from Part 6.6 & Figure 3:
  1. Single-column power (tiny decision tree on each feature alone)
  2. ID and copy columns (high-cardinality IDs, sorted-by-target IDs, exact/noisy target copies)
  3. Future-looking names (column names hinting at post-outcome data)
  4. Duplicates across the train/test split
  5. Order of operations (fit/transform before train_test_split in scripts)
  6. Too good to be true (score suspiciously far above baseline and above high limit)
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

FUTURE_KEYWORDS = (
    "result",
    "outcome",
    "status_after",
    "after_",
    "post_",
    "refund",
    "cancelled_date",
    "canceled_date",
    "cancel_date",
    "churn_date",
    "termination",
    "closed_date",
    "label",
    "ground_truth",
    "actual_",
    "target_copy",
    "future_",
    "leak",
)

ID_NAME_HINTS = ("id", "uuid", "guid", "customerid", "passengerid", "row_id", "index", "code")


def _encode_target(y: pd.Series, task_type: str) -> np.ndarray:
    if task_type == "classification":
        le = LabelEncoder()
        return le.fit_transform(y.astype(str))
    return pd.to_numeric(y, errors="coerce").to_numpy(dtype=float)


def _encode_single_feature(series: pd.Series) -> pd.DataFrame:
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        s = pd.to_numeric(series, errors="coerce")
        return pd.DataFrame({str(series.name): s.fillna(s.median() if s.notna().any() else 0.0)})
    # High-cardinality strings -> integer factorized codes to keep tree fast and memory-safe
    if series.nunique(dropna=True) > 50:
        codes, _ = pd.factorize(series.astype(str), sort=False)
        return pd.DataFrame({str(series.name): codes})
    return pd.get_dummies(series.astype(str).fillna("__MISSING__"), drop_first=True, dtype=float)


def check_single_column_power(
    df: pd.DataFrame,
    target: str,
    task_type: str,
    limit_clf: float = 0.96,
    limit_reg: float = 0.95,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Check 1: Train a shallow decision tree on each column alone."""
    flags: List[Dict[str, Any]] = []
    if target not in df.columns or len(df) < 20:
        return flags

    valid_mask = df[target].notna()
    df_clean = df.loc[valid_mask].copy()
    if len(df_clean) > 3000:
        df_clean = df_clean.sample(n=3000, random_state=seed)

    y_raw = df_clean[target]
    y = _encode_target(y_raw, task_type)
    if task_type == "classification" and len(np.unique(y)) < 2:
        return flags

    for col in df_clean.columns:
        if col == target:
            continue
        series = df_clean[col]
        if series.nunique(dropna=True) <= 1:
            continue
        X = _encode_single_feature(series)
        if X.shape[1] == 0:
            continue

        try:
            if task_type == "classification":
                n_classes = len(np.unique(y))
                scoring = "roc_auc" if n_classes == 2 else "roc_auc_ovr"
                model = DecisionTreeClassifier(max_depth=4, random_state=seed)
                score = float(cross_val_score(model, X, y, cv=3, scoring=scoring).mean())
                if np.isfinite(score) and score >= limit_clf:
                    flags.append(
                        {
                            "check": "single_column_power",
                            "column": str(col),
                            "score": round(score, 4),
                            "severity": "major",
                            "why": f"Column '{col}' alone achieves CV {scoring}={score:.4f} (>= {limit_clf}), strongly suggesting target leakage.",
                        }
                    )
            else:
                model = DecisionTreeRegressor(max_depth=4, random_state=seed)
                score = float(cross_val_score(model, X, y, cv=3, scoring="r2").mean())
                if np.isfinite(score) and score >= limit_reg:
                    flags.append(
                        {
                            "check": "single_column_power",
                            "column": str(col),
                            "score": round(score, 4),
                            "severity": "major",
                            "why": f"Column '{col}' alone achieves CV R2={score:.4f} (>= {limit_reg}), strongly suggesting target leakage.",
                        }
                    )
        except Exception:
            continue

    return flags


def _extract_numeric_id(series: pd.Series) -> Optional[np.ndarray]:
    """Extract numeric ordering from pure numeric IDs or string IDs like 'ID_00123'."""
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        if np.isfinite(arr).mean() >= 0.9:
            return arr
        return None
    sample = series.dropna().astype(str).head(50)
    if sample.empty:
        return None
    if sample.str.contains(r"\d+", regex=True).mean() >= 0.9:
        extracted = series.astype(str).str.extract(r"(\d+)(?!.*\d)", expand=False)
        arr = pd.to_numeric(extracted, errors="coerce").to_numpy(dtype=float)
        if np.isfinite(arr).mean() >= 0.9:
            return arr
    return None


def check_id_and_copy_columns(
    df: pd.DataFrame,
    target: str,
    task_type: str,
    corr_limit: float = 0.92,
) -> List[Dict[str, Any]]:
    """Check 2: Flag exact/noisy copies of the target, high-cardinality IDs, and target-sorted IDs."""
    flags: List[Dict[str, Any]] = []
    if target not in df.columns or len(df) < 10:
        return flags

    valid_mask = df[target].notna()
    df_clean = df.loc[valid_mask]
    y_raw = df_clean[target]
    y_num = _encode_target(y_raw, task_type)
    n = len(df_clean)

    for col in df_clean.columns:
        if col == target:
            continue
        col_str = str(col)
        col_lower = col_str.lower()
        s = df_clean[col]
        nunique = int(s.nunique(dropna=True))
        unique_ratio = nunique / n if n > 0 else 0.0

        # 2a. Exact match (or inverted exact match) with target
        try:
            if s.astype(str).equals(y_raw.astype(str)):
                flags.append(
                    {
                        "check": "id_and_copy_columns",
                        "column": col_str,
                        "score": 1.0,
                        "severity": "major",
                        "why": f"Column '{col_str}' is an exact copy of the target '{target}'.",
                    }
                )
                continue
        except Exception:
            pass

        # 2b. High absolute correlation (catches noisy copies & monotonic transforms)
        x_num: Optional[np.ndarray] = None
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            x_num = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
        else:
            # Categorical exact/near-1:1 copy check (e.g., 'yes'/'no' renamed from 1/0)
            if nunique <= 20 and task_type == "classification":
                ct = pd.crosstab(s.astype(str), y_raw.astype(str))
                purity = float(ct.max(axis=1).sum() / max(n, 1))
                if purity >= 0.98 and nunique >= 2:
                    flags.append(
                        {
                            "check": "id_and_copy_columns",
                            "column": col_str,
                            "score": round(purity, 4),
                            "severity": "major",
                            "why": f"Categorical column '{col_str}' maps almost 1-to-1 to target '{target}' (purity={purity:.4f}).",
                        }
                    )
                    continue
            x_num = _extract_numeric_id(s)

        is_id_name = any(
            col_lower == h or col_lower.endswith(f"_{h}") or col_lower.startswith(f"{h}_")
            for h in ID_NAME_HINTS
        ) or col_lower in ("customerid", "passengerid", "recordid", "rowid", "uuid", "guid")
        is_high_card = unique_ratio >= 0.90 and n >= 20

        # Check Pearson / Spearman correlation on numeric or extracted-ID values
        if x_num is not None:
            valid_xy = np.isfinite(x_num) & np.isfinite(y_num)
            if valid_xy.sum() >= 10:
                xv = x_num[valid_xy]
                yv = y_num[valid_xy]
                if np.std(xv) > 0 and np.std(yv) > 0:
                    pearson = abs(float(np.corrcoef(xv, yv)[0, 1]))
                    spearman = abs(float(pd.Series(xv).corr(pd.Series(yv), method="spearman")))
                    best_corr = max(pearson if np.isfinite(pearson) else 0.0, spearman if np.isfinite(spearman) else 0.0)

                    # Exact/noisy copy
                    if best_corr >= corr_limit:
                        flags.append(
                            {
                                "check": "id_and_copy_columns",
                                "column": col_str,
                                "score": round(best_corr, 4),
                                "severity": "major",
                                "why": f"Column '{col_str}' is strongly correlated with target '{target}' (max |r|={best_corr:.4f}).",
                            }
                        )
                        continue

                    # Binary ID leak: an ID sorted by binary target has very high ROC-AUC / rank corr
                    if (is_id_name or is_high_card) and task_type == "classification" and len(np.unique(yv)) == 2:
                        try:
                            auc = float(roc_auc_score(yv, xv))
                            auc_eff = max(auc, 1.0 - auc)
                            if auc_eff >= 0.85:
                                flags.append(
                                    {
                                        "check": "id_and_copy_columns",
                                        "column": col_str,
                                        "score": round(auc_eff, 4),
                                        "severity": "major",
                                        "why": f"ID-like column '{col_str}' appears sorted/ordered by target '{target}' (AUC={auc_eff:.4f}).",
                                    }
                                )
                                continue
                        except Exception:
                            pass
                    if (is_id_name or is_high_card) and best_corr >= 0.70:
                        flags.append(
                            {
                                "check": "id_and_copy_columns",
                                "column": col_str,
                                "score": round(best_corr, 4),
                                "severity": "major",
                                "why": f"ID-like column '{col_str}' correlates strongly with target '{target}' (|r|={best_corr:.4f}).",
                            }
                        )
                        continue

        # Plain high-cardinality ID column (not necessarily leaking yet, but should be dropped)
        if (is_id_name and unique_ratio >= 0.85) or (not pd.api.types.is_float_dtype(s) and is_high_card):
            if pd.api.types.is_integer_dtype(s) or not pd.api.types.is_numeric_dtype(s) or is_id_name:
                flags.append(
                    {
                        "check": "id_and_copy_columns",
                        "column": col_str,
                        "score": round(unique_ratio, 4),
                        "severity": "minor",
                        "why": f"Column '{col_str}' looks like an ID ({nunique}/{n} unique values) and should generally be excluded.",
                    }
                )

    return flags


def check_future_looking_names(columns: Sequence[str], target: str) -> List[Dict[str, Any]]:
    """Check 3: Flag column names that suggest future or post-outcome information."""
    flags: List[Dict[str, Any]] = []
    for col in columns:
        col_str = str(col)
        if col_str == target:
            continue
        col_lower = col_str.lower()
        matched = [kw for kw in FUTURE_KEYWORDS if kw in col_lower]
        if matched:
            flags.append(
                {
                    "check": "future_looking_names",
                    "column": col_str,
                    "severity": "minor",
                    "why": f"Column '{col_str}' has future-looking name hint ({', '.join(matched)}). Verify it is available at prediction time.",
                }
            )
    return flags


def check_duplicates_across_split(
    train_df: Optional[pd.DataFrame],
    test_df: Optional[pd.DataFrame],
    target: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Check 4: Count identical rows appearing in both train and test splits."""
    flags: List[Dict[str, Any]] = []
    if train_df is None or test_df is None or train_df.empty or test_df.empty:
        return flags

    common_cols = [c for c in train_df.columns if c in test_df.columns and c != target]
    if not common_cols:
        return flags

    tr_hash = pd.util.hash_pandas_object(train_df[common_cols].fillna("__NA__").astype(str), index=False)
    te_hash = pd.util.hash_pandas_object(test_df[common_cols].fillna("__NA__").astype(str), index=False)
    train_set = set(tr_hash.values)
    overlap_count = int(sum(1 for h in te_hash.values if h in train_set))
    overlap_pct = (overlap_count / len(test_df)) * 100.0 if len(test_df) else 0.0

    if overlap_count > 0:
        severity = "major" if (overlap_count >= 5 or overlap_pct >= 5.0) else "minor"
        flags.append(
            {
                "check": "duplicates_across_split",
                "count": overlap_count,
                "score": round(overlap_pct, 2),
                "severity": severity,
                "why": f"Found {overlap_count} duplicate rows ({overlap_pct:.1f}% of test set) appearing in both train and test splits.",
            }
        )
    return flags


def check_order_of_operations(scripts: Sequence[str]) -> List[Dict[str, Any]]:
    """Check 5: Scan generated scripts to ensure train/test split happens before fitting preprocessors."""
    flags: List[Dict[str, Any]] = []
    fit_pattern = re.compile(
        r"\b(SimpleImputer|StandardScaler|MinMaxScaler|RobustScaler|OneHotEncoder|OrdinalEncoder|LabelEncoder|TargetEncoder|KBinsDiscretizer|TFIDF|TfidfVectorizer)\b.*\.fit(?:_transform)?\s*\("
        r"|(?:imputer|scaler|encoder|preprocessor|vec)\.fit(?:_transform)?\s*\(",
        flags=re.IGNORECASE,
    )
    split_pattern = re.compile(r"\b(train_test_split|StratifiedKFold|KFold|GroupKFold|TimeSeriesSplit)\b")

    for idx, code in enumerate(scripts):
        if not code:
            continue
        lines = code.splitlines()
        split_line: Optional[int] = None
        first_fit_line: Optional[int] = None
        fit_text = ""

        for lineno, line in enumerate(lines, start=1):
            stripped = line.strip()
            if stripped.startswith("#"):
                continue
            if split_line is None and split_pattern.search(stripped):
                split_line = lineno
            if first_fit_line is None and fit_pattern.search(stripped):
                # Ignore Pipeline definitions — pipelines inside CV fit per fold safely
                if "Pipeline(" not in code or ".fit(" in stripped:
                    if not re.search(r"model\.fit|pipe\.fit|pipeline\.fit|clf\.fit|reg\.fit|estimator\.fit", stripped):
                        first_fit_line = lineno
                        fit_text = stripped

        # Flag if fitting happened before split in the same script (excluding safe Pipeline objects)
        if first_fit_line is not None and split_line is not None and first_fit_line < split_line:
            flags.append(
                {
                    "check": "order_of_operations",
                    "severity": "major",
                    "why": f"Script #{idx + 1} line {first_fit_line} appears to fit a preprocessor before train_test_split (line {split_line}): {fit_text[:80]}",
                }
            )
    return flags


def check_too_good_to_be_true(
    best_score: Optional[float],
    baseline_score: Optional[float],
    task_type: str,
    metric: str = "",
) -> List[Dict[str, Any]]:
    """Check 6: Flag scores that look suspiciously close to perfection compared with baseline."""
    flags: List[Dict[str, Any]] = []
    if best_score is None or baseline_score is None:
        return flags

    metric_lower = (metric or "").lower()
    if task_type == "classification":
        if "auc" in metric_lower or "roc" in metric_lower or "f1" in metric_lower or "acc" in metric_lower or not metric_lower:
            jump = best_score - baseline_score
            if best_score >= 0.99 and jump >= 0.25:
                flags.append(
                    {
                        "check": "too_good_to_be_true",
                        "score": round(best_score, 4),
                        "severity": "major",
                        "why": f"Best score ({best_score:.4f}) is >= 0.99 and jumps {jump:.4f} above baseline ({baseline_score:.4f}). Check for leakage.",
                    }
                )
            elif best_score >= 0.995:
                flags.append(
                    {
                        "check": "too_good_to_be_true",
                        "score": round(best_score, 4),
                        "severity": "minor",
                        "why": f"Best score ({best_score:.4f}) is extremely high (>= 0.995). Double-check for subtle leakage.",
                    }
                )
    else:
        if "r2" in metric_lower:
            jump = best_score - baseline_score
            if best_score >= 0.99 and jump >= 0.30:
                flags.append(
                    {
                        "check": "too_good_to_be_true",
                        "score": round(best_score, 4),
                        "severity": "major",
                        "why": f"Best R2 ({best_score:.4f}) is >= 0.99 and jumps {jump:.4f} above baseline ({baseline_score:.4f}). Check for leakage.",
                    }
                )
        elif "rmse" in metric_lower or "mae" in metric_lower:
            if baseline_score > 0 and best_score / baseline_score <= 0.05:
                flags.append(
                    {
                        "check": "too_good_to_be_true",
                        "score": round(best_score, 4),
                        "severity": "major",
                        "why": f"Best {metric} ({best_score:.4f}) is <= 5% of baseline ({baseline_score:.4f}). Check for leakage.",
                    }
                )

    return flags


def run_all_leakage_checks(
    df: pd.DataFrame,
    target: str,
    task_type: str,
    train_df: Optional[pd.DataFrame] = None,
    test_df: Optional[pd.DataFrame] = None,
    scripts: Optional[Sequence[str]] = None,
    best_score: Optional[float] = None,
    baseline_score: Optional[float] = None,
    metric: str = "",
    seed: int = 42,
) -> Dict[str, Any]:
    """Run all 6 deterministic leakage checks and return verdict + flags."""
    flags: List[Dict[str, Any]] = []
    flags.extend(check_single_column_power(df, target, task_type, seed=seed))
    flags.extend(check_id_and_copy_columns(df, target, task_type))
    flags.extend(check_future_looking_names(list(df.columns), target))
    flags.extend(check_duplicates_across_split(train_df, test_df, target=target))
    flags.extend(check_order_of_operations(scripts or []))
    flags.extend(check_too_good_to_be_true(best_score, baseline_score, task_type, metric))

    # Deduplicate same (check, column) while keeping highest severity
    seen = set()
    unique_flags: List[Dict[str, Any]] = []
    for f in sorted(flags, key=lambda x: 0 if x["severity"] == "major" else 1):
        key = (f["check"], f.get("column"))
        if key not in seen:
            seen.add(key)
            unique_flags.append(f)

    has_major = any(f["severity"] == "major" for f in unique_flags)
    has_minor = any(f["severity"] == "minor" for f in unique_flags)
    if has_major:
        verdict = "FAIL"
    elif has_minor:
        verdict = "WARN"
    else:
        verdict = "PASS"

    # Columns that are clearly leaking (major flag tied to a specific column)
    # Note: future_looking_names is minor/hint unless paired with power/copy check
    suspected_columns = sorted(
        {
            str(f["column"])
            for f in unique_flags
            if f["severity"] == "major" and f.get("column")
        }
    )

    return {
        "verdict": verdict,
        "flags": unique_flags,
        "major_count": sum(1 for f in unique_flags if f["severity"] == "major"),
        "minor_count": sum(1 for f in unique_flags if f["severity"] == "minor"),
        "suspected_columns": suspected_columns,
    }
