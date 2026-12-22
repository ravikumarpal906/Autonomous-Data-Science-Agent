"""Dataset loading, SHA-256 fingerprinting, size validation, and profiling helpers."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from app.config import DEFAULT_SEED, MAX_CSV_SIZE_MB, RUNS_DIR

ID_NAME_HINTS = ("id", "uuid", "guid", "code", "index", "unnamed", "passengerid", "customerid", "row_id")
DATE_NAME_HINTS = ("date", "time", "timestamp", "month", "year", "day", "datetime", "created", "updated")
COMMON_TARGET_NAMES = (
    "target",
    "label",
    "y",
    "class",
    "survived",
    "churn",
    "outcome",
    "price",
    "saleprice",
    "medhouseval",
    "charges",
    "quality",
    "cnt",
    "count",
    "default",
    "fraud",
    "disease",
)


def compute_file_hash(path: str | Path) -> str:
    """Compute SHA-256 fingerprint of a file (same CSV -> same hash)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_run_id(prefix: str = "run") -> str:
    """Generate a short, readable, unique run identifier."""
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def get_run_dirs(run_id: str, base_dir: Optional[Path] = None) -> Dict[str, Path]:
    """Return paths for a run folder (run_dir and read-only data_dir)."""
    root = (base_dir or RUNS_DIR) / run_id
    data_dir = root / "data"
    work_dir = root / "work"
    return {"root": root, "data_dir": data_dir, "work_dir": work_dir}


def load_dataset(
    csv_path: str | Path,
    run_id: Optional[str] = None,
    seed: int = DEFAULT_SEED,
    max_size_mb: float = MAX_CSV_SIZE_MB,
    base_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Copy a CSV into runs/<run_id>/data/input.csv, verify size, and compute its hash."""
    src = Path(csv_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"CSV file not found: {src}")
    if src.suffix.lower() != ".csv":
        raise ValueError(f"Only .csv files are supported, got: {src.suffix}")

    size_mb = src.stat().st_size / (1024 * 1024)
    if size_mb > max_size_mb:
        raise ValueError(f"CSV exceeds size limit ({size_mb:.2f} MB > {max_size_mb:.2f} MB)")

    rid = run_id or make_run_id()
    dirs = get_run_dirs(rid, base_dir=base_dir)
    dirs["data_dir"].mkdir(parents=True, exist_ok=True)
    dirs["work_dir"].mkdir(parents=True, exist_ok=True)

    dest_csv = dirs["data_dir"] / "input.csv"
    if src != dest_csv.resolve():
        shutil.copy2(src, dest_csv)

    data_hash = compute_file_hash(dest_csv)
    df = pd.read_csv(dest_csv)

    meta = {
        "run_id": rid,
        "source_filename": src.name,
        "csv_path": str(dest_csv),
        "run_dir": str(dirs["work_dir"]),
        "data_dir": str(dirs["data_dir"]),
        "rows": int(df.shape[0]),
        "cols": int(df.shape[1]),
        "size_mb": round(size_mb, 4),
        "seed": int(seed),
        "data_hash": data_hash,
    }
    (dirs["root"] / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def guess_target_column(df: pd.DataFrame, goal: str = "") -> str:
    """Heuristically guess the target column from the goal text and column names."""
    cols = list(df.columns)
    goal_lower = (goal or "").lower()

    # 1. Exact column name mentioned in goal
    best_match = None
    best_len = 0
    for col in cols:
        cl = str(col).lower()
        if len(cl) >= 2 and re.search(rf"(?<![a-z0-9_]){re.escape(cl)}(?![a-z0-9_])", goal_lower):
            if len(cl) > best_len:
                best_match = col
                best_len = len(cl)
    if best_match is not None:
        return str(best_match)

    # 2. Keyword clues in goal mapped to column names
    goal_clues = {
        "churn": ("churn", "leave", "cancel", "attrition"),
        "survived": ("surviv", "titanic"),
        "price": ("price", "cost", "value", "worth", "house", "val"),
        "charges": ("charge", "insurance", "bill", "expense"),
        "income": ("income", "salary", "earn"),
        "quality": ("quality", "rating", "score"),
        "default": ("default", "credit", "risk", "loan"),
        "diabetes": ("diabet", "outcome"),
        "heart": ("heart", "disease", "target"),
        "cnt": ("bike", "rental", "demand", "count"),
        "fraud": ("fraud",),
    }
    for col_hint, words in goal_clues.items():
        if any(w in goal_lower for w in words):
            for col in cols:
                if col_hint in str(col).lower():
                    return str(col)

    # 3. Common target column names
    for target_name in COMMON_TARGET_NAMES:
        for col in cols:
            if str(col).lower() == target_name:
                return str(col)

    # 4. Fallback: last column
    return str(cols[-1])


def infer_task_type(df: pd.DataFrame, target_column: str) -> str:
    """Infer 'classification' or 'regression' strictly from the target column data."""
    if target_column not in df.columns:
        return "classification"
    series = df[target_column].dropna()
    if series.empty:
        return "classification"

    if pd.api.types.is_bool_dtype(series) or pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series) or isinstance(series.dtype, pd.CategoricalDtype):
        return "classification"

    nunique = int(series.nunique())
    n = len(series)
    if pd.api.types.is_integer_dtype(series):
        if nunique <= 15 or (n > 0 and nunique / n < 0.02 and nunique <= 20):
            return "classification"
        return "regression"

    # Floats: binary/tiny discrete integers stored as float -> classification
    if nunique <= 2:
        return "classification"
    if nunique <= 10 and np.allclose(series.values, np.round(series.values), atol=1e-6):
        return "classification"
    return "regression"


def looks_like_id_column(series: pd.Series, col_name: str) -> bool:
    """Return True if a column appears to be an identifier (unique or ID-like name)."""
    name_lower = str(col_name).lower().strip()
    n = len(series)
    if n == 0:
        return False
    nunique = int(series.nunique(dropna=True))
    ratio = nunique / n
    is_numeric = pd.api.types.is_numeric_dtype(series)
    is_integer = pd.api.types.is_integer_dtype(series)

    is_id_name = any(
        name_lower == h
        or name_lower.endswith(f"_{h}")
        or name_lower.startswith(f"{h}_")
        for h in ID_NAME_HINTS
    ) or name_lower in ("passengerid", "customerid", "unnamed: 0")
    if is_id_name and ratio >= 0.85 and not pd.api.types.is_float_dtype(series):
        return True
    if name_lower.startswith("unnamed:"):
        return True
    if not is_numeric and ratio >= 0.95 and n >= 20:
        return True
    if is_integer and nunique == n and n >= 20:
        # Check monotonic step-1 sequence (classic row ID)
        vals = series.dropna().values
        if len(vals) >= 2 and np.array_equal(np.sort(vals), np.arange(vals.min(), vals.min() + len(vals))):
            return True
    return False


def profile_dataframe(df: pd.DataFrame, goal: str = "", target_override: Optional[str] = None) -> Dict[str, Any]:
    """Compute real pandas profiling statistics (no LLM numbers)."""
    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    dup_rows = int(df.duplicated().sum())

    target_column = target_override if (target_override and target_override in df.columns) else guess_target_column(df, goal)
    task_type = infer_task_type(df, target_column)

    columns_info: Dict[str, Dict[str, Any]] = {}
    warnings: List[str] = []
    id_columns: List[str] = []
    constant_columns: List[str] = []
    skewed_columns: List[str] = []
    date_columns: List[str] = []
    missing_columns: List[str] = []

    for col in df.columns:
        s = df[col]
        col_name = str(col)
        missing_count = int(s.isna().sum())
        missing_pct = round((missing_count / n_rows) * 100.0, 2) if n_rows else 0.0
        nunique = int(s.nunique(dropna=True))

        info: Dict[str, Any] = {
            "dtype": str(s.dtype),
            "missing": missing_count,
            "missing_pct": missing_pct,
            "nunique": nunique,
            "sample_values": [str(v)[:50] for v in s.dropna().head(3).tolist()],
        }

        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            non_null = s.dropna()
            if len(non_null) > 0:
                info["min"] = round(float(non_null.min()), 4)
                info["max"] = round(float(non_null.max()), 4)
                info["mean"] = round(float(non_null.mean()), 4)
                info["median"] = round(float(non_null.median()), 4)
                info["std"] = round(float(non_null.std(ddof=0)), 4)
                if len(non_null) > 2 and float(non_null.std(ddof=0)) > 0:
                    skew_val = float(non_null.skew())
                    if np.isfinite(skew_val):
                        info["skew"] = round(skew_val, 3)
                        if abs(skew_val) > 2.0 and col_name != target_column:
                            skewed_columns.append(col_name)
            else:
                info["min"] = None
                info["max"] = None
        else:
            top_vals = s.dropna().astype(str).value_counts().head(3).to_dict()
            info["top_values"] = {str(k)[:40]: int(v) for k, v in top_vals.items()}

        if missing_count > 0:
            missing_columns.append(col_name)
            warnings.append(f"Column '{col_name}' has {missing_count} missing values ({missing_pct}%).")

        if nunique <= 1 and col_name != target_column:
            constant_columns.append(col_name)
            warnings.append(f"Column '{col_name}' is constant ({nunique} unique value).")

        if col_name != target_column and looks_like_id_column(s, col_name):
            id_columns.append(col_name)
            warnings.append(f"Column '{col_name}' looks like an ID column ({nunique}/{n_rows} unique).")

        cl = col_name.lower()
        if any(h in cl for h in DATE_NAME_HINTS) and not pd.api.types.is_numeric_dtype(s):
            date_columns.append(col_name)

        columns_info[col_name] = info

    if dup_rows > 0:
        warnings.append(f"Dataset contains {dup_rows} duplicate rows.")

    class_balance: Dict[str, float] = {}
    if task_type == "classification" and target_column in df.columns:
        vc = df[target_column].dropna().value_counts(normalize=True)
        class_balance = {str(k): round(float(v) * 100.0, 2) for k, v in vc.head(20).items()}
        if class_balance:
            min_pct = min(class_balance.values())
            if min_pct < 15.0:
                warnings.append(f"Target '{target_column}' is imbalanced (smallest class: {min_pct}%).")

    return {
        "rows": n_rows,
        "cols": n_cols,
        "column_names": [str(c) for c in df.columns],
        "duplicate_rows": dup_rows,
        "target_column": target_column,
        "task_type": task_type,
        "class_balance_pct": class_balance,
        "id_columns": id_columns,
        "constant_columns": constant_columns,
        "skewed_columns": skewed_columns,
        "date_columns": date_columns,
        "missing_columns": missing_columns,
        "columns": columns_info,
        "warnings": warnings,
    }


def make_profiling_script() -> str:
    """Return the standalone pandas profiling script executed inside the sandbox."""
    return '''import json
import numpy as np
import pandas as pd

df = pd.read_csv("/data/input.csv")
n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
dup_rows = int(df.duplicated().sum())

cols = {}
for col in df.columns:
    s = df[col]
    entry = {
        "dtype": str(s.dtype),
        "missing": int(s.isna().sum()),
        "missing_pct": round((int(s.isna().sum()) / n_rows) * 100.0, 2) if n_rows else 0.0,
        "nunique": int(s.nunique(dropna=True)),
        "sample_values": [str(v)[:50] for v in s.dropna().head(3).tolist()],
    }
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        nn = s.dropna()
        if len(nn) > 0:
            entry["min"] = round(float(nn.min()), 4)
            entry["max"] = round(float(nn.max()), 4)
            entry["mean"] = round(float(nn.mean()), 4)
            entry["std"] = round(float(nn.std(ddof=0)), 4)
            if len(nn) > 2 and float(nn.std(ddof=0)) > 0:
                sk = float(nn.skew())
                if np.isfinite(sk):
                    entry["skew"] = round(sk, 3)
    cols[str(col)] = entry

out = {
    "rows": n_rows,
    "cols": n_cols,
    "column_names": [str(c) for c in df.columns],
    "duplicate_rows": dup_rows,
    "columns": cols,
}
with open("/work/raw_profile.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(f"Profiled {n_rows} rows x {n_cols} cols ({dup_rows} duplicate rows).")
'''
