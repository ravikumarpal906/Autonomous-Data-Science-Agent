"""Modeler script generator: baseline + cross-validation + light tuning + untouched test eval."""

from __future__ import annotations

import json


def build_modeling_script(
    target_column: str,
    task_type: str,
    metric: str,
    seed: int = 42,
    resample_strategy: str = "auto",
) -> str:
    """Return a clean, reproducible modeling script that runs inside the sandbox."""
    return f'''import json
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold, cross_val_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

SEED = {int(seed)}
TARGET = {json.dumps(target_column)}
TASK_TYPE = {json.dumps(task_type)}
METRIC = {json.dumps(metric.lower())}
RESAMPLE_STRATEGY = {json.dumps(resample_strategy.lower())}


class ResamplingClassifier(BaseEstimator, ClassifierMixin):
    """Leak-free resampling wrapper: resamples ONLY inside fit() on each training fold."""

    def __init__(self, estimator=None, strategy: str = "smote", random_state: int = 42):
        self.estimator = estimator
        self.strategy = strategy
        self.random_state = random_state

    def _resample(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y)
        classes, counts = np.unique(y_arr, return_counts=True)
        if len(classes) < 2 or self.strategy == "none":
            return X_arr, y_arr

        # Try imblearn if installed in the environment
        try:
            if self.strategy == "smote" and counts.min() >= 2:
                from imblearn.over_sampling import SMOTE
                k = min(5, int(counts.min()) - 1)
                return SMOTE(k_neighbors=k, random_state=self.random_state).fit_resample(X_arr, y_arr)
            if self.strategy == "oversample":
                from imblearn.over_sampling import RandomOverSampler
                return RandomOverSampler(random_state=self.random_state).fit_resample(X_arr, y_arr)
            if self.strategy == "undersample":
                from imblearn.under_sampling import RandomUnderSampler
                return RandomUnderSampler(random_state=self.random_state).fit_resample(X_arr, y_arr)
        except Exception:
            pass

        rng = np.random.RandomState(self.random_state)
        if self.strategy == "undersample":
            target_n = int(counts.min())
            idx_list = [rng.choice(np.where(y_arr == c)[0], size=target_n, replace=False) for c in classes]
            idx = np.concatenate(idx_list)
            rng.shuffle(idx)
            return X_arr[idx], y_arr[idx]

        # Oversample or pure-numpy/sklearn SMOTE
        target_n = int(counts.max())
        X_parts = [X_arr]
        y_parts = [y_arr]
        for c, cnt in zip(classes, counts):
            n_need = target_n - int(cnt)
            if n_need <= 0:
                continue
            cls_X = X_arr[y_arr == c]
            if self.strategy == "smote" and len(cls_X) >= 2:
                k = min(5, len(cls_X) - 1)
                nn = NearestNeighbors(n_neighbors=k + 1).fit(cls_X)
                neighbors = nn.kneighbors(cls_X, return_distance=False)[:, 1:]
                base_idx = rng.randint(0, len(cls_X), size=n_need)
                nbr_choice = rng.randint(0, k, size=n_need)
                nbr_idx = neighbors[base_idx, nbr_choice]
                alpha = rng.rand(n_need, 1)
                synth = cls_X[base_idx] + alpha * (cls_X[nbr_idx] - cls_X[base_idx])
                X_parts.append(synth)
                y_parts.append(np.full(n_need, c, dtype=y_arr.dtype))
            else:
                pick = rng.choice(len(cls_X), size=n_need, replace=True)
                X_parts.append(cls_X[pick])
                y_parts.append(np.full(n_need, c, dtype=y_arr.dtype))
        return np.vstack(X_parts), np.concatenate(y_parts)

    def fit(self, X, y):
        X_res, y_res = self._resample(X, y)
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X_res, y_res)
        self.classes_ = getattr(self.estimator_, "classes_", np.unique(y))
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

train_df = pd.read_csv("/work/train_clean.csv")
test_df = pd.read_csv("/work/test_clean.csv")

X_train = train_df.drop(columns=[TARGET]).copy()
X_test = test_df.drop(columns=[TARGET]).copy()
y_train_raw = train_df[TARGET].copy()
y_test_raw = test_df[TARGET].copy()

label_mapping = None
if TASK_TYPE == "classification":
    le = LabelEncoder()
    y_train = le.fit_transform(y_train_raw.astype(str))
    # Filter any unseen test class safely (rare edge case)
    known = set(le.classes_)
    keep_mask = y_test_raw.astype(str).isin(known)
    X_test = X_test.loc[keep_mask].copy()
    y_test = le.transform(y_test_raw.loc[keep_mask].astype(str))
    n_classes = len(le.classes_)
    label_mapping = [str(c) for c in le.classes_]
else:
    y_train = pd.to_numeric(y_train_raw, errors="coerce").to_numpy(dtype=float)
    y_test = pd.to_numeric(y_test_raw, errors="coerce").to_numpy(dtype=float)
    n_classes = 0

num_cols = X_train.select_dtypes(include=[np.number, "bool"]).columns.tolist()
cat_cols = [c for c in X_train.columns if c not in num_cols]

# Convert bools to int so SimpleImputer/StandardScaler work smoothly across numpy/pandas versions
for c in num_cols:
    if X_train[c].dtype == "bool":
        X_train[c] = X_train[c].astype(int)
        X_test[c] = X_test[c].astype(int)

# Drop ultra-high-cardinality text columns (>100 unique categories) to avoid exploding OHE memory
high_card_cats = [c for c in cat_cols if X_train[c].nunique(dropna=True) > 100]
if high_card_cats:
    print(f"Dropping high-cardinality text columns inside modeling pipeline: {{high_card_cats}}")
    X_train = X_train.drop(columns=high_card_cats)
    X_test = X_test.drop(columns=high_card_cats)
    cat_cols = [c for c in cat_cols if c not in high_card_cats]

transformers = []
if num_cols:
    transformers.append((
        "num",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]),
        num_cols,
    ))
if cat_cols:
    transformers.append((
        "cat",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]),
        cat_cols,
    ))

def make_preprocessor():
    return ColumnTransformer(transformers=transformers, remainder="drop")

is_imbalanced = False
min_class_pct = 100.0
active_resample = "none"

if TASK_TYPE == "classification":
    class_counts = pd.Series(y_train).value_counts()
    min_class = int(class_counts.min())
    min_class_pct = float(min_class / max(1, len(y_train)) * 100.0)
    is_imbalanced = (n_classes >= 2) and (min_class_pct < 15.0)
    cw = "balanced" if is_imbalanced else None
    spw = 1.0
    if is_imbalanced and n_classes == 2:
        neg_cnt = int((y_train == 0).sum())
        pos_cnt = int((y_train == 1).sum())
        spw = round(neg_cnt / max(1, pos_cnt), 4)

    if RESAMPLE_STRATEGY in ("smote", "oversample", "undersample"):
        active_resample = RESAMPLE_STRATEGY
    elif RESAMPLE_STRATEGY == "auto" and is_imbalanced:
        active_resample = "smote" if min_class >= 2 else "oversample"

    if is_imbalanced:
        print(f"Detected imbalanced classes (smallest class={{min_class_pct:.2f}}%). Enabling class_weight='balanced', scale_pos_weight={{spw}}, and CV-only {{active_resample}}.")

    n_splits = max(2, min(5, min_class))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    higher_is_better = True
    if METRIC in ("roc_auc", "auc"):
        cv_scoring = "roc_auc" if n_classes == 2 else "roc_auc_ovr"
        metric_name = "roc_auc"
    elif METRIC in ("f1", "f1_macro", "f1_weighted"):
        cv_scoring = "f1" if n_classes == 2 else "f1_weighted"
        metric_name = "f1"
    else:
        cv_scoring = "accuracy"
        metric_name = "accuracy"

    candidates = [
        ("DummyClassifier (baseline)", DummyClassifier(strategy="most_frequent"), {{}}),
        ("LogisticRegression", LogisticRegression(max_iter=1000, class_weight=cw, random_state=SEED), {{"model__C": [0.1, 1.0, 5.0]}}),
        ("RandomForestClassifier", RandomForestClassifier(n_estimators=100, class_weight=cw, random_state=SEED, n_jobs=1), {{"model__max_depth": [None, 8, 14], "model__min_samples_leaf": [1, 3]}}),
        ("HistGradientBoostingClassifier", HistGradientBoostingClassifier(class_weight=cw, random_state=SEED), {{"model__max_depth": [4, 6, None], "model__learning_rate": [0.05, 0.1]}}),
    ]
    if active_resample != "none":
        candidates.append((
            f"{{active_resample.upper()}} + LogisticRegression",
            ResamplingClassifier(LogisticRegression(max_iter=1000, random_state=SEED), strategy=active_resample, random_state=SEED),
            {{"model__estimator__C": [0.1, 1.0, 5.0]}},
        ))
        candidates.append((
            f"{{active_resample.upper()}} + RandomForestClassifier",
            ResamplingClassifier(RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1), strategy=active_resample, random_state=SEED),
            {{"model__estimator__max_depth": [None, 8, 14], "model__estimator__min_samples_leaf": [1, 3]}},
        ))
    try:
        from xgboost import XGBClassifier
        candidates.append(("XGBClassifier", XGBClassifier(n_estimators=100, learning_rate=0.08, max_depth=5, scale_pos_weight=spw, random_state=SEED, eval_metric="logloss" if n_classes == 2 else "mlogloss", verbosity=0, n_jobs=1), {{"model__max_depth": [3, 5, 7], "model__learning_rate": [0.05, 0.1]}}))
    except Exception:
        pass
    try:
        from lightgbm import LGBMClassifier
        candidates.append(("LGBMClassifier", LGBMClassifier(n_estimators=100, learning_rate=0.08, class_weight=cw, random_state=SEED, verbosity=-1, n_jobs=1), {{"model__num_leaves": [15, 31], "model__learning_rate": [0.05, 0.1]}}))
    except Exception:
        pass
else:
    n_splits = max(2, min(5, len(X_train)))
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    if METRIC in ("r2", "r_squared"):
        cv_scoring = "r2"
        higher_is_better = True
        metric_name = "r2"
    elif METRIC in ("mae",):
        cv_scoring = "neg_mean_absolute_error"
        higher_is_better = False
        metric_name = "mae"
    else:
        cv_scoring = "neg_root_mean_squared_error"
        higher_is_better = False
        metric_name = "rmse"

    candidates = [
        ("DummyRegressor (baseline)", DummyRegressor(strategy="mean"), {{}}),
        ("Ridge", Ridge(random_state=SEED), {{"model__alpha": [0.1, 1.0, 10.0]}}),
        ("RandomForestRegressor", RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=1), {{"model__max_depth": [None, 10, 16], "model__min_samples_leaf": [1, 3]}}),
        ("HistGradientBoostingRegressor", HistGradientBoostingRegressor(random_state=SEED), {{"model__max_depth": [4, 6, None], "model__learning_rate": [0.05, 0.1]}}),
    ]
    try:
        from xgboost import XGBRegressor
        candidates.append(("XGBRegressor", XGBRegressor(n_estimators=100, learning_rate=0.08, max_depth=5, random_state=SEED, verbosity=0, n_jobs=1), {{"model__max_depth": [3, 5, 7], "model__learning_rate": [0.05, 0.1]}}))
    except Exception:
        pass
    try:
        from lightgbm import LGBMRegressor
        candidates.append(("LGBMRegressor", LGBMRegressor(n_estimators=100, learning_rate=0.08, random_state=SEED, verbosity=-1, n_jobs=1), {{"model__num_leaves": [15, 31], "model__learning_rate": [0.05, 0.1]}}))
    except Exception:
        pass

def compute_test_score(pipe, X_te, y_te):
    if TASK_TYPE == "classification":
        if metric_name == "roc_auc":
            proba = pipe.predict_proba(X_te)
            if n_classes == 2:
                return float(roc_auc_score(y_te, proba[:, 1]))
            return float(roc_auc_score(y_te, proba, multi_class="ovr"))
        pred = pipe.predict(X_te)
        if metric_name == "f1":
            return float(f1_score(y_te, pred, average="binary" if n_classes == 2 else "weighted"))
        return float(accuracy_score(y_te, pred))
    else:
        pred = pipe.predict(X_te)
        if metric_name == "r2":
            return float(r2_score(y_te, pred))
        if metric_name == "mae":
            return float(mean_absolute_error(y_te, pred))
        return float(np.sqrt(mean_squared_error(y_te, pred)))

results_table = []
fitted_pipes = {{}}
grids = {{}}
baseline_score = None

for name, estimator, grid in candidates:
    pipe = Pipeline([("prep", make_preprocessor()), ("model", estimator)])
    try:
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring=cv_scoring, n_jobs=1)
        if cv_scoring.startswith("neg_"):
            scores = -scores
        mean_s = float(np.mean(scores))
        std_s = float(np.std(scores))
        results_table.append({{
            "model": name,
            "cv_mean": round(mean_s, 4),
            "cv_std": round(std_s, 4),
            "tuned": False,
        }})
        grids[name] = (estimator, grid)
        if "baseline" in name.lower():
            baseline_score = round(mean_s, 4)
        print(f"CV {{name}}: {{mean_s:.4f}} +/- {{std_s:.4f}}")
    except Exception as exc:
        print(f"Skipped {{name}}: {{exc}}")

non_baseline = [r for r in results_table if "baseline" not in r["model"].lower()]
non_baseline.sort(key=lambda r: r["cv_mean"], reverse=higher_is_better)

# Small tuning step on the top 2 models
best_name = non_baseline[0]["model"] if non_baseline else results_table[0]["model"]
best_cv = non_baseline[0]["cv_mean"] if non_baseline else results_table[0]["cv_mean"]
best_pipe = None

for row in non_baseline[:2]:
    mname = row["model"]
    est, grid = grids[mname]
    if not grid:
        continue
    pipe = Pipeline([("prep", make_preprocessor()), ("model", est)])
    try:
        search = RandomizedSearchCV(
            pipe,
            param_distributions=grid,
            n_iter=min(3, int(np.prod([len(v) for v in grid.values()]))),
            cv=cv,
            scoring=cv_scoring,
            random_state=SEED,
            n_jobs=1,
        )
        search.fit(X_train, y_train)
        tuned_mean = float(-search.best_score_ if cv_scoring.startswith("neg_") else search.best_score_)
        better = (tuned_mean > row["cv_mean"]) if higher_is_better else (tuned_mean < row["cv_mean"])
        if better:
            row["cv_mean"] = round(tuned_mean, 4)
            row["tuned"] = True
            print(f"Tuned {{mname}} improved CV to {{tuned_mean:.4f}}")
            is_best = (tuned_mean > best_cv) if higher_is_better else (tuned_mean < best_cv)
            if is_best:
                best_cv = tuned_mean
                best_name = mname
                best_pipe = search.best_estimator_
    except Exception as exc:
        print(f"Tuning skipped for {{mname}}: {{exc}}")

# Fit winning model on full train set if not already fitted via search
if best_pipe is None:
    est, _ = grids[best_name]
    best_pipe = Pipeline([("prep", make_preprocessor()), ("model", est)])
    best_pipe.fit(X_train, y_train)

# Evaluate ONCE on the untouched test set
best_test_score = compute_test_score(best_pipe, X_test, y_test)
y_pred = best_pipe.predict(X_test)

# Compute baseline on untouched test set too for fair comparison
base_est, _ = grids[results_table[0]["model"]]
base_pipe = Pipeline([("prep", make_preprocessor()), ("model", base_est)])
base_pipe.fit(X_train, y_train)
baseline_test_score = compute_test_score(base_pipe, X_test, y_test)

# Sort table by CV score
results_table.sort(key=lambda r: r["cv_mean"], reverse=higher_is_better)

# Extra summary metrics on test set
extra_metrics = {{}}
if TASK_TYPE == "classification":
    extra_metrics["test_accuracy"] = round(float(accuracy_score(y_test, y_pred)), 4)
    extra_metrics["test_f1"] = round(float(f1_score(y_test, y_pred, average="binary" if n_classes == 2 else "weighted")), 4)
else:
    extra_metrics["test_rmse"] = round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4)
    extra_metrics["test_mae"] = round(float(mean_absolute_error(y_test, y_pred)), 4)
    extra_metrics["test_r2"] = round(float(r2_score(y_test, y_pred)), 4)

payload = {{
    "metric": metric_name,
    "higher_is_better": higher_is_better,
    "task_type": TASK_TYPE,
    "target_column": TARGET,
    "n_train": int(len(X_train)),
    "n_test": int(len(X_test)),
    "n_features": int(X_train.shape[1]),
    "best_model": best_name,
    "best_cv_score": round(float(best_cv), 4),
    "best_test_score": round(float(best_test_score), 4),
    "baseline_cv_score": round(float(baseline_score if baseline_score is not None else baseline_test_score), 4),
    "baseline_test_score": round(float(baseline_test_score), 4),
    "extra_metrics": extra_metrics,
    "table": results_table,
    "label_mapping": label_mapping,
    "imbalance_handled": is_imbalanced,
    "min_class_pct": round(min_class_pct, 2),
    "resample_strategy": active_resample,
}}

with open("/work/model_results.json", "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)

joblib.dump(best_pipe, "/work/best_model.joblib")
pd.DataFrame({{"y_true": y_test, "y_pred": y_pred}}).to_csv("/work/predictions.csv", index=False)
with open("/work/feature_names.json", "w", encoding="utf-8") as f:
    json.dump(list(X_train.columns), f, indent=2)

print(f"Best model: {{best_name}} | CV {{metric_name}}={{best_cv:.4f}} | Test {{metric_name}}={{best_test_score:.4f}} (baseline test={{baseline_test_score:.4f}})")
'''
