"""Charts, SHAP explainability, HTML report export, and report number verification."""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_model_comparison(
    model_results: Dict[str, Any],
    output_path: str | Path,
) -> Optional[str]:
    """Save a clean horizontal bar chart comparing baseline and candidate models."""
    rows = model_results.get("table", [])
    if not rows:
        return None

    metric = model_results.get("metric", "score")
    names = [str(r["model"]) for r in rows]
    means = [float(r["cv_mean"]) for r in rows]
    stds = [float(r.get("cv_std", 0.0) or 0.0) for r in rows]
    best_name = model_results.get("best_model", "")

    colors = []
    for n in names:
        if n == best_name:
            colors.append("#4f46e5")
        elif "baseline" in n.lower():
            colors.append("#94a3b8")
        else:
            colors.append("#60a5fa")

    fig, ax = plt.subplots(figsize=(8.0, max(3.2, 0.7 * len(names) + 1.2)))
    y_pos = np.arange(len(names))
    ax.barh(y_pos, means, xerr=stds, color=colors, capsize=4, edgecolor="#1e293b", linewidth=0.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel(f"Cross-Validation {metric}")
    ax.set_title(f"Model Comparison ({metric}, mean ± std)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    for i, m in enumerate(means):
        ax.text(m, i, f"  {m:.4f}", va="center", fontsize=9, fontweight="bold" if names[i] == best_name else "normal")

    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return str(out)


def compute_shap_chart(
    model_path: str | Path,
    cleaned_train_path: str | Path,
    target_column: str,
    output_path: str | Path,
    max_samples: int = 200,
) -> Tuple[Optional[str], List[Dict[str, Any]]]:
    """Compute SHAP feature importances (with permutation/coef fallback) and save chart."""
    mpath = Path(model_path)
    dpath = Path(cleaned_train_path)
    if not mpath.exists() or not dpath.exists():
        return None, []

    try:
        pipe = joblib.load(mpath)
        df = pd.read_csv(dpath)
        if target_column not in df.columns:
            return None, []
        X = df.drop(columns=[target_column])
        if len(X) > max_samples:
            X = X.sample(n=max_samples, random_state=42)

        # Unwrap sklearn Pipeline(prep, model) when possible for SHAP TreeExplainer
        feature_names = list(X.columns)
        X_trans = X
        estimator = pipe
        if hasattr(pipe, "named_steps") and "prep" in pipe.named_steps and "model" in pipe.named_steps:
            prep = pipe.named_steps["prep"]
            estimator = getattr(pipe.named_steps["model"], "estimator_", pipe.named_steps["model"])
            X_trans = prep.transform(X)
            if hasattr(X_trans, "toarray"):
                X_trans = X_trans.toarray()
            try:
                feature_names = [str(n).split("__")[-1] for n in prep.get_feature_names_out()]
            except Exception:
                feature_names = [f"f_{i}" for i in range(X_trans.shape[1])]
        else:
            X_trans = X.values

        mean_abs: Optional[np.ndarray] = None
        method_used = "SHAP"
        try:
            import shap  # type: ignore

            X_df = pd.DataFrame(X_trans, columns=feature_names[: X_trans.shape[1]])
            explainer = shap.Explainer(estimator, X_df)
            sv = explainer(X_df)
            vals = np.asarray(sv.values)
            if vals.ndim == 3:
                vals = np.abs(vals).mean(axis=(0, 2))
            else:
                vals = np.abs(vals).mean(axis=0)
            mean_abs = vals
        except Exception:
            # Fast reliable fallback if SHAP doesn't support this estimator cleanly
            if hasattr(estimator, "feature_importances_"):
                mean_abs = np.asarray(estimator.feature_importances_, dtype=float)
                method_used = "Feature Importance"
            elif hasattr(estimator, "coef_"):
                coef = np.asarray(estimator.coef_, dtype=float)
                mean_abs = np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
                method_used = "Absolute Coefficient"

        if mean_abs is None or len(mean_abs) == 0:
            return None, []

        names = feature_names[: len(mean_abs)]
        order = np.argsort(mean_abs)[::-1][:12]
        top_features = [
            {"feature": str(names[i]), "importance": round(float(mean_abs[i]), 5), "method": method_used}
            for i in order
        ]

        fig, ax = plt.subplots(figsize=(8.0, max(3.2, 0.45 * len(top_features) + 1.2)))
        labels = [t["feature"] for t in top_features]
        vals = [t["importance"] for t in top_features]
        y_pos = np.arange(len(labels))
        ax.barh(y_pos, vals, color="#0ea5e9", edgecolor="#0f172a", linewidth=0.4)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel(f"Mean |{method_used}| Impact")
        ax.set_title(f"Top Features Driving Predictions ({method_used})")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        plt.tight_layout()

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=140, bbox_inches="tight")
        plt.close(fig)
        return str(out), top_features
    except Exception:
        return None, []


def _collect_allowed_numbers(obj: Any, out: Set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        v = float(obj)
        if np.isfinite(v):
            out.add(v)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_allowed_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_allowed_numbers(v, out)


def verify_report_numbers(
    report_text: str,
    sources: Dict[str, Any],
    tolerance: float = 0.0051,
) -> Dict[str, Any]:
    """Verify every floating-point metric number in the report matches saved results (Part 6.7)."""
    allowed: Set[float] = set()
    _collect_allowed_numbers(sources, allowed)

    # Check decimal numbers (e.g., 0.8742, 12.34) ignoring markdown image paths & version strings
    cleaned = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", report_text)
    cleaned = re.sub(r"`[^`]*`", "", cleaned)
    found_floats = re.findall(r"(?<![A-Za-z0-9_./])-?\d+\.\d+(?![A-Za-z0-9_./])", cleaned)

    unmatched: List[str] = []
    matched = 0
    for token in found_floats:
        val = float(token)
        # Allow rounded versions of any real number in saved sources
        ok = any(abs(val - a) <= max(tolerance, abs(a) * 0.005) for a in allowed)
        if ok:
            matched += 1
        else:
            unmatched.append(token)

    return {
        "ok": len(unmatched) == 0,
        "checked_count": len(found_floats),
        "matched_count": matched,
        "unmatched": sorted(set(unmatched)),
    }


def markdown_to_simple_html(md_text: str, title: str = "Autonomous Data Science Report") -> str:
    """Convert generated markdown report into a clean, self-contained HTML file."""
    body_lines: List[str] = []
    in_table = False
    in_list = False

    def close_blocks() -> None:
        nonlocal in_table, in_list
        if in_table:
            body_lines.append("</tbody></table>")
            in_table = False
        if in_list:
            body_lines.append("</ul>")
            in_list = False

    for raw in md_text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            close_blocks()
            continue

        if line.startswith("|") and "|" in line[1:]:
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            if not in_table:
                close_blocks()
                body_lines.append("<table><thead><tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in cells) + "</tr></thead><tbody>")
                in_table = True
            else:
                body_lines.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in cells) + "</tr>")
            continue

        close_blocks()
        if line.startswith("### "):
            body_lines.append(f"<h3>{html.escape(line[4:])}</h3>")
        elif line.startswith("## "):
            body_lines.append(f"<h2>{html.escape(line[3:])}</h2>")
        elif line.startswith("# "):
            body_lines.append(f"<h1>{html.escape(line[2:])}</h1>")
        elif line.startswith("- ") or line.startswith("* "):
            if not in_list:
                body_lines.append("<ul>")
                in_list = True
            item = html.escape(line[2:])
            item = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", item)
            item = re.sub(r"`(.+?)`", r"<code>\1</code>", item)
            body_lines.append(f"<li>{item}</li>")
        elif re.match(r"!\[[^\]]*\]\(([^)]+)\)", line):
            m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", line)
            if m:
                body_lines.append(f'<figure><img src="{html.escape(m.group(2))}" alt="{html.escape(m.group(1))}" style="max-width:100%;border:1px solid #e2e8f0;border-radius:6px;"><figcaption>{html.escape(m.group(1))}</figcaption></figure>')
        else:
            esc = html.escape(line)
            esc = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", esc)
            esc = re.sub(r"`(.+?)`", r"<code>\1</code>", esc)
            body_lines.append(f"<p>{esc}</p>")

    close_blocks()
    body = "\n".join(body_lines)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; max-width: 900px; margin: 2rem auto; padding: 0 1.5rem; color: #1e293b; line-height: 1.6; }}
  h1 {{ color: #312e81; border-bottom: 2px solid #e0e7ff; padding-bottom: .4rem; }}
  h2 {{ color: #4338ca; margin-top: 2rem; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
  th, td {{ border: 1px solid #cbd5e1; padding: .5rem .75rem; text-align: left; }}
  th {{ background: #eef2ff; }}
  code {{ background: #f1f5f9; padding: .15rem .35rem; border-radius: 4px; font-size: .92em; }}
  figure {{ margin: 1.2rem 0; }}
  figcaption {{ color: #64748b; font-size: .9em; margin-top: .3rem; }}
</style>
</head>
<body>
{body}
</body>
</html>
"""
