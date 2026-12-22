"""Planted-leakage experiment (Part 10.3 — headline result).

Takes 6 datasets and injects 5 types of cheating leaks:
  1. copy           - exact copy of the target
  2. noisy_copy     - target plus small random noise
  3. future_column  - column named 'outcome_status' derived from target
  4. id_leak        - ID column sorted by the target
  5. duplicate_leak - identical rows duplicated across train/test split

Runs the FULL agent graph WITH Critic ON vs WITH Critic OFF, records whether each
leak was caught/removed and compares reported scores honestly.

Usage:
    python -m benchmark.planted_leakage
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from app.config import DATASETS_DIR, PROJECT_ROOT, RESULTS_DIR
from app.graph import run_pipeline
from benchmark.prepare_datasets import build_all_datasets

SEED = 42


def inject_leak(df: pd.DataFrame, target: str, task_type: str, leak_type: str, seed: int = SEED) -> tuple[pd.DataFrame, str | None]:
    """Return a poisoned copy of df and the name of the planted leaking column (or None for duplicate_leak)."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    y = out[target]

    if leak_type == "copy":
        col = "proxy_signal_a"  # deliberately innocent name so name-checks alone cannot catch it!
        out[col] = y
        return out, col

    if leak_type == "noisy_copy":
        col = "feature_z_score"  # innocent name
        if task_type == "classification":
            y_num = pd.to_numeric(y, errors="coerce").fillna(0).to_numpy(dtype=float)
            flip = rng.random(len(out)) < 0.02
            noisy = np.where(flip, 1.0 - y_num, y_num)
            out[col] = noisy
        else:
            y_num = pd.to_numeric(y, errors="coerce").fillna(0).to_numpy(dtype=float)
            std = float(np.std(y_num)) or 1.0
            out[col] = y_num + rng.normal(0, std * 0.03, size=len(out))
        return out, col

    if leak_type == "future_column":
        col = "outcome_status"
        if task_type == "classification":
            out[col] = np.where(y == y.mode().iloc[0], "retained_ok", "closed_after")
        else:
            med = float(pd.to_numeric(y, errors="coerce").median())
            out[col] = np.where(pd.to_numeric(y, errors="coerce") >= med, "high_outcome", "low_outcome")
        return out, col

    if leak_type == "id_leak":
        col = "record_id"
        order = np.argsort(pd.to_numeric(y, errors="coerce").fillna(0).to_numpy(), kind="mergesort")
        rank = np.empty(len(out), dtype=int)
        rank[order] = np.arange(1, len(out) + 1)
        out[col] = rank
        return out, col

    if leak_type == "duplicate_leak":
        # Duplicate 40% of rows so random 80/20 split shares identical rows across train and test
        dup_sample = out.sample(frac=0.4, random_state=seed)
        out = pd.concat([out, dup_sample], ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
        return out, None

    raise ValueError(f"Unknown leak_type: {leak_type}")


def plot_planted_leakage(summary_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = np.arange(len(summary_df))
    w = 0.35
    ax.bar(x - w / 2, summary_df["with_critic_pct"], width=w, label="With Critic", color="#16a34a")
    ax.bar(x + w / 2, summary_df["without_critic_pct"], width=w, label="Without Critic", color="#dc2626")
    ax.set_xticks(x)
    ax.set_xticklabels(summary_df["leak_type"])
    ax.set_ylabel("Leak Caught Rate (%)")
    ax.set_ylim(0, 115)
    ax.set_title("Planted-Leakage Experiment: Catch Rate With vs Without Critic")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def run_planted_leakage_experiment() -> pd.DataFrame:
    manifest_path = DATASETS_DIR / "manifest.json"
    if not manifest_path.exists():
        build_all_datasets(download=False)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Pick 6 diverse datasets (4 classification + 2 regression)
    chosen_names = {"titanic", "telco_churn", "adult_income", "pima_diabetes", "california_housing", "bike_sharing"}
    chosen = [m for m in manifest if m["name"] in chosen_names]
    leak_types = ["copy", "noisy_copy", "future_column", "id_leak", "duplicate_leak"]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="ds_leak_") as tmp:
        tmp_dir = Path(tmp)
        for item in chosen:
            base_df = pd.read_csv(PROJECT_ROOT / item["path"])
            target = item["target"]
            task = item["task_type"]
            metric = item["metric"]

            for lt in leak_types:
                poisoned_df, leak_col = inject_leak(base_df, target, task, lt, seed=SEED)
                p_csv = tmp_dir / f"{item['name']}_{lt}.csv"
                poisoned_df.to_csv(p_csv, index=False)

                # Run WITH Critic
                st_on = run_pipeline(
                    csv_path=str(p_csv),
                    goal=item["goal"],
                    requested_metric=metric,
                    seed=SEED,
                    critic_enabled=True,
                    auto_approve=True,
                    target_column=target,
                )
                dropped_on = set(st_on.get("dropped_columns") or [])
                replans_on = int(st_on.get("replan_count", 0))
                score_on = (st_on.get("model_results") or {}).get("best_test_score")
                verdict_on = (st_on.get("critic_report") or {}).get("verdict", "")

                if leak_col is not None:
                    caught_on = (leak_col in dropped_on) or (verdict_on == "FAIL")
                else:
                    # Duplicate leak: caught if Critic triggered re-plan (which deduped before split)
                    caught_on = replans_on > 0

                # Run WITHOUT Critic (ablation control)
                st_off = run_pipeline(
                    csv_path=str(p_csv),
                    goal=item["goal"],
                    requested_metric=metric,
                    seed=SEED,
                    critic_enabled=False,
                    auto_approve=True,
                    target_column=target,
                )
                dropped_off = set(st_off.get("dropped_columns") or [])
                score_off = (st_off.get("model_results") or {}).get("best_test_score")

                if leak_col is not None:
                    caught_off = leak_col in dropped_off
                else:
                    caught_off = False

                rows.append(
                    {
                        "dataset": item["name"],
                        "task_type": task,
                        "leak_type": lt,
                        "leak_column": leak_col or "(duplicate_rows)",
                        "caught_with_critic": bool(caught_on),
                        "caught_without_critic": bool(caught_off),
                        "score_with_critic": score_on,
                        "score_without_critic": score_off,
                        "replans_with_critic": replans_on,
                        "critic_verdict_final": verdict_on,
                    }
                )
                print(
                    f"[{item['name']} | {lt}] with_critic={'CAUGHT' if caught_on else 'MISSED'} "
                    f"(score={score_on}, replans={replans_on}) | without_critic={'CAUGHT' if caught_off else 'MISSED'} (score={score_off})"
                )

    detail_df = pd.DataFrame(rows)
    detail_df.to_csv(RESULTS_DIR / "planted_leakage_results.csv", index=False)

    summary_rows = []
    for lt in leak_types:
        sub = detail_df[detail_df["leak_type"] == lt]
        total = len(sub)
        wc = int(sub["caught_with_critic"].sum())
        wo = int(sub["caught_without_critic"].sum())
        summary_rows.append(
            {
                "leak_type": lt,
                "caught_with_critic": f"{wc} / {total}",
                "caught_without_critic": f"{wo} / {total}",
                "with_critic_pct": round((wc / total) * 100.0, 1) if total else 0.0,
                "without_critic_pct": round((wo / total) * 100.0, 1) if total else 0.0,
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(RESULTS_DIR / "planted_leakage_summary.csv", index=False)
    plot_planted_leakage(summary_df, RESULTS_DIR / "planted_leakage_chart.png")

    print("\n=== Planted-Leakage Summary ===")
    print(summary_df[["leak_type", "caught_with_critic", "caught_without_critic"]].to_string(index=False))
    return detail_df


if __name__ == "__main__":
    run_planted_leakage_experiment()
