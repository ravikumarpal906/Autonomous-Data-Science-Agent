"""End-to-end integration test proving Critic catches a planted leak and triggers re-plan."""

import os
import numpy as np
import pandas as pd
import pytest

from app import config
from app.graph import run_pipeline
from app.tools import sandbox


@pytest.mark.slow
def test_e2e_catches_planted_leak_and_replans(tmp_path, monkeypatch):
    # Force local runner and mock LLM inside this offline E2E test
    monkeypatch.setattr(sandbox, "SANDBOX_MODE", "local_unsafe")
    monkeypatch.setattr(config, "LLM_PROVIDER", "mock")
    os.environ["SANDBOX_MODE"] = "local_unsafe"

    rng = np.random.default_rng(42)
    n = 200
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    prob = 1.0 / (1.0 + np.exp(-(x1 * 1.1 - x2 * 0.7)))
    y = (rng.random(n) < prob).astype(int)
    df = pd.DataFrame(
        {
            "CustomerId": np.arange(1, n + 1),
            "x1": x1,
            "x2": x2,
            "innocent_leak": y,  # planted exact copy with innocent name!
            "Churn": y,
        }
    )
    csv_path = tmp_path / "poisoned.csv"
    df.to_csv(csv_path, index=False)

    final_state = run_pipeline(
        csv_path=str(csv_path),
        goal="Predict customer Churn",
        requested_metric="roc_auc",
        seed=42,
        critic_enabled=True,
        auto_approve=True,
    )

    assert final_state["status"] == "completed"
    assert final_state["replan_count"] >= 1
    assert "innocent_leak" in final_state["dropped_columns"]
    assert final_state["critic_report"]["verdict"] in ("PASS", "WARN")
    assert final_state["number_check"]["ok"] is True
    assert 0.55 <= final_state["model_results"]["best_test_score"] <= 0.95
