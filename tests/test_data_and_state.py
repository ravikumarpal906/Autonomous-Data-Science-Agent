"""Tests for dataset loading, SHA-256 hashing, size checks, and Titanic profiling."""

import numpy as np
import pandas as pd
import pytest
from app.tools.data import compute_file_hash, load_dataset, profile_dataframe


def test_same_csv_always_same_hash(tmp_path):
    csv1 = tmp_path / "a.csv"
    csv2 = tmp_path / "b.csv"
    content = "x,y\n1,0\n2,1\n3,0\n"
    csv1.write_text(content, encoding="utf-8")
    csv2.write_text(content, encoding="utf-8")
    assert compute_file_hash(csv1) == compute_file_hash(csv2)

    meta = load_dataset(csv1, run_id="test_hash_1", base_dir=tmp_path / "runs")
    assert meta["data_hash"] == compute_file_hash(csv1)
    assert meta["rows"] == 3
    assert meta["cols"] == 2


def test_rejects_oversized_csv(tmp_path):
    csv = tmp_path / "big.csv"
    csv.write_text("x,y\n" + "1,2\n" * 2000, encoding="utf-8")
    with pytest.raises(ValueError, match="size limit"):
        load_dataset(csv, max_size_mb=0.001, base_dir=tmp_path / "runs")


def test_profiler_finds_titanic_issues():
    df = pd.DataFrame(
        {
            "PassengerId": np.arange(1, 51),
            "Age": [np.nan if i % 5 == 0 else 25.0 + i for i in range(50)],
            "Sex": ["male" if i % 2 == 0 else "female" for i in range(50)],
            "ConstCol": ["same"] * 50,
            "Survived": [i % 2 for i in range(50)],
        }
    )
    profile = profile_dataframe(df, goal="Predict who survived on Titanic")
    assert profile["target_column"] == "Survived"
    assert profile["task_type"] == "classification"
    assert "Age" in profile["missing_columns"]
    assert "PassengerId" in profile["id_columns"]
    assert "ConstCol" in profile["constant_columns"]
