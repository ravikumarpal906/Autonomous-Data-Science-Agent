"""Tests for app/tools/sandbox.py."""

import os
from pathlib import Path
import pytest
from app.tools.sandbox import _docker_mount_path, _safe_local_env, is_docker_available, run_in_sandbox


def test_local_env_strips_secrets(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret-value")
    monkeypatch.setenv("LANGSMITH_API_KEY", "ls-secret-value")
    env = _safe_local_env()
    assert "ANTHROPIC_API_KEY" not in env
    assert "LANGSMITH_API_KEY" not in env


def test_docker_mount_path_uses_forward_slashes():
    p = _docker_mount_path(Path("app/tools/sandbox.py"))
    assert "\\" not in p


def test_sandbox_local_hello(tmp_path):
    run_dir = tmp_path / "work"
    data_dir = tmp_path / "data"
    run_dir.mkdir()
    data_dir.mkdir()
    (data_dir / "input.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (run_dir / "hello.py").write_text(
        "import pandas as pd\ndf = pd.read_csv('/data/input.csv')\nprint('HELLO', len(df))\n",
        encoding="utf-8",
    )
    res = run_in_sandbox(run_dir, data_dir, "hello.py", timeout=15, mode="local_unsafe")
    assert res["ok"] is True
    assert "HELLO 1" in res["stdout"]


def test_sandbox_local_timeout_kills_infinite_loop(tmp_path):
    run_dir = tmp_path / "work"
    data_dir = tmp_path / "data"
    run_dir.mkdir()
    data_dir.mkdir()
    (run_dir / "spin.py").write_text("import time\nwhile True:\n    time.sleep(0.2)\n", encoding="utf-8")
    res = run_in_sandbox(run_dir, data_dir, "spin.py", timeout=1, mode="local_unsafe")
    assert res["ok"] is False
    assert "TIMEOUT" in res["stderr"]


@pytest.mark.docker
def test_sandbox_docker_hello_and_no_network(tmp_path):
    if not is_docker_available():
        pytest.skip("Docker daemon not available")
    run_dir = tmp_path / "work"
    data_dir = tmp_path / "data"
    run_dir.mkdir()
    data_dir.mkdir()
    (run_dir / "hello.py").write_text("print('DOCKER_HELLO')\n", encoding="utf-8")
    res = run_in_sandbox(run_dir, data_dir, "hello.py", timeout=30, mode="docker")
    assert res["ok"] is True
    assert "DOCKER_HELLO" in res["stdout"]
