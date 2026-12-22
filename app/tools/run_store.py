"""Run directory storage for logs, state snapshots, and human-in-the-loop answers."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import RUNS_DIR

_LOCK = threading.Lock()


def run_root(run_id: str, base_dir: Optional[Path] = None) -> Path:
    return (base_dir or RUNS_DIR) / run_id


def append_log(run_id: str, message: str, base_dir: Optional[Path] = None) -> str:
    """Append a timestamped line to runs/<run_id>/events.log."""
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {message}"
    root = run_root(run_id, base_dir)
    root.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        with open(root / "events.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return line


def read_logs(run_id: str, base_dir: Optional[Path] = None) -> List[str]:
    log_path = run_root(run_id, base_dir) / "events.log"
    if not log_path.exists():
        return []
    return [line for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def save_state(run_id: str, state: Dict[str, Any], base_dir: Optional[Path] = None) -> Path:
    root = run_root(run_id, base_dir)
    root.mkdir(parents=True, exist_ok=True)
    out = root / "state.json"
    with _LOCK:
        out.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    return out


def load_state(run_id: str, base_dir: Optional[Path] = None) -> Dict[str, Any]:
    path = run_root(run_id, base_dir) / "state.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def list_artifacts(run_id: str, base_dir: Optional[Path] = None) -> List[str]:
    work = run_root(run_id, base_dir) / "work"
    if not work.exists():
        return []
    return sorted(p.name for p in work.iterdir() if p.is_file())
