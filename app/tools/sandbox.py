"""Sandboxed code runner.

By default (SANDBOX_MODE="docker") all generated scripts run inside a Docker container
with:
  - no network (--network none)
  - memory limit (2g)
  - CPU limit (2)
  - hard timeout (120s) + docker kill on expiry
  - data mounted read-only (/data:ro)
  - run folder mounted at /work
  - no API keys passed into the container

For environments without Docker Desktop (e.g., local unit tests or CI runners),
setting SANDBOX_MODE="local_unsafe" explicitly opts into a stripped-env subprocess
runner that rewrites /data and /work paths to the run directory. It never leaks
API keys or secrets into the child environment, and always records its mode.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Dict, Optional

from app.config import (
    SANDBOX_CPUS,
    SANDBOX_IMAGE,
    SANDBOX_MEMORY,
    SANDBOX_MODE,
    SANDBOX_TIMEOUT,
)


def is_docker_available() -> bool:
    """Return True if Docker CLI and daemon respond."""
    try:
        proc = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.returncode == 0
    except Exception:
        return False


def is_sandbox_image_built(image: str = SANDBOX_IMAGE) -> bool:
    """Return True if the sandbox Docker image exists locally."""
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _docker_mount_path(path: Path) -> str:
    """Convert a local Path (including Windows paths) into a Docker-friendly mount path."""
    return path.resolve().as_posix()


def _run_in_docker(
    run_dir: Path,
    data_dir: Path,
    script_name: str,
    timeout: int,
    image: str,
    memory: str,
    cpus: str,
) -> Dict[str, object]:
    """Execute script inside an isolated Docker container."""
    container_name = f"ds-{uuid.uuid4().hex[:8]}"
    cmd = [
        "docker",
        "run",
        "--rm",
        "--name",
        container_name,
        "--network",
        "none",
        "--memory",
        memory,
        "--cpus",
        str(cpus),
        "-v",
        f"{_docker_mount_path(data_dir)}:/data:ro",
        "-v",
        f"{_docker_mount_path(run_dir)}:/work",
        image,
        "python",
        f"/work/{script_name}",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {
            "ok": proc.returncode == 0,
            "stdout": (proc.stdout or "")[-4000:],
            "stderr": (proc.stderr or "")[-4000:],
            "mode": "docker",
            "returncode": proc.returncode,
        }
    except subprocess.TimeoutExpired:
        try:
            subprocess.run(["docker", "kill", container_name], capture_output=True, timeout=10)
        except Exception:
            pass
        return {
            "ok": False,
            "stdout": "",
            "stderr": f"TIMEOUT after {timeout}s",
            "mode": "docker",
            "returncode": -1,
        }
    except FileNotFoundError:
        return {
            "ok": False,
            "stdout": "",
            "stderr": "Docker executable not found. Start Docker Desktop or set SANDBOX_MODE=local_unsafe for local testing.",
            "mode": "docker",
            "returncode": -1,
        }


def _rewrite_paths_for_local(code: str, run_dir: Path, data_dir: Path) -> str:
    """Map container paths (/data, /work) to local filesystem paths for local dev mode."""
    work_posix = run_dir.resolve().as_posix()
    data_posix = data_dir.resolve().as_posix()
    # Replace /work and /data inside quoted string literals or simple paths
    code = re.sub(r"(?<![A-Za-z0-9_])/work(?=/|['\"])", work_posix, code)
    code = re.sub(r"(?<![A-Za-z0-9_])/data(?=/|['\"])", data_posix, code)
    return code


def _safe_local_env() -> Dict[str, str]:
    """Build a minimal environment with NO API keys or secrets."""
    allowed = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME", "USERPROFILE", "LOCALAPPDATA")
    env = {k: os.environ[k] for k in allowed if k in os.environ}
    env["PYTHONUTF8"] = "1"
    env["MPLBACKEND"] = "Agg"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _run_local_subprocess(
    run_dir: Path,
    data_dir: Path,
    script_name: str,
    timeout: int,
) -> Dict[str, object]:
    """Explicit opt-in local subprocess runner (stripped env, timeout enforced)."""
    script_path = run_dir / script_name
    if not script_path.exists():
        return {
            "ok": False,
            "stdout": "",
            "stderr": f"Script not found: {script_path}",
            "mode": "local_unsafe",
            "returncode": -1,
        }

    raw_code = script_path.read_text(encoding="utf-8")
    rewritten = _rewrite_paths_for_local(raw_code, run_dir, data_dir)
    exec_path = run_dir / f"_exec_{script_name}"
    exec_path.write_text(rewritten, encoding="utf-8")

    try:
        proc = subprocess.run(
            [sys.executable, str(exec_path)],
            cwd=str(run_dir),
            env=_safe_local_env(),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {
            "ok": proc.returncode == 0,
            "stdout": (proc.stdout or "")[-4000:],
            "stderr": (proc.stderr or "")[-4000:],
            "mode": "local_unsafe",
            "returncode": proc.returncode,
        }
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "stdout": "",
            "stderr": f"TIMEOUT after {timeout}s",
            "mode": "local_unsafe",
            "returncode": -1,
        }
    finally:
        try:
            exec_path.unlink(missing_ok=True)
        except Exception:
            pass


def run_in_sandbox(
    run_dir: str | Path,
    data_dir: str | Path,
    script_name: str,
    timeout: Optional[int] = None,
    mode: Optional[str] = None,
) -> Dict[str, object]:
    """Run a script located inside run_dir with data_dir mounted read-only.

    Returns dict: {"ok": bool, "stdout": str, "stderr": str, "mode": str, "returncode": int}.
    """
    run_path = Path(run_dir).resolve()
    data_path = Path(data_dir).resolve()
    effective_timeout = timeout if timeout is not None else SANDBOX_TIMEOUT
    effective_mode = (mode or SANDBOX_MODE).strip().lower()

    if effective_mode == "docker":
        return _run_in_docker(
            run_dir=run_path,
            data_dir=data_path,
            script_name=script_name,
            timeout=effective_timeout,
            image=SANDBOX_IMAGE,
            memory=SANDBOX_MEMORY,
            cpus=SANDBOX_CPUS,
        )
    if effective_mode == "local_unsafe":
        return _run_local_subprocess(
            run_dir=run_path,
            data_dir=data_path,
            script_name=script_name,
            timeout=effective_timeout,
        )
    return {
        "ok": False,
        "stdout": "",
        "stderr": f"Unknown SANDBOX_MODE={effective_mode!r}. Use 'docker' or 'local_unsafe'.",
        "mode": effective_mode,
        "returncode": -1,
    }
