"""FastAPI server exposing the Autonomous Data Science Agent (Part 11.2).

Endpoints:
  GET  /health
  GET  /runs
  POST /runs
  GET  /runs/{run_id}
  POST /runs/{run_id}/answer
  GET  /runs/{run_id}/report
  GET  /runs/{run_id}/artifacts/{name}
"""

from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse

from app.config import DEFAULT_SEED, MAX_CSV_SIZE_MB, PUBLIC_DEMO_MODE, RUNS_DIR
from app.graph import graph
from app.state import RunState
from app.tools.data import get_run_dirs, load_dataset, make_run_id
from app.tools.run_store import append_log, list_artifacts, load_state, read_logs, save_state
from app.tools.schemas import HumanAnswerRequest, RunStatusResponse

app = FastAPI(
    title="Autonomous Data Science Agent API",
    version="1.0.0",
    description="Multi-agent tabular ML pipeline with deterministic leakage checks.",
)


def _execute_graph_background(run_id: str, init_state: Dict[str, Any], resume_from_coder: bool = False) -> None:
    """Run (or resume) the LangGraph workflow in a background thread."""
    try:
        if resume_from_coder:
            # Resume cleanly from coder node after human approval
            from app.agents.coder import coder_node
            from app.agents.critic import critic_node
            from app.agents.planner import planner_node
            from app.agents.reporter import reporter_node
            from app.graph import (
                MAX_FIXES,
                MAX_REPLANS,
                advance_step_node,
                advance_to_modeling_node,
                ask_human_node,
                prepare_replan_node,
                route_after_critic,
                route_after_safety,
                route_after_sandbox,
                safety_node,
                sandbox_node,
            )

            st: Dict[str, Any] = dict(init_state)
            st["status"] = "running"
            save_state(run_id, st)

            # Bounded execution loop matching graph edges
            for _ in range(40):
                st.update(coder_node(st))  # type: ignore[arg-type]
                st.update(safety_node(st))  # type: ignore[arg-type]
                r_safe = route_after_safety(st)  # type: ignore[arg-type]
                if r_safe == "fix":
                    save_state(run_id, st)
                    continue
                if r_safe == "ask_human":
                    st.update(ask_human_node(st))  # type: ignore[arg-type]
                    break

                st.update(sandbox_node(st))  # type: ignore[arg-type]
                r_sb = route_after_sandbox(st)  # type: ignore[arg-type]
                if r_sb == "fix":
                    save_state(run_id, st)
                    continue
                if r_sb == "next_step":
                    st.update(advance_step_node(st))  # type: ignore[arg-type]
                    save_state(run_id, st)
                    continue
                if r_sb == "start_modeling":
                    st.update(advance_to_modeling_node(st))  # type: ignore[arg-type]
                    save_state(run_id, st)
                    continue
                if r_sb == "ask_human":
                    st.update(ask_human_node(st))  # type: ignore[arg-type]
                    break
                if r_sb == "to_critic":
                    st.update(critic_node(st))  # type: ignore[arg-type]
                    r_cr = route_after_critic(st)  # type: ignore[arg-type]
                    if r_cr == "replan":
                        st.update(prepare_replan_node(st))  # type: ignore[arg-type]
                        st.update(planner_node(st))  # type: ignore[arg-type]
                        save_state(run_id, st)
                        continue
                    if r_cr == "ask_human":
                        st.update(ask_human_node(st))  # type: ignore[arg-type]
                        break
                    st.update(reporter_node(st))  # type: ignore[arg-type]
                    break
            save_state(run_id, st)
            return

        final_state = graph.invoke(init_state, config={"recursion_limit": 60})
        save_state(run_id, dict(final_state))
    except Exception as exc:
        err_state = load_state(run_id)
        err_state["status"] = "failed"
        err_state["error_message"] = str(exc)
        save_state(run_id, err_state)
        append_log(run_id, f"RUN FAILED: {exc}")


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "public_demo_mode": PUBLIC_DEMO_MODE}


@app.get("/runs")
def list_runs() -> List[Dict[str, Any]]:
    if not RUNS_DIR.exists():
        return []
    items: List[Dict[str, Any]] = []
    for p in sorted(RUNS_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True):
        if not p.is_dir():
            continue
        st = load_state(p.name)
        if not st:
            continue
        mr = st.get("model_results") or {}
        items.append(
            {
                "run_id": p.name,
                "status": st.get("status", "unknown"),
                "goal": st.get("goal", ""),
                "best_model": mr.get("best_model"),
                "best_score": mr.get("best_test_score"),
                "metric": mr.get("metric"),
                "critic_verdict": (st.get("critic_report") or {}).get("verdict"),
            }
        )
    return items[:50]


@app.post("/runs")
async def create_run(
    file: UploadFile = File(...),
    goal: str = Form(...),
    metric: str = Form("auto"),
    critic_enabled: bool = Form(True),
    auto_approve: bool = Form(False),
    seed: int = Form(DEFAULT_SEED),
) -> Dict[str, Any]:
    if PUBLIC_DEMO_MODE:
        raise HTTPException(
            status_code=403,
            detail="Live CSV uploads and code execution are disabled in PUBLIC_DEMO_MODE for safety.",
        )

    filename = file.filename or "upload.csv"
    if not filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only .csv files are accepted.")

    rid = make_run_id()
    dirs = get_run_dirs(rid)
    dirs["data_dir"].mkdir(parents=True, exist_ok=True)
    dirs["work_dir"].mkdir(parents=True, exist_ok=True)
    temp_path = dirs["root"] / filename

    # Stream upload with hard size cap
    max_bytes = int(MAX_CSV_SIZE_MB * 1024 * 1024)
    total = 0
    with open(temp_path, "wb") as out:
        while True:
            chunk = await file.read(65536)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                out.close()
                shutil.rmtree(dirs["root"], ignore_errors=True)
                raise HTTPException(status_code=413, detail=f"CSV exceeds {MAX_CSV_SIZE_MB:.0f} MB limit.")
            out.write(chunk)

    try:
        meta = load_dataset(temp_path, run_id=rid, seed=seed)
    except Exception as exc:
        shutil.rmtree(dirs["root"], ignore_errors=True)
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        temp_path.unlink(missing_ok=True)

    init_state: Dict[str, Any] = {
        "run_id": rid,
        "goal": goal,
        "csv_path": meta["csv_path"],
        "requested_metric": metric,
        "seed": seed,
        "data_hash": meta["data_hash"],
        "critic_enabled": critic_enabled,
        "auto_approve": auto_approve,
        "current_stage": "prepare",
        "current_step": 0,
        "code_history": [],
        "fix_count": 0,
        "replan_count": 0,
        "llm_calls": 0,
        "tokens_in": 0,
        "tokens_out": 0,
        "cost_so_far": 0.0,
        "started_at": time.time(),
        "status": "running",
        "needs_human": False,
        "dropped_columns": [],
    }
    save_state(rid, init_state)
    append_log(rid, f"Run queued: {filename} ({meta['rows']}x{meta['cols']}), hash={meta['data_hash'][:12]}")

    thread = threading.Thread(target=_execute_graph_background, args=(rid, init_state, False), daemon=True)
    thread.start()

    return {"run_id": rid, "status": "running", "data_hash": meta["data_hash"], "seed": seed}


@app.get("/runs/{run_id}", response_model=RunStatusResponse)
def get_run(run_id: str) -> RunStatusResponse:
    st = load_state(run_id)
    if not st:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    mr = st.get("model_results") or {}
    critic = st.get("critic_report") or {}
    return RunStatusResponse(
        run_id=run_id,
        status=st.get("status", "unknown"),
        log_lines=read_logs(run_id),
        pending_question=st.get("human_question") if st.get("needs_human") else None,
        needs_human=bool(st.get("needs_human", False)),
        seed=st.get("seed"),
        data_hash=st.get("data_hash"),
        cost_so_far=float(st.get("cost_so_far", 0.0)),
        elapsed_seconds=float(st.get("elapsed_seconds", 0.0)),
        critic_verdict=critic.get("verdict"),
        best_model=mr.get("best_model"),
        best_score=mr.get("best_test_score"),
        metric=mr.get("metric"),
        model_results=mr or None,
        error_message=st.get("error_message") or None,
        artifacts=list_artifacts(run_id),
    )


@app.post("/runs/{run_id}/answer")
def answer_run(run_id: str, payload: HumanAnswerRequest) -> Dict[str, Any]:
    st = load_state(run_id)
    if not st:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    if not st.get("needs_human"):
        raise HTTPException(status_code=400, detail="This run is not waiting for human input.")

    answer = payload.answer.strip().lower()
    approved = answer in ("yes", "y", "approve", "ok", "true")
    st["needs_human"] = False
    st["human_question"] = ""
    st["human_answer"] = ""
    st["approved_drop_columns"] = approved
    st["fix_count"] = 0
    st["status"] = "running"
    save_state(run_id, st)
    append_log(run_id, f"Human answered '{payload.answer}' (approved_drop_columns={approved}). Resuming...")

    thread = threading.Thread(target=_execute_graph_background, args=(run_id, st, True), daemon=True)
    thread.start()
    return {"run_id": run_id, "status": "running", "approved_drop_columns": approved}


@app.get("/runs/{run_id}/report")
def get_report(run_id: str, format: str = Query("md", pattern="^(md|html)$")):
    dirs = get_run_dirs(run_id)
    filename = "report.html" if format == "html" else "report.md"
    path = dirs["work_dir"] / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"{filename} not ready for run '{run_id}'.")
    if format == "html":
        return FileResponse(path, media_type="text/html", filename=filename)
    return PlainTextResponse(path.read_text(encoding="utf-8"), media_type="text/markdown")


@app.get("/runs/{run_id}/artifacts/{name}")
def get_artifact(run_id: str, name: str):
    # Prevent path traversal
    safe_name = Path(name).name
    if safe_name != name:
        raise HTTPException(status_code=400, detail="Invalid artifact filename.")
    path = get_run_dirs(run_id)["work_dir"] / safe_name
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail=f"Artifact '{safe_name}' not found for run '{run_id}'.")
    return FileResponse(path, filename=safe_name)
