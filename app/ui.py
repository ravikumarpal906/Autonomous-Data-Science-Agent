"""Streamlit web UI for the Autonomous Data Science Agent (Part 11.1).

Run with:
    streamlit run app/ui.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Dict

# Ensure project root is on sys.path when invoked via `streamlit run app/ui.py`
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pandas as pd
import requests
import streamlit as st

from app.config import API_URL, MAX_CSV_SIZE_MB, PUBLIC_DEMO_MODE

st.set_page_config(page_title="Autonomous Data Science Agent", page_icon="🧪", layout="wide")

st.title("Autonomous Data Science Agent")
st.caption("Upload a CSV, state your goal in plain English, and let 6 specialized agents clean, model, check for data leakage, and report.")

if PUBLIC_DEMO_MODE:
    st.info("Live code execution is disabled on this public demo for safety. Browse saved example runs below.")

with st.sidebar:
    st.header("Run History")
    try:
        r = requests.get(f"{API_URL}/runs", timeout=3)
        runs = r.json() if r.ok else []
    except Exception:
        runs = []
        st.warning(f"FastAPI backend not reachable at {API_URL}. Start it with: `uvicorn app.api:app --port 8000`")

    if runs:
        options = {
            f"{item['run_id']} ({item['status']} | {item.get('critic_verdict') or '-'})": item["run_id"]
            for item in runs
        }
        chosen = st.selectbox("Open a previous run", ["(new run)"] + list(options.keys()))
        if chosen != "(new run)":
            st.session_state["active_run_id"] = options[chosen]
    else:
        st.write("No runs yet.")

col_left, col_right = st.columns([2, 1])

with col_left:
    uploaded = st.file_uploader(
        f"1. Upload CSV file (max {MAX_CSV_SIZE_MB:.0f} MB)",
        type=["csv"],
        disabled=PUBLIC_DEMO_MODE,
    )
    goal = st.text_input(
        "2. Goal in plain English",
        value="Predict the target column accurately and check for data leakage.",
        disabled=PUBLIC_DEMO_MODE,
    )

with col_right:
    metric = st.selectbox(
        "3. Metric",
        ["auto", "roc_auc", "f1", "accuracy", "rmse", "mae", "r2"],
        index=0,
        disabled=PUBLIC_DEMO_MODE,
    )
    critic_enabled = st.checkbox("Enable Critic (leakage checks)", value=True, disabled=PUBLIC_DEMO_MODE)
    auto_approve = st.checkbox("Auto-approve dropping ID columns", value=False, disabled=PUBLIC_DEMO_MODE)

start_clicked = st.button("Start Run", type="primary", disabled=PUBLIC_DEMO_MODE or uploaded is None)

if start_clicked and uploaded is not None:
    files = {"file": (uploaded.name, uploaded.getvalue(), "text/csv")}
    data = {
        "goal": goal,
        "metric": metric,
        "critic_enabled": str(critic_enabled).lower(),
        "auto_approve": str(auto_approve).lower(),
    }
    try:
        resp = requests.post(f"{API_URL}/runs", files=files, data=data, timeout=30)
        if resp.ok:
            st.session_state["active_run_id"] = resp.json()["run_id"]
            st.rerun()
        else:
            st.error(f"Could not start run: {resp.text}")
    except Exception as exc:
        st.error(f"Backend error: {exc}")

active_run_id = st.session_state.get("active_run_id")

if active_run_id:
    st.divider()
    st.subheader(f"Run: `{active_run_id}`")

    try:
        status_resp = requests.get(f"{API_URL}/runs/{active_run_id}", timeout=5)
        if not status_resp.ok:
            st.error(f"Failed to load run status: {status_resp.text}")
            st.stop()
        info: Dict[str, Any] = status_resp.json()
    except Exception as exc:
        st.error(f"Error contacting backend: {exc}")
        st.stop()

    # Run details box (Part 11.1 item 8)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Status", str(info.get("status", "")).upper())
    m2.metric("Critic", str(info.get("critic_verdict") or "pending"))
    m3.metric("Seed", str(info.get("seed", "-")))
    m4.metric("Cost (USD)", f"${float(info.get('cost_so_far', 0.0)):.4f}")
    m5.metric("Time (s)", f"{float(info.get('elapsed_seconds', 0.0)):.1f}")
    st.caption(f"Data SHA-256: `{info.get('data_hash', '')}`")

    # Human approval area (Part 11.1 item 6)
    if info.get("needs_human") and info.get("pending_question"):
        st.warning(f"**Approval needed:** {info['pending_question']}")
        b1, b2, _ = st.columns([1, 1, 6])
        if b1.button("Yes, allow"):
            requests.post(f"{API_URL}/runs/{active_run_id}/answer", json={"answer": "yes"}, timeout=10)
            st.rerun()
        if b2.button("No, keep columns"):
            requests.post(f"{API_URL}/runs/{active_run_id}/answer", json={"answer": "no"}, timeout=10)
            st.rerun()

    # Live log area (Part 11.1 item 5)
    with st.expander("Live Agent Log", expanded=info.get("status") != "completed"):
        logs = info.get("log_lines", [])
        st.code("\n".join(logs) if logs else "Waiting for log lines...", language="text")

    if info.get("status") == "failed":
        st.error(f"Run failed: {info.get('error_message')}")

    # Results area (Part 11.1 item 7)
    if info.get("status") == "completed":
        mr = info.get("model_results") or {}
        if mr.get("table"):
            st.subheader("Model Comparison")
            st.dataframe(pd.DataFrame(mr["table"]), use_container_width=True)

        c1, c2 = st.columns(2)
        artifacts = set(info.get("artifacts", []))
        if "model_comparison.png" in artifacts:
            img = requests.get(f"{API_URL}/runs/{active_run_id}/artifacts/model_comparison.png", timeout=10)
            if img.ok:
                c1.image(img.content, caption="Model Comparison Chart")
        if "shap_summary.png" in artifacts:
            img = requests.get(f"{API_URL}/runs/{active_run_id}/artifacts/shap_summary.png", timeout=10)
            if img.ok:
                c2.image(img.content, caption="SHAP Feature Importance")

        st.subheader("Downloads")
        d1, d2, d3, d4 = st.columns(4)
        rep_md = requests.get(f"{API_URL}/runs/{active_run_id}/report?format=md", timeout=10)
        if rep_md.ok:
            d1.download_button("Download report.md", rep_md.content, file_name=f"{active_run_id}_report.md")
        rep_html = requests.get(f"{API_URL}/runs/{active_run_id}/report?format=html", timeout=10)
        if rep_html.ok:
            d2.download_button("Download report.html", rep_html.content, file_name=f"{active_run_id}_report.html")
        if "best_model.joblib" in artifacts:
            mod_bytes = requests.get(f"{API_URL}/runs/{active_run_id}/artifacts/best_model.joblib", timeout=20)
            if mod_bytes.ok:
                d3.download_button("Download best_model.joblib", mod_bytes.content, file_name=f"{active_run_id}_model.joblib")
        py_files = sorted(a for a in artifacts if a.endswith(".py") and "model" in a)
        if py_files:
            code_bytes = requests.get(f"{API_URL}/runs/{active_run_id}/artifacts/{py_files[-1]}", timeout=10)
            if code_bytes.ok:
                d4.download_button("Download modeling script", code_bytes.content, file_name=py_files[-1])

        if rep_md.ok:
            st.subheader("Final Report")
            st.markdown(rep_md.text)

    if info.get("status") == "running":
        time.sleep(1.5)
        st.rerun()
