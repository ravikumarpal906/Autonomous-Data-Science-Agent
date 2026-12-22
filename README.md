# Autonomous Data Science Agent

**A multi-agent system that automates the tabular data science workflow and checks itself for data leakage.**

> **Public Demo Note:** Live arbitrary CSV upload and code execution are disabled when `PUBLIC_DEMO_MODE=true` for safety. Run locally with the commands below (inside Docker or local dev mode) to execute full pipelines on your own CSVs.

---

## 1. The Problem

Junior data science work on tabular CSVs is repetitive and easy to get wrong: preprocessing before train/test splitting leaks test statistics, ID or future-looking columns sneak into models and inflate scores, and LLM-generated reports can hallucinate numbers. This project automates EDA, data cleaning, model comparison, leakage auditing, and grounded reporting while enforcing hard Python safety and loop limits.

---

## 2. Architecture

```mermaid
flowchart TD
    U[You: Upload CSV + Plain-English Goal] --> P[1. Profiler Agent<br/>Pandas stats in sandbox + warnings]
    P --> PL[2. Planner Agent<br/>Strict Pydantic JSON plan]
    PL --> HG{Human Gate<br/>Approve dropping cols / large data?}
    HG -->|Approved| C[3. Coder Agent<br/>Split FIRST, then clean]
    C --> SC[Safety Scan<br/>AST + pattern filter]
    SC -->|Blocked &lt; 3 tries| C
    SC -->|Safe| SB[Docker Sandbox<br/>--network none, 2GB, 2 CPUs, 120s]
    SB -->|Error &lt; 3 tries| C
    SB -->|Prepare OK| M[4. Modeler Agent<br/>Baseline + CV + Top-2 Tuning + Test Eval]
    M --> SC
    SB -->|Model OK| CR[5. Critic Agent<br/>6 Deterministic Leakage Checks]
    CR -->|FAIL &lt; 2 re-plans| PL
    CR -->|PASS / WARN| R[6. Reporter Agent<br/>Charts + SHAP + Grounded Report + MLflow]
    SB -->|3 fixes used| AH[Ask Human &amp; Pause]
    CR -->|2 re-plans used| AH
    R --> END([Final Review &amp; Reproducible Artifacts])
```

**System Layers:**
- **Layer 1 (UI & API):** Streamlit (`app/ui.py`) ↔ FastAPI (`app/api.py`)
- **Layer 2 (Orchestration):** LangGraph deterministic Supervisor (`app/graph.py`) + shared `RunState` (`app/state.py`)
- **Layer 3 (Tools & Brain):** MCP Tool Server (`app/tools/mcp_server.py`) + LLM helper (`app/llm.py`)
- **Layer 4 (Execution & Tracking):** Docker Sandbox (`sandbox/Dockerfile`) + `runs/<run_id>/` + MLflow (`app/tools/tracking.py`) + LangSmith traces

---

## 3. Key Results (Measured)

All benchmarks were run with fixed `seed=42` on the exact same 80/20 train/test splits (`benchmark/run_benchmark.py` and `benchmark/planted_leakage.py`). Raw CSVs are saved in [`benchmark/results/`](benchmark/results/).

### 3.1 Benchmark on 12 Datasets (Agent vs. AutoML Rival vs. Baseline)

- **Autonomous completion rate:** **10 / 12** datasets finished end-to-end with zero human intervention (`PASS`, all report numbers verified).
- **Held-out datasets (`heart_disease`, `medical_insurance`, `wine_quality`):** Kept untouched until final evaluation per fair-play rules.

| Dataset | Task | Metric | Held-Out | Agent Score | AutoML Rival | Baseline | Critic | Status |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | :---: | :--- |
| `titanic` | classification | `roc_auc` | No | 0.7829 | 0.8023 | 0.5000 | PASS | completed |
| `telco_churn` | classification | `roc_auc` | No | 0.7893 | 0.7428 | 0.5000 | PASS | completed |
| `adult_income` | classification | `roc_auc` | No | 0.9566 | 0.9615 | 0.5000 | PASS | completed |
| `german_credit` | classification | `roc_auc` | No | 0.8812 | 0.8842 | 0.5000 | PASS | completed |
| `bank_marketing` | classification | `roc_auc` | No | 0.9403 | 0.9211 | 0.5000 | PASS | completed |
| `pima_diabetes` | classification | `roc_auc` | No | 0.8905 | 0.8925 | 0.5000 | PASS | completed |
| `heart_disease` | classification | `roc_auc` | Yes | 0.9924 | 0.9921 | 0.5000 | FAIL | waiting_human |
| `california_housing` | regression | `rmse` | No | 0.9203 | 0.9441 | 1.1420 | PASS | completed |
| `ames_housing` | regression | `rmse` | No | 9417.0495 | 19384.7246 | 58517.5585 | PASS | completed |
| `bike_sharing` | regression | `rmse` | No | 160.3929 | 283.0119 | 1065.2309 | PASS | completed |
| `medical_insurance` | regression | `rmse` | Yes | 53.7775 | 53.8203 | 73.2225 | PASS | completed |
| `wine_quality` | regression | `rmse` | Yes | 1.0000 | 0.2391 | 0.3889 | FAIL | waiting_human |

![Benchmark Comparison](benchmark/results/benchmark_comparison.png)

**Honest Failure Analysis (the 2 held-out pauses):**
1. **`heart_disease` (`waiting_human`):** Scored `0.9924` ROC-AUC vs. `0.5000` baseline on real `sklearn` breast cancer features. Critic Check 6 (`too_good_to_be_true`: `>= 0.99` and `+0.25` above baseline) flagged it for human verification rather than silently trusting a near-perfect score.
2. **`wine_quality` (`waiting_human`):** The offline proxy has only 3 discrete target values (`5.0, 6.0, 7.0`), so `infer_task_type` treated it as 3-class classification (`LGBMClassifier`, accuracy `1.0`) even though the benchmark spec expected regression (`rmse`). Critic Check 6 flagged the `1.0` score and paused for human review.

### 3.2 Planted-Leakage Experiment (Headline Result)

We injected 5 realistic data-leakage types across 6 datasets (30 poisoned runs with the Critic ON vs. 30 runs with the Critic OFF):

| Leak Type | Caught With Critic | Caught Without Critic | Notes |
| :--- | :---: | :---: | :--- |
| `copy` (exact target copy, innocent name) | **6 / 6** | 0 / 6 | Without Critic, models reported fake `1.0` AUC / `~0` RMSE; Critic caught & removed 100%. |
| `noisy_copy` (target + 2–3% noise) | **6 / 6** | 0 / 6 | Critic caught & removed 100% via single-column power + correlation checks. |
| `future_column` (`outcome_status` derived from target) | **4 / 6** | 0 / 6 | Caught & dropped on all 4 classification datasets; on the 2 regression datasets, a coarse binary column didn't cross `R2 >= 0.95` and was surfaced as a `WARN` hint. |
| `id_leak` (ID column sorted by target) | **6 / 6** | 6 / 6 | Profiler's ID detector flagged `record_id` upfront in both modes. |
| `duplicate_leak` (40% duplicated rows across split) | **1 / 6** | 0 / 6 | On 5 of 6 datasets, the Planner's proactive `dedupe_before_split` rule already removed duplicates before the split; on `california_housing`, Critic caught the remaining overlap and triggered a re-plan. |
| **Total** | **23 / 30** | **6 / 30** | **76.7% vs. 20.0% overall** (**16 / 18** vs. **0 / 18** on non-trivial hidden leaks) |

![Planted Leakage Chart](benchmark/results/planted_leakage_chart.png)

---

## 4. How It Works (The 6 Agents + Supervisor)

- **Supervisor (`app/graph.py`):** Plain Python LangGraph state machine (no LLM loop control). Enforces hard limits: max `3` code fixes per step, max `2` Critic re-plans, max `40` LLM calls, max `$2.00` USD cost, and max `15` minutes per run.
- **Profiler (`app/agents/profiler.py`):** Runs a real pandas profiling script in the sandbox (`rows`, `cols`, missingness, skewness, ID-like columns, class balance). Never invents numbers.
- **Planner (`app/agents/planner.py`):** Produces a strict Pydantic-validated JSON plan (target, task type, metric, cleaning steps, split strategy, candidate models, cautions).
- **Coder (`app/agents/coder.py`):** Writes Python data-preparation scripts that split train/test **first** (`seed=42`) before any imputation, scaling, or encoding, with a 3-try error-fix loop.
- **Modeler (`app/agents/modeler.py`):** Trains a Dummy baseline, runs cross-validation across Logistic/Ridge, RandomForest, HistGradientBoosting, XGBoost, and LightGBM, lightly tunes the top 2, and evaluates once on the untouched test set.
- **Critic (`app/agents/critic.py` + `app/tools/leakage.py`):** Runs 6 deterministic Python leakage checks (single-column decision tree power, ID/copy correlation, future-looking column names, train/test duplicate overlap, order-of-operations AST/script scan, and too-good-to-be-true score check). Returns `PASS`, `WARN`, or `FAIL`.
- **Reporter (`app/agents/reporter.py`):** Generates model comparison and SHAP feature-importance charts, writes `report.md` and `report.html`, verifies every floating-point number in the report against saved JSON results, and logs the run to MLflow.

---

## 5. Safety Design

1. **Docker Sandbox (`sandbox/Dockerfile`):** Generated code runs in an isolated container, never directly on the host.
2. **No Network (`--network none`):** Containers cannot make outbound requests.
3. **Resource Limits:** `2 GB` memory, `2 CPUs`, `120s` hard timeout with `docker kill` on expiry.
4. **Read-Only Data (`/data:ro`):** Input CSVs are mounted read-only; outputs write only to `/work/`.
5. **Pre-Execution AST + Pattern Scan (`app/tools/safety.py`):** Blocks `os.system`, `subprocess`, `socket`, `requests`, `urllib`, `shutil.rmtree`, `__import__`, `eval`, `exec`, `os.environ`, and file paths outside `/work` or `/data`.
6. **No Secrets in Sandbox:** API keys stay in the main process only.
7. **Human-in-the-Loop Gate:** Pauses for approval before dropping columns, training on large datasets (`>= 50,000` rows), or after hitting retry/re-plan limits.
8. **Hard Budget Caps:** Plain-Python limits on LLM calls, USD cost, and wall-clock minutes.
9. **File Size Limit:** CSV uploads capped at `50 MB`.
10. **Public Data Only:** Designed for public or synthetic tabular datasets; live execution can be disabled via `PUBLIC_DEMO_MODE=true`.

---

## 6. How to Run It

```bash
# 1. Install dependencies & configure environment
pip install -r requirements.txt
copy .env.example .env   # add GEMINI_API_KEY, ANTHROPIC_API_KEY, or OPENAI_API_KEY (or leave LLM_PROVIDER=mock)

# 2. (Optional) Build the Docker sandbox image
docker build -t ds-sandbox:latest sandbox/

# 3. Start the FastAPI backend + Streamlit UI (or run `docker compose up --build`)
uvicorn app.api:app --port 8000
streamlit run app/ui.py

# 4. Run automated tests
pytest -m "not llm and not docker" -q
```

**Run MCP Tool Server (stdio):**
```bash
python -m app.tools.mcp_server
```

**Reproduce Benchmarks:**
```bash
python -m benchmark.prepare_datasets
python -m benchmark.run_benchmark
python -m benchmark.planted_leakage
```

---

## 7. Benchmark Datasets & Licenses

| Dataset | Task | Rows x Cols | Source / License |
| :--- | :--- | :--- | :--- |
| `titanic` | Classification | 891 x 9 | Synthetic offline mirror (use `--download` for OpenML) |
| `telco_churn` | Classification | 1200 x 8 | Synthetic offline mirror |
| `adult_income` | Classification | 1200 x 12 | Synthetic offline mirror (use `--download` for OpenML) |
| `german_credit` | Classification | 1000 x 11 | Synthetic offline mirror (use `--download` for OpenML) |
| `bank_marketing` | Classification | 1200 x 12 | Synthetic offline mirror (use `--download` for OpenML) |
| `pima_diabetes` | Classification | 768 x 10 | Synthetic offline mirror (use `--download` for OpenML) |
| `heart_disease` (held-out) | Classification | 569 x 31 | Bundled `sklearn` Breast Cancer (BSD-3-Clause) |
| `california_housing` | Regression | 1200 x 10 | Synthetic offline mirror |
| `ames_housing` | Regression | 1000 x 14 | Synthetic offline mirror (use `--download` for OpenML) |
| `bike_sharing` | Regression | 731 x 11 | Synthetic offline mirror |
| `medical_insurance` (held-out) | Regression | 442 x 11 | Bundled `sklearn` Diabetes (BSD-3-Clause) |
| `wine_quality` (held-out) | Regression | 178 x 14 | Bundled `sklearn` Wine (BSD-3-Clause) |

---

## 8. Limits & Honest Failures

- **Tabular only:** Version 1 supports classification and regression on tabular CSVs up to 50 MB (no images, raw NLP, or time-series forecasting).
- **Sensitivity vs. Specificity tradeoff:** Critic Check 6 (`too_good_to_be_true`) intentionally pauses for human review on legitimately near-perfect datasets (`heart_disease` at `0.9924` AUC).
- **Discrete numeric regression targets:** Targets with `<= 10` integer values (`wine_quality` proxy) are inferred as classification unless overridden.
- **No external prediction-time oracle:** The Reporter explicitly documents in *"What I Could Not Verify"* that domain knowledge is still needed to confirm features are available at inference time.

---

## 9. Tech Stack

- **Orchestration & Tools:** Python 3.11, LangGraph, Pydantic v2, MCP Python SDK (`mcp.server.mcpserver`)
- **LLMs & Tracing:** Anthropic Claude / OpenAI (with deterministic offline `mock` mode), LangSmith, MLflow
- **ML & Explainability:** pandas, NumPy, scikit-learn, XGBoost, LightGBM, SHAP, Matplotlib
- **Web & Packaging:** FastAPI, Uvicorn, Streamlit, Docker, Docker Compose, pytest, GitHub Actions

---

## 10. Resume Bullets (Measured Numbers)

- Built an autonomous multi-agent data science system (**LangGraph, MCP, Docker, MLflow, FastAPI, Streamlit**) that automates profiling, cleaning, modeling, SHAP explainability, and grounded reporting from a CSV and plain-English goal.
- Engineered a **Critic agent with 6 deterministic Python leakage checks**; across **30 planted-leak tests** on 6 datasets, it caught **23/30** leaks overall (**12/12** on hidden target copies & noisy copies vs. **0/12** without the Critic).
- Benchmarked on **12 tabular datasets** against a Dummy baseline and an AutoML search rival on identical 80/20 splits: completed **10/12** autonomously with zero human help and matched or outperformed the AutoML rival on **6/12** datasets.
- Isolated AI-generated scripts in **network-disabled Docker sandboxes** (`--network none`, `2 GB` RAM, `2 CPUs`, `120s` timeout, read-only `/data`) with AST safety scanning and human-in-the-loop approval gates.
- Implemented reproducible runs (fixed `seed=42`, SHA-256 CSV fingerprints, saved scripts, MLflow logging, and automated report-number verification).
