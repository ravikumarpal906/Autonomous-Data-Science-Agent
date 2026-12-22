"""Central configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = PROJECT_ROOT / "app"
PROMPTS_DIR = APP_DIR / "prompts"
RUNS_DIR = PROJECT_ROOT / "runs"
BENCHMARK_DIR = PROJECT_ROOT / "benchmark"
DATASETS_DIR = BENCHMARK_DIR / "datasets"
RESULTS_DIR = BENCHMARK_DIR / "results"
MLRUNS_DIR = PROJECT_ROOT / "mlruns"

# LLM settings
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "").strip().lower()
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514").strip()
ANTHROPIC_FAST_MODEL = os.getenv("ANTHROPIC_FAST_MODEL", "claude-3-5-haiku-latest").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
OPENAI_FAST_MODEL = os.getenv("OPENAI_FAST_MODEL", "gpt-4o-mini").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
GEMINI_FAST_MODEL = os.getenv("GEMINI_FAST_MODEL", GEMINI_MODEL).strip()
GEMINI_BASE_URL = os.getenv(
    "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"
).strip()

# Sandbox settings
SANDBOX_MODE = os.getenv("SANDBOX_MODE", "docker").strip().lower()
SANDBOX_IMAGE = os.getenv("SANDBOX_IMAGE", "ds-sandbox:latest").strip()
SANDBOX_TIMEOUT = int(os.getenv("SANDBOX_TIMEOUT", "120"))
SANDBOX_MEMORY = os.getenv("SANDBOX_MEMORY", "2g").strip()
SANDBOX_CPUS = os.getenv("SANDBOX_CPUS", "2").strip()

# Safety and budget limits (enforced in plain Python, never by the LLM)
MAX_CSV_SIZE_MB = float(os.getenv("MAX_CSV_SIZE_MB", "50"))
MAX_FIXES = int(os.getenv("MAX_FIXES", "3"))
MAX_REPLANS = int(os.getenv("MAX_REPLANS", "2"))
MAX_LLM_CALLS = int(os.getenv("MAX_LLM_CALLS", "40"))
MAX_COST_USD = float(os.getenv("MAX_COST_USD", "2.0"))
MAX_RUN_MINUTES = float(os.getenv("MAX_RUN_MINUTES", "15"))
DEFAULT_SEED = int(os.getenv("DEFAULT_SEED", "42"))
LARGE_DATASET_ROWS = int(os.getenv("LARGE_DATASET_ROWS", "50000"))

# Tracking & Web settings
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "").strip()
LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false").strip().lower() in ("1", "true", "yes")
PUBLIC_DEMO_MODE = os.getenv("PUBLIC_DEMO_MODE", "false").strip().lower() in ("1", "true", "yes")
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").strip()


def resolve_llm_provider() -> str:
    """Resolve active LLM provider with safe fallback to mock if no key is set."""
    if LLM_PROVIDER in ("anthropic", "openai", "gemini", "mock"):
        if LLM_PROVIDER == "anthropic" and not _is_real_key(ANTHROPIC_API_KEY):
            return "mock"
        if LLM_PROVIDER == "openai" and not _is_real_key(OPENAI_API_KEY):
            return "mock"
        if LLM_PROVIDER == "gemini" and not _is_real_key(GEMINI_API_KEY):
            return "mock"
        return LLM_PROVIDER
    if _is_real_key(ANTHROPIC_API_KEY):
        return "anthropic"
    if _is_real_key(OPENAI_API_KEY):
        return "openai"
    if _is_real_key(GEMINI_API_KEY):
        return "gemini"
    return "mock"


def _is_real_key(value: str) -> bool:
    if not value:
        return False
    lower = value.lower()
    if lower.startswith("your_") or "placeholder" in lower or "here" in lower:
        return False
    return len(value) > 10
