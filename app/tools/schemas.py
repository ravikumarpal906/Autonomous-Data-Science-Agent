"""Pydantic schemas for strict LLM JSON validation and API requests."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class Plan(BaseModel):
    """Structured plan returned by the Planner agent."""

    target_column: str
    task_type: Literal["classification", "regression"]
    metric: str
    cleaning_steps: List[str] = Field(default_factory=list)
    feature_steps: List[str] = Field(default_factory=list)
    split: Literal["random", "time"] = "random"
    models: List[str] = Field(default_factory=list)
    cautions: List[str] = Field(default_factory=list)
    drop_columns: List[str] = Field(default_factory=list)
    steps: List[str] = Field(default_factory=list)


class LeakageFlag(BaseModel):
    """A single flag raised by a deterministic leakage check."""

    check: str
    column: Optional[str] = None
    score: Optional[float] = None
    count: Optional[int] = None
    severity: Literal["major", "minor"]
    why: str


class CriticReview(BaseModel):
    """Structured verdict produced by the Critic agent."""

    verdict: Literal["PASS", "WARN", "FAIL"]
    notes: List[str] = Field(default_factory=list)
    fixes_for_planner: List[str] = Field(default_factory=list)
    drop_columns: List[str] = Field(default_factory=list)
    flags: List[Dict[str, Any]] = Field(default_factory=list)


class HumanAnswerRequest(BaseModel):
    """Payload for POST /runs/{id}/answer."""

    answer: str  # "yes" or "no" (or a custom column choice)


class RunStatusResponse(BaseModel):
    """Payload for GET /runs/{id}."""

    run_id: str
    status: str
    log_lines: List[str] = Field(default_factory=list)
    pending_question: Optional[str] = None
    needs_human: bool = False
    seed: Optional[int] = None
    data_hash: Optional[str] = None
    cost_so_far: float = 0.0
    elapsed_seconds: float = 0.0
    critic_verdict: Optional[str] = None
    best_model: Optional[str] = None
    best_score: Optional[float] = None
    metric: Optional[str] = None
    model_results: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None
    artifacts: List[str] = Field(default_factory=list)
