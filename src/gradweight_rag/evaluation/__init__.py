"""Evaluation: Goldset, Metriken, Leckageprüfung und Berichte."""

from __future__ import annotations

from .golden import GoldenQuestion, GoldenSet, data_dir, load_golden
from .metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from .report import render_markdown
from .runner import (
    ContextEchoGenerator,
    EvalSettings,
    LeakageChecker,
    check_thresholds,
    evaluate,
    run_demo_evaluation,
)

__all__ = [
    "ContextEchoGenerator",
    "EvalSettings",
    "GoldenQuestion",
    "GoldenSet",
    "LeakageChecker",
    "check_thresholds",
    "data_dir",
    "evaluate",
    "load_golden",
    "ndcg_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "render_markdown",
    "run_demo_evaluation",
]
