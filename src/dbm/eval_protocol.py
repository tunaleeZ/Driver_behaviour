"""Validation-only model selection and single-use test evaluation protocol."""

from __future__ import annotations

from typing import Callable, TypeVar

T = TypeVar("T")


def _get_nested_metric(result: dict, metric_path: str) -> float:
    cur: object = result
    for part in metric_path.split("."):
        assert isinstance(cur, dict) and part in cur, f"Missing metric key {part!r} in {metric_path!r}"
        cur = cur[part]
    assert isinstance(cur, (int, float)), f"Metric {metric_path!r} must be numeric, got {type(cur)}"
    return float(cur)


def select_best_by_val(
    val_results_by_run: dict[str, dict],
    metric_path: str = "segment.macro_f1",
) -> tuple[str, float]:
    """Select the single best candidate run strictly using validation results."""
    assert val_results_by_run, "val_results_by_run must not be empty"
    best_name = ""
    best_score = float("-inf")
    for run_name, res in val_results_by_run.items():
        assert "test" not in res, f"Test metrics must not be present during val selection ({run_name})"
        score = _get_nested_metric(res, metric_path)
        if score > best_score:
            best_score = score
            best_name = run_name
    assert best_name != ""
    return best_name, best_score


class SingleTestEvalGuard:
    """Ensures the held-out test set is evaluated at most once per experiment."""

    def __init__(self) -> None:
        self._evaluated_run: str | None = None

    @property
    def evaluated_run(self) -> str | None:
        return self._evaluated_run

    def run_once(self, run_name: str, eval_fn: Callable[[], T]) -> T:
        assert self._evaluated_run is None, (
            f"Test set already evaluated for {self._evaluated_run!r}; "
            f"refusing second test evaluation for {run_name!r}."
        )
        self._evaluated_run = run_name
        return eval_fn()
