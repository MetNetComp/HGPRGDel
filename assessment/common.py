"""Run-directory helpers shared by the assessment tools."""

from __future__ import annotations

from pathlib import Path

from evaluation.paths import (
    DEFAULT_RUN_NAME,
    REPO_ROOT,
    assessment_dir,
    predictions_csv as _predictions_csv,
)
from evaluation.splits import load_splits


def predictions_csv(cbm: str, run_name: str = DEFAULT_RUN_NAME) -> Path:
    """Path to the leave-out score table of a run, raising if it has not been produced yet."""
    path = _predictions_csv(cbm, run_name)
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing leave-out scores at {path}. Run `python -m evaluation.score_leaveout "
            f"--CBM {cbm} --run-name {run_name}` first."
        )
    return path


def downstream_dir(cbm: str, run_name: str = DEFAULT_RUN_NAME) -> Path:
    """``<run>/assessment`` (created on demand)."""
    return assessment_dir(cbm, run_name)


def data_root() -> Path:
    """Repository ``Data/`` directory."""
    return REPO_ROOT / "Data"


def fold_val_metabolites(cbm: str) -> list[list[str]]:
    """Held-out (outer-test) target lists, one list per outer fold (0-based index)."""
    return [list(fold["outer_test"]) for fold in load_splits(cbm)["folds"]]


__all__ = ["data_root", "downstream_dir", "fold_val_metabolites", "predictions_csv"]
