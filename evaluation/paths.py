"""Filesystem locations used by the evaluation, assessment and search tools.

Everything is resolved relative to the repository root and can be redirected with an
environment variable, so no machine-specific path appears anywhere in the code.

Environment variables
---------------------
HGPRGDEL_DATA_ROOT        Directory holding the unpacked ``<GEM>/`` datasets (default ``Data/``).
HGPRGDEL_RUNS_ROOT        Output root for checkpoints, scores and metrics (default ``runs/``).
HGPRGDEL_BACKBONE_CACHE   Cache of the frozen ESM-2 / ChemBERTa pooled features (per GEM).

Run layout (``<RUNS_ROOT>/<GEM>/<run_name>/``)
----------------------------------------------
``fold_<k>/``    checkpoint and metrics of the model trained for outer fold ``k``
``scores/``      leave-out scores, ``target_fold_checkpoint_map.json`` and ``scoring_meta.json``
``assessment/``  constraint-based assessment outputs
``analysis/``    recovery, ranking and baseline-comparison outputs
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Repository root (the directory that contains ``model/``, ``utils/``, ``evaluation/`` ...).
REPO_ROOT = Path(__file__).resolve().parent.parent


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default


DATA_ROOT = _env_path("HGPRGDEL_DATA_ROOT", REPO_ROOT / "Data")
RUNS_ROOT = _env_path("HGPRGDEL_RUNS_ROOT", REPO_ROOT / "runs")
BACKBONE_CACHE_ROOT = _env_path("HGPRGDEL_BACKBONE_CACHE", RUNS_ROOT / "_cache")

EVALUATION_DIR = REPO_ROOT / "evaluation"
PROTOCOL_YAML = EVALUATION_DIR / "protocol.yaml"
SPLITS_DIR = EVALUATION_DIR / "splits"

DEFAULT_RUN_NAME = "leaveout"
SUPPORTED_GEMS = ("e_coli_core", "iMM904", "iML1515")


def ensure_repo_on_path() -> None:
    """Make ``model`` / ``utils`` / ``baseline`` importable when a script is run directly."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))


def gem_data_dir(cbm: str) -> Path:
    """Directory holding ``<GEM>.json`` and ``Label/`` (unzip ``Data/<GEM>.zip`` first)."""
    return DATA_ROOT / cbm


def backbone_cache_dir(cbm: str) -> Path:
    """Cache directory of the frozen-backbone pooled features for one GEM."""
    return BACKBONE_CACHE_ROOT / cbm


def run_dir(cbm: str, run_name: str = DEFAULT_RUN_NAME) -> Path:
    """``<RUNS_ROOT>/<GEM>/<run_name>``."""
    return RUNS_ROOT / cbm / run_name


def scores_dir(cbm: str, run_name: str = DEFAULT_RUN_NAME) -> Path:
    """Directory of the leave-out scores of a run."""
    return run_dir(cbm, run_name) / "scores"


def predictions_csv(cbm: str, run_name: str = DEFAULT_RUN_NAME) -> Path:
    """Leave-out gene-by-target scores (``Gene, Metabolite, Prediction, Binary_Prediction, True_Label``)."""
    return scores_dir(cbm, run_name) / "all_metabolites_predictions.csv"


def assessment_dir(cbm: str, run_name: str = DEFAULT_RUN_NAME) -> Path:
    """``<run>/assessment``, created on demand."""
    out = run_dir(cbm, run_name) / "assessment"
    out.mkdir(parents=True, exist_ok=True)
    return out


def analysis_dir(cbm: str, run_name: str = DEFAULT_RUN_NAME) -> Path:
    """``<run>/analysis``, created on demand."""
    out = run_dir(cbm, run_name) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    return out
