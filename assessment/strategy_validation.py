"""Per-target comparison of a predicted deletion set with the MetNetComp reference.

For one target metabolite this module compares the thresholded prediction set with the
curated MetNetComp reference set and tests each of the two sets independently with the
weak and strong growth-coupling criteria of :mod:`assessment.growth_coupling`.

Deletion sets are read from the score table schema
``Gene,Metabolite,Prediction,Binary_Prediction,True_Label``:

* predicted deletion set = rows with ``Binary_Prediction == 0`` (0 means "predicted deleted");
  ``Binary_Prediction == 1`` marks a retained gene;
* reference deletion set = rows with ``True_Label == 0``; ``True_Label == -1`` marks an
  unlabelled pair and therefore never contributes a deletion.

The overlap of the two sets is summarised by Jaccard index, gene recall and gene precision.
This module is a library used by :mod:`assessment.fixed_threshold`; it has no command line.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, Set

from cobra import Model

from assessment.growth_coupling import (
    GR_THRESHOLD,
    PR_THRESHOLD,
    _apply_deletions,
    _find_biomass_reaction,
    _growth_coupled_dual,
    _growth_coupled_feasible,
    _production_reaction_id,
)


def _load_predictions(path: Path) -> list[dict[str, str]]:
    """Read the score table as a list of string rows."""
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _strategy_from_rows(
    rows: Iterable[dict[str, str]],
    metabolite: str,
    *,
    use_prediction: bool,
) -> Set[str]:
    """Return the deletion set for ``metabolite``.

    ``use_prediction=True`` reads ``Binary_Prediction`` (0 == deleted);
    ``use_prediction=False`` reads ``True_Label`` (0 == deleted, -1 == unlabelled).
    """
    deleted: Set[str] = set()
    for row in rows:
        if row["Metabolite"] != metabolite:
            continue
        label = int(row["Binary_Prediction"] if use_prediction else row["True_Label"])
        if label == 0:
            deleted.add(row["Gene"])
    return deleted


def _safe_rate(items: list[dict[str, object]], key: str) -> float | None:
    """Mean of a boolean field over items that carry it (``None`` if empty)."""
    values = [bool(item[key]) for item in items if key in item]
    return sum(values) / len(values) if values else None


def _safe_mean(items: list[dict[str, object]], key: str) -> float | None:
    """Mean of a numeric field over items with a non-``None`` value."""
    values = [float(item[key]) for item in items if key in item and item[key] is not None]
    return sum(values) / len(values) if values else None


def validate_metabolite(
    model: Model,
    rows: list[dict[str, str]],
    metabolite: str,
) -> dict[str, object]:
    """Run the growth-coupling validation for one target metabolite.

    ``model`` must be a fresh, unmodified model instance for ``metabolite``; it may be
    mutated by :func:`assessment.growth_coupling._production_reaction_id` when a demand
    sink has to be created. Returns a flat record consumed by
    :mod:`assessment.fixed_threshold`. A metabolite whose production reaction cannot be
    resolved yields ``{"metabolite": ..., "status": "missing_production_reaction",
    "error": ...}`` and is excluded from every rate.
    """
    biomass_id = _find_biomass_reaction(model)
    try:
        production_id = _production_reaction_id(model, metabolite)
    except Exception as exc:  # noqa: BLE001 - report the failure instead of aborting the run
        return {
            "metabolite": metabolite,
            "status": "missing_production_reaction",
            "error": str(exc),
        }

    truth_deleted = _strategy_from_rows(rows, metabolite, use_prediction=False)
    pred_deleted = _strategy_from_rows(rows, metabolite, use_prediction=True)
    intersection = truth_deleted & pred_deleted
    union = truth_deleted | pred_deleted

    results: dict[str, object] = {
        "metabolite": metabolite,
        "production_reaction_id": production_id,
        "biomass_id": biomass_id,
        "n_true_deletions": len(truth_deleted),
        "n_pred_deletions": len(pred_deleted),
        "n_intersection": len(intersection),
        "jaccard": (len(intersection) / len(union) if union else 1.0),
        "gene_recall": (len(intersection) / len(truth_deleted) if truth_deleted else None),
        "gene_precision": (len(intersection) / len(pred_deleted) if pred_deleted else None),
    }

    for label, deleted in (("ground_truth", truth_deleted), ("prediction", pred_deleted)):
        test_model = model.copy()
        _apply_deletions(test_model, deleted)
        dual = _growth_coupled_dual(test_model, biomass_id, production_id)
        # ``<label>_growth_coupled`` is an alias of the weak criterion.
        results[f"{label}_growth_coupled"] = bool(dual["weak_feasible"])
        results[f"{label}_growth"] = float(dual["growth"])
        results[f"{label}_production"] = float(dual["production_max"])
        results[f"{label}_production_max"] = float(dual["production_max"])
        results[f"{label}_production_min"] = float(dual["production_min"])
        results[f"{label}_weak_growth_coupled"] = bool(dual["weak_feasible"])
        results[f"{label}_strong_growth_coupled"] = bool(dual["strong_feasible"])

    return results


__all__ = [
    "GR_THRESHOLD",
    "PR_THRESHOLD",
    "_load_predictions",
    "_safe_mean",
    "_safe_rate",
    "_strategy_from_rows",
    "validate_metabolite",
    "_growth_coupled_feasible",
]
