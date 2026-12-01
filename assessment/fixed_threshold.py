"""Fixed-threshold growth-coupling assessment of the predicted deletion sets.

The continuous leave-out scores are binarised (``Binary_Prediction`` in the score table) and
each held-out target metabolite is tested with the weak and strong growth-coupling criteria
of :mod:`assessment.growth_coupling`, for both the predicted deletion set and the MetNetComp
reference set. Aggregate keys without a ``weak``/``strong`` infix (for example
``prediction_feasible_rate``) are aliases of the weak criterion.

Run from the repository root::

    python -m assessment.fixed_threshold --CBM e_coli_core
    python -m assessment.fixed_threshold --CBM iMM904 --run-name leaveout --limit-targets 5

Inputs
    ``runs/<GEM>/<run_name>/scores/all_metabolites_predictions.csv`` and the GEM JSON under
    ``Data/<GEM>/``. Outer-fold membership comes from :func:`evaluation.splits.load_splits`.

Outputs (in ``runs/<GEM>/<run_name>/assessment/fixed_threshold/``)
    ``fold_<i>.json``   per-fold summary (0-based ``i``), including every case;
    ``aggregate.json``  pooled aggregate (weak and strong rates, reference recovery, Jaccard).

Every metabolite is evaluated on a freshly loaded model so that the demand sink created for
one target never leaks into the next.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from assessment.common import downstream_dir, predictions_csv
from assessment.growth_coupling import load_model
from assessment.strategy_validation import (
    _load_predictions,
    _safe_mean,
    _safe_rate,
    validate_metabolite,
)
from evaluation.paths import DEFAULT_RUN_NAME, SUPPORTED_GEMS, gem_data_dir
from evaluation.splits import load_splits

PROTOCOL_ID = "modelSetting_EX_DM_exact"


def _evaluate_fold(
    *,
    model_path: Path,
    rows: list[dict[str, str]],
    fold_index: int,
    val_metabolites: list[str],
) -> dict[str, Any]:
    """Evaluate one fold's held-out metabolites and build its summary record."""
    per_metabolite = []
    for metabolite in val_metabolites:
        model = load_model(model_path)
        per_metabolite.append(validate_metabolite(model, rows, metabolite))
    completed = [item for item in per_metabolite if item.get("status") is None]
    return {
        "fold": fold_index + 1,
        "n_val_metabolites": len(val_metabolites),
        "n_evaluated": len(completed),
        "n_failed": len(per_metabolite) - len(completed),
        # Keys without a weak/strong infix are aliases of the weak criterion.
        "ground_truth_feasible_rate": _safe_rate(completed, "ground_truth_growth_coupled"),
        "prediction_feasible_rate": _safe_rate(completed, "prediction_growth_coupled"),
        "ground_truth_weak_feasible_rate": _safe_rate(completed, "ground_truth_weak_growth_coupled"),
        "prediction_weak_feasible_rate": _safe_rate(completed, "prediction_weak_growth_coupled"),
        "ground_truth_strong_feasible_rate": _safe_rate(
            completed, "ground_truth_strong_growth_coupled"
        ),
        "prediction_strong_feasible_rate": _safe_rate(
            completed, "prediction_strong_growth_coupled"
        ),
        "mean_jaccard": _safe_mean(completed, "jaccard"),
        "per_metabolite": per_metabolite,
    }


def run(
    cbm: str,
    run_name: str = DEFAULT_RUN_NAME,
    *,
    limit_targets: int = 0,
) -> dict[str, Any]:
    """Run the fixed-threshold assessment for one GEM and write its outputs.

    ``limit_targets`` > 0 keeps only the first N held-out metabolites in fold order
    (quick test). Weak and strong rates are always written.
    """
    splits = load_splits(cbm)
    pred_path = predictions_csv(cbm, run_name)
    rows = _load_predictions(pred_path)
    model_path = gem_data_dir(cbm) / f"{cbm}.json"

    out_dir = downstream_dir(cbm, run_name) / "fixed_threshold"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_fold: list[dict[str, Any]] = []
    all_items: list[dict[str, Any]] = []
    remaining = limit_targets if limit_targets > 0 else None

    for fold in splits["folds"]:
        fold_index = int(fold["fold"]) - 1
        val_metabolites = list(fold["outer_test"])
        if remaining is not None:
            if remaining <= 0:
                break
            val_metabolites = val_metabolites[:remaining]
            remaining -= len(val_metabolites)
        fold_summary = _evaluate_fold(
            model_path=model_path,
            rows=rows,
            fold_index=fold_index,
            val_metabolites=val_metabolites,
        )
        (out_dir / f"fold_{fold_index}.json").write_text(json.dumps(fold_summary, indent=2) + "\n")
        per_fold.append({k: v for k, v in fold_summary.items() if k != "per_metabolite"})
        all_items.extend(item for item in fold_summary["per_metabolite"] if item.get("status") is None)

    gt_flags = [bool(item["ground_truth_growth_coupled"]) for item in all_items]
    pred_flags = [bool(item["prediction_growth_coupled"]) for item in all_items]
    gt_weak = [bool(item["ground_truth_weak_growth_coupled"]) for item in all_items]
    pred_weak = [bool(item["prediction_weak_growth_coupled"]) for item in all_items]
    gt_strong = [bool(item["ground_truth_strong_growth_coupled"]) for item in all_items]
    pred_strong = [bool(item["prediction_strong_growth_coupled"]) for item in all_items]
    jaccards = [float(item["jaccard"]) for item in all_items]
    n_gt = sum(gt_flags)
    n_pred_and_gt = sum(
        1
        for item in all_items
        if item["ground_truth_growth_coupled"] and item["prediction_growth_coupled"]
    )
    n_gt_strong = sum(gt_strong)
    n_pred_and_gt_strong = sum(
        1
        for item in all_items
        if item["ground_truth_strong_growth_coupled"] and item["prediction_strong_growth_coupled"]
    )
    gene_recalls = [
        float(item["gene_recall"]) for item in all_items if item.get("gene_recall") is not None
    ]
    gene_recalls_on_gt = [
        float(item["gene_recall"])
        for item in all_items
        if item["ground_truth_growth_coupled"] and item.get("gene_recall") is not None
    ]
    aggregate: dict[str, Any] = {
        "cbm": cbm,
        "predictions_csv": str(pred_path),
        "protocol": PROTOCOL_ID,
        "dual_criterion": True,
        "limit_targets": limit_targets or None,
        "n_metabolites": len(all_items),
        "n_failed": sum(f.get("n_failed", 0) for f in per_fold),
        # Keys without a weak/strong infix are aliases of the weak criterion.
        "ground_truth_feasible_rate": sum(gt_flags) / len(gt_flags) if gt_flags else None,
        "prediction_feasible_rate": sum(pred_flags) / len(pred_flags) if pred_flags else None,
        "ground_truth_weak_feasible_rate": sum(gt_weak) / len(gt_weak) if gt_weak else None,
        "prediction_weak_feasible_rate": sum(pred_weak) / len(pred_weak) if pred_weak else None,
        "ground_truth_strong_feasible_rate": (
            sum(gt_strong) / len(gt_strong) if gt_strong else None
        ),
        "prediction_strong_feasible_rate": (
            sum(pred_strong) / len(pred_strong) if pred_strong else None
        ),
        "n_gt_growth_coupled": n_gt,
        "n_gt_weak_growth_coupled": sum(gt_weak),
        "n_gt_strong_growth_coupled": n_gt_strong,
        "n_pred_recover_gt": n_pred_and_gt,
        "n_pred_recover_gt_strong": n_pred_and_gt_strong,
        "gt_recovery_rate": (n_pred_and_gt / n_gt if n_gt else None),
        "gt_recovery_rate_strong": (
            n_pred_and_gt_strong / n_gt_strong if n_gt_strong else None
        ),
        "mean_jaccard": sum(jaccards) / len(jaccards) if jaccards else None,
        "mean_gene_recall": sum(gene_recalls) / len(gene_recalls) if gene_recalls else None,
        "mean_gene_recall_on_gt_success": (
            sum(gene_recalls_on_gt) / len(gene_recalls_on_gt) if gene_recalls_on_gt else None
        ),
        "per_fold": per_fold,
        "cases": all_items,
    }
    (out_dir / "aggregate.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    return aggregate


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fixed-threshold weak/strong growth-coupling assessment of the predicted deletion sets."
    )
    parser.add_argument("--CBM", default="e_coli_core", choices=list(SUPPORTED_GEMS))
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument(
        "--limit-targets",
        type=int,
        default=0,
        help="Quick test: only the first N held-out targets in fold order (0 = all).",
    )
    args = parser.parse_args()
    payload = run(args.CBM, args.run_name, limit_targets=args.limit_targets)
    print(
        json.dumps(
            {k: v for k, v in payload.items() if k not in ("cases", "per_fold")},
            indent=2,
        )
    )
    return 0


__all__ = ["PROTOCOL_ID", "run"]


if __name__ == "__main__":
    raise SystemExit(main())
