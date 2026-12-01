"""Failure-mode breakdown of predicted deletion sets that are not growth-coupled.

The fixed-threshold binarisation is a single operating point of the continuous ranking.
This module characterises *why* the predicted deletion sets that fail the weak
growth-coupling criterion (``prediction_growth_coupled == False``, see
:mod:`assessment.fixed_threshold`) fail, and how their size compares with the MetNetComp
reference set. Three independent labels are recorded for every such target.

Phenotypic mode (mutually exclusive, exhaustive)
    ``lethal``               predicted-set growth ``< GR_THRESHOLD``: the knockouts abolish biomass.
    ``growth_no_production`` growth ``>= GR_THRESHOLD`` but production ``< PR_THRESHOLD``: the
                             cell grows but cannot make the target at that growth.
    ``other``                neither (should not occur; kept as a guard).

Cardinality mode (sign of ``Delta = n_pred - n_ref``)
    ``under_deletion``    ``Delta < 0``
    ``over_deletion``     ``Delta > 0``
    ``equal_cardinality`` ``Delta == 0`` (same size, different gene identity)

The mean ``Delta`` is reported over two populations: all evaluated targets, and only the
targets with explicit supervised labels (``True_Label != -1`` on at least one row of the
score table). Genome-scale GEMs contain targets without any labelled gene, for which
``Delta > 0`` holds trivially because ``n_ref == 0``; the labelled-only mean removes that
inflation.

Run from the repository root, after :mod:`assessment.fixed_threshold`::

    python -m assessment.failure_modes --CBM iMM904

Inputs
    ``runs/<GEM>/<run_name>/scores/all_metabolites_predictions.csv`` and
    ``runs/<GEM>/<run_name>/assessment/fixed_threshold/aggregate.json`` (the FBA outcomes;
    the fixed-threshold step is the only place where the expensive checks run).

Outputs (in ``runs/<GEM>/<run_name>/assessment/failure_modes/``)
    ``failure_modes.json`` and ``failure_modes.md``.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from assessment.common import downstream_dir, predictions_csv
from assessment.growth_coupling import GR_THRESHOLD, PR_THRESHOLD
from assessment.strategy_validation import _load_predictions
from evaluation.paths import DEFAULT_RUN_NAME, SUPPORTED_GEMS

MODE_LETHAL = "lethal"
MODE_GROWTH_NO_PRODUCTION = "growth_no_production"
MODE_OTHER = "other"


def _labelled_targets(rows: list[dict[str, str]]) -> set[str]:
    """Targets with at least one explicit (``True_Label != -1``) label row."""
    return {
        row["Metabolite"] for row in rows if int(row["True_Label"]) != -1
    }


def _classify(case: dict[str, Any]) -> str:
    """Phenotypic mode for one non-growth-coupled case."""
    if float(case["prediction_growth"]) < GR_THRESHOLD:
        return MODE_LETHAL
    if float(case["prediction_production"]) < PR_THRESHOLD:
        return MODE_GROWTH_NO_PRODUCTION
    return MODE_OTHER


def _cardinality_mode(delta: int) -> str:
    if delta < 0:
        return "under_deletion"
    if delta > 0:
        return "over_deletion"
    return "equal_cardinality"


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize(cases: list[dict[str, Any]], labelled: set[str]) -> dict[str, Any]:
    """Decompose ``cases`` into phenotypic and cardinality modes.

    ``labelled`` is the set of target metabolites with explicit supervised labels; it only
    affects the two mean-Delta populations, never the failure classification.
    """
    failures = [case for case in cases if not case["prediction_growth_coupled"]]

    phenotype_counts = {MODE_LETHAL: 0, MODE_GROWTH_NO_PRODUCTION: 0, MODE_OTHER: 0}
    cardinality_counts = {"under_deletion": 0, "over_deletion": 0, "equal_cardinality": 0}
    per_target: list[dict[str, Any]] = []
    for case in failures:
        delta = int(case["n_pred_deletions"]) - int(case["n_true_deletions"])
        mode = _classify(case)
        card = _cardinality_mode(delta)
        phenotype_counts[mode] += 1
        cardinality_counts[card] += 1
        per_target.append(
            {
                "metabolite": case["metabolite"],
                "phenotype_mode": mode,
                "cardinality_mode": card,
                "n_pred": int(case["n_pred_deletions"]),
                "n_gt": int(case["n_true_deletions"]),
                "delta": delta,
                "prediction_growth": float(case["prediction_growth"]),
                "prediction_production": float(case["prediction_production"]),
                "labelled": case["metabolite"] in labelled,
            }
        )

    deltas_all = [
        float(case["n_pred_deletions"]) - float(case["n_true_deletions"]) for case in cases
    ]
    labelled_cases = [case for case in cases if case["metabolite"] in labelled]
    deltas_labelled = [
        float(case["n_pred_deletions"]) - float(case["n_true_deletions"])
        for case in labelled_cases
    ]

    return {
        "n_evaluated": len(cases),
        "n_not_weak_gc": len(failures),
        "lethal": phenotype_counts[MODE_LETHAL],
        "growth_no_production": phenotype_counts[MODE_GROWTH_NO_PRODUCTION],
        "other_phenotype": phenotype_counts[MODE_OTHER],
        "under_deletion": cardinality_counts["under_deletion"],
        "over_deletion": cardinality_counts["over_deletion"],
        "equal_cardinality": cardinality_counts["equal_cardinality"],
        "mean_delta_all": _mean(deltas_all),
        "n_targets_all": len(deltas_all),
        "mean_delta_labelled": _mean(deltas_labelled),
        "n_targets_labelled": len(labelled_cases),
        "n_targets_unlabelled": len(cases) - len(labelled_cases),
        "per_target": per_target,
    }


def _render_table(cbm: str, summary: dict[str, Any]) -> str:
    """Markdown rendering of the failure-mode row for one GEM."""
    lines = [
        "| GEM | n not weak-GC | Lethal | Growth, no PR | Under-del. | Over-del. |",
        "|---|---|---|---|---|---|",
        f"| {cbm} | {summary['n_not_weak_gc']} | {summary['lethal']} | "
        f"{summary['growth_no_production']} | {summary['under_deletion']} | "
        f"{summary['over_deletion']} |",
        "",
        "Footnotes:",
        "* `Lethal`: Pred growth < 0.001. `Growth, no PR`: growth >= 0.001 but production < 0.001.",
        "* Under/over: n_pred < n_GT / n_pred > n_GT. `n not weak-GC` counts Pred sets that are "
        "not weakly growth-coupled at the fixed threshold.",
        f"* Equal-cardinality failures (Delta = 0, same size but different gene identity), omitted "
        f"from the under/over columns: {summary['equal_cardinality']}.",
        f"* Mean cardinality difference Delta = n_pred - n_GT: "
        f"{summary['mean_delta_all']} over all {summary['n_targets_all']} evaluated targets; "
        f"{summary['mean_delta_labelled']} over the {summary['n_targets_labelled']} targets with "
        f"explicit supervised labels ({summary['n_targets_unlabelled']} unlabelled targets carry "
        "True_Label = -1 and have n_GT = 0).",
    ]
    return "\n".join(lines)


def run(cbm: str, run_name: str = DEFAULT_RUN_NAME) -> dict[str, Any]:
    """Write ``failure_modes.json`` and ``failure_modes.md`` for one GEM.

    Requires :mod:`assessment.fixed_threshold` to have run first; its ``aggregate.json``
    supplies the FBA outcomes. Returns the summary payload.
    """
    agg_path = downstream_dir(cbm, run_name) / "fixed_threshold" / "aggregate.json"
    if not agg_path.is_file():
        raise FileNotFoundError(
            f"Missing {agg_path}. Run the fixed-threshold step first "
            f"(python -m assessment.fixed_threshold --CBM {cbm} --run-name {run_name})."
        )

    cases = json.loads(agg_path.read_text())["cases"]
    pred_path = predictions_csv(cbm, run_name)
    rows = _load_predictions(pred_path)
    labelled = _labelled_targets(rows)

    summary = summarize(cases, labelled)
    summary["cbm"] = cbm
    summary["predictions_csv"] = str(pred_path)
    summary["source_aggregate"] = str(agg_path)
    summary["pr_threshold"] = PR_THRESHOLD
    summary["gr_threshold"] = GR_THRESHOLD

    dest = downstream_dir(cbm, run_name) / "failure_modes"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "failure_modes.json").write_text(json.dumps(summary, indent=2) + "\n")
    (dest / "failure_modes.md").write_text(_render_table(cbm, summary) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Failure-mode breakdown of predicted deletion sets that are not growth-coupled."
    )
    parser.add_argument("--CBM", default="e_coli_core", choices=list(SUPPORTED_GEMS))
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    args = parser.parse_args()
    payload = run(args.CBM, args.run_name)
    print(json.dumps({k: v for k, v in payload.items() if k != "per_target"}, indent=2))
    return 0


__all__ = ["run", "summarize"]


if __name__ == "__main__":
    raise SystemExit(main())
