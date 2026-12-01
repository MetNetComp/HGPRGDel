"""Gene-set recovery of curated deletion strategies.

Reports, per GEM, the overlap between the curated maximal deletion set and the
*thresholded* leave-out predictions, over the **full curated maximal gene roster**
(pre-determined genes included).

Run from the repository root::

    python -m evaluation.recovery --CBM e_coli_core
    python -m evaluation.recovery --CBM iMM904 --priors

Reads ``runs/<GEM>/<run_name>/scores/all_metabolites_predictions.csv`` and writes
``runs/<GEM>/<run_name>/analysis/gene_recovery.{json,md}`` (plus
``gene_recovery_priors.{json,md}`` with ``--priors``).

Averaging convention
--------------------
Macro averaging over the scored targets:

* ``recall    = mean_t  |GT_t & Pred_t| / |GT_t|``
* ``precision = mean_t  |GT_t & Pred_t| / |Pred_t|``
* ``f1        = mean_t  F1_t`` (the per-target F1 is computed first, then averaged;
  this is *not* the harmonic mean of the two macro columns).

Micro-averaged values are reported alongside in the JSON.

Definitions
-----------
``#Held-out``
    Distinct target metabolites the run predicts.
``#Scored``
    Targets carrying at least one explicit label (``True_Label >= 0``) and at least one
    curated deletion. Unlabelled targets are excluded from every metric.
``Avg |GT|``, ``Avg |Pred|``
    Mean number of genes with ``True_Label == 0`` / ``Binary_Prediction == 0``
    over the scored targets, using every gene row in the predictions CSV.
``Recall``, ``Precision``, ``F1``
    Macro overlap of the thresholded deletion set with the curated reference, in
    percent. The binary set is the exported ``Binary_Prediction`` column
    (``0`` = deleted), i.e. the per-fold thresholds of :mod:`evaluation.score_leaveout`;
    this module never picks its own cutoff.
``Mean AP``
    Deletion-ranking quality, computed with the AP definition of
    :mod:`evaluation.ranking` (``average_precision_score`` on ``1 - retention``),
    averaged over the scored targets and reported in percent.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from evaluation.paths import (
    DEFAULT_RUN_NAME,
    RUNS_ROOT,
    SUPPORTED_GEMS,
    analysis_dir,
    predictions_csv as default_predictions_csv,
)

AVERAGING = "macro"
AVERAGING_NOTE = (
    "mean over scored targets; F1 computed per target then averaged"
)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_rows(predictions_csv: str | Path) -> list[dict]:
    with Path(predictions_csv).open(newline="") as handle:
        return list(csv.DictReader(handle))


def group_by_metabolite(rows: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["Metabolite"], []).append(row)
    return grouped


def _is_labelled(row: dict) -> bool:
    """An explicit supervised label (``True_Label`` in ``{0, 1}``)."""
    return int(float(row["True_Label"])) >= 0


# --------------------------------------------------------------------------- #
# Per-target and GEM-level metrics
# --------------------------------------------------------------------------- #
def target_recovery(rows: list[dict]) -> dict:
    """Overlap of one target's thresholded deletion set with the curated set."""
    truth = {r["Gene"] for r in rows if int(float(r["True_Label"])) == 0}
    predicted = {r["Gene"] for r in rows if int(float(r["Binary_Prediction"])) == 0}
    intersection = truth & predicted
    tp = len(intersection)
    fp = len(predicted - truth)
    fn = len(truth - predicted)
    tn = len(rows) - tp - fp - fn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "n_rows": len(rows),
        "n_gt_deleted": len(truth),
        "n_pred_deleted": len(predicted),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def summarize(cbm: str, predictions_csv: str | Path, rows: list[dict] | None = None) -> dict:
    """Compute the recovery summary of one GEM plus its per-target decomposition."""
    rows = rows if rows is not None else load_rows(predictions_csv)
    grouped = group_by_metabolite(rows)

    scored: list[dict] = []
    per_target: list[dict] = []
    for metabolite in sorted(grouped):
        target_rows = grouped[metabolite]
        if not any(_is_labelled(r) for r in target_rows):
            continue
        metrics = target_recovery(target_rows)
        if metrics["n_gt_deleted"] == 0:
            # A labelled target that carries no curated deletion is not scored.
            continue
        scored.append(metrics)
        per_target.append({"metabolite": metabolite, **metrics})

    n_gt = sum(m["n_gt_deleted"] for m in scored)
    n_pred = sum(m["n_pred_deleted"] for m in scored)
    n_tp = sum(m["tp"] for m in scored)

    macro = {
        "recall": _mean([m["recall"] for m in scored]),
        "precision": _mean([m["precision"] for m in scored]),
        "f1": _mean([m["f1"] for m in scored]),
    }
    micro = {
        "recall": n_tp / n_gt if n_gt else 0.0,
        "precision": n_tp / n_pred if n_pred else 0.0,
        "f1": (
            2 * (n_tp / n_gt) * (n_tp / n_pred) / ((n_tp / n_gt) + (n_tp / n_pred))
            if n_gt and n_pred
            else 0.0
        ),
    }

    return {
        "cbm": cbm,
        "predictions": str(predictions_csv),
        "averaging": AVERAGING,
        "averaging_note": AVERAGING_NOTE,
        "n_held_out_targets": len(grouped),
        "n_scored_targets": len(scored),
        "avg_gt": _mean([m["n_gt_deleted"] for m in scored]),
        "avg_pred": _mean([m["n_pred_deleted"] for m in scored]),
        "macro": macro,
        "micro": micro,
        "mean_ap": _mean_ap(scored, grouped, per_target),
        "per_target": per_target,
    }


def _mean(values: list[float]) -> float | None:
    return float(sum(values) / len(values)) if values else None


def _mean_ap(scored: list[dict], grouped: dict[str, list[dict]], per_target: list[dict]) -> float | None:
    """Mean AP using the :mod:`evaluation.ranking` definition, in percent."""
    import numpy as np

    from evaluation.ranking import average_precision

    aps: list[float] = []
    scored_names = {entry["metabolite"] for entry in per_target}
    for metabolite in sorted(scored_names):
        target_rows = grouped[metabolite]
        genes = sorted(r["Gene"] for r in target_rows)
        by_gene = {r["Gene"]: r for r in target_rows}
        labels = np.array([int(float(by_gene[g]["True_Label"])) for g in genes], dtype=int)
        retention = np.array([float(by_gene[g]["Prediction"]) for g in genes], dtype=float)
        gt = labels == 0
        if gt.sum() in (0, gt.size):
            continue
        aps.append(average_precision(gt, 1.0 - retention))
    return 100.0 * _mean(aps) if aps else None


# --------------------------------------------------------------------------- #
# Rendering / persistence
# --------------------------------------------------------------------------- #
_COLUMNS = ("GEM", "#Held-out", "#Scored", "Avg. |GT|", "Avg. |Pred|",
            "Rec. (%)", "Prec. (%)", "F1 (%)", "AP (%)")


def _fmt(value: float | None, digits: int = 2) -> str:
    return "NA" if value is None else f"{value:.{digits}f}"


def render_markdown(summaries: list[dict]) -> str:
    """Render one row per GEM as a Markdown table."""
    lines = [
        "| " + " | ".join(_COLUMNS) + " |",
        "|" + "---|" * len(_COLUMNS),
    ]
    for s in summaries:
        macro = s["macro"]
        lines.append(
            "| {gem} | {held} | {scored} | {gt} | {pred} | {rec} | {prec} | {f1} | {ap} |".format(
                gem=s["cbm"],
                held=s["n_held_out_targets"],
                scored=s["n_scored_targets"],
                gt=_fmt(s["avg_gt"], 1),
                pred=_fmt(s["avg_pred"], 1),
                rec=_fmt(100 * macro["recall"]),
                prec=_fmt(100 * macro["precision"]),
                f1=_fmt(100 * macro["f1"]),
                ap=_fmt(s["mean_ap"]),
            )
        )
    lines += [
        "",
        f"Averaging: **{AVERAGING}** ({AVERAGING_NOTE}). Full curated maximal gene ",
        "roster (pre-determined genes included). Binary sets are the exported ",
        "`Binary_Prediction` column (0 = deleted), i.e. the ",
        "per-fold thresholds of `evaluation.score_leaveout`.",
    ]
    return "\n".join(lines) + "\n"


def write(
    cbm: str,
    run_name: str,
    predictions_csv: str | Path,
    rows: list[dict] | None = None,
) -> Path:
    """Write ``analysis/gene_recovery.json`` and ``.md`` for one GEM/run."""
    summary = summarize(cbm, predictions_csv, rows)
    out_dir = analysis_dir(cbm, run_name)
    (out_dir / "gene_recovery.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "gene_recovery.md").write_text(
        f"# Gene-set recovery: {cbm} / {run_name}\n\n{render_markdown([summary])}"
    )
    return out_dir / "gene_recovery.json"


def write_combined(summaries: list[dict], out_dir: Path | None = None) -> tuple[Path, Path]:
    """Write a multi-GEM table (one row per GEM)."""
    out_dir = out_dir or (RUNS_ROOT / "analysis")
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "averaging": AVERAGING,
        "averaging_note": AVERAGING_NOTE,
        "rows": summaries,
    }
    json_path = out_dir / "gene_recovery_all.json"
    md_path = out_dir / "gene_recovery_all.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    md_path.write_text("# Gene-set recovery\n\n" + render_markdown(summaries))
    return json_path, md_path


# --------------------------------------------------------------------------- #
# Heuristic priors: same metrics on the prior's Binary_Prediction
# --------------------------------------------------------------------------- #
def _prior_rows_as_predictions(scores_csv: str | Path) -> list[dict]:
    """Map a prior ranking CSV onto the predictions schema gene_recovery expects.

    Accepts ``Score`` (retention) + ``Binary_Prediction`` + ``True_Label``. Raises
    if the binary column is absent -- recovery metrics need a thresholded set.
    """
    rows = load_rows(scores_csv)
    if not rows:
        return []
    if "Binary_Prediction" not in rows[0]:
        raise KeyError(
            f"{scores_csv} has no Binary_Prediction; re-run `python -m evaluation.baselines.priors` "
            "without --no-binary"
        )
    out = []
    for row in rows:
        score = row.get("Score", row.get("Prediction"))
        out.append(
            {
                "Gene": row["Gene"],
                "Metabolite": row["Metabolite"],
                "Prediction": score,
                "Binary_Prediction": row["Binary_Prediction"],
                "True_Label": row["True_Label"],
            }
        )
    return out


def summarize_prior(cbm: str, method: str, scores_csv: str | Path) -> dict:
    """Recovery metrics for one heuristic prior's leave-out score CSV."""
    rows = _prior_rows_as_predictions(scores_csv)
    summary = summarize(cbm, scores_csv, rows)
    summary["method"] = method
    summary["kind"] = "simple_prior"
    return summary


def write_priors(
    cbm: str,
    analysis_run_name: str = DEFAULT_RUN_NAME,
    *,
    methods: list[str] | None = None,
) -> Path:
    """Recover curated sets for every available heuristic prior; write a combined file.

    Looks under ``runs/<GEM>/prior_<Name>/analysis/ranking_scores.csv``. Methods
    without a CSV are recorded as missing rather than fabricated.
    """
    from evaluation.baselines.priors import PRIOR_METHODS, scores_csv_path

    methods = list(methods) if methods is not None else list(PRIOR_METHODS)
    summaries: list[dict] = []
    missing: list[dict] = []
    for method in methods:
        path = scores_csv_path(cbm, method)
        if not path.is_file():
            missing.append(
                {
                    "status": "missing",
                    "method": method,
                    "expected": str(path),
                    "reason": f"run `python -m evaluation.baselines.priors --CBM {cbm}` first",
                }
            )
            continue
        summaries.append(summarize_prior(cbm, method, path))

    out_dir = analysis_dir(cbm, analysis_run_name)
    payload = {
        "cbm": cbm,
        "averaging": AVERAGING,
        "averaging_note": AVERAGING_NOTE,
        "methods": summaries,
        "missing": missing,
    }
    json_path = out_dir / "gene_recovery_priors.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    md_lines = [
        f"# Gene-set recovery, heuristic priors: {cbm}",
        "",
        "Leave-out RetentionRate / GPRRole / Degree priors "
        "(``evaluation/baselines/priors.py``). Binary sets use a per-fold macro-F1 "
        "theta tuned on outer-train pairs only.",
        "",
    ]
    if summaries:
        # Method column first.
        md_lines.append(
            "| Method | #Held-out | #Scored | Avg. |GT| | Avg. |Pred| | "
            "Rec. (%) | Prec. (%) | F1 (%) | AP (%) |"
        )
        md_lines.append("|---|---|---|---|---|---|---|---|---|")
        for s in summaries:
            macro = s["macro"]
            md_lines.append(
                "| {method} | {held} | {scored} | {gt} | {pred} | {rec} | {prec} | {f1} | {ap} |".format(
                    method=s["method"],
                    held=s["n_held_out_targets"],
                    scored=s["n_scored_targets"],
                    gt=_fmt(s["avg_gt"], 1),
                    pred=_fmt(s["avg_pred"], 1),
                    rec=_fmt(100 * macro["recall"]),
                    prec=_fmt(100 * macro["precision"]),
                    f1=_fmt(100 * macro["f1"]),
                    ap=_fmt(s["mean_ap"]),
                )
            )
    if missing:
        md_lines.append("")
        md_lines.append("Missing priors: " + ", ".join(m["method"] for m in missing))
    (out_dir / "gene_recovery_priors.md").write_text("\n".join(md_lines) + "\n")
    return json_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Gene-set recovery of the curated deletion sets")
    parser.add_argument("--CBM", default="e_coli_core", choices=list(SUPPORTED_GEMS))
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--predictions-csv", default=None, help="Override the run's leave-out predictions CSV")
    parser.add_argument(
        "--priors",
        action="store_true",
        help="Also summarise the RetentionRate/GPRRole/Degree priors.",
    )
    args = parser.parse_args()
    predictions = (
        Path(args.predictions_csv)
        if args.predictions_csv
        else default_predictions_csv(args.CBM, args.run_name)
    )
    out = write(args.CBM, args.run_name, predictions)
    print(f"Wrote {out}")
    if args.priors:
        prior_out = write_priors(args.CBM, args.run_name)
        print(f"Wrote {prior_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
