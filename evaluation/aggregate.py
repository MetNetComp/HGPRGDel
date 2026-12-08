"""Fold-level aggregation of the outer-fold test metrics.

Turns the per-fold results in ``runs/<GEM>/<run_name>/summary.json`` written by
``python -m trainer.leaveout_train`` (or by any baseline runner that writes the same
layout) into, under ``runs/<GEM>/<run_name>/``:

    metrics_by_fold.csv    one row per fold
    metrics_summary.json   mean / s.d. / per-metric fold values
    metrics_summary.md     human-readable table

Classification metrics are computed per fold first, then reported as mean +- s.d.
across folds.

Usage (from the repository root)::

    python -m evaluation.aggregate --CBM e_coli_core
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from evaluation.paths import DEFAULT_RUN_NAME, SUPPORTED_GEMS, run_dir

METRIC_KEYS = ("accuracy", "precision_macro", "recall_macro", "f1_macro", "auc")


def _collect(summary: dict) -> dict[int, dict]:
    return {int(f["fold"]): f for f in summary.get("folds", [])}


def aggregate_run(cbm: str, run_name: str = DEFAULT_RUN_NAME, *, write: bool = True) -> dict:
    exp_dir = run_dir(cbm, run_name)
    summary_path = exp_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing {summary_path}")
    summary = json.loads(summary_path.read_text())

    folds = sorted(summary["folds"], key=lambda f: f["fold"])
    per_fold: list[dict] = []
    for fold in folds:
        test = fold.get("test", {})
        row = {"fold": fold["fold"], "theta": fold.get("theta")}
        for key in METRIC_KEYS:
            row[key] = test.get(key)
        per_fold.append(row)

    def _mean(key):
        vals = [r[key] for r in per_fold if r.get(key) is not None]
        return float(statistics.fmean(vals)) if vals else None

    def _std(key):
        vals = [r[key] for r in per_fold if r.get(key) is not None]
        return float(statistics.stdev(vals)) if len(vals) >= 2 else 0.0

    mean = {key: _mean(key) for key in METRIC_KEYS}
    std = {key: _std(key) for key in METRIC_KEYS}

    result = {
        "cbm": cbm,
        "run_name": run_name,
        "n_folds": len(per_fold),
        "n_target_dependent_genes": summary.get("n_target_dependent_genes"),
        "per_fold": per_fold,
        "mean": mean,
        "std": std,
    }

    if write:
        import csv

        exp_dir.mkdir(parents=True, exist_ok=True)
        with open(exp_dir / "metrics_by_fold.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=["fold", "theta", *METRIC_KEYS])
            writer.writeheader()
            writer.writerows(per_fold)
        (exp_dir / "metrics_summary.json").write_text(json.dumps(result, indent=2))

        lines = [
            f"# {cbm} / {run_name}",
            "",
            f"Outer folds: {len(per_fold)}  |  target-dependent genes: {summary.get('n_target_dependent_genes')}",
            "",
            "| Fold | theta | Accuracy | M-Prec | M-Recall | M-F1 | AUC |",
            "|------|-------|----------|--------|----------|------|-----|",
        ]
        for row in per_fold:
            auc = row["auc"]
            lines.append(
                f"| {row['fold']} | {row['theta']:.2f} | {row['accuracy']:.4f} | "
                f"{row['precision_macro']:.4f} | {row['recall_macro']:.4f} | "
                f"{row['f1_macro']:.4f} | {auc:.4f} |"
            )
        lines.append(
            f"| **mean** | | {mean['accuracy']:.4f} | {mean['precision_macro']:.4f} | "
            f"{mean['recall_macro']:.4f} | {mean['f1_macro']:.4f} | {mean['auc']:.4f} |"
        )
        lines.append(
            f"| **s.d.** | | {std['accuracy']:.4f} | {std['precision_macro']:.4f} | "
            f"{std['recall_macro']:.4f} | {std['f1_macro']:.4f} | {std['auc']:.4f} |"
        )
        (exp_dir / "metrics_summary.md").write_text("\n".join(lines) + "\n")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate per-fold metrics")
    parser.add_argument("--CBM", default="e_coli_core", choices=list(SUPPORTED_GEMS))
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    args = parser.parse_args()
    result = aggregate_run(args.CBM, args.run_name)
    print(json.dumps({"mean": result["mean"], "std": result["std"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
