"""Ranking statistics of the deletion-priority scores: AP, cumulative recall and k90.

Run from the repository root::

    python -m evaluation.ranking --CBM e_coli_core
    python -m evaluation.ranking --CBM iMM904 --method MyMethod=path/to/scores.csv

The reference is ``runs/<GEM>/<run_name>/scores/all_metabolites_predictions.csv`` (leave-out
scores, see :mod:`evaluation.score_leaveout`). Re-trained baselines
(:mod:`evaluation.baselines.scores`) and heuristic priors
(:mod:`evaluation.baselines.priors`) are compared with it when their score files exist.
Output: ``runs/<GEM>/<run_name>/analysis/ranking.json`` and ``ranking.md``.

Definitions
-----------
Score polarity
    ``Score`` / ``Prediction`` is the **retention probability** :math:`\\hat y_{g,m}`
    (higher = more likely retained). The deletion-priority score is
    :math:`1 - \\hat y_{g,m}` (higher = earlier deletion).
Average precision (AP), per target
    ``sklearn.metrics.average_precision_score(y_true = (True_Label == 0),
    y_score = 1 - retention)``; targets with ``n_gt == 0`` or ``n_gt == n`` are
    skipped; the GEM value is ``100 * mean(AP over targets)``. The random
    prevalence baseline is ``100 * mean(n_gt / n)`` over the same targets.
Cumulative-recall curve, per target
    With ``n`` scored genes and ``n_gt`` curated deletions, genes are ordered by
    decreasing deletion score and ``cumsum(ordered_gt) / n_gt`` is evaluated at
    ``k / n`` for ``k = 1..n``; that step function is resampled at
    ``K_FRACS = linspace(0.01, 1.0, 100)`` with ``numpy.interp``. The GEM curve
    is ``100 * mean(curve over targets)``. The ``Random`` curve is the identity.
``k90``
    The smallest ``x`` (in percent, on the ``K_FRACS * 100`` grid) at which the
    mean curve reaches ``90``, found by linear interpolation between the two
    bracketing grid points; ``None`` when the mean curve never reaches 90%.
Baseline coverage
    A method is skipped for a target when the target is absent, or when more
    than 1% of the target's genes are missing from its score file; missing genes
    are filled with retention ``1.0`` (deletion score ``0``).

Score files need ``Gene`` and ``Metabolite`` columns plus a retention-score column
(``Score`` by default, ``Prediction`` is accepted as a fallback). An optional
``binary_column`` enables the work-ratio ECDF for that method.

Auxiliary output: :func:`_summarize_work_ratio` gives the ratio
:math:`W = |S_{curated}| / |S_{pred}|` per target and its ECDF (``work_ratio`` for the
reference, ``work_ratio_by_method`` for methods that carry a binary set).
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from evaluation.paths import DEFAULT_RUN_NAME, SUPPORTED_GEMS, analysis_dir, predictions_csv

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
K_FRACS: np.ndarray = np.linspace(0.01, 1.0, 100)
"""Fraction-of-genes-examined grid of the cumulative-recall curves."""

BASELINE_METHODS: tuple[str, ...] = ("GraphGDel", "NMA", "DeepGDel", "DNN")
#: Leave-out heuristic priors from ``evaluation/baselines/priors.py``.
SIMPLE_PRIOR_METHODS: tuple[str, ...] = ("RetentionRate", "GPRRole", "Degree")
CURVE_METHODS: tuple[str, ...] = ("HGPRGDel", *BASELINE_METHODS, "Random")
REFERENCE_NAME = "HGPRGDel"

_MISSING_FRACTION_TOLERANCE = 0.01
"""Skip a target for a baseline when more than 1% of its genes are missing."""


@dataclass(frozen=True)
class ScoreSource:
    """One method's per-(gene, metabolite) retention scores.

    ``polarity`` is ``"retention"`` for the released convention (higher = more
    likely retained, deletion score ``1 - value``) or ``"deletion"`` when the
    column already stores the deletion-priority score.
    """

    name: str
    path: Path
    score_column: str = "Score"
    binary_column: str | None = None
    polarity: str = "retention"


_REGISTRY: dict[str, ScoreSource] = {}


def register_method(
    name: str,
    path: str | Path,
    *,
    score_column: str = "Score",
    binary_column: str | None = None,
    polarity: str = "retention",
) -> ScoreSource:
    """Register ``name -> scores CSV`` for the next :func:`compute` call."""
    if polarity not in ("retention", "deletion"):
        raise ValueError(f"Unknown polarity {polarity!r}; expected retention|deletion")
    source = ScoreSource(
        name=name,
        path=Path(path),
        score_column=score_column,
        binary_column=binary_column,
        polarity=polarity,
    )
    _REGISTRY[name] = source
    return source


def registered_methods() -> dict[str, ScoreSource]:
    """A copy of the current registry."""
    return dict(_REGISTRY)


def clear_registry() -> None:
    """Drop every registered method."""
    _REGISTRY.clear()


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_reference(predictions_csv: str | Path) -> dict[str, dict[str, tuple[float, int]]]:
    """Read a predictions CSV into ``{metabolite: {gene: (retention, label)}}``.

    ``label == -1`` marks an unlabelled roster slot and is preserved here; the
    caller decides whether to keep it.
    """
    by_met: dict[str, dict[str, tuple[float, int]]] = {}
    with Path(predictions_csv).open(newline="") as handle:
        for row in csv.DictReader(handle):
            by_met.setdefault(row["Metabolite"], {})[row["Gene"]] = (
                float(row["Prediction"]),
                int(float(row["True_Label"])),
            )
    return by_met


def load_binary(predictions_csv: str | Path) -> dict[str, dict[str, int]]:
    """Read the exported ``Binary_Prediction`` column (``0`` = predicted deleted)."""
    by_met: dict[str, dict[str, int]] = {}
    with Path(predictions_csv).open(newline="") as handle:
        for row in csv.DictReader(handle):
            if "Binary_Prediction" not in row:
                raise KeyError(
                    f"{predictions_csv} has no Binary_Prediction column; "
                    "the work-ratio ECDF needs an exported binary set"
                )
            by_met.setdefault(row["Metabolite"], {})[row["Gene"]] = int(
                float(row["Binary_Prediction"])
            )
    return by_met


def _pick_column(fieldnames: Sequence[str], requested: str, name: str) -> str:
    if requested in fieldnames:
        return requested
    for fallback in ("Score", "Prediction"):
        if fallback in fieldnames:
            return fallback
    raise KeyError(
        f"{name}: none of {requested!r}, 'Score', 'Prediction' found in {list(fieldnames)}"
    )


def load_method_scores(source: ScoreSource) -> dict[str, dict[str, float]]:
    """Read a registered scores CSV into ``{metabolite: {gene: deletion score}}``.

    The returned value is already the deletion-priority score (higher = earlier
    deletion), i.e. ``1 - value`` for the released retention convention.
    """
    path = Path(source.path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        column = _pick_column(reader.fieldnames or [], source.score_column, source.name)
        by_met: dict[str, dict[str, float]] = {}
        for row in reader:
            value = float(row[column])
            if source.polarity == "retention":
                value = 1.0 - value
            by_met.setdefault(row["Metabolite"], {})[row["Gene"]] = value
    return by_met


def _load_method_binary(source: ScoreSource) -> dict[str, set[str]] | None:
    """Deletion sets for a method, from the reference CSV or an explicit column."""
    if source.binary_column is None:
        return None
    path = Path(source.path)
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        column = _pick_column(reader.fieldnames or [], source.binary_column, source.name)
        deleted: dict[str, set[str]] = {}
        for row in reader:
            # The released convention is 0 = deleted for Binary_Prediction.
            if column == "Binary_Prediction":
                is_deleted = int(float(row[column])) == 0
            else:
                is_deleted = bool(int(float(row[column])))
            if is_deleted:
                deleted.setdefault(row["Metabolite"], set()).add(row["Gene"])
    return deleted


# --------------------------------------------------------------------------- #
# Metric cores
# --------------------------------------------------------------------------- #
def average_precision(gt: np.ndarray, deletion_scores: np.ndarray) -> float:
    """Per-target average precision of the deletion ranking."""
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(gt.astype(float), deletion_scores))


def cumulative_recall_curve(
    gt: np.ndarray, deletion_scores: np.ndarray, k_fracs: np.ndarray = K_FRACS
) -> np.ndarray | None:
    """``interp(k_fracs, k/n, cumsum(gt in deletion order)/n_gt)``; ``None`` if degenerate."""
    n_gt = int(gt.sum())
    n = int(gt.size)
    if n_gt == 0 or n_gt == n:
        return None
    xs = np.arange(1, n + 1) / float(n)
    order = np.argsort(-deletion_scores)
    cumulative = np.cumsum(gt[order]) / float(n_gt)
    return np.interp(k_fracs, xs, cumulative)


def mean_curve_and_k90(
    curves: Sequence[np.ndarray], k_fracs: np.ndarray = K_FRACS
) -> tuple[np.ndarray | None, float | None]:
    """Mean curve (in %) and its ``k90``; as defined in the module docstring."""
    if not curves:
        return None, None
    mean_curve = np.mean(np.stack(curves, axis=0), axis=0) * 100.0
    return mean_curve, k90_from_curve(mean_curve, k_fracs)


def k90_from_curve(mean_curve_pct: np.ndarray, k_fracs: np.ndarray = K_FRACS) -> float | None:
    """Smallest x (in %) at which the mean curve reaches 90%, or ``None``.

    Linear interpolation between the two bracketing ``k_fracs * 100`` grid points;
    returns ``None`` when the curve ends below 90%.
    """
    xs = k_fracs * 100.0
    if float(mean_curve_pct[-1]) < 90.0 - 1e-8:
        return None
    hit = np.where(mean_curve_pct >= 90.0 - 1e-8)[0]
    i = int(hit[0])
    if i == 0:
        return float(xs[0])
    x0, x1 = float(xs[i - 1]), float(xs[i])
    y0, y1 = float(mean_curve_pct[i - 1]), float(mean_curve_pct[i])
    if y1 <= y0:
        return x1
    return x0 + (90.0 - y0) / (y1 - y0) * (x1 - x0)


# --------------------------------------------------------------------------- #
# GEM-level computation
# --------------------------------------------------------------------------- #
def _scored_metabolites(reference: Mapping[str, Mapping[str, tuple[float, int]]]) -> list[str]:
    """Targets with at least one labelled row, in sorted order."""
    out = []
    for met, pairs in reference.items():
        if any(label >= 0 for _score, label in pairs.values()):
            out.append(met)
    return sorted(out)


def compute(
    cbm: str,
    reference_csv: str | Path,
    sources: Mapping[str, ScoreSource] | None = None,
    *,
    metabolites: Iterable[str] | None = None,
) -> dict:
    """Compute AP, cumulative-recall curves and k90 for one GEM.

    ``reference_csv`` supplies both the ground truth (``True_Label``), the gene
    roster and the HGPRGDel ranking. ``sources`` are the baseline methods.
    """
    sources = dict(sources if sources is not None else _REGISTRY)
    reference = load_reference(reference_csv)
    reference_binary = None
    try:
        reference_binary = load_binary(reference_csv)
    except KeyError:
        pass

    method_scores = {name: load_method_scores(src) for name, src in sources.items()}
    method_binary = {
        name: _load_method_binary(src) for name, src in sources.items()
    }

    mets = list(metabolites) if metabolites is not None else _scored_metabolites(reference)
    mets = sorted(mets)

    # Include every registered method in the curve map (baselines, simple priors,
    # and any --method extras), not only the hard-coded CURVE_METHODS list.
    curve_names = list(dict.fromkeys([*CURVE_METHODS, *method_scores.keys()]))

    aps: list[float] = []
    ap_rand: list[float] = []
    ap_by_method: dict[str, list[float]] = {name: [] for name in method_scores}
    curves: dict[str, list[np.ndarray]] = {name: [] for name in curve_names}
    coverage: dict[str, dict[str, int]] = {
        name: {"used": 0, "skipped": 0} for name in method_scores
    }
    work_ratio: list[dict] = []
    work_ratio_by_method: dict[str, list[dict]] = {name: [] for name in method_scores}

    for met in mets:
        pairs = reference.get(met)
        if not pairs:
            continue
        genes = sorted(pairs)
        labels = np.array([pairs[g][1] for g in genes], dtype=int)
        retention = np.array([pairs[g][0] for g in genes], dtype=float)
        gt = labels == 0
        n_gt = int(gt.sum())
        n = int(labels.size)
        if n_gt == 0 or n_gt == n:
            continue

        deletion_reference = 1.0 - retention
        aps.append(average_precision(gt, deletion_reference))
        ap_rand.append(n_gt / float(n))

        curve = cumulative_recall_curve(gt, deletion_reference)
        if curve is not None:
            curves[REFERENCE_NAME].append(curve)
        curves["Random"].append(K_FRACS.copy())

        if reference_binary is not None and met in reference_binary:
            n_pred = sum(
                1 for g in genes if reference_binary[met].get(g, 1) == 0
            )
            work_ratio.append(
                {
                    "metabolite": met,
                    "n_gt": n_gt,
                    "n_pred": n_pred,
                    "w": (n_gt / float(n_pred)) if n_pred else None,
                }
            )

        # Per-method ECDF, for every registered method that ships a binary set.
        for name, deleted in method_binary.items():
            if deleted is None or met not in deleted:
                continue
            n_pred_method = len(deleted[met])
            if n_pred_method:
                work_ratio_by_method[name].append(
                    {
                        "metabolite": met,
                        "n_gt": n_gt,
                        "n_pred": n_pred_method,
                        "w": n_gt / float(n_pred_method),
                    }
                )

        for name, scores in method_scores.items():
            if met not in scores:
                coverage[name]["skipped"] += 1
                continue
            vals = []
            missing = 0
            for gene in genes:
                if gene in scores[met]:
                    vals.append(scores[met][gene])
                else:
                    missing += 1
                    # Missing gene -> retention 1.0 -> deletion score 0.0 .
                    vals.append(0.0)
            if missing / float(n) > _MISSING_FRACTION_TOLERANCE:
                coverage[name]["skipped"] += 1
                continue
            coverage[name]["used"] += 1
            deletion_method = np.asarray(vals, dtype=float)
            ap_by_method[name].append(average_precision(gt, deletion_method))
            method_curve = cumulative_recall_curve(gt, deletion_method)
            if method_curve is not None:
                curves[name].append(method_curve)

    out: dict = {
        "cbm": cbm,
        "reference_csv": str(reference_csv),
        "k_fracs": K_FRACS.tolist(),
        "n_targets_considered": len(mets),
        "n_targets_used": len(curves[REFERENCE_NAME]),
        "ap": 100.0 * float(np.mean(aps)) if aps else None,
        "ap_rand": 100.0 * float(np.mean(ap_rand)) if ap_rand else None,
        "ap_by_method": {
            name: (100.0 * float(np.mean(vals)) if vals else None)
            for name, vals in ap_by_method.items()
        },
        "n_ap_by_method": {name: len(vals) for name, vals in ap_by_method.items()},
        "coverage": coverage,
        "curves": {},
        "k90": {},
        "n_curve": {},
        "methods": {
            name: {
                "path": str(src.path),
                "score_column": src.score_column,
                "polarity": src.polarity,
            }
            for name, src in sources.items()
        },
        "work_ratio": _summarize_work_ratio(work_ratio),
        "work_ratio_by_method": {
            name: _summarize_work_ratio(rows) for name, rows in work_ratio_by_method.items()
        },
    }
    for name in curve_names:
        mean_curve, k90 = mean_curve_and_k90(curves[name])
        out["curves"][name] = mean_curve.tolist() if mean_curve is not None else None
        out["k90"][name] = k90
        out["n_curve"][name] = len(curves[name])
    out["curve_methods"] = curve_names
    return out


def _summarize_work_ratio(rows: list[dict]) -> dict:
    """ECDF of ``W = |S_curated| / |S_pred|`` over targets with a binary set."""
    if not rows:
        return {"values": [], "ecdf": None, "x_cap": 3.0}
    values = np.array([r["w"] for r in rows if r["w"] is not None], dtype=float)
    if values.size == 0:
        return {"values": [], "ecdf": None, "x_cap": 3.0}
    ordered = np.sort(values)
    ecdf_y = np.arange(1, ordered.size + 1) / float(ordered.size)
    grid = np.linspace(0.0, 3.0, 121)
    # Right-continuous ECDF evaluated on the capped grid.
    ecdf_grid = np.searchsorted(ordered, grid, side="right") / float(ordered.size)
    return {
        "values": rows,
        "mean_w": float(values.mean()),
        "median_w": float(np.median(values)),
        "x_cap": 3.0,
        "ecdf": {"x": ordered.tolist(), "y": ecdf_y.tolist()},
        "ecdf_capped": {"x": grid.tolist(), "y": ecdf_grid.tolist()},
    }


# --------------------------------------------------------------------------- #
# Outputs
# --------------------------------------------------------------------------- #
def write(
    cbm: str,
    run_name: str,
    reference_csv: str | Path,
    sources: Mapping[str, ScoreSource] | None = None,
    *,
    result: dict | None = None,
) -> Path:
    """Compute (unless ``result`` is given) and write ``analysis/ranking.json`` and ``.md``."""
    result = result if result is not None else compute(cbm, reference_csv, sources)
    out = analysis_dir(cbm, run_name) / "ranking.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    _write_markdown(cbm, run_name, result, out.with_suffix(".md"))
    return out


def _write_markdown(cbm: str, run_name: str, result: dict, path: Path) -> None:
    lines = [
        f"# Ranking statistics: {cbm} / {run_name}",
        "",
        f"Reference predictions: `{result['reference_csv']}`",
        f"Targets used: {result['n_targets_used']} of {result['n_targets_considered']} considered",
        "",
        f"Mean AP (HGPRGDel): **{_fmt(result['ap'])}** vs random prevalence {_fmt(result['ap_rand'])}",
        "",
        "| Method | mean AP (%) | k90 (%) | targets in curve | used / skipped |",
        "|---|---|---|---|---|",
    ]
    table_methods = result.get("curve_methods") or list(CURVE_METHODS)
    for name in table_methods:
        if name == REFERENCE_NAME:
            ap = result["ap"]
            used = f"{result['n_curve'][name]} / 0"
        elif name == "Random":
            ap = None
            used = f"{result['n_curve'][name]} / 0"
        else:
            ap = result["ap_by_method"].get(name)
            coverage = result["coverage"].get(name)
            used = f"{coverage['used']} / {coverage['skipped']}" if coverage else "-"
        lines.append(
            f"| {name} | {_fmt(ap)} | {_fmt(result['k90'].get(name))} | "
            f"{result['n_curve'].get(name, 0)} | {used} |"
        )
    lines.append("")
    lines.append(
        "Mean AP is taken over targets with `0 < n_gt < n`; cumulative recall is resampled on "
        "`linspace(0.01, 1, 100)`; `k90` is linearly interpolated where the mean curve crosses 90%."
    )
    lines.append("")
    lines.append(
        "Work-ratio ECDF (auxiliary): `W = |S_curated| / |S_pred|` per target; the "
        "HGPRGDel series is `work_ratio`, per-method series are in "
        "`work_ratio_by_method` (a method needs a `binary_column` to appear)."
    )
    path.write_text("\n".join(lines) + "\n")


def _fmt(value: float | None) -> str:
    return "NA" if value is None else f"{value:.2f}"


# --------------------------------------------------------------------------- #
# Discovery of comparison methods
# --------------------------------------------------------------------------- #
def discover_baseline_sources(cbm: str) -> tuple[dict[str, ScoreSource], list[dict]]:
    """Register every exported baseline score CSV for one GEM; report the rest missing.

    A baseline contributes a curve only if its leave-out run exported
    ``analysis/ranking_scores.csv`` (see :mod:`evaluation.baselines.scores`).
    Returns ``(registered, missing)``.
    """
    from evaluation.baselines.scores import ranking_scores_path

    registered: dict[str, ScoreSource] = {}
    missing: list[dict] = []
    for method in BASELINE_METHODS:
        csv_path = ranking_scores_path(cbm, method)
        if csv_path.is_file():
            registered[method] = register_method(
                method, csv_path, score_column="Score", polarity="retention"
            )
        else:
            missing.append(
                {
                    "status": "missing",
                    "method": method,
                    "cbm": cbm,
                    "expected": str(csv_path),
                    "reason": "no ranking_scores.csv; run `python -m evaluation.baselines.scores`",
                }
            )
    return registered, missing


def discover_simple_prior_sources(cbm: str) -> tuple[dict[str, ScoreSource], list[dict]]:
    """Register every heuristic-prior score CSV for one GEM.

    Priors live under ``runs/<GEM>/prior_<Name>/analysis/ranking_scores.csv``.
    Returns ``(registered, missing)``.
    """
    from evaluation.baselines.priors import scores_csv_path

    registered: dict[str, ScoreSource] = {}
    missing: list[dict] = []
    for method in SIMPLE_PRIOR_METHODS:
        csv_path = scores_csv_path(cbm, method)
        if csv_path.is_file():
            registered[method] = register_method(
                method, csv_path, score_column="Score", polarity="retention"
            )
        else:
            missing.append(
                {
                    "status": "missing",
                    "method": method,
                    "cbm": cbm,
                    "expected": str(csv_path),
                    "reason": "no ranking_scores.csv; run `python -m evaluation.baselines.priors`",
                }
            )
    return registered, missing


def discover_all_sources(cbm: str) -> tuple[dict[str, ScoreSource], list[dict]]:
    """Baselines plus heuristic priors for one GEM."""
    registered, missing = discover_baseline_sources(cbm)
    prior_reg, prior_miss = discover_simple_prior_sources(cbm)
    registered.update(prior_reg)
    missing.extend(prior_miss)
    return registered, missing


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Ranking statistics (AP, cumulative recall, k90) of the leave-out scores"
    )
    parser.add_argument("--CBM", default="e_coli_core", choices=list(SUPPORTED_GEMS))
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument(
        "--predictions-csv",
        default=None,
        help="Override the run's leave-out predictions CSV.",
    )
    parser.add_argument(
        "--method",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Register an extra method scores CSV (retention column 'Score' or 'Prediction').",
    )
    args = parser.parse_args()

    reference = (
        Path(args.predictions_csv)
        if args.predictions_csv
        else predictions_csv(args.CBM, args.run_name)
    )
    clear_registry()
    discover_all_sources(args.CBM)
    for item in args.method:
        name, _, raw = item.partition("=")
        register_method(name.strip(), raw.strip())
    out = write(args.CBM, args.run_name, reference)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
