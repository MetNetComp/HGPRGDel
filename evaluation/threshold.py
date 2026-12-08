"""Binary decision rule applied to the retention scores.

The model outputs a continuous retention probability per (gene, target metabolite) pair.
``Binary_Prediction`` is its binarisation, ``1 if score > theta else 0``: ``0`` means
"predicted deleted" and ``1`` means "predicted retained".

Leave-out scoring (:mod:`evaluation.score_leaveout`) binarises every target with the
threshold of the fold that held it out, i.e. the macro-F1-optimal theta selected on that
fold's own inner validation metabolites (:func:`apply_per_fold_binary`). The outer test
fold never influences the threshold applied to it.

For analyses that need one scalar threshold, :func:`resolve_theta` offers:

``fold_theta_mean``
    The mean of the per-fold inner-validation thresholds (default).
``quickrun``
    One global theta tuned on the fold-1 outer-training metabolites' evaluable pairs,
    maximising macro-F1 over the threshold grid. This matches ``quickrun/``; it is not
    leak-free for the fold-1 test metabolites.
``explicit``
    A caller-supplied constant.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

THRESHOLD_MODES = ("fold_theta_mean", "quickrun", "explicit")

#: Scalar mode used when a caller does not name one.
DEFAULT_THRESHOLD_MODE = "fold_theta_mean"


def configured_theta_mode() -> str:
    """The default scalar threshold mode (``fold_theta_mean``)."""
    return DEFAULT_THRESHOLD_MODE


def fold0_train_metabolites(cbm: str) -> list[str]:
    """Outer-training metabolites of the first fold (the quickrun theta-tuning partition)."""
    from evaluation.splits import load_splits

    splits = load_splits(cbm)
    first = next(f for f in splits["folds"] if f["fold"] == 1)
    return sorted(set(splits["target_metabolites"]) - set(first["outer_test"]))


def fold_theta_mean(fold_thetas: Sequence[float]) -> float:
    """Mean of the per-fold thresholds recorded by a leave-out training run."""
    values = [float(t) for t in fold_thetas]
    if not values:
        raise ValueError("fold_theta_mean requires at least one per-fold threshold")
    return float(sum(values) / len(values))


def quickrun_threshold(rows: Iterable[dict], cbm: str) -> float:
    """Global threshold tuned on the fold-1 outer-training metabolites."""
    from utils.prediction_threshold import global_threshold_from_train_rows

    return float(global_threshold_from_train_rows(list(rows), fold0_train_metabolites(cbm)))


def resolve_theta(
    mode: str | None,
    *,
    cbm: str,
    rows: Iterable[dict],
    fold_thetas: Sequence[float] | None = None,
    explicit: float | None = None,
) -> float:
    """Resolve one scalar threshold from the named mode (``None`` = ``fold_theta_mean``)."""
    if mode is None:
        mode = configured_theta_mode()
    if mode not in THRESHOLD_MODES:
        raise ValueError(f"Unknown theta mode {mode!r}; expected one of {THRESHOLD_MODES}")
    if mode == "fold_theta_mean":
        if not fold_thetas:
            raise ValueError("mode 'fold_theta_mean' needs the run's per-fold thresholds")
        return fold_theta_mean(fold_thetas)
    if mode == "quickrun":
        return quickrun_threshold(rows, cbm)
    if explicit is None:
        raise ValueError("mode 'explicit' needs a threshold value")
    return float(explicit)


def apply_binary(rows: list[dict], theta: float) -> None:
    """Write ``Binary_Prediction`` into ``rows`` in place using one scalar ``theta``."""
    for row in rows:
        row["Binary_Prediction"] = int(1 if float(row["Prediction"]) > float(theta) else 0)


def apply_per_fold_binary(
    rows: list[dict],
    target_fold: Mapping[str, int],
    fold_thetas: Mapping[int, float],
) -> None:
    """Write ``Binary_Prediction`` in place using, per row, the theta of its target's fold.

    ``target_fold`` maps a target metabolite to the outer fold that held it out and
    ``fold_thetas`` maps a fold to its inner-validation threshold.
    """
    for row in rows:
        theta = float(fold_thetas[int(target_fold[row["Metabolite"]])])
        row["Binary_Prediction"] = int(1 if float(row["Prediction"]) > theta else 0)
