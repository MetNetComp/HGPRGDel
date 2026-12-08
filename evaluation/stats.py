"""Paired significance tests over the outer folds.

Given the per-fold metric values of two methods evaluated on the same outer folds,
this reports:

    * two-sided Wilcoxon signed-rank test
    * one-sided Wilcoxon signed-rank test (``a > b``)
    * paired 95% confidence interval of the mean difference
    * Cohen's d_z (paired effect size)
    * Nadeau-Bengio corrected resampled t-test

Two honesty constraints are built in rather than left to the reader.

**The Wilcoxon p-value has a floor.** With ``k`` pairs and no ties, the smallest
attainable two-sided p-value is ``2 / 2**k``; for the five outer folds that is
``0.0625``, and the one-sided floor is ``0.03125``. A report of ``p = 0.0625`` is
therefore *the test saturating*, not evidence against an effect. The output records
``wilcoxon_min_attainable_p`` and whether the observed value hit it, so a five-fold
Wilcoxon is never read as if it could reach ``0.05``.

**The Nadeau-Bengio sample sizes are per fold.** The correction inflates the
variance of the ``k`` paired differences by ``(1/k + n_test/n_train)`` to account for
the dependence between cross-validation folds; the statistic is referred to a t
distribution with ``k - 1`` degrees of freedom. Because the folds do not all hold the
same number of targets (e.g. ``e_coli_core`` has 41 targets in five folds), the ratio
is not constant. This module accepts ``n_train`` / ``n_test`` as *sequences* and uses
the mean ratio, recording every per-fold ratio so the aggregation is auditable. The
classic single-ratio form is the degenerate case of a constant sequence.

Usage (from the repository root)
--------------------------------
    python -m evaluation.stats --a runs/<GEM>/leaveout/summary.json \\
        --b runs/<GEM>/baseline_GraphGDel/summary.json --nb-perfold
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np


def _as_float_sequence(value: float | Sequence[float] | None) -> np.ndarray | None:
    """Normalise a scalar-or-sequence argument to a float array."""
    if value is None:
        return None
    if np.isscalar(value):
        return np.asarray([float(value)], dtype=float)
    array = np.asarray([float(v) for v in value], dtype=float)
    if array.size == 0:
        raise ValueError("sample-size arguments must not be empty")
    return array


def _broadcast_to_k(sizes: np.ndarray | None, k: int, label: str) -> np.ndarray | None:
    """Either one value (applied to every fold) or exactly ``k`` per-fold values."""
    if sizes is None:
        return None
    if sizes.size == 1:
        return np.repeat(sizes, k)
    if sizes.size != k:
        raise ValueError(f"{label} has {sizes.size} values but there are {k} folds")
    return sizes


def paired_t_ci(diffs: np.ndarray, confidence: float = 0.95) -> tuple[float, float]:
    from scipy import stats

    n = len(diffs)
    mean = float(diffs.mean())
    if n < 2:
        return (mean, mean)
    sem = float(diffs.std(ddof=1) / np.sqrt(n))
    tcrit = float(stats.t.ppf(0.5 + confidence / 2, df=n - 1))
    return (mean - tcrit * sem, mean + tcrit * sem)


def cohens_dz(diffs: np.ndarray) -> float | None:
    """Paired effect size: mean difference over the sd of the differences."""
    if len(diffs) < 2:
        return None
    sd = float(diffs.std(ddof=1))
    if sd == 0:
        return None
    return float(diffs.mean() / sd)


def wilcoxon_min_attainable_p(n: int, alternative: str = "two-sided") -> float:
    """Smallest p the signed-rank test can return with ``n`` pairs and no ties.

    With all differences on one side, every sign assignment is equally likely, so the
    extreme tail has probability ``2**-n``; doubling it for a two-sided test gives
    ``2 / 2**n``. Ties can only raise the floor, never lower it.
    """
    if n < 1:
        return 1.0
    one_sided = 2.0 ** (-n)
    if alternative == "two-sided":
        return min(1.0, 2.0 * one_sided)
    return min(1.0, one_sided)


def wilcoxon(a: np.ndarray, b: np.ndarray, alternative: str = "two-sided") -> float:
    from scipy import stats

    diffs = a - b
    if np.allclose(diffs, 0.0):
        return 1.0
    return float(stats.wilcoxon(a, b, alternative=alternative).pvalue)


def nadeau_bengio_t(
    a: np.ndarray,
    b: np.ndarray,
    n_train: float | Sequence[float],
    n_test: float | Sequence[float],
) -> dict:
    """Corrected resampled t-test (Nadeau & Bengio, 2003).

    ``n_train`` / ``n_test`` may be a single number (the classic constant-ratio form)
    or one value per fold, in which case the mean test/train ratio is used.
    """
    from scipy import stats

    diffs = a - b
    k = len(diffs)
    nan = float("nan")
    if k < 2:
        return {"t": nan, "p": nan, "df": 0, "mean_test_to_train_ratio": None, "ratios": None}

    train = _broadcast_to_k(_as_float_sequence(n_train), k, "n_train")
    test = _broadcast_to_k(_as_float_sequence(n_test), k, "n_test")
    if train is None or test is None:
        return {"t": nan, "p": nan, "df": 0, "mean_test_to_train_ratio": None, "ratios": None}
    if np.any(train <= 0):
        raise ValueError("n_train must be positive for every fold")
    ratios = test / train
    mean_ratio = float(ratios.mean())

    mean = float(diffs.mean())
    var = float(diffs.var(ddof=1))
    corrected_var = (1.0 / k + mean_ratio) * var
    if corrected_var <= 0:
        # Zero variance: identical fold differences. p = 1 when there is also no shift.
        if abs(mean) < 1e-12:
            t, p = 0.0, 1.0
        else:
            t, p = (float("inf") if mean > 0 else float("-inf")), 0.0
    else:
        t = mean / np.sqrt(corrected_var)
        p = float(2 * stats.t.sf(abs(t), df=k - 1))
    return {
        "t": float(t),
        "p": p,
        "df": k - 1,
        "mean_test_to_train_ratio": mean_ratio,
        "ratios": [float(r) for r in ratios],
    }


def compare(
    a_values: list[float],
    b_values: list[float],
    *,
    a_name: str = "A",
    b_name: str = "B",
    n_train: float | Sequence[float] | None = None,
    n_test: float | Sequence[float] | None = None,
) -> dict:
    a = np.asarray(a_values, dtype=float)
    b = np.asarray(b_values, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired arrays must have the same length: {a.shape} vs {b.shape}")

    diffs = a - b
    lo, hi = paired_t_ci(diffs)
    nb = nadeau_bengio_t(a, b, n_train, n_test) if (n_train and n_test) else None

    two_sided_p = wilcoxon(a, b, "two-sided")
    one_sided_p = wilcoxon(a, b, "greater")
    floor_two = wilcoxon_min_attainable_p(len(a), "two-sided")
    floor_one = wilcoxon_min_attainable_p(len(a), "greater")

    return {
        "a_name": a_name,
        "b_name": b_name,
        "n_folds": int(len(a)),
        "per_fold_a": [float(v) for v in a],
        "per_fold_b": [float(v) for v in b],
        "per_fold_diff": [float(v) for v in diffs],
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "mean_diff": float(diffs.mean()),
        "sd_diff": float(diffs.std(ddof=1)) if len(diffs) > 1 else None,
        "paired_ci_95": [lo, hi],
        "cohens_dz": cohens_dz(diffs),
        "wilcoxon_two_sided_p": two_sided_p,
        "wilcoxon_one_sided_p": one_sided_p,
        "wilcoxon_min_attainable_p_two_sided": floor_two,
        "wilcoxon_min_attainable_p_one_sided": floor_one,
        "wilcoxon_two_sided_at_floor": bool(abs(two_sided_p - floor_two) < 1e-12),
        "wilcoxon_one_sided_at_floor": bool(abs(one_sided_p - floor_one) < 1e-12),
        "nadeau_bengio_t": None if nb is None else nb["t"],
        "nadeau_bengio_p": None if nb is None else nb["p"],
        "nadeau_bengio_df": None if nb is None else nb["df"],
        "nadeau_bengio_mean_test_to_train_ratio": None if nb is None else nb["mean_test_to_train_ratio"],
        "nadeau_bengio_per_fold_ratios": None if nb is None else nb["ratios"],
        "n_train": None if n_train is None else list(_as_float_sequence(n_train)),
        "n_test": None if n_test is None else list(_as_float_sequence(n_test)),
        "power_note": (
            f"n={len(a)} folds: the Wilcoxon signed-rank test cannot return a two-sided "
            f"p below {floor_two:.4f} (one-sided {floor_one:.4f}), because each of the "
            f"{len(a)} fold pairs can only be on one side. Treat an at-floor p as "
            f"'test saturated', not as a non-significant effect."
        ),
    }


def _load_fold_values(path: Path, metric: str, method_label: str) -> list[float]:
    payload = json.loads(path.read_text())
    if "folds" in payload and payload["folds"] and "test" in payload["folds"][0]:
        return [float(f["test"][metric]) for f in payload["folds"]]
    if "per_fold" in payload:
        return [float(r[metric]) for r in payload["per_fold"]]
    raise ValueError(f"Cannot find per-fold '{metric}' values in {path} ({method_label})")


def per_fold_sample_sizes(summary_path: Path, n_genes: int | None = None) -> tuple[list[float], list[float]]:
    """Per-fold ``(n_train, n_test)`` for the Nadeau-Bengio correction.

    ``n_test`` is the fold's evaluated pair count (``test.n``, i.e. target-dependent
    pairs of the held-out targets). ``n_train`` is the training pair count implied by
    the fold's inner-training metabolites times the target-dependent gene count, which
    ``trainer.leaveout_train`` records as ``n_target_dependent_genes`` in ``summary.json``.
    """
    payload = json.loads(summary_path.read_text())
    folds = payload.get("folds")
    if not folds:
        raise ValueError(f"{summary_path} has no 'folds' block")
    genes = int(n_genes if n_genes is not None else payload.get("n_target_dependent_genes") or 0)
    if genes <= 0:
        raise ValueError(
            f"{summary_path} does not record 'n_target_dependent_genes'; pass --n-genes"
        )
    n_train: list[float] = []
    n_test: list[float] = []
    for fold in folds:
        inner_train = fold.get("inner_train_metabolites")
        if inner_train is None:
            raise ValueError(
                f"{summary_path} fold {fold.get('fold')} has no 'inner_train_metabolites'; "
                "cannot derive per-fold n_train"
            )
        n_train.append(float(len(inner_train) * genes))
        n_test.append(float(fold["test"]["n"]))
    return n_train, n_test


def main() -> int:
    parser = argparse.ArgumentParser(description="Paired significance tests over folds")
    parser.add_argument("--a", required=True, help="summary.json (or metrics_summary.json) for method A")
    parser.add_argument("--b", required=True, help="summary.json (or metrics_summary.json) for method B")
    parser.add_argument("--metric", default="f1_macro")
    parser.add_argument("--a-name", default="A")
    parser.add_argument("--b-name", default="B")
    parser.add_argument("--n-train", default=None,
                        help="Nadeau-Bengio training size: one number or comma-separated per fold")
    parser.add_argument("--n-test", default=None,
                        help="Nadeau-Bengio test size: one number or comma-separated per fold")
    parser.add_argument("--nb-perfold", action="store_true",
                        help="Derive per-fold n_train/n_test from the method-A summary.json")
    parser.add_argument("--n-genes", type=int, default=None,
                        help="Target-dependent gene count (default: read from the summary)")
    args = parser.parse_args()

    a_path, b_path = Path(args.a), Path(args.b)
    a = _load_fold_values(a_path, args.metric, args.a_name)
    b = _load_fold_values(b_path, args.metric, args.b_name)

    def _parse(raw: str | None) -> list[float] | None:
        if raw is None:
            return None
        return [float(part) for part in raw.split(",") if part.strip()]

    n_train, n_test = _parse(args.n_train), _parse(args.n_test)
    if args.nb_perfold:
        n_train, n_test = per_fold_sample_sizes(a_path, args.n_genes)

    result = compare(
        a, b, a_name=args.a_name, b_name=args.b_name, n_train=n_train, n_test=n_test
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
