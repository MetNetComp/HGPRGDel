"""Leave-out heuristic ranking priors (simple baselines without a learned model).

Three label-leak-free heuristics. Each prior scores every gene--metabolite pair of a
held-out outer fold using **only** statistics from that fold's outer-training
metabolites (and/or the static GEM graph). Scores are pooled across folds into one
full-roster CSV with columns ``Gene,Metabolite,Score,True_Label`` (retention polarity)
plus an optional ``Binary_Prediction`` column for gene-set recovery.

Priors
------
``RetentionRate``
    Per-gene mean retention label (:math:`P(\\mathrm{True\\_Label}=1 \\mid g)`)
    on the outer-train metabolites; applied to every test metabolite of the fold.
``GPRRole``
    Exclusive gene GPR role (AND / OR / SINGLE / MIXED / EMPTY) from the GEM
    reaction rules; each role's mean train-fold retention becomes the score.
``Degree``
    Gene reaction degree (unique reactions whose GPR mentions the gene), min-max
    normalised to :math:`[0, 1]` as a retention score. Structure only (no labels), but
    still emitted under the leave-out fold roster for a fair comparison.

Outputs (per prior)::

    runs/<GEM>/prior_<Name>/analysis/ranking_scores.csv
    runs/<GEM>/prior_<Name>/analysis/ranking_scores_meta.json
    runs/<GEM>/<run_name>/analysis/simple_priors.json        (manifest)

Usage (from the repository root; unzip ``Data/<GEM>.zip`` first)::

    python -m evaluation.baselines.priors --CBM e_coli_core
    python -m evaluation.baselines.priors --CBM iMM904 --prior GPRRole

    # compare with the model
    python -m evaluation.ranking --CBM e_coli_core
    python -m evaluation.recovery --CBM e_coli_core --priors

:mod:`evaluation.ranking` discovers the score files through
``discover_simple_prior_sources``.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from evaluation.embeddings import build_reaction_metadata, exclusive_gene_roles
from evaluation.paths import (
    DATA_ROOT,
    DEFAULT_RUN_NAME,
    SUPPORTED_GEMS,
    analysis_dir,
    run_dir as _run_dir,
)
from evaluation.splits import load_protocol, load_splits
from model.gpr_module import GPRRuleParser, collect_gpr_gene_names
from trainer.common import (
    load_bundle,
    select_threshold_macro_f1,
    target_dependent_genes,
    threshold_grid,
)

PRIOR_METHODS: tuple[str, ...] = ("RetentionRate", "GPRRole", "Degree")
DEFAULT_RUN_PREFIX = "prior_"


def default_run_name(method: str) -> str:
    """Run directory name of a prior: ``prior_<Name>``."""
    return f"{DEFAULT_RUN_PREFIX}{method}"


def run_dir(cbm: str, method: str) -> Path:
    return _run_dir(cbm, default_run_name(method))


def scores_csv_path(cbm: str, method: str) -> Path:
    return run_dir(cbm, method) / "analysis" / "ranking_scores.csv"


# --------------------------------------------------------------------------- #
# Label / graph helpers
# --------------------------------------------------------------------------- #
def _labelled_pairs(
    task_labels: Mapping[tuple[str, str], int],
    metabolites: Iterable[str],
) -> list[tuple[str, str, int]]:
    allowed = set(metabolites)
    return [
        (gene, met, int(label))
        for (gene, met), label in task_labels.items()
        if met in allowed
    ]


def _roster_for_metabolites(
    task_labels: Mapping[tuple[str, str], int],
    gene_names: Sequence[str],
    metabolites: Sequence[str],
) -> list[tuple[str, str, int]]:
    """Full gene roster per metabolite; ``True_Label = -1`` when unsupervised."""
    labelled = {(g, m): int(lab) for (g, m), lab in task_labels.items()}
    rows: list[tuple[str, str, int]] = []
    for met in metabolites:
        for gene in gene_names:
            rows.append((gene, met, labelled.get((gene, met), -1)))
    return rows


def _mean_or(default: float, values: Sequence[float]) -> float:
    return float(sum(values) / len(values)) if values else float(default)


def gene_reaction_degrees(gpr_rules: Sequence[str], gene_names: Sequence[str]) -> dict[str, int]:
    """Unique reactions mentioning each gene (case-insensitive leaf match)."""
    parser = GPRRuleParser()
    counts: dict[str, int] = defaultdict(int)
    for rule in gpr_rules:
        if not rule or not str(rule).strip():
            continue
        parsed = parser.parse_gpr_rule(rule)
        leaves = {str(g).lower() for g in collect_gpr_gene_names(parsed)}
        for gene in leaves:
            counts[gene] += 1
    # Map back onto the dataset's canonical gene identifiers.
    out = {name: int(counts.get(name.lower(), 0)) for name in gene_names}
    return out


def _role_lookup(cbm: str, gpr_rules: Sequence[str], gene_names: Sequence[str]) -> dict[str, str]:
    """Canonical gene name -> exclusive GPR role (uppercase stratum or MIXED/EMPTY)."""
    metadata = build_reaction_metadata(cbm, gpr_rules)
    roles_lower = exclusive_gene_roles(metadata, convention="metadata")
    out: dict[str, str] = {}
    for name in gene_names:
        out[name] = roles_lower.get(name.lower(), "EMPTY")
    return out


# --------------------------------------------------------------------------- #
# Per-fold score builders
# --------------------------------------------------------------------------- #
def _retention_rate_scores(
    train_pairs: Sequence[tuple[str, str, int]],
    test_roster: Sequence[tuple[str, str, int]],
) -> tuple[dict[tuple[str, str], float], dict]:
    by_gene: dict[str, list[int]] = defaultdict(list)
    for gene, _met, label in train_pairs:
        by_gene[gene].append(label)
    global_mean = _mean_or(0.5, [lab for _g, _m, lab in train_pairs])
    gene_score = {
        gene: _mean_or(global_mean, labs) for gene, labs in by_gene.items()
    }
    scores = {
        (gene, met): float(gene_score.get(gene, global_mean))
        for gene, met, _lab in test_roster
    }
    meta = {
        "global_train_retention": global_mean,
        "n_genes_scored": len(gene_score),
        "n_train_pairs": len(train_pairs),
    }
    return scores, meta


def _gpr_role_scores(
    train_pairs: Sequence[tuple[str, str, int]],
    test_roster: Sequence[tuple[str, str, int]],
    roles: Mapping[str, str],
) -> tuple[dict[tuple[str, str], float], dict]:
    by_role: dict[str, list[int]] = defaultdict(list)
    for gene, _met, label in train_pairs:
        by_role[roles.get(gene, "EMPTY")].append(label)
    global_mean = _mean_or(0.5, [lab for _g, _m, lab in train_pairs])
    role_score = {
        role: _mean_or(global_mean, labs) for role, labs in by_role.items()
    }
    # Roles unseen in train fall back to the global train mean.
    scores = {
        (gene, met): float(role_score.get(roles.get(gene, "EMPTY"), global_mean))
        for gene, met, _lab in test_roster
    }
    meta = {
        "global_train_retention": global_mean,
        "role_train_retention": {k: float(v) for k, v in sorted(role_score.items())},
        "n_train_pairs": len(train_pairs),
    }
    return scores, meta


def _degree_scores(
    test_roster: Sequence[tuple[str, str, int]],
    degrees: Mapping[str, int],
) -> tuple[dict[tuple[str, str], float], dict]:
    max_deg = max(degrees.values()) if degrees else 0
    if max_deg <= 0:
        norm = {g: 0.5 for g in degrees}
    else:
        norm = {g: deg / float(max_deg) for g, deg in degrees.items()}
    scores = {
        (gene, met): float(norm.get(gene, 0.0))
        for gene, met, _lab in test_roster
    }
    meta = {
        "max_degree": int(max_deg),
        "n_genes": len(degrees),
        "note": "structure-only min-max degree; higher degree => higher retention score",
    }
    return scores, meta


def _binarise_fold(
    train_pairs: Sequence[tuple[str, str, int]],
    train_scores: Mapping[tuple[str, str], float],
    test_scores: Mapping[tuple[str, str], float],
    grid: Sequence[float],
) -> tuple[dict[tuple[str, str], int], float, bool]:
    """Pick theta on ``train_pairs`` (macro-F1), apply to test scores.

    Returns ``(binary, theta, theta_fallback)``. Fallback theta=0.5 when the
    selection split has fewer than two classes or fewer than two labelled pairs.
    """
    labels = [float(lab) for gene, met, lab in train_pairs]
    scores = [float(train_scores[(gene, met)]) for gene, met, _lab in train_pairs]
    fallback = len(labels) < 2 or len(set(int(x) for x in labels)) < 2
    if fallback:
        theta = 0.5
    else:
        theta = float(select_threshold_macro_f1(labels, scores, grid))
    binary = {
        key: int(1 if value > theta else 0) for key, value in test_scores.items()
    }
    return binary, theta, fallback


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def compute_prior(
    cbm: str,
    method: str,
    *,
    write_binary: bool = True,
) -> dict:
    """Build one prior's leave-out score CSV and return a summary dict.

    Frequencies are fitted on all non-test metabolites of each outer fold, and theta is
    picked (macro-F1) on those same outer-train labelled pairs.
    """
    if method not in PRIOR_METHODS:
        raise ValueError(f"Unknown prior {method!r}; expected one of {PRIOR_METHODS}")

    protocol = load_protocol()
    splits = load_splits(cbm)
    bundle = load_bundle(cbm, DATA_ROOT)
    grid = threshold_grid(protocol)
    all_targets = list(splits["target_metabolites"])
    folds = splits["folds"]
    rho = float(protocol["evaluation"]["label_consistency_threshold"])
    td_genes = set(target_dependent_genes(bundle, rho))

    roles = _role_lookup(cbm, bundle.gpr_rules, bundle.gene_names) if method == "GPRRole" else {}
    degrees = (
        gene_reaction_degrees(bundle.gpr_rules, bundle.gene_names)
        if method == "Degree"
        else {}
    )

    pooled_rows: list[dict] = []
    fold_meta: list[dict] = []
    seen_test: set[str] = set()

    for fold in folds:
        fold_id = int(fold["fold"])
        test_mets = list(fold["outer_test"])
        outer_train_mets = sorted(set(all_targets) - set(test_mets))
        fit_mets = outer_train_mets
        val_mets = outer_train_mets

        fit_pairs = _labelled_pairs(bundle.task_labels, fit_mets)
        theta_pairs = fit_pairs

        test_roster = _roster_for_metabolites(bundle.task_labels, bundle.gene_names, test_mets)
        theta_roster = [(g, m, lab) for g, m, lab in theta_pairs]

        if method == "RetentionRate":
            test_scores, method_meta = _retention_rate_scores(fit_pairs, test_roster)
            theta_scores, _ = _retention_rate_scores(fit_pairs, theta_roster)
        elif method == "GPRRole":
            test_scores, method_meta = _gpr_role_scores(fit_pairs, test_roster, roles)
            theta_scores, _ = _gpr_role_scores(fit_pairs, theta_roster, roles)
        else:  # Degree
            test_scores, method_meta = _degree_scores(test_roster, degrees)
            theta_scores, _ = _degree_scores(theta_roster, degrees)

        binary: dict[tuple[str, str], int] = {}
        theta = None
        theta_fallback = False
        if write_binary:
            binary, theta, theta_fallback = _binarise_fold(
                theta_pairs, theta_scores, test_scores, grid
            )

        for gene, met, label in test_roster:
            row = {
                "Gene": gene,
                "Metabolite": met,
                "Score": f"{test_scores[(gene, met)]:.10f}",
                "True_Label": int(label),
            }
            if write_binary:
                row["Binary_Prediction"] = int(binary[(gene, met)])
            pooled_rows.append(row)

        seen_test.update(test_mets)
        fold_meta.append(
            {
                "fold": fold_id,
                "n_fit_metabolites": len(fit_mets),
                "n_theta_metabolites": len(val_mets),
                "n_test_metabolites": len(test_mets),
                "n_fit_labelled_pairs": len(fit_pairs),
                "n_theta_labelled_pairs": len(theta_pairs),
                "n_test_rows": len(test_roster),
                "n_target_dependent_genes": len(td_genes),
                "theta": theta,
                "theta_fallback": bool(theta_fallback) if write_binary else None,
                "method_meta": method_meta,
            }
        )

    missing = sorted(set(all_targets) - seen_test)
    if missing:
        raise RuntimeError(f"{cbm}/{method}: outer folds miss metabolites {missing}")

    out_dir = run_dir(cbm, method) / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "ranking_scores.csv"
    fieldnames = ["Gene", "Metabolite", "Score", "True_Label"]
    if write_binary:
        fieldnames.append("Binary_Prediction")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(pooled_rows)

    label_source = "outer-train metabolites only"
    summary = {
        "status": "ok",
        "cbm": cbm,
        "method": method,
        "run_name": default_run_name(method),
        "scores_csv": str(csv_path),
        "n_rows": len(pooled_rows),
        "n_metabolites": len(seen_test),
        "n_genes": len(bundle.gene_names),
        "n_target_dependent_genes": len(td_genes),
        "polarity": "retention",
        "leave_out": True,
        "label_source": label_source,
                "folds": fold_meta,
        "written_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "ranking_scores_meta.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_all(
    cbm: str,
    *,
    methods: Sequence[str] | None = None,
    analysis_run_name: str = DEFAULT_RUN_NAME,
    write_binary: bool = True,
) -> dict:
    """Compute every requested prior and write a manifest under the analysis run."""
    methods = list(methods) if methods is not None else list(PRIOR_METHODS)
    records = []
    for method in methods:
        print(f"[priors] {cbm} / {method}")
        records.append(compute_prior(cbm, method, write_binary=write_binary))

    manifest = {
        "cbm": cbm,
        "analysis_run_name": analysis_run_name,
        "methods": records,
        "written_at": datetime.now(timezone.utc).isoformat(),
    }
    path = analysis_dir(cbm, analysis_run_name) / "simple_priors.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {path}")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Leave-out heuristic ranking priors")
    parser.add_argument("--CBM", default="e_coli_core", choices=list(SUPPORTED_GEMS))
    parser.add_argument(
        "--prior",
        action="append",
        choices=list(PRIOR_METHODS),
        default=None,
        help="Prior to compute (repeatable). Default: all three.",
    )
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME, help="Run directory for the manifest")
    parser.add_argument(
        "--no-binary",
        action="store_true",
        help="Omit Binary_Prediction (ranking-only CSV).",
    )
    args = parser.parse_args()
    run_all(
        args.CBM,
        methods=args.prior,
        analysis_run_name=args.run_name,
        write_binary=not args.no_binary,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
