"""Forward selection of deletion genes from a continuous ranking, with controls.

For each target metabolite ``m``, genes are ordered by deletion priority
``d_{g,m} = 1 - Prediction_{g,m}`` (descending). Starting from an empty deletion set, genes
are added one at a time in that order and growth coupling is re-checked after every addition
with the two-stage FBA test of :mod:`assessment.growth_coupling` (maximise biomass, pin
biomass at its optimum, then maximise the target production for the weak criterion or
minimise it for the strong criterion; success iff growth and production are both
>= 0.001).

Three termination types are distinguished, because conflating them would make a random
control look artificially efficient (a random order that knocks out an essential gene early
terminates before ever reaching a feasible set):

``weak_gc``
    First prefix that satisfies the selected criterion (the token is also used for strong
    successes; the ``criterion`` field records which one). ``k*`` is recorded.
``lethal_break``
    Biomass was abolished (growth < 0.001). By monotonicity of FBA with respect to knockout
    accumulation, every longer prefix is also lethal, so the search stops. Counted as a
    failure; ``k*`` is *not* averaged into success means. The stopping position is recorded
    as ``lethal_break_position``.
``exhausted``
    All genes were added without ever reaching growth coupling.

Controls
--------
* Random order: identical protocol with a shuffled gene order, repeated ``--n-random-orders``
  times per target with fixed seeds ``random.Random(f"{seed}|{target}|{order_idx}")``
  (mean and min-max).
* Reference-first order: identical protocol with the curated MetNetComp reference set placed
  first (then the remaining genes), giving the upper bound on the achievable success rate.

Run from the repository root::

    python -m assessment.forward_selection --CBM e_coli_core
    python -m assessment.forward_selection --CBM iMM904 --criterion both --limit-targets 5

Inputs
    ``runs/<GEM>/<run_name>/scores/all_metabolites_predictions.csv`` and the GEM JSON under
    ``Data/<GEM>/``.

Outputs (in ``runs/<GEM>/<run_name>/assessment/forward_selection/``; the strong criterion
writes to ``forward_selection_strong/``)
    ``results.json``     per-target records, aggregates and the prefix-property audit
    ``curves.json``      cumulative success vs. genes examined
    ``per_target.csv``   flat per-target table
    ``summary_table.md`` Markdown summary table
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set

from assessment.common import downstream_dir, predictions_csv
from assessment.growth_coupling import (
    CRITERION_STRONG,
    CRITERION_WEAK,
    GR_THRESHOLD,
    PR_THRESHOLD,
    _find_biomass_reaction,
    _growth_coupled_dual,
    _growth_coupled_feasible,
    _production_reaction_id,
    load_model,
)
from assessment.strategy_validation import _load_predictions
from evaluation.paths import DEFAULT_RUN_NAME, SUPPORTED_GEMS, gem_data_dir

TERM_WEAK_GC = "weak_gc"
TERM_LETHAL = "lethal_break"
TERM_EXHAUSTED = "exhausted"


# ---------------------------------------------------------------------------
# Targets and rankings
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TargetData:
    """Continuous scores, binary calls and reference labels for one target."""

    scores: Dict[str, float]          # Prediction, continuous
    binary_positive: Set[str]         # Binary_Prediction == 1 (retained)
    reference_deleted: Set[str]       # True_Label == 0 (MetNetComp reference)

    @property
    def predicted_deleted(self) -> Set[str]:
        """Genes called deleted by the binary threshold (``Binary_Prediction == 0``)."""
        return set(self.scores) - self.binary_positive


def _build_targets(rows: Sequence[Dict[str, str]]) -> Dict[str, TargetData]:
    """Group prediction rows into one :class:`TargetData` per metabolite."""
    by_target: Dict[str, List[Dict[str, str]]] = {}
    for row in rows:
        by_target.setdefault(row["Metabolite"], []).append(row)

    out: Dict[str, TargetData] = {}
    for target, subset in by_target.items():
        scores: Dict[str, float] = {}
        binary_positive: Set[str] = set()
        reference_deleted: Set[str] = set()
        for row in subset:
            gene = row["Gene"]
            scores[gene] = float(row["Prediction"])
            if int(row["Binary_Prediction"]) == 1:
                binary_positive.add(gene)
            if int(row["True_Label"]) == 0:
                reference_deleted.add(gene)
        out[target] = TargetData(scores, binary_positive, reference_deleted)
    return out


def _priority_order(data: TargetData, genes: Sequence[str]) -> List[str]:
    """Deletion priority descending == continuous Prediction ascending.

    Ties are broken by gene id so that the ranking is a deterministic total
    order (the prefix-property audit below depends on this).
    """
    return sorted(genes, key=lambda g: (data.scores[g], g))


def _audit_prefix_property(
    targets: Dict[str, TargetData], genes: Sequence[str]
) -> Dict[str, Any]:
    """Verify that the binary call set is exactly a prefix of the ranking.

    If this holds on every target, the forward-selection procedure must pass
    through the thresholded prediction set at ``k = |Pred|``, hence its success rate is
    bounded below by the fixed-threshold rate of :mod:`assessment.fixed_threshold`.
    """
    failures: List[Dict[str, Any]] = []
    for target, data in sorted(targets.items()):
        ranked = _priority_order(data, genes)
        k = len(data.predicted_deleted)
        prefix = set(ranked[:k])
        if prefix != data.predicted_deleted:
            failures.append(
                {
                    "target": target,
                    "n_pred": k,
                    "prefix_missing": sorted(data.predicted_deleted - prefix),
                    "prefix_extra": sorted(prefix - data.predicted_deleted),
                }
            )
    return {
        "n_targets": len(targets),
        "holds_on_all_targets": not failures,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Forward selection
# ---------------------------------------------------------------------------
def _forward_select(
    model,
    biomass_id: str,
    production_id: str,
    order: Sequence[str],
    *,
    criterion: str = CRITERION_WEAK,
) -> Dict[str, Any]:
    """Add genes in ``order``; stop at the first growth-coupled prefix.

    ``criterion`` selects which dual-protocol flag terminates success:

    * ``CRITERION_WEAK`` (default): max PR | GR*
    * ``CRITERION_STRONG``: min PR | GR*

    The model is mutated in place (gene knockouts accumulate). Dual checks restore
    the objective and biomass bounds on exit, so repeated checks are safe.
    Both weak and strong fluxes are always recorded on the winning / stopping step.
    """
    if criterion not in (CRITERION_WEAK, CRITERION_STRONG):
        raise ValueError(f"Unknown FBA criterion: {criterion!r}")
    success_key = "weak_feasible" if criterion == CRITERION_WEAK else "strong_feasible"
    # The ``weak_gc`` termination token is used for both criteria; the ``criterion``
    # field records which one terminated the search.
    added: List[str] = []
    for gene_id in order:
        if gene_id in model.genes:
            model.genes.get_by_id(gene_id).knock_out()
        added.append(gene_id)
        examined = len(added)
        dual = _growth_coupled_dual(model, biomass_id, production_id)
        growth = float(dual["growth"])
        if bool(dual[success_key]):
            return {
                "termination": TERM_WEAK_GC,
                "criterion": criterion,
                "k_star": examined,
                "deleted_set": list(added),
                "growth": growth,
                "production": float(dual["production_max"]),
                "production_max": float(dual["production_max"]),
                "production_min": float(dual["production_min"]),
                "weak_feasible": bool(dual["weak_feasible"]),
                "strong_feasible": bool(dual["strong_feasible"]),
                "lethal_break_position": None,
            }
        if growth < GR_THRESHOLD:
            return {
                "termination": TERM_LETHAL,
                "criterion": criterion,
                "k_star": None,
                "deleted_set": None,
                "growth": growth,
                "production": 0.0,
                "production_max": float(dual["production_max"]),
                "production_min": float(dual["production_min"]),
                "weak_feasible": False,
                "strong_feasible": False,
                "lethal_break_position": examined,
            }
    return {
        "termination": TERM_EXHAUSTED,
        "criterion": criterion,
        "k_star": None,
        "deleted_set": list(added),
        "growth": None,
        "production": None,
        "production_max": None,
        "production_min": None,
        "weak_feasible": None,
        "strong_feasible": None,
        "lethal_break_position": None,
    }


def _set_metrics(deleted: Set[str], reference: Set[str]) -> Dict[str, float]:
    """Recall / precision / Jaccard of a recovered set against the reference."""
    if not deleted and not reference:
        return {"recall": 1.0, "precision": 1.0, "jaccard": 1.0}
    intersection = len(deleted & reference)
    union = len(deleted | reference)
    return {
        "recall": (intersection / len(reference)) if reference else 0.0,
        "precision": (intersection / len(deleted)) if deleted else 0.0,
        "jaccard": (intersection / union) if union else 1.0,
    }


def _prepared_model(model_path: Path, target: str):
    """Load a fresh model and resolve its biomass / production reactions.

    ``_production_reaction_id`` adds a demand sink for targets without an
    exchange reaction, so it must be resolved on the very model instance that
    will be optimised -- resolving it on a probe model and reusing the id on a
    freshly loaded model raises ``ValueError: invalid objective``.
    """
    model = load_model(model_path)
    biomass_id = _find_biomass_reaction(model)
    production_id = _production_reaction_id(model, target)
    return model, biomass_id, production_id


# ---------------------------------------------------------------------------
# Per-target evaluation
# ---------------------------------------------------------------------------
def _evaluate_target(
    *,
    model_path: Path,
    target: str,
    data: TargetData,
    genes: Sequence[str],
    n_random_orders: int,
    seed: int,
    criterion: str = CRITERION_WEAK,
) -> Dict[str, Any]:
    """Run ranking-guided, random-order and reference-first forward selection."""
    reference = data.reference_deleted
    predicted = data.predicted_deleted

    # --- HGPRGDel-guided -----------------------------------------------
    order = _priority_order(data, genes)
    model, biomass_id, production_id = _prepared_model(model_path, target)
    hg = _forward_select(model, biomass_id, production_id, order, criterion=criterion)
    hg_success = hg["termination"] == TERM_WEAK_GC
    hg_deleted = set(hg["deleted_set"]) if hg["deleted_set"] is not None else set()
    hg_metrics = _set_metrics(hg_deleted, reference) if hg_success else None
    pred_metrics = _set_metrics(predicted, reference)

    # --- random control --------------------------------------------------
    random_records: List[Dict[str, Any]] = []
    for order_idx in range(n_random_orders):
        rng = random.Random(f"{seed}|{target}|{order_idx}")
        shuffled = list(genes)
        rng.shuffle(shuffled)
        model, biomass_id, production_id = _prepared_model(model_path, target)
        random_records.append(
            _forward_select(model, biomass_id, production_id, shuffled, criterion=criterion)
        )
    random_successes = [r for r in random_records if r["termination"] == TERM_WEAK_GC]
    random_lethals = [r for r in random_records if r["termination"] == TERM_LETHAL]

    # --- reference-first order (MetNetComp reference genes first) ---------
    oracle_order = sorted(reference) + [g for g in genes if g not in reference]
    model, biomass_id, production_id = _prepared_model(model_path, target)
    oracle = _forward_select(
        model, biomass_id, production_id, oracle_order, criterion=criterion
    )

    return {
        "target": target,
        "criterion": criterion,
        "production_reaction_id": production_id,
        "n_reference": len(reference),
        "n_pred": len(predicted),
        "hgprgdel": {
            **hg,
            "metrics_at_D_star": hg_metrics,
            "metrics_at_Pred": pred_metrics,
        },
        "random": {
            "n_orders": n_random_orders,
            "success_count": len(random_successes),
            "success_fraction": len(random_successes) / n_random_orders,
            "mean_k_star": (
                statistics.mean(r["k_star"] for r in random_successes)
                if random_successes
                else None
            ),
            "mean_lethal_break_position": (
                statistics.mean(r["lethal_break_position"] for r in random_lethals)
                if random_lethals
                else None
            ),
            "mean_abs_D_star": (
                statistics.mean(len(r["deleted_set"]) for r in random_successes)
                if random_successes
                else None
            ),
            "mean_recall_at_D_star": (
                statistics.mean(
                    _set_metrics(set(r["deleted_set"]), reference)["recall"]
                    for r in random_successes
                )
                if random_successes
                else None
            ),
            "k_star_per_order": [r["k_star"] for r in random_records],
            "recall_at_D_star_per_order": [
                _set_metrics(set(r["deleted_set"]), reference)["recall"]
                if r["termination"] == TERM_WEAK_GC
                else None
                for r in random_records
            ],
            "jaccard_at_D_star_per_order": [
                _set_metrics(set(r["deleted_set"]), reference)["jaccard"]
                if r["termination"] == TERM_WEAK_GC
                else None
                for r in random_records
            ],
            "termination_per_order": [r["termination"] for r in random_records],
        },
        "oracle": {
            **oracle,
            "metrics_at_D_star": (
                _set_metrics(set(oracle["deleted_set"]), reference)
                if oracle["deleted_set"] is not None
                else None
            ),
        },
    }


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    present = [float(v) for v in values if v is not None]
    return statistics.mean(present) if present else None


def _aggregate(records: Sequence[Dict[str, Any]], n_targets: int) -> Dict[str, Any]:
    hg = [r["hgprgdel"] for r in records]
    hg_success = [h for h in hg if h["termination"] == TERM_WEAK_GC]

    # Whole records (not just their hgprgdel sub-dicts) are kept for the solved and
    # lethal-break populations, so per-target cardinality fields such as n_pred stay
    # available alongside them.
    hg_success_records = [r for r in records if r["hgprgdel"]["termination"] == TERM_WEAK_GC]
    hg_break_targets = {r["target"] for r in records if r["hgprgdel"]["termination"] == TERM_LETHAL}
    # Trim relative to the thresholded set, defined only on solved targets:
    # both terms come from the same population, unlike a cross-population
    # subtraction of mean |Pred| over all targets.
    trim_on_solved = [
        r["n_pred"] - len(r["hgprgdel"]["deleted_set"]) for r in hg_success_records
    ]

    def count(term: str) -> int:
        return sum(1 for h in hg if h["termination"] == term)

    n_orders = records[0]["random"]["n_orders"] if records else 0

    # Per-order success counts: how many of the n_targets were solved by a given
    # random order.
    per_order_success_counts = [
        sum(1 for r in records if r["random"]["k_star_per_order"][order_idx] is not None)
        for order_idx in range(n_orders)
    ]
    # Estimators follow the same "mean over solved targets" convention used for
    # the HGPRGDel and oracle rows; a pooled-over-trials value would mix
    # populations within a single table column.
    solved_target_records = [r for r in records if r["random"]["success_count"] > 0]

    def _target_mean(key: str) -> Optional[float]:
        vals = []
        for r in solved_target_records:
            per = [v for v in r["random"][key] if v is not None]
            if per:
                vals.append(statistics.mean(per))
        return statistics.mean(vals) if vals else None

    pooled_k = [
        kv for r in records for kv in r["random"]["k_star_per_order"] if kv is not None
    ]
    pooled_recall = [
        r["random"]["recall_at_D_star_per_order"][order_idx]
        for r in records
        for order_idx in range(n_orders)
        if r["random"]["recall_at_D_star_per_order"][order_idx] is not None
    ]

    # Separation: targets the random control never solved in any order.
    never_solved = {r["target"] for r in records if r["random"]["success_count"] == 0}
    solved_by_hg = {r["target"] for r in records if r["hgprgdel"]["termination"] == TERM_WEAK_GC}
    hg_only = solved_by_hg & never_solved

    return {
        "n_targets": n_targets,
        "hgprgdel": {
            "success": count(TERM_WEAK_GC),
            "lethal_break": count(TERM_LETHAL),
            "exhausted": count(TERM_EXHAUSTED),
            "success_rate": count(TERM_WEAK_GC) / n_targets,
            "mean_genes_examined_to_success": _mean([h["k_star"] for h in hg_success]),
            "mean_abs_D_star": _mean([len(h["deleted_set"]) for h in hg_success]),
            "mean_recall_at_D_star": _mean(
                [h["metrics_at_D_star"]["recall"] for h in hg_success]
            ),
            "mean_recall_at_Pred": _mean([h["metrics_at_Pred"]["recall"] for h in hg_success]),
            "mean_jaccard_at_D_star": _mean(
                [h["metrics_at_D_star"]["jaccard"] for h in hg_success]
            ),
            "mean_jaccard_at_Pred": _mean([h["metrics_at_Pred"]["jaccard"] for h in hg_success]),
            "mean_lethal_break_position": _mean(
                [h["lethal_break_position"] for h in hg if h["termination"] == TERM_LETHAL]
            ),
            # Restricting to the solved targets raises mean |Pred| above the all-target
            # value, so these fields are the ones comparable with
            # mean_genes_examined_to_success.
            "mean_pred_on_solved": _mean([r["n_pred"] for r in hg_success_records]),
            "mean_trim_on_solved": _mean(trim_on_solved),
            "median_trim_on_solved": (
                statistics.median(trim_on_solved) if trim_on_solved else None
            ),
        },
        "random": {
            "n_orders_per_target": n_orders,
            "n_trials": n_orders * n_targets,
            "mean_success_count_per_order": (
                _mean(per_order_success_counts) if per_order_success_counts else None
            ),
            "min_success_count_per_order": (
                min(per_order_success_counts) if per_order_success_counts else None
            ),
            "max_success_count_per_order": (
                max(per_order_success_counts) if per_order_success_counts else None
            ),
            "success_count_per_order": per_order_success_counts,
            "mean_success_count_per_target": _mean(
                [r["random"]["success_count"] for r in records]
            ),
            "n_solved_targets": len(solved_target_records),
            "mean_k_star_over_solved_targets": _target_mean("k_star_per_order"),
            "mean_recall_over_solved_targets": _target_mean("recall_at_D_star_per_order"),
            "mean_jaccard_over_solved_targets": _target_mean("jaccard_at_D_star_per_order"),
            "pooled_n_successes": len(pooled_k),
            "mean_k_star_pooled": _mean(pooled_k),
            "mean_recall_pooled": _mean(pooled_recall),
            "mean_lethal_break_position": _mean(
                [r["random"]["mean_lethal_break_position"] for r in records]
            ),
            # Same-population companion to hgprgdel.mean_lethal_break_position:
            # restrict random's lethal-break position to exactly the targets where
            # HGPRGDel hit a lethal break, so the two values form a paired
            # comparison. The all-target field above mixes in targets HGPRGDel
            # solved, where random orders tend to survive longer.
            "mean_lethal_break_position_paired_to_hgprgdel": _mean(
                [
                    r["random"]["mean_lethal_break_position"]
                    for r in records
                    if r["target"] in hg_break_targets
                ]
            ),
            "n_lethal_break_targets_paired": len(hg_break_targets),
        },
        "oracle": {
            "success": sum(1 for r in records if r["oracle"]["termination"] == TERM_WEAK_GC),
            "mean_genes_examined_to_success": _mean(
                [
                    r["oracle"]["k_star"]
                    for r in records
                    if r["oracle"]["termination"] == TERM_WEAK_GC
                ]
            ),
            "mean_abs_D_star": _mean(
                [
                    len(r["oracle"]["deleted_set"])
                    for r in records
                    if r["oracle"]["deleted_set"] is not None
                    and r["oracle"]["termination"] == TERM_WEAK_GC
                ]
            ),
            "mean_recall_at_D_star": _mean(
                [
                    r["oracle"]["metrics_at_D_star"]["recall"]
                    for r in records
                    if r["oracle"]["metrics_at_D_star"] is not None
                ]
            ),
            "mean_jaccard_at_D_star": _mean(
                [
                    r["oracle"]["metrics_at_D_star"]["jaccard"]
                    for r in records
                    if r["oracle"]["metrics_at_D_star"] is not None
                ]
            ),
        },
        "separation": {
            "n_targets_never_solved_by_random": len(never_solved),
            "n_of_those_solved_by_hgprgdel": len(hg_only),
            "n_random_trials_on_those_targets": len(never_solved) * n_orders,
            "n_targets_solved_by_random_but_not_hgprgdel": len(
                {r["target"] for r in records if r["random"]["success_count"] > 0} - solved_by_hg
            ),
        },
        "mean_reference_cardinality": _mean([r["n_reference"] for r in records]),
        "mean_pred_cardinality": _mean([r["n_pred"] for r in records]),
    }


def _curves(records: Sequence[Dict[str, Any]], max_k: int) -> Dict[str, Any]:
    """Cumulative success vs. genes examined.

    ``k`` counts every gene examined under the ordering, including genes added
    before a ``lethal_break`` -- such targets advance ``k`` without ever
    contributing to the cumulative success count.
    """
    if not records:
        return {
            "max_k": max_k,
            "k": list(range(1, max_k + 1)),
            "hgprgdel": [],
            "random_mean": [],
            "random_min": [],
            "random_max": [],
        }
    hg_k = [r["hgprgdel"]["k_star"] for r in records]
    n = len(records)

    hg_cumulative = []
    for k in range(1, max_k + 1):
        hits = sum(1 for kv in hg_k if kv is not None and kv <= k)
        hg_cumulative.append(hits / n)

    per_order: List[List[float]] = []
    for order_idx in range(records[0]["random"]["n_orders"]):
        ks = [r["random"]["k_star_per_order"][order_idx] for r in records]
        per_order.append(
            [
                sum(1 for kv in ks if kv is not None and kv <= k) / n
                for k in range(1, max_k + 1)
            ]
        )
    random_mean = [statistics.mean(order[k] for order in per_order) for k in range(max_k)]
    random_min = [min(order[k] for order in per_order) for k in range(max_k)]
    random_max = [max(order[k] for order in per_order) for k in range(max_k)]

    return {
        "max_k": max_k,
        "k": list(range(1, max_k + 1)),
        "hgprgdel": hg_cumulative,
        "random_mean": random_mean,
        "random_min": random_min,
        "random_max": random_max,
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def _fmt(value: Optional[float], digits: int = 1) -> str:
    return "--" if value is None else f"{value:.{digits}f}"


def _render_table(agg: Dict[str, Any]) -> str:
    hg = agg["hgprgdel"]
    rnd = agg["random"]
    orc = agg["oracle"]
    n = agg["n_targets"]

    lines = [
        f"| Ranking source | Successes (of {n}) | Genes examined | "
        "Mean GT recall | Mean Jaccard |",
        "|---|---|---|---|---|",
        f"| HGPRGDel deletion priority | {hg['success']} | "
        f"{_fmt(hg['mean_genes_examined_to_success'])} | "
        f"{_fmt(hg['mean_recall_at_D_star'], 3)} | {_fmt(hg['mean_jaccard_at_D_star'], 3)} |",
        f"| Random order (mean of {rnd['n_orders_per_target']}) | "
        f"{_fmt(rnd['mean_success_count_per_order'])} "
        f"[{rnd['min_success_count_per_order']}--{rnd['max_success_count_per_order']}] | "
        f"{_fmt(rnd['mean_k_star_over_solved_targets'])} | "
        f"{_fmt(rnd['mean_recall_over_solved_targets'], 3)} | "
        f"{_fmt(rnd['mean_jaccard_over_solved_targets'], 3)} |",
        f"| Reference-first order | {orc['success']} | "
        f"{_fmt(orc['mean_genes_examined_to_success'])} | "
        f"{_fmt(orc['mean_recall_at_D_star'], 3)} | {_fmt(orc['mean_jaccard_at_D_star'], 3)} |",
        "",
        "Footnotes:",
        "* The stopping rank equals the recovered set size by construction ($|D^*| = k^*$); "
        "'Genes examined' is that rank, averaged over successes.",
        f"* HGPRGDel terminations: weak_gc {hg['success']}, lethal_break {hg['lethal_break']}, "
        f"exhausted {hg['exhausted']} (of {n}).",
        f"* Mean lethal-break position: HGPRGDel {_fmt(hg['mean_lethal_break_position'])} "
        f"(over its {hg['lethal_break']} lethal breaks) vs random "
        f"{_fmt(rnd['mean_lethal_break_position_paired_to_hgprgdel'])} "
        f"(restricted to the same {rnd['n_lethal_break_targets_paired']} targets).",
    ]
    return "\n".join(lines)


def _write_per_target(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    fieldnames = [
        "target",
        "termination",
        "k_star",
        "n_reference",
        "n_pred",
        "abs_D_star",
        "recall_at_D_star",
        "recall_at_Pred",
        "jaccard_at_D_star",
        "jaccard_at_Pred",
        "lethal_break_position",
        "random_success_fraction",
        "random_mean_k_star",
        "random_mean_lethal_break_position",
        "oracle_termination",
        "oracle_k_star",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            hg = r["hgprgdel"]
            m_star = hg["metrics_at_D_star"]
            m_pred = hg["metrics_at_Pred"]
            writer.writerow(
                {
                    "target": r["target"],
                    "termination": hg["termination"],
                    "k_star": hg["k_star"],
                    "n_reference": r["n_reference"],
                    "n_pred": r["n_pred"],
                    "abs_D_star": (len(hg["deleted_set"]) if hg["deleted_set"] is not None else ""),
                    "recall_at_D_star": (f"{m_star['recall']:.4f}" if m_star else ""),
                    "recall_at_Pred": f"{m_pred['recall']:.4f}",
                    "jaccard_at_D_star": (f"{m_star['jaccard']:.4f}" if m_star else ""),
                    "jaccard_at_Pred": f"{m_pred['jaccard']:.4f}",
                    "lethal_break_position": hg["lethal_break_position"] or "",
                    "random_success_fraction": f"{r['random']['success_fraction']:.4f}",
                    "random_mean_k_star": (
                        f"{r['random']['mean_k_star']:.4f}" if r["random"]["mean_k_star"] else ""
                    ),
                    "random_mean_lethal_break_position": (
                        f"{r['random']['mean_lethal_break_position']:.4f}"
                        if r["random"]["mean_lethal_break_position"]
                        else ""
                    ),
                    "oracle_termination": r["oracle"]["termination"],
                    "oracle_k_star": r["oracle"]["k_star"] or "",
                }
            )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run(
    cbm: str,
    run_name: str = DEFAULT_RUN_NAME,
    *,
    n_random_orders: int = 20,
    seed: int = 42,
    limit_targets: int = 0,
    self_check: bool = False,
    criterion: str = CRITERION_WEAK,
) -> Dict[str, Any]:
    """Run forward selection for one GEM and write its outputs.

    ``criterion`` is ``CRITERION_WEAK`` or ``CRITERION_STRONG``; strong runs write under
    ``forward_selection_strong/`` so they cannot overwrite the weak-criterion outputs.
    With ``self_check`` only the prefix-property audit is run. Returns the full
    ``results.json`` payload. Raises ``RuntimeError`` if the prefix-property audit fails.
    """
    if criterion not in (CRITERION_WEAK, CRITERION_STRONG):
        raise ValueError(f"Unknown FBA criterion: {criterion!r}")
    pred_path = predictions_csv(cbm, run_name)
    rows = _load_predictions(pred_path)
    targets = _build_targets(rows)
    genes = sorted({row["Gene"] for row in rows})

    audit = _audit_prefix_property(targets, genes)
    print(
        "prefix-property audit: holds on all %d targets = %s"
        % (audit["n_targets"], audit["holds_on_all_targets"]),
        flush=True,
    )
    if not audit["holds_on_all_targets"]:
        raise RuntimeError(
            "Prefix-property audit FAILED; the 'success rate >= fixed-threshold rate' "
            "bound does not hold. Details: " + json.dumps(audit["failures"], indent=2)
        )
    if self_check:
        return {"prefix_property_audit": audit}

    model_path = gem_data_dir(cbm) / f"{cbm}.json"
    model_probe = load_model(model_path)
    model_genes = {gene.id for gene in model_probe.genes}
    missing = sorted(set(genes) - model_genes)
    if missing:
        print(
            "WARNING: %d roster genes absent from the model: %s" % (len(missing), missing),
            flush=True,
        )

    target_names = sorted(targets)
    if limit_targets:
        target_names = target_names[:limit_targets]

    records: List[Dict[str, Any]] = []
    for idx, target in enumerate(target_names, 1):
        record = _evaluate_target(
            model_path=model_path,
            target=target,
            data=targets[target],
            genes=genes,
            n_random_orders=n_random_orders,
            seed=seed,
            criterion=criterion,
        )
        records.append(record)
        hg = record["hgprgdel"]
        print(
            "[%2d/%2d] %-12s %-13s k*=%-5s lethal@%-5s n_GT=%d n_Pred=%d criterion=%s"
            % (
                idx,
                len(target_names),
                target,
                hg["termination"],
                hg["k_star"] if hg["k_star"] is not None else "-",
                hg["lethal_break_position"] if hg["lethal_break_position"] is not None else "-",
                record["n_reference"],
                record["n_pred"],
                criterion,
            ),
            flush=True,
        )

    if not audit["holds_on_all_targets"]:
        raise RuntimeError(
            "Prefix-property audit FAILED; the 'success rate >= fixed-threshold rate' "
            "bound does not hold. Details: " + json.dumps(audit["failures"], indent=2)
        )

    agg = _aggregate(records, len(target_names))
    curves = _curves(records, len(genes))

    step_name = (
        "forward_selection"
        if criterion == CRITERION_WEAK
        else "forward_selection_strong"
    )
    out_dir = downstream_dir(cbm, run_name) / step_name
    out_dir.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "cbm": cbm,
        "predictions_csv": str(pred_path.resolve()),
        "gr_threshold": GR_THRESHOLD,
        "pr_threshold": PR_THRESHOLD,
        "criterion": criterion,
        "n_genes": len(genes),
        "n_random_orders": n_random_orders,
        "seed": seed,
        "limit_targets": limit_targets or None,
        "prefix_property_audit": audit,
        "aggregate": agg,
        "per_target": records,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2))
    (out_dir / "curves.json").write_text(json.dumps(curves, indent=2))
    (out_dir / "summary_table.md").write_text(_render_table(agg) + "\n")
    _write_per_target(out_dir / "per_target.csv", records)

    print("\n=== AGGREGATE ===", flush=True)
    print(json.dumps(agg, indent=2), flush=True)
    print("\n=== SUMMARY TABLE ===", flush=True)
    print(_render_table(agg), flush=True)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Forward selection of deletion genes from the leave-out ranking, with random-order "
            "and reference-first controls."
        )
    )
    parser.add_argument("--CBM", default="e_coli_core", choices=list(SUPPORTED_GEMS))
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--n-random-orders", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--limit-targets",
        type=int,
        default=0,
        help="Quick test: only the first N targets in sorted order (0 = all).",
    )
    parser.add_argument(
        "--criterion",
        choices=["weak", "strong", "both"],
        default="weak",
        help="Success criterion (both = weak then strong, written to separate directories).",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Only run the prefix-property audit (no FBA).",
    )
    args = parser.parse_args()

    criteria = []
    if args.criterion in ("weak", "both"):
        criteria.append(CRITERION_WEAK)
    if args.criterion in ("strong", "both"):
        criteria.append(CRITERION_STRONG)
    for crit in criteria:
        run(
            args.CBM,
            args.run_name,
            n_random_orders=args.n_random_orders,
            seed=args.seed,
            limit_targets=args.limit_targets,
            self_check=args.self_check,
            criterion=crit,
        )
        if args.self_check:
            break
    return 0


__all__ = [
    "TERM_EXHAUSTED",
    "TERM_LETHAL",
    "TERM_WEAK_GC",
    "TargetData",
    "_aggregate",
    "_audit_prefix_property",
    "_build_targets",
    "_curves",
    "_forward_select",
    "_priority_order",
    "_render_table",
    "_write_per_target",
    "main",
    "run",
]


if __name__ == "__main__":
    raise SystemExit(main())
