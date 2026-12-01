"""COBRApy primitives for the growth-coupling (FBA) checks.

A deletion strategy is *growth-coupled* for a target metabolite when the mutant still
grows and is forced to produce the target while it grows. This module implements the
two-stage flux-balance test used by every tool in :mod:`assessment`:

1. **Growth phase.** Maximise biomass on the (knocked-out) model. If the LP is not
   optimal, or the optimal biomass flux is below :data:`GR_THRESHOLD`, the deletion set
   cannot sustain growth and both criteria fail.
2. **Production phase.** Pin biomass at the optimum found in step 1
   (``lower_bound = upper_bound = growth``), then compute both the **maximum** and the
   **minimum** flux through the target's production reaction at that fixed growth. Two
   criteria are derived from the pair:

   * **Strong criterion** (:data:`CRITERION_STRONG`): ``min PR | GR*  >=  PR_THRESHOLD``.
     Every flux distribution that grows at the optimal rate also produces the target, so
     production is guaranteed. This is the same check as the MetNetComp ``GRPRchecker.m``
     (gDel-minRN code): it fixes the growth flux at its optimum and *minimises* the
     production flux (``cplexlp`` minimises the objective it is given).
   * **Weak criterion** (:data:`CRITERION_WEAK`): ``max PR | GR*  >=  PR_THRESHOLD``.
     Production is *possible* at optimal growth, but zero-production optima are not ruled
     out. This corresponds to a "can produce" check rather than the MetNetComp
     minimum-production check.

:func:`_growth_coupled_dual` returns both verdicts together with the underlying fluxes;
:func:`_growth_coupled_feasible` is a convenience wrapper that returns the weak verdict only.

Production reaction
-------------------
:func:`_production_reaction_id` resolves the objective reaction with the priority
``EX_<metabolite_id>`` (exchange), then ``DM_<metabolite_id>`` (demand), and only if
neither exists creates a demand sink on the metabolite. This mirrors the gDel-minRN
``modelSetting.m`` convention. The metabolite id must match the reaction suffix exactly;
no ``m_c`` to ``EX_m_e`` remapping is applied.

The module is self-contained and depends only on COBRApy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Set, Tuple

import cobra
from cobra import Model, Reaction

#: Minimum biomass flux for a deletion set to count as growing.
GR_THRESHOLD = 0.001
#: Minimum target production flux (at optimal growth) to count as coupled.
PR_THRESHOLD = 0.001

#: Explicit biomass reaction ids, tried before the case-insensitive fallback.
_BIOMASS_REACTION_IDS = (
    "BIOMASS_Ecoli_core_w_GAM",
    "BIOMASS_Ec_iMM904_core",
    "BIOMASS_Ec_iML1515_WT_75p95M",
)

#: Names of the two criteria (used as ``criterion`` arguments and in output records).
CRITERION_WEAK = "weak_max_pr_at_opt_growth"
CRITERION_STRONG = "strong_min_pr_at_opt_growth"
PRIMARY_CRITERION = CRITERION_STRONG


def load_model(model_path: Path) -> Model:
    """Load a fresh COBRApy model from a JSON GEM file.

    Every check must run on its own model instance: knockouts mutate the model in place,
    and a demand sink created for one target must not leak into another target's
    optimisation.
    """
    return cobra.io.load_json_model(str(model_path))


def _find_biomass_reaction(model: Model) -> str:
    """Return the model's biomass reaction id.

    Prefers the three ids used by the released GEMs, then falls back to the first
    reaction whose id contains ``biomass`` (case-insensitive).
    """
    for reaction in model.reactions:
        if reaction.id in _BIOMASS_REACTION_IDS:
            return reaction.id
    for reaction in model.reactions:
        if "biomass" in reaction.id.lower():
            return reaction.id
    raise ValueError("Biomass reaction not found")


def _production_reaction_id(model: Model, metabolite_id: str) -> str:
    """Return the production reaction id for ``metabolite_id`` (gDel-minRN convention).

    Priority (exact metabolite id only, no ``m_c`` to ``EX_m_e`` remapping):

    1. ``EX_<metabolite_id>`` if present;
    2. ``DM_<metabolite_id>`` if present;
    3. otherwise create a demand sink ``DM_<metabolite_id>`` draining the metabolite and
       add it to ``model``.

    An arbitrary internal producing reaction is never used as the objective.
    """
    exchange_id = f"EX_{metabolite_id}"
    if exchange_id in model.reactions:
        return exchange_id

    sink_id = f"DM_{metabolite_id}"
    if sink_id in model.reactions:
        return sink_id

    metabolite = model.metabolites.get_by_id(metabolite_id)
    sink = Reaction(sink_id)
    sink.lower_bound = 0.0
    sink.upper_bound = 1000.0
    sink.add_metabolites({metabolite: -1.0})
    model.add_reactions([sink])
    return sink_id


def _growth_coupled_dual(
    model: Model,
    biomass_id: str,
    production_id: str,
) -> Dict[str, float | bool]:
    """Evaluate the weak and strong growth-coupling criteria at pinned optimal growth.

    Returns a dict with:

    ``growth``
        Maximum biomass (0.0 on infeasible / sub-threshold growth).
    ``production_max`` / ``production_min``
        Maximum / minimum target flux at the pinned ``growth`` (0.0 when that LP fails).
    ``weak_feasible``
        ``growth >= GR_THRESHOLD`` and ``production_max >= PR_THRESHOLD``.
    ``strong_feasible``
        ``growth >= GR_THRESHOLD`` and ``production_min >= PR_THRESHOLD``.
    ``status_growth`` / ``status_max`` / ``status_min``
        Solver status strings, kept for auditing.
    """
    with model:
        biomass = model.reactions.get_by_id(biomass_id)
        model.objective = biomass_id
        growth_solution = model.optimize()
        if growth_solution.status != "optimal":
            return {
                "growth": 0.0,
                "production_max": 0.0,
                "production_min": 0.0,
                "weak_feasible": False,
                "strong_feasible": False,
                "status_growth": str(growth_solution.status),
                "status_max": "skipped",
                "status_min": "skipped",
            }
        growth = float(growth_solution.fluxes[biomass_id])
        if growth < GR_THRESHOLD:
            return {
                "growth": growth,
                "production_max": 0.0,
                "production_min": 0.0,
                "weak_feasible": False,
                "strong_feasible": False,
                "status_growth": "subthreshold_growth",
                "status_max": "skipped",
                "status_min": "skipped",
            }

        # Pin growth at its optimum (lb = ub), then optimise production in both directions.
        biomass.lower_bound = growth
        biomass.upper_bound = growth
        model.objective = production_id

        max_solution = model.optimize(objective_sense="maximize")
        if max_solution.status != "optimal":
            production_max = 0.0
            status_max = str(max_solution.status)
        else:
            production_max = float(max_solution.fluxes[production_id])
            status_max = "optimal"

        min_solution = model.optimize(objective_sense="minimize")
        if min_solution.status != "optimal":
            production_min = 0.0
            status_min = str(min_solution.status)
        else:
            production_min = float(min_solution.fluxes[production_id])
            status_min = "optimal"

        return {
            "growth": growth,
            "production_max": production_max,
            "production_min": production_min,
            "weak_feasible": production_max >= PR_THRESHOLD,
            "strong_feasible": production_min >= PR_THRESHOLD,
            "status_growth": "optimal",
            "status_max": status_max,
            "status_min": status_min,
        }


def _growth_coupled_feasible(
    model: Model,
    biomass_id: str,
    production_id: str,
) -> Tuple[bool, float, float]:
    """Weak-criterion check: ``(feasible, growth, max production at pinned growth)``.

    Use :func:`_growth_coupled_dual` when both criteria are needed. Note that this is the
    weak (maximum-production) check; the MetNetComp ``GRPRchecker.m`` corresponds to the
    strong criterion.
    """
    dual = _growth_coupled_dual(model, biomass_id, production_id)
    return (
        bool(dual["weak_feasible"]),
        float(dual["growth"]),
        float(dual["production_max"]),
    )


def _apply_deletions(model: Model, deleted_genes: Set[str]) -> None:
    """Knock out every gene in ``deleted_genes`` that exists in ``model``.

    Unknown genes are ignored rather than raising: prediction tables may contain genes that
    are absent from a given GEM.
    """
    for gene in deleted_genes:
        if gene in model.genes:
            model.genes.get_by_id(gene).knock_out()
