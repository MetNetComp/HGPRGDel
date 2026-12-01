# `assessment/` — constraint-based assessment

HGPRGDel produces deletion priorities; these tools check what they imply under the metabolic
model. Feasibility is always decided by flux balance analysis (COBRApy), never by the learned
scores.

**Growth-coupling criteria** (`growth_coupling.py`). Biomass is maximised and fixed at its
optimum `GR*` (required `GR* >= 0.001`). Then the target flux is optimised under that growth
constraint:

* **strong** (primary): minimum production `>= 0.001`, i.e. production is guaranteed at optimal
  growth. This corresponds to the minimum-production check used for the MetNetComp reference
  strategies.
* **weak** (secondary): maximum production `>= 0.001`, i.e. production is possible at optimal growth.

| Module | Purpose |
|---|---|
| `fixed_threshold.py` | Assess the thresholded deletion set of every target under both criteria |
| `forward_selection.py` | Add genes in deletion-priority order and report the first feasible prefix (`--criterion weak|strong|both`), with random-order and reference-first controls |
| `failure_modes.py` | Classify predicted sets that fail the weak criterion (lethal vs. no production; smaller/larger than the reference) |
| `reference_discordant.py` | Feasibility of predicted sets that differ from the curated reference set |
| `prefix_vs_reference.py` | Compare the first feasible prefix with the reference set (R, R*, D*) |
| `strategy_validation.py`, `common.py` | Shared FBA validation and run-directory helpers |

```bash
python -m assessment.fixed_threshold --CBM e_coli_core
python -m assessment.forward_selection --CBM e_coli_core --criterion both
python -m assessment.reference_discordant --CBM e_coli_core
```

Inputs are the leave-out scores in `runs/<GEM>/<run>/scores/` (see `evaluation/`); outputs are
written to `runs/<GEM>/<run>/assessment/`.
