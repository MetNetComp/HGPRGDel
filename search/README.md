# Search-space restriction for gDel-minRN

This folder contains MATLAB scripts that combine the HGPRGDel ranking with the
gDel-minRN deletion-strategy search. For each target metabolite the
candidate gene pool of gDel-minRN is limited to the top-B% of the HGPRGDel deletion-priority
ranking (priority = `1 - Prediction`); every other gene is fixed to "remain" in the MILP. The
scripts then report how many search iterations are needed and how much of the MetNetComp
reference deletion set is recovered, for several budgets B, and compare against random and
external-baseline rankings.

## Requirements

- MATLAB (R2019b or newer) and the COBRA Toolbox.
- The gDel-minRN code directory (`modelSetting.m`, `geneReactionMILP.m`, `calculateGR.m`,
  `readGeneRules.m`, and the model files `e_coli_core.mat`, `iMM904.mat`, `iML1515.mat`).
  This code is not redistributed here.
- One MILP solver:
  - `intlinprog` (default): MATLAB Optimization Toolbox, no CPLEX needed (`gDel_minRN_opt.m`).
  - `cplex`: CPLEX with its MATLAB API on the path (`gDel_minRN_budget.m`).
- Leave-out scores produced by the HGPRGDel pipeline:
  `runs/<GEM>/<run_name>/scores/all_metabolites_predictions.csv`
  (columns `Gene, Metabolite, Prediction, Binary_Prediction, True_Label`).

## Environment variables

| Variable | Meaning | Default |
|---|---|---|
| `GDEL_MINRN_DIR` | gDel-minRN code directory | required |
| `COBRA_TOOLBOX_DIR` | COBRA Toolbox directory, initialised by the scripts | if unset, `initCobraToolbox` must already be on the MATLAB path |
| `HGPRGDEL_RUNS_ROOT` | runs root | `<repository>/runs` |
| `HGPRGDEL_BASELINE_SCORES` | baseline score table for `run_search_cost_baselines` | none (random baseline only) |
| `HGPRGDEL_BASELINE_NAME` | label of that baseline | `Baseline` |
| `MATLAB_BIN` | MATLAB executable used by the launcher | `matlab` |

## Usage

Start MATLAB in this folder (`search/`) with the variables set, for example:

```bash
export GDEL_MINRN_DIR=/path/to/gDel-minRN
export COBRA_TOOLBOX_DIR=/path/to/cobratoolbox
cd search
matlab -batch "run_search_cost('e_coli_core', 'leaveout')"
```

```matlab
run_search_cost('e_coli_core', 'leaveout')                       % budget sweep, intlinprog
run_search_cost('e_coli_core', 'leaveout', 'cplex')              % same with CPLEX
run_search_cost_baselines('e_coli_core', 'leaveout', 'intlinprog', ...
                          'baseline_scores.csv', 'MyBaseline')   % baseline rankings
```

Genome-scale GEMs (for example iMM904) have too many jobs for one process. Use the sharded
workers, from the repository root:

```bash
bash search/genome_scale/launch_imm904_workers.sh 16 iMM904 leaveout
```

This starts one tmux window per worker; each worker processes its share of the job list and
can be restarted (finished jobs are skipped).

## Inputs and outputs

All outputs go to `runs/<GEM>/<run_name>/assessment/search_cost/`:

| File | Content |
|---|---|
| `search_cost_sanity_check.csv` | per target: search with no restriction vs. restriction that allows every gene (must agree) |
| `search_cost_results.csv` | per target and budget B: `success`, iterations `it`, final growth `gr` and production `pr`, `n_deleted`, `n_recovered`, `n_reference`, `recall`, `jaccard` |
| `search_cost_results_baselines.csv` | same columns for the baseline and random rankings (`ranking_source`, `shuffle_idx`) |
| `genome_scale/worker_NN.csv`, `.log`, `.DONE` | per-worker results, logs and completion markers of the genome-scale sweep |

The reference set is the set of genes with `True_Label == 0`. The baseline score table must
use the same columns and polarity as the HGPRGDel score table (higher `Prediction` = retain)
and the same genes and targets.

## Scripts

| Script | Role |
|---|---|
| `search_setup.m` | resolves paths from the environment variables, initialises COBRA, puts the gDel-minRN code ahead of COBRA's incompatible `readGeneRules.m` on the path |
| `gDel_minRN_budget.m` | gDel-minRN (CPLEX) with an `allowedGenes` restriction on the deletable genes |
| `gDel_minRN_opt.m` | the same search with `intlinprog`/`linprog` instead of CPLEX |
| `run_search_cost.m` | budget sweep B = 5, 10, 20, 30, 50, 100% on the HGPRGDel ranking, plus the consistency check and a `maxLoop` truncation check |
| `run_search_cost_baselines.m` | the same sweep for an external baseline ranking and for 5 random orders per target |
| `genome_scale/gDel_minRN_opt_gs.m` | `gDel_minRN_opt.m` with a per-call time limit, for genome-scale models |
| `genome_scale/run_search_cost_imm904_worker.m` | one shard of the genome-scale job list (unrestricted, top-20%/50%, random 20%/50%) |
| `genome_scale/launch_imm904_workers.sh` | starts the workers in tmux |

## Notes

- `gDel_minRN_budget.m`, `gDel_minRN_opt.m` and `gDel_minRN_opt_gs.m` are derivatives of
  gDel_minRN.m (T. Tamura); the only functional change is the `allowedGenes` restriction (and
  the solver port in the `_opt` variants). Check the licence of the gDel-minRN code before
  redistributing it.
- With `intlinprog`, integrality cannot be tightened to CPLEX's `1e-12`, so on marginal
  instances the verdict may differ from the CPLEX version. Spot-check a few targets with
  `'cplex'` if it is available.
- The default `maxLoop` is 10 iterations per search. If more than 10% of the B=100% runs stop
  at `maxLoop` without success, increase it and re-run all budgets with the same value.
