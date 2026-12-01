# HGPRGDel

**HGPRGDel: GPR-Aware Learning and Ranking for Growth-Coupled Gene Deletion Design**

[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE.txt)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](requirements.txt)

Learn gene–target deletion priorities for growth-coupled strain design in genome-scale metabolic models (GEMs) using differentiable GPR logic, a reaction-centric metabolic hypergraph, and molecular representations. This repository provides the implementation, data, pretrained weights, and evaluation code for HGPRGDel.

---

## Overview

Growth-coupled gene deletion is a strain-design strategy in metabolic engineering in which genetic interventions couple target production to cellular growth. Identifying such interventions requires searching a combinatorial space of gene-deletion combinations under constraint-based metabolic models. HGPRGDel learns from previously obtained computational deletion strategies from [MetNetComp](https://www.genome.jp/metnetcomp/database1/indexFiles/index.html) and produces continuous gene–target deletion priorities that can be used to order the intervention space for downstream constraint-based search and assessment.

<p align="center">
  <img src="assets/ov.png" alt="HGPRGDel model overview" width="900"/>
</p>

<p align="center">
  <em>HGPRGDel learning component (Gene-M · Meta-M · GPR-M · Graph-M · Pred-M).</em>
</p>

- **GPR-aware learning**: COBRA-style AND/OR rules are represented through differentiable soft aggregation, capturing enzyme-complex and isozyme relationships.
- **Reaction-centric hypergraph**: reactions are represented as hyperedges over participating metabolites, with GPR-derived attributes incorporated into message passing.
- **Molecular representations**: frozen ESM-2 and ChemBERTa backbones provide protein and metabolite representations.
- **Deletion prioritization**: the model produces continuous retention scores that are converted into gene–target deletion priorities and used to construct ordered candidate intervention spaces.
- **Downstream assessment**: candidate deletion sets are evaluated independently using constraint-based metabolic analysis; the learned ranking does not itself determine growth-coupling feasibility.
- **Ready to run**: three GEMs and checkpoints are included in the repository; the *e_coli_core* quick-run takes a few minutes.

| Module | Code | Role |
|--------|------|------|
| **Gene-M** | [`model/gene_module.py`](model/gene_module.py) | ESM-2 → gene embeddings |
| **Meta-M** | [`model/metabolite_module.py`](model/metabolite_module.py) | ChemBERTa → metabolite embeddings |
| **GPR-M** | [`model/gpr_module.py`](model/gpr_module.py) | Soft AND/OR → reaction embeddings |
| **Graph-M** | [`model/hypergraph_module.py`](model/hypergraph_module.py) | Hypergraph MP with GPR hyperedge attrs |
| **Pred-M** | [`model/hgprgdel_model.py`](model/hgprgdel_model.py) | Integrates gene, metabolite, and reaction context → retention score |

## Workflows

| I want to … | Use | Documentation |
|---|---|---|
| Get deletion priorities for a GEM with the shipped weights | `quickrun/quick_run_HGPRGDel.py` | [Quick start](#quick-start) |
| Train and evaluate with a strict target-level leave-out protocol | `trainer/leaveout_train.py`, `evaluation/` | [Leave-out evaluation](#leave-out-evaluation) |
| Check what a ranking implies under the metabolic model (strong and weak growth coupling) | `assessment/` | [Constraint-based assessment](#constraint-based-assessment) |
| Restrict gDel-minRN to the top-ranked genes | `search/` (MATLAB) | [`search/README.md`](search/README.md) |
| Compare with other methods and simple priors | `baseline/`, `baseline/leaveout/`, `evaluation/baselines/` | [Baselines](#baselines-optional) |

---

## Quick start

```bash
# Prefer Installation below if you need CUDA + torch-geometric
pip install -r requirements.txt

cd Data && unzip -o e_coli_core.zip && cd ..

python quickrun/verify_data_layout.py --quick-start-only
python quickrun/verify_release_checkpoints.py
python quickrun/quick_run_HGPRGDel.py --CBM e_coli_core
```

**Output:** `runs/quick_run/e_coli_core/predictions/all_metabolites_predictions.csv`

| Column | Meaning |
|--------|---------|
| `Prediction` | Retention score in \([0,1]\); lower values correspond to higher deletion priority |
| `Binary_Prediction` | Thresholded reference-label prediction (`0` = deletion-associated, `1` = retention-associated) |
| `True_Label` | Reference label when available (`-1` if missing) |

First run downloads ESM-2 / ChemBERTa from Hugging Face (cached afterward). Larger GEMs: unzip `iMM904.zip` / `iML1515.zip` and pass `--CBM` accordingly — see [`Data/README.md`](Data/README.md), [`checkpoints/README.md`](checkpoints/README.md).

The shipped weights are intended for scoring with the quick-run script. For evaluation, where each target must be scored by a model that did not see its labels, use the leave-out workflow below.

### Baselines (optional)

```bash
python quickrun/quick_run_baseline_GraphGdel.py
python quickrun/quick_run_baseline_DNN.py
python quickrun/quick_run_baseline_DeepGDel.py
python quickrun/quick_run_baseline_NMA.py
```

Weights: [`baseline/`](baseline/) · notes: [`quickrun/README.md`](quickrun/README.md).

---

## Installation

- **Python 3.11+** recommended.
- Install **PyTorch first**, matching your CUDA/CPU build — `torch-geometric` extension wheels must use the **same** Torch/CUDA combo, or imports fail with cryptic symbol errors. Follow the [PyG install matrix](https://pytorch-geometric.readthedocs.io/en/stable/install/installation.html). Example aligned with `requirements.txt` (Torch 2.11 + CUDA 12.6):

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126
pip install torch-geometric==2.7.0
pip install pyg_lib torch_scatter torch_sparse -f https://data.pyg.org/whl/torch-2.11.0+cu126.html
pip install -r requirements.txt   # skips torch if 2.11.0 is already satisfied
```

For CPU-only: use the `cpu` Torch wheel index and `torch-2.11.0+cpu` in the PyG `-f` URL.
- **Core inference** (HGPRGDel quick-run): PyTorch, torch-geometric, transformers, pandas, scikit-learn, pyyaml, tqdm.
- **Constraint-based assessment** (`assessment/`): COBRApy and SciPy (in `requirements.txt`).
- **Baselines** also need TensorFlow (pinned in `requirements.txt`). Skip that stack if you only run HGPRGDel.
- **Restricted-pool search** (`search/`): MATLAB, the COBRA Toolbox, a MILP solver (CPLEX or `intlinprog`) and the gDel-minRN code; see [`search/README.md`](search/README.md).
- GPU optional; *e_coli_core* is fine on CPU.

---

## Leave-out evaluation

Fold definitions are in [`utils/cv_partitions.json`](utils/cv_partitions.json) (metabolite-held-out five-fold, seed 42). In the leave-out workflow each outer fold has its own model, and every target is scored only by the checkpoint of the fold that held it out: its labels are excluded from training, gene weighting, checkpoint selection and threshold selection. Early stopping and the decision threshold use an inner validation split of the training targets.

```bash
cd Data && unzip -o e_coli_core.zip && cd ..

python -m evaluation.splits --verify                    # fold definitions vs. utils/cv_partitions.json
python -m trainer.leaveout_train --CBM e_coli_core      # one checkpoint per outer fold
python -m evaluation.score_leaveout --CBM e_coli_core   # target-specific leave-out scores
python -m evaluation.recovery --CBM e_coli_core --priors
python -m evaluation.ranking --CBM e_coli_core
```

Outputs go to `runs/<GEM>/leaveout/` (`fold_<k>/`, `scores/`, `analysis/`). `scores/target_fold_checkpoint_map.json` records which checkpoint scored each target. See [`evaluation/README.md`](evaluation/README.md).

The original single-run training loop is still available:

```bash
python HGPRGDel_main.py --CBM e_coli_core
```

Configs: [`trainer/configs/`](trainer/configs/). Prediction threshold defaults to train-set macro-F1 tuning. For downstream use, continuous retention scores are converted to deletion priorities rather than treated as final growth-coupling predictions.

---

## Constraint-based assessment

Feasibility is decided by flux balance analysis, not by the learned scores. Biomass is maximised and fixed at its optimum; then the target flux is optimised under that constraint.

- **Strong criterion (primary)**: minimum production at optimal growth ≥ 0.001, i.e. guaranteed production (the minimum-production check used for the MetNetComp reference strategies).
- **Weak criterion (secondary)**: maximum production at optimal growth ≥ 0.001, i.e. possible production.

```bash
python -m assessment.fixed_threshold --CBM e_coli_core                    # thresholded sets
python -m assessment.forward_selection --CBM e_coli_core --criterion both # first feasible prefix of the ranking
python -m assessment.reference_discordant --CBM e_coli_core               # sets that differ from the reference
```

See [`assessment/README.md`](assessment/README.md).

---

## Layout

```
HGPRGDel_main.py     train / CV / inference
quickrun/            verify + quick_run (HGPRGDel & baselines)
model/               Gene-M · Meta-M · GPR-M · Graph-M · Pred-M
trainer/             training loops & configs, leave-out training
evaluation/          leave-out scoring, recovery, ranking, statistics, simple priors
assessment/          growth-coupling criteria and constraint-based assessment
search/              gDel-minRN restricted-pool search (MATLAB)
utils/               data, CV, metrics
Data/                *.zip → unpack once
checkpoints/         model_<GEM>.sav
baseline/            baseline code & e_coli_core weights; baseline/leaveout/ for leave-out training
assets/              overview figure
```

---

## License

Source code in this repository is released under the [MIT License](LICENSE.txt).
