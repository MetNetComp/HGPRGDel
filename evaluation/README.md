# `evaluation/` — leave-out evaluation

Tools for scoring and evaluating HGPRGDel with a strict target-level leave-out protocol:
every target metabolite is scored only by the checkpoint of the fold whose outer test set
contains it. That target's labels are excluded from training, gene weighting, checkpoint
selection and threshold selection for that checkpoint.

| Module | Purpose |
|---|---|
| `splits.py` | Outer folds and inner validation splits (`splits/*.json`); `--verify` checks them against `utils/cv_partitions.json` |
| `score_leaveout.py` | Scores each target with its leave-out checkpoint and writes `scores/all_metabolites_predictions.csv`, `scores/target_fold_checkpoint_map.json` (target → fold → checkpoint) and `scores/scoring_meta.json` |
| `threshold.py` | Per-fold decision thresholds selected on inner validation |
| `recovery.py` | Set-level recovery of the curated deletion sets (recall, precision, F1, mean AP) |
| `ranking.py` | Ranking statistics: average precision, cumulative recall, k90 |
| `aggregate.py`, `stats.py` | Per-fold aggregation and paired significance tests |
| `param_counts.py` | Trainable and frozen parameter counts of HGPRGDel and the baselines |
| `baselines/` | Simple ranking priors (`RetentionRate`, `GPRRole`, `Degree`) and leave-out scores of the learned baselines |
| `embeddings.py` | GPR-role and reaction-metadata helpers used by the priors |
| `paths.py`, `protocol.yaml` | Output locations (`runs/<GEM>/<run>/`) and training/evaluation settings |

Typical sequence (from the repository root, after `unzip`-ing the datasets in `Data/`):

```bash
python -m evaluation.splits --verify
python -m trainer.leaveout_train --CBM e_coli_core
python -m evaluation.score_leaveout --CBM e_coli_core
python -m evaluation.recovery --CBM e_coli_core --priors
python -m evaluation.ranking --CBM e_coli_core
```

All outputs go to `runs/<GEM>/<run-name>/` (default run name `leaveout`). Set
`HGPRGDEL_DATA_ROOT`, `HGPRGDEL_RUNS_ROOT` or `HGPRGDEL_BACKBONE_CACHE` to relocate inputs, outputs
or the cached ESM-2 / ChemBERTa features.
