# Custom data

Place these five files in one directory. The [example](../examples/toy) includes four labeled targets and one target for prediction.

| File | Required content |
| --- | --- |
| `model.json` | A COBRA-style `reactions` array with unique reaction IDs, metabolite coefficients and optional `gene_reaction_rule` strings |
| `genes.csv` | `gene,sequence` with one protein sequence per gene |
| `metabolites.csv` | `metabolite,smiles` with one structure per compartment-specific metabolite |
| `targets.csv` | `target` listing the metabolite IDs available for prediction |
| `labels.csv` | `gene,target,retained` with 1 for retention and 0 for deletion |

Use exact, case-sensitive IDs across files. Include each gene in a GPR rule and each metabolite in a reaction in its corresponding CSV. Rules support parentheses, AND and OR. Omit unknown gene–target labels. Each labeled pair can occur once. Provide labels for at least three targets.

## Training

Install the training dependencies from the source directory with `python -m pip install ".[train]"`. The first training run downloads ESM-2 and ChemBERTa. The encoders use sequences of up to 256 tokens including special tokens. Masked mean pooling excludes padding.

```bash
hgprgdel validate --data examples/toy
hgprgdel train --data examples/toy --output runs/toy --epochs 2
hgprgdel predict --checkpoint runs/toy/model.pt --target m5_c --output runs/toy-result
```

Training holds out about 20% of labeled targets for validation. The default seed is 42. Each training gene receives a weight of 0.05 plus 0.95 times its binary label entropy in bits. Adam minimizes the weighted binary cross-entropy with a learning rate of 0.001 and batches of 16 pairs.

Model selection uses pooled validation AUC for genes whose majority label occurs in less than 90% of their training pairs. Both classes must be present among these validation pairs. Training saves the best epoch and stops after five epochs without improvement or at the epoch limit (default 50). The synthetic example demonstrates the file formats and model workflow.

The checkpoint includes the molecular features, network, model parameters, selected epoch, validation targets and AUC. Use `--device cuda` for training or prediction on a CUDA-enabled PyTorch installation.

## Training record

Each run writes `training.json` beside `model.pt`. It records the target split, genes included in validation, per-epoch validation AUC, selected epoch and SHA-256 fingerprints of the input files and model parameters. Use a separate output directory for each run. Matching parameter fingerprints identify identical model states across different checkpoint files.

Each entry in `history` includes five measurements.

| Field | Meaning |
|---|---|
| `training_loss` | Mean of the weighted batch losses during the epoch |
| `peak_gradient_norm` | Largest L2 norm of the full gradient before an optimizer step |
| `validation_bce` | Unweighted binary cross-entropy on the validation pairs |
| `largest_tie_fraction` | Fraction of validation pairs sharing the most common exact logit before the sigmoid |
| `validation_auc` | ROC AUC used to select the checkpoint |

A `largest_tie_fraction` of 1 means all validation pairs received the same score. Only validation AUC determines the selected epoch. If a loss or gradient norm becomes non-finite, training stops before writing the output files.
