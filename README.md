# HGPRGDel

**[Download Python (.whl)](https://github.com/MetNetComp/HGPRGDel/releases/download/v1.2.0/hgprgdel-1.2.0-py3-none-any.whl)** · [v1.2.0 release notes](https://github.com/MetNetComp/HGPRGDel/releases/tag/v1.2.0)

HGPRGDel ranks genes by deletion priority for growth-coupled production of a target metabolite. It combines protein sequences and metabolite structures with gene–protein–reaction (GPR) rules and the reaction network of a genome-scale metabolic model.

[Installation](#python) · [Quick start](#quick-start) · [Your own data](#use-your-own-data) · [Outputs](#read-the-results) · [Python API](#python-api)

## How HGPRGDel works

![HGPRGDel molecular encoders, GPR rules, reaction hypergraph and scoring model](docs/figures/overview.png)

1. **Represent genes and metabolites.** Gene-M uses ESM-2 to encode each protein sequence. Meta-M uses ChemBERTa to encode each metabolite’s SMILES string. A linear layer projects each embedding into the model. The bundled networks include the precomputed embeddings.
2. **Connect genes to reactions.** GPR-M combines the proteins required together by an AND rule and weighs the alternatives in an OR rule. Graph-M treats each reaction as a hyperedge connecting its metabolites. In each of two layers, it sums the connected metabolite features and combines them with the GPR representation. The resulting reaction vector guides attention and is added to the incoming message before it passes back to the metabolites.
3. **Rank genes for the target.** Pred-M combines each protein’s features, the target’s network representation and the reactions involving either one. It assigns a retention score to each gene. Lower retention scores give higher deletion priority.

The ranking orders candidates for downstream metabolic analysis. Growth coupling is assessed separately for each candidate set.

## Installation

### Python

Use Python 3.11 or later. [Download the wheel](https://github.com/MetNetComp/HGPRGDel/releases/download/v1.2.0/hgprgdel-1.2.0-py3-none-any.whl), activate a virtual environment and run the following command from the download directory.

```bash
python -m pip install ./hgprgdel-1.2.0-py3-none-any.whl
```

To install from the source directory, run `python -m pip install .`. For custom checkpoints trained with 1.1.2, use that version or retrain with 1.2.

## Quick start

List the networks, look up a target ID and rank genes for extracellular succinate.

```bash
hgprgdel datasets
hgprgdel datasets --targets e_coli_core
hgprgdel predict --dataset e_coli_core --target succ_e --output runs/succinate
```

| Network | Genes | Metabolites | Reactions | Targets |
| --- | ---: | ---: | ---: | ---: |
| e_coli_core | 137 | 72 | 95 | 41 |
| iMM904 | 905 | 1,226 | 1,577 | 105 |
| iML1515 | 1,516 | 1,877 | 2,712 | 443 |

Keep the compartment suffix in each target ID. For example, `succ_e` and `succ_c` refer to different nodes.

## Use your own data

Start with the [toy network](examples/toy). Run these commands from the source directory to train a model and rank genes for an unlabeled target.

```bash
python -m pip install ".[train]"
hgprgdel validate --data examples/toy
hgprgdel train --data examples/toy --epochs 2 --output runs/toy
hgprgdel predict --checkpoint runs/toy/model.pt --target m5_c --output runs/toy-result
```

Reference strategies for supported networks are available from [MetNetComp](https://www.genome.jp/metnetcomp/database1/indexFiles/index.html). See the [input and training guide](docs/custom-data.md) for file formats and validation.

## Read the results

Open `runs/succinate/predictions.csv`. Each row corresponds to one gene.

| Column | Meaning |
| --- | --- |
| `rank` | Position in the ranking, starting at 1 |
| `gene`, `target` | Gene and target metabolite IDs |
| `retention_score` | Model score for retaining the gene, from 0 to 1 |
| `deletion_priority` | One minus the retention score |

Use `rank` to read the priority order. HGPRGDel sorts the raw retention logits from lowest to highest before converting them to probabilities. Distinct logits can round to identical scores near 0 or 1. Gene ID breaks exact logit ties.

## Python API

```python
from hgprgdel import datasets, predict

print(datasets()["e_coli_core"]["targets"])
rows = predict("e_coli_core", "succ_e", output="runs/succinate")
print(rows[0])
```

## Repository guide

- [Bundled networks](docs/datasets.md) covers model inputs and preprocessing.
- [Custom data](docs/custom-data.md) describes network and label files.
- [Python package](src/hgprgdel) contains the model, CLI and Python API.
- [Tests](tests) check input alignment, training and ranking.

## License

The code is available under the [MIT License](LICENSE). See [NOTICE.md](NOTICE.md) for data, model and figure credits.

## Citation

Ziwei Yang and Takeyuki Tamura. *HGPRGDel: GPR-Aware Learning and Ranking for Growth-Coupled Gene Deletion Design*. [Software citation](CITATION.cff).
