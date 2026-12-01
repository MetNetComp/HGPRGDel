"""Baseline data preparation and the shared leave-out driver.

Every baseline is re-trained from scratch under the same folds as the main model:
the outer metabolite folds from ``evaluation.splits``, the inner validation split of
each fold, early stopping on inner-validation macro-F1, threshold selection on inner
validation, then a single evaluation on the outer test fold. Use
``python -m baseline.leaveout.run --help`` to run it.

Each fold writes ``checkpoint.sav``, ``metrics.json``, ``history.json`` and
``test_pairs.json`` to ``runs/<GEM>/<run_name>/fold_<k>/``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

from evaluation.paths import ensure_repo_on_path, run_dir

ensure_repo_on_path()

from baseline.leaveout.base import BaselineAdapter, BaselineData  # noqa: E402
from evaluation.splits import load_protocol, load_splits  # noqa: E402
from trainer.common import (  # noqa: E402
    classification_metrics,
    macro_f1,
    select_threshold_macro_f1,
    threshold_grid,
)


# --------------------------------------------------------------------------- #
# Data preparation
# --------------------------------------------------------------------------- #
def load_baseline_data(cbm: str, data_dir: Path, protocol: dict) -> BaselineData:
    """Tokenise gene/SMILES strings and load labels as the baseline scripts do."""
    from baseline.leaveout.char_tokenize import CharTokenizer, pad_sequences
    from utils.read_gene_metabolite_relationships import read_gene_metabolite_relationships
    from utils.read_gene_sequences import read_gene_sequences
    from utils.read_metabolite_smiles import read_metabolite_smiles

    gene_names, gene_raw = read_gene_sequences(str(data_dir / "Gene_AA"))
    metabolite_names, smiles_raw = read_metabolite_smiles(str(data_dir / "Target metabolites_smile.csv"))
    relationships = read_gene_metabolite_relationships(str(data_dir / "Label"))

    # CharTokenizer mirrors keras Tokenizer(char_level=True); no TensorFlow needed.
    gene_tokenizer = CharTokenizer()
    gene_tokenizer.fit_on_texts(gene_raw)
    gene_vocab_size = len(gene_tokenizer.word_index) + 1
    max_gene_len = max(len(s) for s in gene_raw)
    gene_sequences = pad_sequences(gene_tokenizer.texts_to_sequences(gene_raw), maxlen=max_gene_len)

    smiles_tokenizer = CharTokenizer()
    smiles_tokenizer.fit_on_texts(smiles_raw)
    smiles_vocab_size = len(smiles_tokenizer.word_index) + 1
    max_smiles_len = max(len(s) for s in smiles_raw)
    smiles_features = pad_sequences(smiles_tokenizer.texts_to_sequences(smiles_raw), maxlen=max_smiles_len)

    # Pre-determined genes: label consistency >= threshold across all metabolites.
    threshold = float(protocol["evaluation"]["label_consistency_threshold"])
    counts: dict[str, dict[int, int]] = {}
    for gene_list, label_list in relationships.values():
        for gene, label in zip(gene_list, label_list):
            tally = counts.setdefault(gene, {0: 0, 1: 0})
            tally[int(label)] = tally.get(int(label), 0) + 1
    predetermined = {
        gene for gene, tally in counts.items()
        if sum(tally.values()) and max(tally.values()) / sum(tally.values()) >= threshold
    }

    return BaselineData(
        cbm=cbm,
        data_dir=data_dir,
        gene_names=list(gene_names),
        gene_sequences=np.asarray(gene_sequences),
        metabolite_names=list(metabolite_names),
        smiles_features=np.asarray(smiles_features),
        relationships={k: (list(v[0]), list(v[1])) for k, v in relationships.items()},
        gene_vocab_size=gene_vocab_size,
        smiles_vocab_size=smiles_vocab_size,
        max_gene_len=max_gene_len,
        max_smiles_len=max_smiles_len,
        predetermined_genes=predetermined,
        gene_name_to_index={g: i for i, g in enumerate(gene_names)},
        metabolite_name_to_index={m: i for i, m in enumerate(metabolite_names)},
    )


# --------------------------------------------------------------------------- #
# Nested driver
# --------------------------------------------------------------------------- #
def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_nested_baseline(
    adapter_cls,
    cbm: str,
    *,
    data_dir: Path,
    run_name: str,
    folds: list[int] | None = None,
    device_name: str = "auto",
    max_epochs: int | None = None,
) -> dict:
    protocol = load_protocol()
    splits = load_splits(cbm)
    cfg = protocol["baselines"]
    grid = threshold_grid(protocol)

    device = torch.device(
        "cuda" if (device_name == "auto" and torch.cuda.is_available()) else
        ("cpu" if device_name == "auto" else device_name)
    )
    data = load_baseline_data(cbm, data_dir, protocol)
    print(
        f"{adapter_cls.name} on {cbm}: genes={len(data.gene_names)} "
        f"metabolites={len(data.metabolite_names)} "
        f"predetermined={len(data.predetermined_genes)} device={device}"
    )

    exp_dir = run_dir(cbm, run_name)
    exp_dir.mkdir(parents=True, exist_ok=True)
    epochs = int(max_epochs or cfg["max_epochs"])
    patience = int(cfg["early_stopping_patience"])

    selected = folds or [f["fold"] for f in splits["folds"]]
    results = []
    for fold_spec in splits["folds"]:
        if fold_spec["fold"] not in selected:
            continue
        fold_index = fold_spec["fold"] - 1
        _set_seed(int(protocol["seed"]) + fold_index)
        adapter: BaselineAdapter = adapter_cls(data, device, protocol, int(protocol["seed"]) + fold_index)
        adapter.reset()

        inner_train = fold_spec["inner_train"]
        inner_val = fold_spec["inner_val"]
        outer_test = fold_spec["outer_test"]
        print(
            f"\n[{adapter_cls.name} fold {fold_spec['fold']}] "
            f"inner_train={len(inner_train)} inner_val={len(inner_val)} outer_test={len(outer_test)}"
        )

        history = []
        best_f1 = -1.0
        best_state = None
        best_epoch = -1
        best_theta = 0.5
        epochs_no_improve = 0

        for epoch in range(epochs):
            loss = adapter.train_epoch(inner_train)
            labels, scores = adapter.predict_pairs(inner_val)
            theta_ep = select_threshold_macro_f1(labels, scores, grid)
            val_f1 = macro_f1(labels, scores, theta_ep)
            history.append(
                {"epoch": epoch + 1, "train_loss": loss, "inner_val_f1": val_f1, "inner_val_threshold": theta_ep}
            )
            print(f"  epoch {epoch + 1:2d}: loss={loss:.4f} inner_val_f1={val_f1:.4f} (theta={theta_ep:.2f})")

            if val_f1 > best_f1:
                best_f1 = val_f1
                best_epoch = epoch + 1
                best_theta = theta_ep
                best_state = {k: v.detach().cpu().clone() for k, v in adapter.model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"  early stopping at epoch {epoch + 1} (patience {patience})")
                    break

        if best_state is not None:
            adapter.model.load_state_dict(best_state)
        test_labels, test_scores = adapter.predict_pairs(outer_test)
        test_metrics = classification_metrics(test_labels, test_scores, best_theta)

        fold_dir = exp_dir / f"fold_{fold_spec['fold']}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_state if best_state is not None else adapter.model.state_dict(), fold_dir / "checkpoint.sav")
        (fold_dir / "history.json").write_text(json.dumps(history, indent=2))
        (fold_dir / "test_pairs.json").write_text(
            json.dumps({"labels": test_labels, "scores": test_scores}, indent=2)
        )
        result = {
            "fold": fold_spec["fold"],
            "inner_train_metabolites": inner_train,
            "inner_val_metabolites": inner_val,
            "outer_test_metabolites": outer_test,
            "best_epoch": best_epoch,
            "epochs_run": len(history),
            "inner_val_f1": best_f1,
            "theta": best_theta,
            "test": test_metrics,
        }
        (fold_dir / "metrics.json").write_text(json.dumps(result, indent=2))
        print(
            f"  -> best epoch {best_epoch}, inner_val_f1={best_f1:.4f}, theta={best_theta:.2f} | "
            f"outer test macro-F1={test_metrics['f1_macro']:.4f} AUC={test_metrics['auc']}"
        )
        results.append(result)

    summary = {
        "cbm": cbm,
        "method": adapter_cls.name,
        "run_name": run_name,
        "protocol_seed": protocol["seed"],
        "outer_seed": splits["outer_seed"],
        "inner_val_fraction": splits["inner_val_fraction"],
        "n_target_metabolites": splits["n_target_metabolites"],
        "folds": results,
    }
    (exp_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {exp_dir / 'summary.json'}")
    return summary
