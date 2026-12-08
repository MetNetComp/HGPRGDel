"""Shared training and inference primitives for leave-out training.

This module builds on the repository's data loading (``utils.data_module``), fold
masking and GPR-tensor construction, and provides the pieces used by
``trainer.leaveout_train`` and the leave-out scoring code:

* ``DataBundle`` / ``load_bundle``: one GEM's sequences, SMILES, labels and graph.
* ``FoldTensors``, ``prepare_fold``, ``full_gem_fold``: per-fold graph structure.
* ``run_epoch`` / ``subset_gem_scores``: training / evaluation loops and pair scoring.
* ``entropy_weights_for_metabolites``: gene-pair weights from label entropy.
* ``select_threshold_macro_f1``, ``roc_auc``, ``classification_metrics``: selection
  and reporting metrics.

It is a library module and has no command-line entry point; run training with
``python -m trainer.leaveout_train --help``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluation.paths import ensure_repo_on_path

ensure_repo_on_path()

from utils.data_module import (  # noqa: E402
    MetabolicDataset,
    _gene_label_counts_from_task_labels,
    build_fold_structure,
    get_evaluation_genes,
    load_metabolic_data_for_gem,
)
from utils.prediction_threshold import _per_class_macro_metrics  # noqa: E402

from model.hgprgdel_model import HGPRGDelHypergraphModel  # noqa: E402

# --------------------------------------------------------------------------- #
# Gene-pair entropy weights
# --------------------------------------------------------------------------- #
DEFAULT_ENTROPY_GAMMA = 1.0
DEFAULT_ENTROPY_EPS = 0.05


def gene_binary_label_entropy(tally: Dict[int, int]) -> float:
    """Binary Shannon entropy (bits) of a gene's KEEP/DELETE label distribution."""
    total = sum(tally.values())
    if total <= 0:
        return 0.0
    p = max(tally.values()) / total
    if p <= 0.0 or p >= 1.0:
        return 0.0
    q = 1.0 - p
    return float(-(p * math.log2(p) + q * math.log2(q)))


def gene_label_entropy_weights(
    task_labels: Dict,
    *,
    gamma: float = DEFAULT_ENTROPY_GAMMA,
    eps: float = DEFAULT_ENTROPY_EPS,
) -> Dict[str, float]:
    """Per-gene training weights from label entropy (same counts as evaluable filter).

    High-consistency (low-entropy) genes get lower weight; balanced genes get weight
    near 1. ``eps`` keeps a small floor so predetermined genes are down-weighted
    rather than removed from the loss.
    """
    if gamma < 0:
        raise ValueError(f"entropy gamma must be >= 0, got {gamma}")
    if not (0.0 <= eps <= 1.0):
        raise ValueError(f"entropy eps must be in [0, 1], got {eps}")
    counts = _gene_label_counts_from_task_labels(task_labels)
    weights: Dict[str, float] = {}
    for gene, tally in counts.items():
        H = gene_binary_label_entropy(tally)
        weights[gene] = float(eps + (1.0 - eps) * (H ** gamma))
    return weights


# --------------------------------------------------------------------------- #
# Bundles and fold structures
# --------------------------------------------------------------------------- #
@dataclass
class DataBundle:
    """Everything the model needs for one GEM, as returned by ``utils.data_module``."""

    cbm: str
    gene_sequences: list
    metabolite_smiles: list
    task_labels: dict
    gene_names: list
    metabolite_names: list
    reaction_compounds: dict
    reaction_genes: dict
    compound_reaction_edges: list
    reaction_gene_edges: list
    gpr_rules: list
    gene_to_idx: dict
    incidence_matrix: torch.Tensor
    num_compounds: int
    num_reactions: int
    compound_names: list
    target_to_compound_idx: dict

    @property
    def all_pairs(self) -> list[tuple[str, str]]:
        return [(g, m) for g in self.gene_names for m in self.metabolite_names]


@dataclass
class FoldTensors:
    """Per-fold graph structure and pre-parsed GPR tensors."""

    incidence_matrix: torch.Tensor
    reaction_compounds: dict
    reaction_genes: dict
    compound_reaction_edges: list
    reaction_gene_edges: list
    gpr_rules: list
    gpr_parsed: object | None
    gene_rxn_incidence: torch.Tensor | None
    compound_rxn_incidence: torch.Tensor | None
    train_metabolite_indices: list
    active_reaction_indices: list


def load_bundle(cbm: str, data_root: str | Path) -> DataBundle:
    """Load one GEM (labels + full-GEM graph).

    ``data_root`` is the directory that contains the unpacked ``<cbm>/`` folder
    (``evaluation.paths.DATA_ROOT``).
    """
    result = load_metabolic_data_for_gem(str(data_root), cbm)
    (
        gene_sequences,
        metabolite_smiles,
        task_labels,
        gene_names,
        metabolite_names,
        reaction_compounds,
        reaction_genes,
        compound_reaction_edges,
        reaction_gene_edges,
        gpr_rules,
        gene_to_idx,
        incidence,
        num_compounds,
        num_reactions,
        compound_names,
        target_to_compound_idx,
    ) = result
    return DataBundle(
        cbm=cbm,
        gene_sequences=gene_sequences,
        metabolite_smiles=metabolite_smiles,
        task_labels=task_labels,
        gene_names=gene_names,
        metabolite_names=metabolite_names,
        reaction_compounds=reaction_compounds,
        reaction_genes=reaction_genes,
        compound_reaction_edges=compound_reaction_edges,
        reaction_gene_edges=reaction_gene_edges,
        gpr_rules=gpr_rules,
        gene_to_idx=gene_to_idx,
        incidence_matrix=incidence,
        num_compounds=num_compounds,
        num_reactions=num_reactions,
        compound_names=compound_names,
        target_to_compound_idx=target_to_compound_idx,
    )


def make_dataset(bundle: DataBundle) -> MetabolicDataset:
    """Target-metabolite dataset with no class balancing."""
    return MetabolicDataset(
        bundle.gene_sequences,
        bundle.metabolite_smiles,
        bundle.task_labels,
        bundle.gene_names,
        bundle.metabolite_names,
        bundle.reaction_compounds,
        bundle.reaction_genes,
        bundle.compound_reaction_edges,
        bundle.reaction_gene_edges,
        bundle.gpr_rules,
        bundle.gene_to_idx,
        compound_names=bundle.compound_names,
        target_to_compound_idx=bundle.target_to_compound_idx,
    )


def build_model(model_kwargs: dict, device: torch.device) -> HGPRGDelHypergraphModel:
    model = HGPRGDelHypergraphModel(**model_kwargs)
    model.to(device)
    return model


def _backbone_cache_identity_ok(cache: dict, bundle: DataBundle) -> bool:
    """True only when cached rows align with the current bundle entity order.

    Row-count alone is insufficient: a permuted gene order yields chance-level
    scores while still passing ``size(0) == n_genes``. Fail closed unless both
    ``gene_names`` and ``compound_names`` are present and exactly equal.

    Gene rows follow ``gene_names`` / ``gene_sequences``. Metabolite/ChemBERTa
    rows follow ``compound_names`` / ``metabolite_smiles`` (full GEM compounds,
    not just the target-metabolite subset).
    """
    cached_genes = cache.get("gene_names")
    cached_compounds = cache.get("compound_names")
    if cached_genes is None or cached_compounds is None:
        return False
    if list(cached_genes) != list(bundle.gene_names):
        return False
    if list(cached_compounds) != list(bundle.compound_names):
        return False
    gene_features = cache.get("gene_backbone_features")
    metabolite_features = cache.get("metabolite_backbone_features")
    if gene_features is not None and gene_features.size(0) != len(bundle.gene_sequences):
        return False
    if metabolite_features is not None and metabolite_features.size(0) != len(
        bundle.metabolite_smiles
    ):
        return False
    return True


def load_backbone_features(model, bundle: DataBundle, cache_dir: Path, refresh: bool = False):
    """Frozen ESM-2 / ChemBERTa pooled states, cached on disk.

    The cache is keyed on the GEM rather than on the run: the encoders are frozen, so
    every run of a GEM reuses the same tensors. Cached tensors are validated against
    the bundle's ``gene_names`` / ``compound_names`` order (not count-only) before
    reuse; a stale or permuted cache is recomputed instead of silently used.
    The pooled states are stored on CPU and moved to the model's device at projection
    time, so one cache serves both CPU and GPU runs.

    A model whose *language-model trunks* are trainable (for example randomly
    initialised and trained end-to-end) has no frozen pooled state to cache.
    Returning ``None`` here keeps its live backbone in the forward pass, and also
    protects the per-GEM cache from being overwritten with random-init features.

    Projection / reconstruction heads on the encoders stay trainable under the
    default freeze flags; do **not** treat those ``requires_grad`` params as a
    signal to skip the cache (that would force live ESM/ChemBERTa every step).
    """
    def _language_trunk_trainable(encoder: torch.nn.Module | None) -> bool:
        if not isinstance(encoder, torch.nn.Module):
            return False
        # ESM2GeneEncoder.esm_model / ChemBERTa wrapper .model are the HF trunks.
        trunk = getattr(encoder, "esm_model", None) or getattr(encoder, "model", None)
        if isinstance(trunk, torch.nn.Module):
            return any(p.requires_grad for p in trunk.parameters())
        # Fallback for unexpected encoder shapes: only then inspect all params.
        return any(p.requires_grad for p in encoder.parameters())

    if _language_trunk_trainable(getattr(model, "gene_encoder", None)) or _language_trunk_trainable(
        getattr(model, "metabolite_encoder", None)
    ):
        return None, None

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "full_gem_language_backbone_features.pt"
    if cache_path.exists() and not refresh:
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        gene_features = cache.get("gene_backbone_features")
        metabolite_features = cache.get("metabolite_backbone_features")
        if gene_features is None and metabolite_features is None:
            return None, None
        if _backbone_cache_identity_ok(cache, bundle):
            return gene_features, metabolite_features
        print(
            f"[backbone] rejecting cache at {cache_path}: missing or mismatched "
            f"gene_names/compound_names vs bundle (fail-closed; will rebuild)"
        )

    model.eval()
    with torch.no_grad():
        if hasattr(model.gene_encoder, "extract_pooled_features"):
            gene_features = model.gene_encoder.extract_pooled_features(bundle.gene_sequences)
        else:
            gene_features = None
        if hasattr(model.metabolite_encoder, "extract_pooled_features"):
            metabolite_features = model.metabolite_encoder.extract_pooled_features(
                bundle.metabolite_smiles
            )
        else:
            metabolite_features = None
    torch.save(
        {
            "gene_backbone_features": gene_features,
            "metabolite_backbone_features": metabolite_features,
            "gene_names": list(bundle.gene_names),
            "compound_names": list(bundle.compound_names),
            "cbm": bundle.cbm,
        },
        cache_path,
    )
    return gene_features, metabolite_features


def _fold_tensors(model, bundle: DataBundle, structure: dict, device: torch.device) -> FoldTensors:
    """Pre-parse the GPR tensors of an already-built graph structure."""
    gpr_parsed = None
    g_rxn = c_rxn = None
    if getattr(model, "use_gpr", True):
        from model.gpr_module import (
            build_gene_compound_reaction_incidence,
            infer_num_reactions,
            pad_gpr_parsed,
            parse_gpr_rules_list,
        )

        num_rxn = infer_num_reactions(
            structure["reaction_compounds"], structure["reaction_genes"], structure["gpr_rules"]
        )
        gpr_parsed = pad_gpr_parsed(
            parse_gpr_rules_list(structure["gpr_rules"], model.gpr_parser), num_rxn
        )
        g_rxn, c_rxn = build_gene_compound_reaction_incidence(
            structure["reaction_genes"],
            structure["reaction_compounds"],
            len(bundle.gene_names),
            len(bundle.metabolite_smiles),
            num_rxn,
            device,
        )

    return FoldTensors(
        incidence_matrix=structure["incidence_matrix"],
        reaction_compounds=structure["reaction_compounds"],
        reaction_genes=structure["reaction_genes"],
        compound_reaction_edges=structure["compound_reaction_edges"],
        reaction_gene_edges=structure["reaction_gene_edges"],
        gpr_rules=structure["gpr_rules"],
        gpr_parsed=gpr_parsed,
        gene_rxn_incidence=g_rxn,
        compound_rxn_incidence=c_rxn,
        train_metabolite_indices=structure["train_metabolite_indices"],
        active_reaction_indices=structure["active_reaction_indices"],
    )


def prepare_fold(model, bundle: DataBundle, train_metabolites: Sequence[str], device: torch.device) -> FoldTensors:
    """Mask the graph to ``train_metabolites`` and pre-parse GPR tensors.

    The masked-out targets are every labelled metabolite that is *not* in
    ``train_metabolites`` (i.e. the outer test fold plus the inner validation set).
    This is the training convention of ``HGPRGDel_main.cross_validate``, which scores
    its validation folds through exactly this masked structure too.

    Note the masking side effect: a reaction whose compound list is empty
    (either because the GEM lists no compounds, or because every compound it touches is
    a masked-out target) is dropped from ``reactions_with_train``, so its GPR rule is
    blanked and its genes disappear from ``reaction_genes``. Full-GEM *inference* must
    not inherit this: use :func:`full_gem_fold` there.
    """
    structure = build_fold_structure(
        list(train_metabolites),
        bundle.metabolite_names,
        bundle.reaction_compounds,
        bundle.reaction_genes,
        bundle.compound_reaction_edges,
        bundle.reaction_gene_edges,
        bundle.gpr_rules,
        bundle.incidence_matrix,
        target_to_compound_idx=bundle.target_to_compound_idx,
    )
    return _fold_tensors(model, bundle, structure, device)


def full_gem_fold(model, bundle: DataBundle, device: torch.device) -> FoldTensors:
    """The complete, unmasked GEM graph, exactly as the quick-run inference path passes it.

    ``write_metabolite_gene_predictions_csv`` forwards ``reaction_compounds``,
    ``reaction_genes``, ``compound_reaction_edges``, ``reaction_gene_edges`` and
    ``gpr_rules`` straight from the loader. Routing full-GEM inference through
    ``build_fold_structure`` instead would silently blank the GPR rules of every
    reaction that has no compound in the GEM (6 such reactions in ``e_coli_core``,
    spanning 7 genes), which changes ~5% of the predicted pairs and the reported
    metrics. Keep this path comparable with ``quickrun/quick_run_HGPRGDel.py``.
    """
    structure = {
        "incidence_matrix": bundle.incidence_matrix,
        "reaction_compounds": bundle.reaction_compounds,
        "reaction_genes": bundle.reaction_genes,
        "compound_reaction_edges": bundle.compound_reaction_edges,
        "reaction_gene_edges": bundle.reaction_gene_edges,
        "gpr_rules": bundle.gpr_rules,
        "train_metabolite_indices": list(range(bundle.num_compounds)),
        "active_reaction_indices": sorted(r for r, c in bundle.reaction_compounds.items() if c),
    }
    return _fold_tensors(model, bundle, structure, device)


def subset_loader(dataset, indices: Sequence[int], batch_size: int, shuffle: bool) -> DataLoader:
    subset = torch.utils.data.Subset(dataset, list(indices))
    return DataLoader(subset, batch_size=batch_size, shuffle=shuffle)


# --------------------------------------------------------------------------- #
# Forward pass / epoch loop
# --------------------------------------------------------------------------- #
def _batch_indices(batch, bundle: DataBundle):
    g_idx = [bundle.gene_to_idx[n] for n in batch["gene_name"]]
    m_idx = [int(v) for v in batch["compound_idx"]]
    return g_idx, m_idx


def _forward(model, bundle, fold: FoldTensors, inc, g_idx, m_idx, gene_bb, meta_bb, fold_context=None):
    extra = {}
    if fold_context is not None:
        # Only models that provide ``encode_fold`` accept a precomputed fold context.
        extra["fold_context"] = fold_context
    out = model(
        bundle.gene_sequences,
        bundle.metabolite_smiles,
        fold.reaction_compounds,
        fold.reaction_genes,
        fold.compound_reaction_edges,
        fold.reaction_gene_edges,
        incidence_matrix=inc,
        gpr_rules=fold.gpr_rules,
        gene_to_idx=bundle.gene_to_idx,
        gpr_parsed=fold.gpr_parsed,
        gene_rxn_incidence=fold.gene_rxn_incidence,
        compound_rxn_incidence=fold.compound_rxn_incidence,
        batch_gene_idx=g_idx,
        batch_metabolite_idx=m_idx,
        return_reconstruction_loss=False,
        gene_backbone_features=gene_bb,
        metabolite_backbone_features=meta_bb,
        **extra,
    )
    if out.dim() > 1:
        out = out.squeeze()
    return out


def run_epoch(
    model,
    loader,
    bundle: DataBundle,
    fold: FoldTensors,
    device: torch.device,
    *,
    optimizer=None,
    criterion=None,
    gene_bb=None,
    meta_bb=None,
    gene_pair_weights: dict | None = None,
    evaluable_genes: set | None = None,
    grad_clip_norm: float | None = None,
) -> dict:
    """One train or eval epoch. Returns scores/labels for the requested gene subset."""
    train_mode = optimizer is not None
    model.train() if train_mode else model.eval()
    inc = fold.incidence_matrix.to(device)

    scores: list[float] = []
    labels: list[float] = []
    genes: list[str] = []
    metabolites: list[str] = []
    total_loss = 0.0
    loss_batches = 0

    for batch in loader:
        g_idx, m_idx = _batch_indices(batch, bundle)
        targets = batch["label"].float().to(device)
        batch_genes = list(batch["gene_name"])
        batch_metabolites = list(batch["metabolite_name"])

        if gene_pair_weights is not None:
            w = torch.tensor(
                [float(gene_pair_weights.get(n, 0.0)) for n in batch_genes],
                device=device,
                dtype=torch.float32,
            )
        else:
            w = None

        def batch_loss(logits):
            per = criterion(logits.float(), targets)
            if w is None:
                return per.mean()
            return (per * w).sum() / w.sum().clamp_min(1e-8)

        if train_mode:
            optimizer.zero_grad(set_to_none=True)
            out = _forward(model, bundle, fold, inc, g_idx, m_idx, gene_bb, meta_bb)
            loss = batch_loss(out)
            if torch.isfinite(loss):
                loss.backward()
                if grad_clip_norm is not None and grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()
        else:
            with torch.no_grad():
                out = _forward(model, bundle, fold, inc, g_idx, m_idx, gene_bb, meta_bb)
            loss = batch_loss(out)

        if torch.isfinite(loss):
            total_loss += float(loss.item())
            loss_batches += 1

        out_np = torch.sigmoid(out).detach().float().cpu().numpy()
        lbl_np = targets.detach().float().cpu().numpy()
        if out_np.ndim == 0:
            out_np = out_np.reshape(1)
            lbl_np = lbl_np.reshape(1)
        for i, gene_name in enumerate(batch_genes):
            if evaluable_genes is not None and gene_name not in evaluable_genes:
                continue
            scores.append(float(out_np[i]))
            labels.append(float(lbl_np[i]))
            genes.append(gene_name)
            metabolites.append(str(batch_metabolites[i]))

    return {
        "loss": total_loss / max(1, loss_batches) if loss_batches else float("nan"),
        "scores": scores,
        "labels": labels,
        # Row identity, so a consumer can group by target metabolite without
        # re-deriving the loader order.
        "genes": genes,
        "metabolites": metabolites,
    }


def subset_gem_scores(
    model,
    bundle: DataBundle,
    fold: FoldTensors,
    device: torch.device,
    pairs: Sequence[tuple[str, str]],
    *,
    gene_bb=None,
    meta_bb=None,
    batch_size: int = 64,
) -> list[float]:
    """Score an explicit list of ``(gene, metabolite)`` pairs on ``fold``.

    ``fold`` decides which graph the forward pass sees. Passing a masked
    ``prepare_fold`` result with only one fold's held-out metabolites therefore
    gives per-fold masked-graph scores, while ``full_gem_fold`` gives the
    full-GEM scores.

    The fold-level representations (gene/compound features, GPR-M reaction
    embeddings) depend only on ``fold`` and the frozen backbone features, not on
    which pairs are being scored. When the model provides ``encode_fold`` they are
    computed once and reused across every batch below; otherwise they are recomputed
    per batch, which gives identical scores. This is an inference-only speedup and
    does not change ``run_epoch``'s training path.
    """
    model.eval()
    inc = fold.incidence_matrix.to(device)
    out_scores: list[float] = []
    with torch.no_grad():
        fold_context = None
        if hasattr(model, "encode_fold"):
            fold_context = model.encode_fold(
                bundle.gene_sequences,
                bundle.metabolite_smiles,
                fold.reaction_compounds,
                fold.reaction_genes,
                incidence_matrix=inc,
                gpr_rules=fold.gpr_rules,
                gene_to_idx=bundle.gene_to_idx,
                gpr_parsed=fold.gpr_parsed,
                gene_backbone_features=gene_bb,
                metabolite_backbone_features=meta_bb,
            )
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            g_idx = [bundle.gene_to_idx[g] for g, _ in chunk]
            m_idx = [bundle.target_to_compound_idx[m] for _, m in chunk]
            out = _forward(model, bundle, fold, inc, g_idx, m_idx, gene_bb, meta_bb, fold_context=fold_context)
            out_scores.extend(float(v) for v in torch.sigmoid(out).float().cpu().numpy())
    return out_scores


def full_gem_scores(
    model,
    bundle: DataBundle,
    fold: FoldTensors,
    device: torch.device,
    *,
    gene_bb=None,
    meta_bb=None,
    batch_size: int = 64,
) -> list[float]:
    """Score every ``(gene, metabolite)`` pair of the GEM in ``bundle.all_pairs`` order."""
    return subset_gem_scores(
        model,
        bundle,
        fold,
        device,
        bundle.all_pairs,
        gene_bb=gene_bb,
        meta_bb=meta_bb,
        batch_size=batch_size,
    )


# --------------------------------------------------------------------------- #
# Evaluation helpers
# --------------------------------------------------------------------------- #
def target_dependent_genes(bundle: DataBundle, threshold: float) -> list[str]:
    return get_evaluation_genes(
        bundle.gene_names, bundle.task_labels, bundle.metabolite_names, threshold=threshold
    )


def labelled_metabolites(bundle: DataBundle) -> list[str]:
    """Target metabolites that carry at least one explicit supervised label.

    On iML1515, 35 of 443 held-out targets have no Label file; the public loader
    still lists them in ``metabolite_names`` and ``MetabolicDataset`` would fill
    missing pairs with label ``0``. Leave-out training therefore drops those
    metabolites from the train / inner-val / outer-test *supervised* index sets
    (they remain in the split file for bookkeeping only).
    """
    present = {m for (_g, m) in bundle.task_labels.keys()}
    return [m for m in bundle.metabolite_names if m in present]


def entropy_weights_for_metabolites(
    bundle: DataBundle,
    metabolites: Sequence[str],
    gamma: float,
    eps: float,
) -> dict:
    """Gene-pair entropy weights using only labels of ``metabolites``.

    Used by leave-out training so each outer fold's weights are computed from that
    fold's inner-training labels only; held-out and unlabelled targets never
    influence them.
    """
    allowed = set(metabolites)
    filtered = {
        key: label
        for key, label in bundle.task_labels.items()
        if key[1] in allowed
    }
    return gene_label_entropy_weights(filtered, gamma=gamma, eps=eps)


def threshold_grid(protocol: dict) -> tuple[float, ...]:
    cfg = protocol["threshold"]
    return tuple(
        float(x)
        for x in np.linspace(cfg["grid_min"], cfg["grid_max"], int(cfg["grid_points"]))
    )


def select_threshold_macro_f1(
    labels: Sequence[float],
    scores: Sequence[float],
    grid: Sequence[float],
) -> float:
    """Pick the grid threshold maximising macro-F1 (``score > t``).

    The objective is deliberately the *unweighted* macro-F1, i.e. exactly the
    metric that is reported. The training loss is gene-pair weighted (entropy
    weighting, ``training.gene_pair_weight`` in ``evaluation/protocol.yaml``), but the selection and
    early-stopping criteria are not: weighting the criterion would make the chosen
    operating point optimal for a different quantity than the one in the tables.
    """
    label_list = [int(x) for x in labels]
    score_list = [float(x) for x in scores]
    if len(label_list) < 2 or len(set(label_list)) < 2:
        return 0.5
    best_t = float(grid[0])
    best_f1 = -1.0
    for t in grid:
        preds = [1 if s > t else 0 for s in score_list]
        acc, _p, _r, f1 = _per_class_macro_metrics(label_list, preds)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t


def roc_auc(labels: Sequence[float], scores: Sequence[float]) -> float | None:
    """Threshold-free ranking quality, or ``None`` when undefined.

    Used as the early-stopping criterion: because AUC does not depend on a decision
    threshold, the epoch choice and the threshold choice cannot leak into each other.
    """
    from sklearn.metrics import roc_auc_score

    if not labels:
        return None
    label_list = [int(x) for x in labels]
    if len(set(label_list)) < 2:
        return None
    try:
        return float(roc_auc_score(label_list, [float(x) for x in scores]))
    except ValueError:
        return None


def macro_f1(labels: Sequence[float], scores: Sequence[float], threshold: float) -> float:
    if not labels:
        return 0.0
    label_list = [int(x) for x in labels]
    preds = [1 if float(s) > threshold else 0 for s in scores]
    _acc, _p, _r, f1 = _per_class_macro_metrics(label_list, preds)
    return float(f1)


def classification_metrics(labels: Sequence[float], scores: Sequence[float], threshold: float) -> dict:
    from sklearn.metrics import roc_auc_score

    if not labels:
        return {
            "accuracy": 0.0,
            "precision_macro": 0.0,
            "recall_macro": 0.0,
            "f1_macro": 0.0,
            "auc": None,
            "binary_threshold": float(threshold),
            "n": 0,
        }
    label_list = [int(x) for x in labels]
    score_list = [float(x) for x in scores]
    preds = [1 if s > threshold else 0 for s in score_list]
    accuracy, precision_macro, recall_macro, f1_macro = _per_class_macro_metrics(label_list, preds)
    try:
        auc = float(roc_auc_score(label_list, score_list))
    except ValueError:
        auc = None
    return {
        "accuracy": float(accuracy),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "auc": auc,
        "binary_threshold": float(threshold),
        "n": len(label_list),
    }
