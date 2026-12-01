"""Shared types for the four re-trained baselines (DNN, DeepGDel, NMA, GraphGDel)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import torch


@dataclass
class BaselineData:
    """Pre-tokenised baseline inputs, shared by every adapter."""

    cbm: str
    data_dir: Path
    gene_names: list[str]
    gene_sequences: np.ndarray
    metabolite_names: list[str]
    smiles_features: np.ndarray
    relationships: dict[str, tuple[list[str], list[int]]]
    gene_vocab_size: int
    smiles_vocab_size: int
    max_gene_len: int
    max_smiles_len: int
    predetermined_genes: set[str] = field(default_factory=set)
    gene_name_to_index: dict[str, int] = field(default_factory=dict)
    metabolite_name_to_index: dict[str, int] = field(default_factory=dict)

    @property
    def all_metabolites(self) -> list[str]:
        return sorted(self.relationships.keys())

    def train_genes(self, metabolite: str) -> list[str]:
        """All labelled genes for a training metabolite."""
        gene_list, _labels = self.relationships[metabolite]
        return [g for g in gene_list if g in self.gene_name_to_index]

    def eval_genes(self, metabolite: str) -> list[str]:
        """Target-dependent genes that carry an explicit label for ``metabolite``."""
        gene_list, _labels = self.relationships[metabolite]
        return [
            g for g in gene_list
            if g not in self.predetermined_genes and g in self.gene_name_to_index
        ]


class BaselineAdapter(ABC):
    """Minimal interface the leave-out driver needs from each baseline."""

    name: str = "baseline"

    def __init__(self, data: BaselineData, device: torch.device, protocol: dict, seed: int):
        self.data = data
        self.device = device
        self.protocol = protocol
        self.seed = seed
        self.model: torch.nn.Module | None = None

    @abstractmethod
    def reset(self) -> torch.nn.Module:
        """Build a fresh, randomly initialised model for a new fold."""

    @abstractmethod
    def train_epoch(self, metabolites: Sequence[str]) -> float:
        """One pass over the training metabolites; returns the mean loss."""

    @abstractmethod
    def scores(self, metabolites: Sequence[str]) -> dict[str, np.ndarray]:
        """Per-metabolite predicted probabilities aligned to ``data.eval_genes(m)``."""

    def predict_pairs(self, metabolites: Sequence[str]) -> tuple[list[float], list[float]]:
        """Flatten per-metabolite predictions into parallel ``(labels, scores)`` lists."""
        labels: list[float] = []
        scores: list[float] = []
        per_metabolite = self.scores(metabolites)
        for metabolite in metabolites:
            genes = self.data.eval_genes(metabolite)
            if not genes:
                continue
            gene_list, label_list = self.data.relationships[metabolite]
            label_lookup = dict(zip(gene_list, label_list))
            probs = per_metabolite.get(metabolite)
            if probs is None or len(probs) != len(genes):
                continue
            for gene, prob in zip(genes, probs):
                labels.append(float(label_lookup[gene]))
                scores.append(float(prob))
        return labels, scores


class PairClassifierAdapter(BaselineAdapter):
    """Generic trainer for baselines whose forward pass is ``f(gene_seq, smiles_seq, node)``.

    Subclasses implement ``build_model`` and ``forward_batch``; models that need a
    per-fold cached tensor (NMA's neighbourhood-mean features, GraphGDel's graph)
    override ``precompute`` and/or ``_node_index``.
    """

    def build_model(self) -> torch.nn.Module:
        raise NotImplementedError

    def forward_batch(
        self, gene_seq: torch.Tensor, smiles_seq: torch.Tensor, meta_idx: torch.Tensor
    ) -> torch.Tensor:
        """Return classification scores shaped ``(batch,)`` or ``(batch, 1)``."""
        raise NotImplementedError

    def precompute(self) -> None:
        """Optional hook run once per fold, after the model is built."""

    def _node_index(self, metabolite: str) -> int:
        """The metabolite identifier handed to the model."""
        return self.data.metabolite_name_to_index[metabolite]

    def reset(self) -> torch.nn.Module:
        cfg = self.protocol["baselines"]
        self.model = self.build_model().to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=float(cfg["learning_rate"]))
        self.criterion = torch.nn.BCELoss()
        self.batch_size = int(cfg["batch_size"])
        self.precompute()
        return self.model

    # -- training ----------------------------------------------------------- #
    def _training_rows(self, metabolites: Sequence[str]):
        gene_idx: list[int] = []
        smiles_row: list[int] = []
        node: list[int] = []
        labels: list[float] = []
        for metabolite in metabolites:
            gene_list, label_list = self.data.relationships[metabolite]
            row = self.data.metabolite_name_to_index[metabolite]
            node_id = self._node_index(metabolite)
            for gene, label in zip(gene_list, label_list):
                gi = self.data.gene_name_to_index.get(gene)
                if gi is None:
                    continue
                gene_idx.append(gi)
                smiles_row.append(row)
                node.append(node_id)
                labels.append(float(label))
        return gene_idx, smiles_row, node, labels

    def train_epoch(self, metabolites: Sequence[str]) -> float:
        gene_idx, smiles_row, node, labels = self._training_rows(metabolites)
        if not gene_idx:
            return float("nan")
        assert self.model is not None
        self.model.train()
        order = np.random.permutation(len(gene_idx))
        total = 0.0
        batches = 0
        for start in range(0, len(order), self.batch_size):
            sel = order[start : start + self.batch_size]
            gene_seq = self._tensor(self.data.gene_sequences, [gene_idx[i] for i in sel])
            smiles_seq = self._tensor(self.data.smiles_features, [smiles_row[i] for i in sel])
            meta_idx = torch.tensor([node[i] for i in sel], dtype=torch.long, device=self.device)
            targets = torch.tensor([labels[i] for i in sel], dtype=torch.float32, device=self.device)
            out = self.forward_batch(gene_seq, smiles_seq, meta_idx)
            loss = self.criterion(out.view(-1), targets)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total += float(loss.item())
            batches += 1
        return total / max(1, batches)

    # -- inference ---------------------------------------------------------- #
    def scores(self, metabolites: Sequence[str]) -> dict[str, np.ndarray]:
        assert self.model is not None
        self.model.eval()
        out: dict[str, np.ndarray] = {}
        with torch.no_grad():
            for metabolite in metabolites:
                genes = self.data.eval_genes(metabolite)
                if not genes:
                    continue
                row = self.data.metabolite_name_to_index[metabolite]
                node_id = self._node_index(metabolite)
                probs: list[float] = []
                for start in range(0, len(genes), self.batch_size):
                    chunk = genes[start : start + self.batch_size]
                    gene_seq = self._tensor(
                        self.data.gene_sequences,
                        [self.data.gene_name_to_index[g] for g in chunk],
                    )
                    smiles_seq = self._tensor(self.data.smiles_features, [row] * len(chunk))
                    meta_idx = torch.full((len(chunk),), node_id, dtype=torch.long, device=self.device)
                    values = self.forward_batch(gene_seq, smiles_seq, meta_idx)
                    probs.extend(float(v) for v in values.view(-1).float().cpu().numpy())
                out[metabolite] = np.asarray(probs)
        return out

    def _tensor(self, table: np.ndarray, rows: Sequence[int]) -> torch.Tensor:
        return torch.tensor(np.asarray(table)[list(rows)], dtype=torch.long, device=self.device)
