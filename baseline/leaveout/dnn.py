"""DNN baseline: char-level embeddings concatenated into an MLP."""

from __future__ import annotations

import torch

from baseline.leaveout.base import PairClassifierAdapter


class DNNAdapter(PairClassifierAdapter):
    name = "DNN"

    def build_model(self) -> torch.nn.Module:
        # Build on CPU here; the shared adapter moves the module to ``self.device``.
        # Avoid ``initialize_model_DNN(..., use_cpu=1)``: that helper still calls
        # ``torch.cuda.get_device_name(cpu_device)`` when CUDA is visible.
        from baseline.DNN import DNN

        return DNN(
            gene_vocab_size=self.data.gene_vocab_size,
            smiles_vocab_size=self.data.smiles_vocab_size,
            max_gene_len=self.data.max_gene_len,
            max_smiles_len=self.data.max_smiles_len,
        )

    def forward_batch(self, gene_seq, smiles_seq, meta_idx) -> torch.Tensor:
        assert self.model is not None
        return self.model(gene_seq, smiles_seq)
