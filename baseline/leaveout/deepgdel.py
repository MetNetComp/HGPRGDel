"""DeepGDel baseline: GeneLSTM + MetaLSTM with a concatenation classifier."""

from __future__ import annotations

import torch

from baseline.leaveout.base import PairClassifierAdapter


class DeepGDelAdapter(PairClassifierAdapter):
    name = "DeepGDel"

    def build_model(self) -> torch.nn.Module:
        # Construct directly (same as initialize_model with freeze_*=False) so we
        # never hit the helper's use_cpu=1 + cuda.get_device_name bug.
        from baseline.graphgdel_model.CombinedModel_DeepGDel import CombinedModel_DeepGDel
        from baseline.graphgdel_model.GeneLSTM import GeneLSTM
        from baseline.graphgdel_model.MetaLSTM import MetaLSTM

        cfg = self.protocol["baselines"]
        embed_dim = int(cfg["vocab_embedding_dim"])
        hidden = int(cfg["hidden_dim"])
        gene_lstm = GeneLSTM(self.data.gene_vocab_size, embed_dim, hidden)
        smiles_lstm = MetaLSTM(self.data.smiles_vocab_size, embed_dim, hidden)
        return CombinedModel_DeepGDel(gene_lstm, smiles_lstm, hidden)

    def forward_batch(self, gene_seq, smiles_seq, meta_idx) -> torch.Tensor:
        assert self.model is not None
        output, _recon_gene, _recon_smiles = self.model(gene_seq, smiles_seq)
        return output
