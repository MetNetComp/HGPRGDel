"""NMA baseline: DeepGDel with a 1-hop neighbourhood-mean metabolite feature."""

from __future__ import annotations

import numpy as np
import torch

from baseline.leaveout.base import PairClassifierAdapter


class NMAAdapter(PairClassifierAdapter):
    name = "NMA"

    def build_model(self) -> torch.nn.Module:
        from baseline.CombinedModel_DeepGDel_NMA import CombinedModel_DeepGDel_NMA
        from baseline.graphgdel_model.GeneLSTM import GeneLSTM
        from baseline.graphgdel_model.MetaLSTM import MetaLSTM

        cfg = self.protocol["baselines"]
        embed_dim = int(cfg["vocab_embedding_dim"])
        hidden = int(cfg["hidden_dim"])
        gene_lstm = GeneLSTM(self.data.gene_vocab_size, embed_dim, hidden)
        smiles_lstm = MetaLSTM(self.data.smiles_vocab_size, embed_dim, hidden)
        return CombinedModel_DeepGDel_NMA(gene_lstm, smiles_lstm, hidden)

    def precompute(self) -> None:
        """Cache the graph node order and the neighbourhood-mean metabolite features."""
        from baseline.graph_utils_nma import compute_nma
        from utils.build_metabolite_graph import load_graph_data

        assert self.model is not None
        cfg = self.protocol["baselines"]
        data_dir = self.data.data_dir.parent
        graph_path = self.data.data_dir / "SMILES_node_feature_final.csv"
        graph_data, num_nodes, node_order = load_graph_data(
            str(graph_path),
            self.data.cbm,
            data_dir=str(data_dir),
            unique_metabolites=list(self.data.relationships.keys()),
            top_k=int(cfg["graph_top_k"]),
            nodes_to_restore=["pyr_c"],
        )
        edge_index = graph_data.edge_index
        if node_order is None:
            node_order = list(self.data.metabolite_names)
            num_nodes = len(node_order)
        self.node_order = list(node_order)
        self.num_nodes = num_nodes

        rows = []
        for name in self.node_order:
            idx = self.data.metabolite_name_to_index.get(name)
            if idx is None:
                rows.append(np.zeros(self.data.max_smiles_len, dtype=np.int64))
            else:
                rows.append(np.asarray(self.data.smiles_features[idx]))
        smiles_tensor = torch.tensor(np.asarray(rows), dtype=torch.long, device=self.device)
        with torch.no_grad():
            z_meta, _ = self.model.smiles_model(smiles_tensor)
            self.z_meta_nma = compute_nma(z_meta, edge_index, num_nodes, no_neighbor_use_self=True)

    def _node_index(self, metabolite: str) -> int:
        try:
            return self.node_order.index(metabolite)
        except ValueError:
            return 0

    def forward_batch(self, gene_seq, smiles_seq, meta_idx) -> torch.Tensor:
        assert self.model is not None
        output, _recon_gene, _recon_smiles = self.model(gene_seq, smiles_seq, meta_idx, self.z_meta_nma)
        return output
