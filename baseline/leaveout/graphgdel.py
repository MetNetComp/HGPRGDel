"""GraphGDel baseline: GeneLSTM + MetaLSTM + GCN over the metabolite graph."""

from __future__ import annotations

import torch

from baseline.leaveout.base import PairClassifierAdapter


class GraphGDelAdapter(PairClassifierAdapter):
    name = "GraphGDel"

    def build_model(self) -> torch.nn.Module:
        from baseline.graphgdel_model.CombinedModel import CombinedModel
        from baseline.graphgdel_model.GCN import GCN
        from baseline.graphgdel_model.GeneLSTM import GeneLSTM
        from baseline.graphgdel_model.MetaLSTM import MetaLSTM

        # The GCN's input dimension comes from the graph, so build it first.
        self.precompute()

        cfg = self.protocol["baselines"]
        embed_dim = int(cfg["vocab_embedding_dim"])
        hidden = int(cfg["hidden_dim"])
        gene_lstm = GeneLSTM(self.data.gene_vocab_size, embed_dim, hidden)
        smiles_lstm = MetaLSTM(self.data.smiles_vocab_size, embed_dim, hidden)
        gcn_model = GCN(
            in_channels=int(self.graph_data.x.size(-1)),
            hidden_channels=int(cfg["gcn_hidden_channels"]),
            out_channels=hidden,
            num_nodes=int(self.num_nodes),
        )
        return CombinedModel(gene_lstm, smiles_lstm, gcn_model, hidden)

    def precompute(self) -> None:
        """Build the metabolite graph once per fold (idempotent)."""
        if getattr(self, "graph_data", None) is not None:
            return
        from utils.build_metabolite_graph import load_graph_data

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
        self.graph_data = graph_data.to(self.device)
        self.num_nodes = num_nodes
        if node_order is not None:
            self.node_order = list(node_order)
            self.graph_node_index = {name: i for i, name in enumerate(self.node_order)}
        else:
            self.node_order = list(self.data.metabolite_names)
            self.graph_node_index = {name: i for i, name in enumerate(self.node_order)}

    def _node_index(self, metabolite: str) -> int:
        return int(self.graph_node_index.get(metabolite, 0))

    def forward_batch(self, gene_seq, smiles_seq, meta_idx) -> torch.Tensor:
        assert self.model is not None
        output, _recon_gene, _recon_smiles = self.model(
            gene_seq, smiles_seq, self.graph_data, meta_idx
        )
        return output
