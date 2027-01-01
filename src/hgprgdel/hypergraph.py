#!/usr/bin/env python3
"""
Hypergraph Neural Network Module for HGPRGDel
=============================================

Uses hypergraph convolution to represent metabolic reaction networks.
Each reaction is a hyperedge connecting its substrate and product compounds.
Incorporates GPR-derived reaction features as hyperedge attributes for gene-metabolite fusion.
"""

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import HypergraphConv


class HypergraphCompoundEncoder(nn.Module):
    """
    Hypergraph neural network for compound (metabolite) representation.
    Nodes = compounds, Hyperedges = reactions.
    Uses reaction features (GPR embeddings) as hyperedge attributes with attention
    to fuse gene information into metabolite representations.
    """

    def __init__(
        self,
        in_channels: int,
        conv_dim: int = 128,
        out_channels: int = 128,
        num_layers: int = 2,
        dropout: float = 0.0,
        reaction_feature_dim: int | None = None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.conv_dim = conv_dim
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.dropout_rate = dropout
        self.reaction_feature_dim = reaction_feature_dim

        self.input_proj = nn.Linear(in_channels, conv_dim)

        hyperedge_in_dim = conv_dim
        if reaction_feature_dim is not None:
            self.reaction_proj = nn.Linear(reaction_feature_dim, conv_dim)
            hyperedge_in_dim = conv_dim * 2
        else:
            self.reaction_proj = None

        self.hyperedge_proj = nn.Linear(hyperedge_in_dim, conv_dim)

        self.hypergraph_conv = HypergraphConv(
            in_channels=conv_dim,
            out_channels=conv_dim,
            use_attention=True,
            attention_mode="node",
            heads=1,
            concat=False,
        )

        self.hypergraph_conv_list = nn.ModuleList()
        self.hyperedge_proj_list = nn.ModuleList()
        for _ in range(num_layers - 1):
            self.hypergraph_conv_list.append(
                HypergraphConv(
                    in_channels=conv_dim,
                    out_channels=conv_dim,
                    use_attention=True,
                    attention_mode="node",
                    heads=1,
                    concat=False,
                )
            )
            self.hyperedge_proj_list.append(nn.Linear(hyperedge_in_dim, conv_dim))

        self.output_proj = nn.Linear(conv_dim, out_channels)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _propagate(conv, nodes, edges, attributes):
        """Add reaction attributes between the two directions of PyG propagation."""
        first_pass = True

        def inject(module, inputs, messages):
            nonlocal first_pass
            if not first_pass:
                return messages
            first_pass = False
            # Only the node-to-reaction pass receives the residual.
            return F.relu(messages + attributes[:, None, :])

        handle = conv.register_propagate_forward_hook(inject)
        try:
            return conv(
                nodes, edges, hyperedge_attr=attributes, num_edges=attributes.size(0)
            )
        finally:
            handle.remove()

    def forward(self, x, incidence_matrix, reaction_features=None):
        x = F.relu(self.input_proj(x))
        reactions, nodes = torch.where(incidence_matrix.T)
        edges = torch.stack((nodes, reactions))
        for conv, project in zip(
            (self.hypergraph_conv, *self.hypergraph_conv_list),
            (self.hyperedge_proj, *self.hyperedge_proj_list),
        ):
            features = incidence_matrix.T @ x
            if self.reaction_proj is not None:
                context = (
                    self.reaction_proj(reaction_features)
                    if reaction_features is not None
                    else torch.zeros_like(features)
                )
                features = torch.cat((features, context), dim=-1)
            attributes = project(features)
            x = self.dropout(F.relu(self._propagate(conv, x, edges, attributes)))
        return self.output_proj(x)
