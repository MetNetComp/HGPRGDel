"""Frozen molecular features, reaction hypergraph and gene–target scoring."""

import torch
from torch import nn

from .gpr import (
    GPRPlan,
    GPRRuleParser,
    SoftBooleanAggregator,
    build_gene_compound_reaction_incidence,
)
from .hypergraph import HypergraphCompoundEncoder


ARCHITECTURE = "hgprgdel-v2"


def projection(width, hidden, out):
    return nn.Sequential(
        nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(0), nn.Linear(hidden, out)
    )


class HGPRGDel(nn.Module):
    def __init__(self):
        super().__init__()
        self.gene_encoder = nn.Module()
        self.gene_encoder.feature_projection = nn.Linear(320, 320)
        self.metabolite_encoder = nn.Module()
        self.metabolite_encoder.proj = nn.Linear(384, 256)
        self.hypergraph = HypergraphCompoundEncoder(
            256, 128, 256, reaction_feature_dim=320
        )
        self.gpr_aggregator = SoftBooleanAggregator()
        self.gpr_associator = nn.Module()
        self.gpr_associator.assoc_mlp = projection(320, 256, 128)
        self.classifier = nn.Sequential(
            *projection(704, 256, 128), nn.ReLU(), nn.Dropout(0), nn.Linear(128, 1)
        )

        self._initialize_graph()

    @torch.no_grad()
    def _initialize_graph(self):
        graph = self.hypergraph
        for layer in (self.metabolite_encoder.proj, graph.input_proj):
            basis, _ = torch.linalg.qr(layer.weight.T)
            layer.weight.copy_(basis.T)
            layer.bias.zero_()
        for layer in (graph.hyperedge_proj, *graph.hyperedge_proj_list):
            layer.weight.div_(3)
            layer.bias.div_(3)

    def prepare(self, data):
        device = next(self.parameters()).device
        self.gene_index = {g: i for i, g in enumerate(data["genes"])}
        parser = GPRRuleParser()
        self.rules = [parser.parse_gpr_rule(rule) for rule in data["rules"]]
        self.plan = GPRPlan(self.rules, self.gene_index, device)
        self.x, self.y = data["x"].to(device), data["y"].to(device)
        self.gmask, self.cmask = build_gene_compound_reaction_incidence(
            data["rg"], data["rc"], len(self.x), len(self.y), len(self.rules), device
        )

    def encode(self):
        genes = self.gene_encoder.feature_projection(self.x)
        nodes = self.metabolite_encoder.proj(self.y)
        reactions = self.plan.evaluate(genes, self.gpr_aggregator)
        return genes, self.hypergraph(nodes, self.cmask, reactions), reactions

    def forward(self, g, c, encoded=None):
        genes, nodes, reactions = self.encode() if encoded is None else encoded
        # Pool the union without materializing a pairs × reactions × features tensor.
        mask = (self.gmask[g] + self.cmask[c] > 0).to(reactions.dtype)
        context = (mask @ reactions) / mask.sum(1, keepdim=True).clamp_min(1)
        association = self.gpr_associator.assoc_mlp(context)
        return self.classifier(
            torch.cat([genes[g], nodes[c], association], 1)
        ).flatten()
