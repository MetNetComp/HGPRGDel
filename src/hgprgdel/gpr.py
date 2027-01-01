import re

import torch
import torch.nn.functional as F
from torch import nn


def build_gene_compound_reaction_incidence(
    reaction_genes: dict[int, list[int]],
    reaction_compounds: dict[int, list[int]],
    num_genes: int,
    num_compounds: int,
    num_reactions: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Dense participation masks: [num_genes, R] and [num_compounds, R], 1 if node participates in reaction.
    Used to vectorize R_g ∪ R_m aggregation in Pred-M.
    """
    g_mat = torch.zeros(num_genes, num_reactions, device=device, dtype=dtype)
    c_mat = torch.zeros(num_compounds, num_reactions, device=device, dtype=dtype)
    for r, genes in (reaction_genes or {}).items():
        if 0 <= int(r) < num_reactions:
            for g in genes:
                gi = int(g)
                if 0 <= gi < num_genes:
                    g_mat[gi, int(r)] = 1.0
    for r, comps in (reaction_compounds or {}).items():
        if 0 <= int(r) < num_reactions:
            for c in comps:
                ci = int(c)
                if 0 <= ci < num_compounds:
                    c_mat[ci, int(r)] = 1.0
    return g_mat, c_mat


def collect_gpr_gene_names(gpr_rule: dict) -> list[str]:
    """Collect unique leaf gene names from a parsed GPR tree (order preserved)."""
    rule_type = gpr_rule.get("type")
    if rule_type == "empty":
        return []
    if rule_type == "gene":
        return list(gpr_rule.get("genes", []))

    names: list[str] = []
    seen: set[str] = set()

    def _add(name: str) -> None:
        if name and name not in seen:
            seen.add(name)
            names.append(name)

    if rule_type == "and":
        for item in gpr_rule.get("genes", []):
            if isinstance(item, str):
                _add(item)
            elif isinstance(item, dict):
                for gene_name in collect_gpr_gene_names(item):
                    _add(gene_name)
    elif rule_type == "or":
        for group in gpr_rule.get("groups", []):
            for gene_name in collect_gpr_gene_names(group):
                _add(gene_name)
        for item in gpr_rule.get("genes", []):
            if isinstance(item, str):
                _add(item)
            elif isinstance(item, dict):
                for gene_name in collect_gpr_gene_names(item):
                    _add(gene_name)
    return names


class GPRRuleParser:
    """Parser for Gene-Protein-Reaction (GPR) rules with Boolean logic."""

    def __init__(self):
        self.operators = {"and", "or"}
        self.parentheses = {"(", ")"}

    def parse_gpr_rule(self, rule_string: str) -> dict:
        """
        Parse GPR rule string into structured format.

        Examples:
        - "b0008 and b0009" -> {'type': 'and', 'genes': ['b0008', 'b0009']}
        - "b0014 or b0015" -> {'type': 'or', 'genes': ['b0014', 'b0015']}
        - "(b0020 and b0021) or b0022" -> {'type': 'or', 'groups': [{'type': 'and', 'genes': ['b0020', 'b0021']}, {'type': 'gene', 'genes': ['b0022']}]}

        Args:
            rule_string: GPR rule as string (e.g., "b0008 and b0009")

        Returns:
            Dictionary representing the parsed rule structure
        """
        if not rule_string or rule_string.strip() == "":
            return {"type": "empty", "genes": []}

        # Clean the rule string. Only the Boolean operators are case-normalised;
        # gene identifiers keep their original case so they match gene_to_idx
        # (e.g. the upper-case yeast ORF names of iMM904).
        rule_string = re.sub(
            r"(?<![\w.\-])(and|or)(?![\w.\-])",
            lambda m: m.group(1).lower(),
            rule_string.strip(),
            flags=re.IGNORECASE,
        )

        # Handle simple cases first
        if (
            " and " in rule_string
            and " or " not in rule_string
            and "(" not in rule_string
        ):
            genes = [g.strip() for g in rule_string.split(" and ")]
            return {"type": "and", "genes": genes}

        if (
            " or " in rule_string
            and " and " not in rule_string
            and "(" not in rule_string
        ):
            genes = [g.strip() for g in rule_string.split(" or ")]
            return {"type": "or", "genes": genes}

        # Handle complex nested rules
        return self._parse_complex_rule(rule_string)

    def _parse_complex_rule(self, rule_string: str) -> dict:
        """Parse complex nested GPR rules with parentheses."""
        # Tokenize the rule
        tokens = self._tokenize(rule_string)

        # Parse using recursive descent
        result, _ = self._parse_expression(tokens, 0)
        return result

    def _tokenize(self, rule_string: str) -> list[str]:
        """Tokenize GPR rule string."""
        # Replace parentheses with spaces for easier parsing
        rule_string = rule_string.replace("(", " ( ").replace(")", " ) ")

        # Split by whitespace and filter empty strings
        tokens = [token.strip() for token in rule_string.split() if token.strip()]
        return tokens

    def _parse_expression(self, tokens: list[str], pos: int) -> tuple[dict, int]:
        """Parse expression using recursive descent."""
        if pos >= len(tokens):
            return {"type": "empty", "genes": []}, pos

        # Parse OR expression (lowest precedence)
        left, pos = self._parse_and_expression(tokens, pos)

        while pos < len(tokens) and tokens[pos] == "or":
            pos += 1  # consume 'or'
            right, pos = self._parse_and_expression(tokens, pos)

            if left["type"] == "or":
                left["groups"].append(right)
            else:
                left = {"type": "or", "groups": [left, right]}

        return left, pos

    def _parse_and_expression(self, tokens: list[str], pos: int) -> tuple[dict, int]:
        """Parse AND expression."""
        left, pos = self._parse_primary(tokens, pos)

        while pos < len(tokens) and tokens[pos] == "and":
            pos += 1  # consume 'and'
            right, pos = self._parse_primary(tokens, pos)

            if left["type"] == "and":
                if right["type"] == "gene":
                    left["genes"].extend(right["genes"])
                else:
                    left["genes"].append(right)
            else:
                left = {"type": "and", "genes": [left]}
                if right["type"] == "gene":
                    left["genes"].extend(right["genes"])
                else:
                    left["genes"].append(right)

        return left, pos

    def _parse_primary(self, tokens: list[str], pos: int) -> tuple[dict, int]:
        """Parse primary expression (gene or parenthesized expression)."""
        if pos >= len(tokens):
            return {"type": "empty", "genes": []}, pos

        if tokens[pos] == "(":
            pos += 1  # consume '('
            result, pos = self._parse_expression(tokens, pos)
            if pos < len(tokens) and tokens[pos] == ")":
                pos += 1  # consume ')'
            return result, pos
        else:
            # Single gene
            gene = tokens[pos]
            pos += 1
            return {"type": "gene", "genes": [gene]}, pos


class SoftBooleanAggregator(nn.Module):
    """Soft Boolean aggregation for GPR rules using differentiable operations."""

    def __init__(
        self,
        gene_dim: int = 320,
        hidden_dim: int = 256,
        dropout_rate: float = 0.0,
    ):
        super().__init__()
        self.gene_dim = gene_dim
        self.hidden_dim = hidden_dim

        # Attention mechanism for OR aggregation
        self.attention = nn.MultiheadAttention(
            embed_dim=gene_dim,
            num_heads=4,
            dropout=dropout_rate,
            batch_first=True,
        )

        # φ_∧: combines mean + soft-min for AND (enzyme-complex bottleneck semantics)
        self.combiner_and = nn.Sequential(
            nn.Linear(gene_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, gene_dim),
        )

        # φ_∨: combines attention + log-sum-exp for OR (isozyme sufficiency semantics)
        self.combiner_or = nn.Sequential(
            nn.Linear(gene_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, gene_dim),
        )

        # Learnable raw temperature; effective tau = softplus(raw) + eps (> 0)
        init_raw = float(torch.log(torch.exp(torch.tensor(1.0)) - 1.0))
        self.temperature = nn.Parameter(torch.tensor([init_raw]))

    def forward(
        self, gene_features: torch.Tensor, gpr_rule: dict, gene_to_idx: dict
    ) -> torch.Tensor:
        """
        Apply soft Boolean aggregation to gene features based on GPR rule.

        Args:
            gene_features: [num_genes, gene_dim] tensor of gene embeddings
            gpr_rule: Parsed GPR rule dictionary
            gene_to_idx: Mapping from gene names to indices

        Returns:
            [gene_dim] tensor representing the aggregated reaction embedding
        """
        if gpr_rule["type"] == "empty":
            return torch.zeros(self.gene_dim, device=gene_features.device)

        if gpr_rule["type"] == "gene":
            # Single gene
            gene_name = gpr_rule["genes"][0]
            if gene_name in gene_to_idx:
                gene_idx = gene_to_idx[gene_name]
                # Check if gene index is within bounds of current batch
                if gene_idx < gene_features.size(0):
                    return gene_features[gene_idx]
                else:
                    return torch.zeros(self.gene_dim, device=gene_features.device)
            else:
                return torch.zeros(self.gene_dim, device=gene_features.device)

        if gpr_rule["type"] == "and":
            return self._soft_and_aggregation(
                gene_features, gpr_rule["genes"], gene_to_idx
            )

        if gpr_rule["type"] == "or":
            # Handle both simple OR (genes) and complex OR (groups)
            if "groups" in gpr_rule:
                return self._soft_or_aggregation(
                    gene_features, gpr_rule["groups"], gene_to_idx
                )
            elif "genes" in gpr_rule:
                groups = [
                    {"type": "gene", "genes": [gene_name]}
                    for gene_name in gpr_rule["genes"]
                ]
                return self._soft_or_aggregation(gene_features, groups, gene_to_idx)

        return torch.zeros(self.gene_dim, device=gene_features.device)

    def _soft_and_aggregation(
        self, gene_features: torch.Tensor, children: list, gene_to_idx: dict
    ) -> torch.Tensor:
        """Soft AND aggregation (φ_∧): mean + soft-min over recursively evaluated child subtrees.

        Each element of `children` is either a plain gene-name string (flat AND rule) or
        a parsed subtree dict (nested rule). All children are evaluated via self.forward()
        so that nested OR/AND subtrees are handled correctly, matching Algorithm 1.
        """
        child_vectors: list[torch.Tensor] = []
        for child in children:
            if isinstance(child, str):
                # Leaf gene name (flat AND rule, e.g. 'b0008')
                vec = self.forward(
                    gene_features, {"type": "gene", "genes": [child]}, gene_to_idx
                )
            elif isinstance(child, dict):
                # Any subtree node (gene, and, or, empty) — fully recursive
                vec = self.forward(gene_features, child, gene_to_idx)
            else:
                continue
            child_vectors.append(vec)

        if not child_vectors:
            return torch.zeros(self.gene_dim, device=gene_features.device)

        # Stack child embeddings: [k, gene_dim]  (k=1 also goes through φ_∧, per Algorithm 1)
        gene_tensor = torch.stack(child_vectors)

        # Mean pooling: overall complex capability
        mean_pooled = torch.mean(gene_tensor, dim=0)

        # Coordinate-wise soft-min: bottleneck (weakest obligate subunit)
        tau = F.softplus(self.temperature) + 1e-6
        soft_min = -torch.logsumexp(-gene_tensor / tau, dim=0)

        # Combined: φ_∧([m ‖ s])
        combined = torch.cat([mean_pooled, soft_min], dim=0)
        return self.combiner_and(combined)

    def _soft_or_aggregation(
        self, gene_features: torch.Tensor, groups: list[dict], gene_to_idx: dict
    ) -> torch.Tensor:
        """Soft OR aggregation (φ_∨): MHA + log-sum-exp over recursively evaluated child subtrees."""
        if not groups:
            return torch.zeros(self.gene_dim, device=gene_features.device)

        # Get embeddings for each group (k=1 also goes through φ_∨, per Algorithm 1)
        group_embeddings = []
        for group in groups:
            group_emb = self.forward(gene_features, group, gene_to_idx)
            group_embeddings.append(group_emb)

        # Stack group embeddings
        group_tensor = torch.stack(group_embeddings).unsqueeze(
            0
        )  # [1, num_groups, gene_dim]

        # Use attention to weight different groups (OR operation)
        # Query: average of all group embeddings
        query = torch.mean(group_tensor, dim=1, keepdim=True)  # [1, 1, gene_dim]

        # Key and Value: group embeddings
        attended, _ = self.attention(query, group_tensor, group_tensor)
        attended = attended.squeeze(0).squeeze(0)  # [gene_dim]

        # Also compute log-sum-exp (alternative OR approximation)
        logsumexp_or = torch.logsumexp(group_tensor.squeeze(0), dim=0)

        # Combined: φ_∨([a ‖ l])
        combined = torch.cat([attended, logsumexp_or], dim=0)
        return self.combiner_or(combined)


class GPRPlan:
    """Group Boolean nodes of equal depth and arity for batched evaluation."""

    def __init__(self, rules, gene_index, device):
        # Row zero represents an empty rule or missing leaf.
        groups = {}

        def visit(node):
            if isinstance(node, str):
                return 0, gene_index.get(node, -1) + 1
            op = node["type"]
            if op == "empty":
                return 0, 0
            if op == "gene":
                return visit(node["genes"][0])
            children = [visit(x) for x in node.get("groups", node.get("genes", []))]
            if not children:
                return 0, 0
            depth = max(child[0] for child in children) + 1
            key = (depth, op, len(children))
            rows = groups.setdefault(key, [])
            rows.append(children)
            return depth, key, len(rows) - 1

        roots = [visit(rule) for rule in rules]
        offsets = {}

        def position(ref):
            return ref[1] if ref[0] == 0 else offsets[ref[1]] + ref[2]

        count = len(gene_index) + 1
        self.levels = []
        for key, rows in sorted(groups.items()):
            depth, op, _ = key
            if len(self.levels) < depth:
                self.levels.append([])
            offsets[key] = count
            count += len(rows)
            indices = torch.tensor(
                [[position(x) for x in row] for row in rows], device=device
            )
            self.levels[-1].append((op, indices))
        self.roots = torch.tensor(
            [position(x) for x in roots], device=device, dtype=torch.long
        )

    def evaluate(self, genes, aggregator):
        values = torch.cat([genes.new_zeros(1, genes.shape[1]), genes])
        for level in self.levels:
            outputs = []
            for op, indices in level:
                children = values[indices]
                mean = children.mean(1)
                if op == "and":
                    tau = F.softplus(aggregator.temperature) + 1e-6
                    soft_min = -torch.logsumexp(-children / tau, dim=1)
                    result = aggregator.combiner_and(torch.cat([mean, soft_min], dim=1))
                else:
                    attention, _ = aggregator.attention(
                        mean[:, None], children, children
                    )
                    pooled = torch.logsumexp(children, dim=1)
                    result = aggregator.combiner_or(
                        torch.cat([attention[:, 0], pooled], dim=1)
                    )
                outputs.append(result)
            values = torch.cat([values, *outputs])
        return values[self.roots]
