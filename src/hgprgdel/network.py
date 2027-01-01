"""Network construction with compartment-specific compound identifiers."""

import re

from .gpr import GPRRuleParser, collect_gpr_gene_names

CURRENCY = {
    "atp",
    "adp",
    "amp",
    "nad",
    "nadh",
    "nadp",
    "nadph",
    "coa",
    "h",
    "h2o",
    "pi",
    "ppi",
    "co2",
    "nh4",
    "o2",
    "glutathione",
    "na1",
    "k",
    "mg2",
    "ca2",
}


def index(ids):
    result = {key: i for i, key in enumerate(ids)}
    if not result or len(result) != len(ids) or any(not s.strip() for s in result):
        raise ValueError("Expected unique, nonempty identifiers")
    return result


def network(genes, compounds, targets, reactions):
    gi, ci = index(genes), index(compounds)
    index(targets)
    index([r["id"] for r in reactions])
    missing = set(targets) - ci.keys()
    if missing:
        raise ValueError(f"Unknown target {min(missing)}")
    target_map = {t: ci[t] for t in targets}
    rc, rg, rules = {}, {}, []
    parser = GPRRuleParser()
    for i, reaction in enumerate(reactions):
        rule = (reaction.get("gene_reaction_rule") or "").strip()
        if rule:
            tokens = re.findall(r"[()]|[^\s()]+", rule)
            depth = 0
            expect_term = True
            for token in tokens:
                if token == "(" and expect_term:
                    depth += 1
                elif token == ")" and not expect_term and depth:
                    depth -= 1
                elif token.lower() in ("and", "or") and not expect_term:
                    expect_term = True
                elif token in gi and expect_term and token.lower() not in ("and", "or"):
                    expect_term = False
                else:
                    raise ValueError(
                        f"Unexpected GPR token {token!r} in {reaction['id']}"
                    )
            if depth or expect_term:
                raise ValueError(f"Incomplete GPR in {reaction['id']}")
        rules.append(rule)
        rg[i] = [gi[g] for g in collect_gpr_gene_names(parser.parse_gpr_rule(rule))]
        rc[i] = []
        for met in reaction["metabolites"]:
            if met not in ci:
                raise ValueError(f"Unknown compound {met}")
            if met in target_map or met.rsplit("_", 1)[0].lower() not in CURRENCY:
                rc[i].append(ci[met])
    if not any(rc.values()):
        raise ValueError("No compound–reaction edges remain")
    return {
        "genes": genes,
        "compounds": compounds,
        "targets": target_map,
        "rules": rules,
        "rc": rc,
        "rg": rg,
    }
