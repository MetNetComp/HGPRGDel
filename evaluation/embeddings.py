"""GPR-rule helpers shared by the evaluation tools.

Reaction metadata read from the GEM JSON (reaction id, subsystem, GPR rule, top-level
GPR logic) and the exclusive gene role derived from it. A gene is

``AND`` / ``OR`` / ``SINGLE``
    when *all* of its GEM reactions have that one top-level GPR type,
``MIXED``
    when it spans more than one type,
``EMPTY``
    when it appears in no non-empty GPR rule (not returned; callers default to ``EMPTY``).

``model.gpr_module.GPRRuleParser`` lowercases every token of a GPR rule, so gene names
returned here are lowercase and callers must match them case-insensitively.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

from evaluation.paths import DEFAULT_RUN_NAME, ensure_repo_on_path, gem_data_dir, run_dir

ensure_repo_on_path()

from model.gpr_module import GPRRuleParser, collect_gpr_gene_names  # noqa: E402

#: Top-level GPR types as returned by ``classify_gpr_type``.
GPR_TYPES: tuple[str, ...] = ("and", "or", "gene", "empty")

#: Exclusive gene strata (MIXED/EMPTY excluded).
GPR_STRATA: tuple[str, ...] = ("AND", "OR", "SINGLE")

#: ``gpr_type`` -> stratum label.
GPR_TYPE_TO_STRATUM: dict[str, str] = {"and": "AND", "or": "OR", "gene": "SINGLE"}

#: Exclusive-role conventions accepted by :func:`exclusive_gene_roles`.
ROLE_CONVENTIONS: tuple[str, ...] = ("metadata",)


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
def mechanism_dir(cbm: str, run_name: str = DEFAULT_RUN_NAME) -> Path:
    """``runs/<GEM>/<run_name>/mechanism``."""
    return run_dir(cbm, run_name) / "mechanism"


def embeddings_dir(cbm: str, run_name: str = DEFAULT_RUN_NAME) -> Path:
    """``runs/<GEM>/<run_name>/mechanism/embeddings``."""
    return mechanism_dir(cbm, run_name) / "embeddings"


# --------------------------------------------------------------------------- #
# GPR parsing helpers
# --------------------------------------------------------------------------- #
def classify_gpr_type(parsed: dict[str, Any]) -> str:
    """Top-level GPR logic of a parsed rule: ``and`` / ``or`` / ``gene`` / ``empty``.

    An unexpected type falls back to ``"other"``, which does not occur for the
    supported GEMs.
    """
    gpr_type = parsed.get("type", "empty")
    if gpr_type in GPR_TYPES:
        return gpr_type
    return "other"


def load_reaction_metadata(cbm: str) -> list[dict[str, str]]:
    """Per-reaction ``(reaction_id, subsystem, gpr_rule)`` in GEM-JSON order.

    The public loader builds ``gpr_rules`` by iterating the same ``reactions`` list
    in the same order, so index ``i`` of the returned list describes reaction ``i``
    of ``DataBundle``.
    """
    gem_dir = gem_data_dir(cbm)
    model_path: Path | None = None
    for name in (f"{cbm}.json", "model.json", "gem.json"):
        candidate = gem_dir / name
        if candidate.is_file():
            model_path = candidate
            break
    if model_path is None:
        raise FileNotFoundError(f"No GEM JSON found in {gem_dir}")

    with model_path.open(encoding="utf-8") as handle:
        model_data = json.load(handle)
    reactions = model_data.get("reactions", model_data.get("reaction", []))
    return [
        {
            "reaction_id": r.get("id", r.get("reaction_id", "")),
            "subsystem": r.get("subsystem", "") or "",
            "gpr_rule": r.get("gene_reaction_rule", "") or "",
        }
        for r in reactions
    ]


def build_reaction_metadata(cbm: str, gpr_rules: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Reaction metadata with an added ``gpr_type`` column.

    ``gpr_rules`` (``DataBundle.gpr_rules``) is cross-checked against the JSON rule
    strings so that a reaction-order mismatch is reported instead of silently
    mislabelling reactions.
    """
    meta = load_reaction_metadata(cbm)
    if gpr_rules is not None:
        if len(meta) != len(gpr_rules):
            raise ValueError(
                f"{cbm}: GEM JSON has {len(meta)} reactions but the loader returned "
                f"{len(gpr_rules)} GPR rules; reaction indices cannot be aligned."
            )
        for index, (row, rule) in enumerate(zip(meta, gpr_rules)):
            if (row["gpr_rule"] or "").strip() != (rule or "").strip():
                raise ValueError(
                    f"{cbm}: GPR rule mismatch at reaction index {index} "
                    f"({row['reaction_id']!r}): JSON {row['gpr_rule']!r} vs loader {rule!r}."
                )

    parser = GPRRuleParser()
    for row in meta:
        rule = row["gpr_rule"]
        parsed = parser.parse_gpr_rule(rule) if rule and rule.strip() else {"type": "empty", "genes": []}
        row["gpr_type"] = classify_gpr_type(parsed)
    return meta


def gene_reaction_strata(
    rows: Sequence[dict[str, Any]],
    stratum_of_row: Callable[[dict[str, Any]], str | None] | None = None,
) -> dict[str, set[str]]:
    """Map every gene name to the set of GPR strata of the reactions it appears in.

    Leaf genes are read from the parsed rule (which lowercases tokens), so the
    returned keys are lowercase. ``gpr_type == "empty"`` reactions contribute
    nothing (they list no genes).

    ``stratum_of_row`` overrides how a reaction row is labelled (``AND`` / ``OR`` /
    ``SINGLE``, or ``None`` to skip the row); by default the ``gpr_type`` column
    written by :func:`build_reaction_metadata` is used.
    """
    parser = GPRRuleParser()
    resolve = stratum_of_row or (lambda row: GPR_TYPE_TO_STRATUM.get(str(row.get("gpr_type", ""))))
    out: dict[str, set[str]] = {}
    for row in rows:
        stratum = resolve(row)
        if stratum is None:
            continue
        rule = str(row.get("gpr_rule", "") or "")
        if not rule.strip():
            continue
        for gene in collect_gpr_gene_names(parser.parse_gpr_rule(rule)):
            out.setdefault(str(gene).lower(), set()).add(str(stratum))
    return out


def exclusive_gene_roles(
    metadata: Sequence[dict[str, Any]],
    *,
    convention: str = "metadata",
) -> dict[str, str]:
    """Lowercased gene name -> exclusive role (``AND``/``OR``/``SINGLE``/``MIXED``).

    The role comes from the ``gpr_type`` column of :func:`build_reaction_metadata`
    (top-level parsed GPR logic of each rule).
    """
    if convention not in ROLE_CONVENTIONS:
        raise ValueError(f"Unknown role convention {convention!r}; expected one of {ROLE_CONVENTIONS}")
    roles: dict[str, str] = {}
    for gene, strata in gene_reaction_strata(metadata).items():
        if len(strata) == 1:
            roles[gene] = next(iter(strata))
        else:
            roles[gene] = "MIXED"
    return roles
