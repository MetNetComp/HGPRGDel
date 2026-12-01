"""Trainable vs frozen parameter counts of HGPRGDel and the baselines.

Instantiates HGPRGDel (``model_kwargs`` of ``evaluation/protocol.yaml``) and the four re-trained
baselines, then reports:

* ``requires_grad=True`` (trainable)
* ``requires_grad=False`` (frozen)
* total parameters
* unused reconstruction-head parameters (present on the gene / metabolite
  encoders but never entered by the training loop, which always
  forwards with ``return_reconstruction_loss=False``)

Expected order of magnitude for the full HGPRGDel model with frozen ESM-2
(t6_8M) + ChemBERTa-77M: ~1.81M trainable / ~10.9M frozen.

Usage (from the repository root)::

    python -m evaluation.param_counts
    python -m evaluation.param_counts --markdown param_counts.md
    python -m evaluation.param_counts --json runs/_tables/param_counts.json
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from evaluation.paths import RUNS_ROOT, ensure_repo_on_path
from evaluation.splits import load_protocol

ensure_repo_on_path()


def _count_parameters(module) -> dict[str, int]:
    trainable = 0
    frozen = 0
    for param in module.parameters():
        n = int(param.numel())
        if param.requires_grad:
            trainable += n
        else:
            frozen += n
    return {
        "trainable": trainable,
        "frozen": frozen,
        "total": trainable + frozen,
    }


def _freeze_language_backbones(model) -> None:
    """Apply the freeze pattern of the model after a config-only (no-weight) build."""
    gene = getattr(model, "gene_encoder", None)
    if gene is not None:
        for attr in ("esm_model", "model"):
            backbone = getattr(gene, attr, None)
            if backbone is not None:
                for param in backbone.parameters():
                    param.requires_grad = False
    meta = getattr(model, "metabolite_encoder", None)
    if meta is not None:
        for attr in ("model", "distilbert_model"):
            backbone = getattr(meta, attr, None)
            if backbone is not None:
                for param in backbone.parameters():
                    param.requires_grad = False


def _reconstruction_head_counts(model) -> dict[str, Any]:
    """Locate unused reconstruction heads on the language-model encoders."""
    heads: dict[str, Any] = {}
    for attr, label in (
        ("gene_encoder", "gene_reconstruction_head"),
        ("metabolite_encoder", "metabolite_reconstruction_head"),
    ):
        encoder = getattr(model, attr, None)
        if encoder is None:
            continue
        head = None
        head_name = None
        for name in ("reconstruction_head", "recon_head"):
            if hasattr(encoder, name):
                head = getattr(encoder, name)
                head_name = name
                break
        if head is None:
            continue
        counts = _count_parameters(head)
        heads[label] = {
            **counts,
            "module_path": f"{attr}.{head_name}",
            "note": (
                "Allocated on the encoder but unused by the training loop "
                "(forward always uses return_reconstruction_loss=False)."
            ),
        }
    total_trainable = sum(h["trainable"] for h in heads.values())
    total_frozen = sum(h["frozen"] for h in heads.values())
    return {
        "heads": heads,
        "trainable": total_trainable,
        "frozen": total_frozen,
        "total": total_trainable + total_frozen,
    }


def count_hgprgdel(protocol: dict | None = None) -> dict[str, Any]:
    """Instantiate the full HGPRGDel model and count parameters."""
    import torch

    from model.hgprgdel_model import HGPRGDelHypergraphModel

    protocol = protocol or load_protocol()
    kwargs = dict(protocol["model_kwargs"])
    device = torch.device("cpu")
    offline_note: str

    try:
        # Preferred: exact configuration (pretrained + frozen backbones).
        model = HGPRGDelHypergraphModel(**kwargs)
        model.to(device)
        offline_note = (
            "counted with protocol model_kwargs "
            "(use_pretrained_encoders=True, freeze_*=True)"
        )
    except Exception as primary_exc:  # noqa: BLE001
        # Offline / cache-miss fallback: same architecture from configs, then
        # manually freeze the LM backbones so trainable/frozen match the paper.
        offline_kwargs = dict(kwargs)
        offline_kwargs["use_pretrained_encoders"] = False
        model = HGPRGDelHypergraphModel(**offline_kwargs)
        model.to(device)
        _freeze_language_backbones(model)
        offline_note = (
            f"pretrained load failed ({primary_exc}); counted config-init "
            "architecture with LM backbones manually frozen to match freeze_*=True"
        )

    counts = _count_parameters(model)
    recon = _reconstruction_head_counts(model)
    children = {name: _count_parameters(child) for name, child in model.named_children()}

    return {
        "method": "HGPRGDel",
        "kind": "proposed",
        **counts,
        "trainable_excluding_unused_recon": counts["trainable"] - recon["trainable"],
        "unused_reconstruction": recon,
        "children": children,
        "model_kwargs": kwargs,
        "instantiation_note": offline_note,
        "expected_approx": {
            "trainable": 1_810_000,
            "frozen": 10_900_000,
            "note": "order-of-magnitude reference (~1.81M trainable / ~10.9M frozen)",
        },
    }


def count_baselines(protocol: dict | None = None) -> list[dict[str, Any]]:
    """Count parameters for DNN / DeepGDel / NMA / GraphGDel (same builders as adapters)."""
    import torch

    protocol = protocol or load_protocol()
    cfg = protocol["baselines"]
    embed_dim = int(cfg["vocab_embedding_dim"])
    hidden = int(cfg["hidden_dim"])
    # Vocab / length stubs: architecture size is independent of the concrete GEM.
    gene_vocab, smiles_vocab = 32, 64
    max_gene_len, max_smiles_len = 64, 64
    n_nodes = 16
    device = torch.device("cpu")
    results: list[dict[str, Any]] = []

    # DNN ------------------------------------------------------------------- #
    try:
        from baseline.initialize_model_DNN import initialize_model_DNN

        model, _ = initialize_model_DNN(
            gene_vocab, smiles_vocab, max_gene_len, max_smiles_len, use_cpu=1
        )
        model.to(device)
        results.append({"method": "DNN", "kind": "baseline", **_count_parameters(model), "status": "ok"})
    except Exception as exc:  # noqa: BLE001
        results.append({"method": "DNN", "kind": "baseline", "status": "error", "error": str(exc)})

    # DeepGDel -------------------------------------------------------------- #
    try:
        from baseline.graphgdel_model.initialize_model import initialize_model

        model, _ = initialize_model(
            gene_vocab, smiles_vocab, embed_dim, hidden,
            freeze_gene=False, freeze_smiles=False, use_cpu=1,
        )
        model.to(device)
        results.append(
            {"method": "DeepGDel", "kind": "baseline", **_count_parameters(model), "status": "ok"}
        )
    except Exception as exc:  # noqa: BLE001
        results.append(
            {"method": "DeepGDel", "kind": "baseline", "status": "error", "error": str(exc)}
        )

    # NMA ------------------------------------------------------------------- #
    try:
        from baseline.CombinedModel_DeepGDel_NMA import CombinedModel_DeepGDel_NMA
        from baseline.graphgdel_model.GeneLSTM import GeneLSTM
        from baseline.graphgdel_model.MetaLSTM import MetaLSTM

        gene_lstm = GeneLSTM(gene_vocab, embed_dim, hidden)
        smiles_lstm = MetaLSTM(smiles_vocab, embed_dim, hidden)
        model = CombinedModel_DeepGDel_NMA(gene_lstm, smiles_lstm, hidden).to(device)
        results.append({"method": "NMA", "kind": "baseline", **_count_parameters(model), "status": "ok"})
    except Exception as exc:  # noqa: BLE001
        results.append({"method": "NMA", "kind": "baseline", "status": "error", "error": str(exc)})

    # GraphGDel ------------------------------------------------------------- #
    try:
        from baseline.graphgdel_model.CombinedModel import CombinedModel
        from baseline.graphgdel_model.GCN import GCN
        from baseline.graphgdel_model.GeneLSTM import GeneLSTM
        from baseline.graphgdel_model.MetaLSTM import MetaLSTM

        gene_lstm = GeneLSTM(gene_vocab, embed_dim, hidden)
        smiles_lstm = MetaLSTM(smiles_vocab, embed_dim, hidden)
        # GCN in/out dims follow the adapter: node features are typically small;
        # use hidden as a stand-in for in_channels so the count is architecture-faithful.
        gcn_in = hidden
        gcn = GCN(
            in_channels=gcn_in,
            hidden_channels=int(cfg["gcn_hidden_channels"]),
            out_channels=hidden,
            num_nodes=n_nodes,
        )
        model = CombinedModel(gene_lstm, smiles_lstm, gcn, hidden).to(device)
        results.append(
            {
                "method": "GraphGDel",
                "kind": "baseline",
                **_count_parameters(model),
                "status": "ok",
                "note": (
                    f"GCN in_channels stubbed to {gcn_in} (GEM node-feature width varies; "
                    "LSTM/classifier capacity dominates the count)"
                ),
            }
        )
    except Exception as exc:  # noqa: BLE001
        results.append(
            {"method": "GraphGDel", "kind": "baseline", "status": "error", "error": str(exc)}
        )

    return results


def collect_all() -> dict[str, Any]:
    protocol = load_protocol()
    proposed = count_hgprgdel(protocol)
    baselines = count_baselines(protocol)
    return {
        "written_at": datetime.now(timezone.utc).isoformat(),
        "protocol_model_kwargs": protocol["model_kwargs"],
        "hgprgdel": proposed,
        "baselines": baselines,
        "note": (
            "Reconstruction heads on the gene/metabolite encoders are counted under "
            "trainable but are unused by the training objective."
        ),
    }


def render_markdown(payload: dict[str, Any]) -> str:
    h = payload["hgprgdel"]

    def fmt(n: int | None) -> str:
        if n is None:
            return "-"
        if n >= 1_000_000:
            return f"{n:,} ({n / 1_000_000:.2f}M)"
        if n >= 1_000:
            return f"{n:,} ({n / 1_000:.1f}K)"
        return f"{n:,}"

    lines = [
        "# Trainable parameter counts",
        "",
        f"Generated: `{payload['written_at']}`",
        "",
        "## Summary",
        "",
        "| Method | Trainable | Frozen | Total | Notes |",
        "|---|---:|---:|---:|---|",
    ]

    recon = h.get("unused_reconstruction") or {}
    recon_train = recon.get("trainable", 0)
    note = (
        f"unused recon heads trainable={fmt(recon_train)}; "
        f"excl. recon trainable={fmt(h.get('trainable_excluding_unused_recon'))}"
    )
    lines.append(
        f"| HGPRGDel | {fmt(h['trainable'])} | {fmt(h['frozen'])} | "
        f"{fmt(h['total'])} | {note} |"
    )
    for b in payload["baselines"]:
        if b.get("status") != "ok":
            lines.append(
                f"| {b['method']} | — | — | — | unavailable: {b.get('error', b.get('status'))} |"
            )
            continue
        extra = b.get("note") or "all parameters trainable (no frozen LM backbone)"
        lines.append(
            f"| {b['method']} | {fmt(b['trainable'])} | {fmt(b['frozen'])} | "
            f"{fmt(b['total'])} | {extra} |"
        )

    lines += [
        "",
        "## HGPRGDel detail",
        "",
        f"- Instantiation: {h.get('instantiation_note')}",
        "- Reference order of magnitude: ~1.81M trainable / ~10.9M frozen "
        "(actual counts above).",
        f"- Trainable excluding unused reconstruction heads: "
        f"**{fmt(h.get('trainable_excluding_unused_recon'))}**",
        "",
        "### Top-level modules",
        "",
        "| Module | Trainable | Frozen | Total |",
        "|---|---:|---:|---:|",
    ]
    for name, counts in (h.get("children") or {}).items():
        lines.append(
            f"| `{name}` | {fmt(counts['trainable'])} | {fmt(counts['frozen'])} | "
            f"{fmt(counts['total'])} |"
        )

    if recon.get("heads"):
        lines += [
            "",
            "### Unused reconstruction heads",
            "",
            "These heads are part of the encoder modules but are never used by the "
            "released training loop (`return_reconstruction_loss=False`).",
            "",
            "| Head | Trainable | Frozen | Path |",
            "|---|---:|---:|---|",
        ]
        for name, info in recon["heads"].items():
            lines.append(
                f"| {name} | {fmt(info['trainable'])} | {fmt(info['frozen'])} | "
                f"`{info['module_path']}` |"
            )

    lines += [
        "",
        "## How to reproduce",
        "",
        "```bash",
        "python -m evaluation.param_counts --markdown param_counts.md \\",
        "  --json runs/_tables/param_counts.json",
        "```",
        "",
        payload["note"],
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Trainable / frozen parameter counts of HGPRGDel and the baselines")
    parser.add_argument(
        "--markdown",
        type=Path,
        default=None,
        help="Write the markdown table to this path.",
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Write the raw JSON payload (default: <runs root>/_tables/param_counts.json).",
    )
    args = parser.parse_args()

    payload = collect_all()
    md = render_markdown(payload)

    json_path = args.json or (RUNS_ROOT / "_tables" / "param_counts.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Wrote {json_path}")

    if args.markdown is not None:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(md)
        print(f"Wrote {args.markdown}")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
