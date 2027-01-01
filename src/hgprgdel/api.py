import csv
import json
from pathlib import Path

DATA = Path(__file__).parent / "data"


def datasets():
    """List network dimensions and available target IDs."""
    return json.loads((DATA / "catalog.json").read_text(encoding="utf-8"))


def predict(dataset=None, target=None, *, checkpoint=None, output=None, device="cpu"):
    """Return a complete deletion-priority ranking for one metabolite."""
    if (dataset is None) == (checkpoint is None):
        raise ValueError("Specify either a dataset or a checkpoint")
    if dataset is not None and dataset not in datasets():
        raise ValueError(f"Unknown dataset {dataset!r}")
    import torch

    from .model import ARCHITECTURE, HGPRGDel

    path = DATA / f"{dataset}.pt" if dataset is not None else Path(checkpoint)
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("architecture") != ARCHITECTURE:
        raise ValueError(
            "Incompatible checkpoint. Use HGPRGDel 1.1.2 for legacy weights "
            "or retrain with the current version."
        )
    if target not in data["targets"]:
        raise ValueError(
            f"Unknown target {target!r}. Use a complete ID including the compartment."
        )
    with torch.no_grad():
        model = HGPRGDel().to(device).eval()
        model.load_state_dict(data["weights"])
        model.prepare(data)
        g = torch.arange(len(data["genes"]), device=device)
        c = torch.full_like(g, data["targets"][target])
        logits = model(g, c).double()
        if not torch.isfinite(logits).all():
            raise ValueError("Model returned non-finite scores")
        # A sigmoid can round distinct large logits to the same probability.
        scores = sorted(zip(logits.tolist(), data["genes"], logits.sigmoid().tolist()))
    rows = [
        {
            "rank": i,
            "gene": gene,
            "target": target,
            "retention_score": s,
            "deletion_priority": 1 - s,
        }
        for i, (_, gene, s) in enumerate(scores, 1)
    ]
    if output is not None:
        directory = Path(output)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "predictions.csv").open(
            "w", newline="", encoding="utf-8"
        ) as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return rows


def train(data, output, *, epochs=50, seed=42, device="cpu"):
    """Fit the ranking model to a custom network and return its checkpoint path."""
    from .training import fit

    return fit(Path(data), Path(output), epochs, seed, device)
