"""Custom model inputs and target-level validation for training."""

import csv
import hashlib
import json
import random
from copy import deepcopy

import torch
from torch.nn import functional as F

from .model import ARCHITECTURE, HGPRGDel
from .network import index, network


def table(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        if not set(fields) <= set(reader.fieldnames or []):
            raise ValueError(f"{path.name} requires {', '.join(fields)}")
        rows = []
        for line, row in enumerate(reader, 2):
            item = tuple((row[k] or "").strip() for k in fields)
            if not all(item):
                raise ValueError(f"Empty value in {path.name} line {line}")
            rows.append(item)
        if not rows:
            raise ValueError(f"No data in {path.name}")
        return rows


def read_inputs(root):
    genes, seqs = map(list, zip(*table(root / "genes.csv", ["gene", "sequence"])))
    compounds, smiles = map(
        list, zip(*table(root / "metabolites.csv", ["metabolite", "smiles"]))
    )
    targets = [t for (t,) in table(root / "targets.csv", ["target"])]
    reactions = json.loads((root / "model.json").read_text(encoding="utf-8"))[
        "reactions"
    ]
    data = network(genes, compounds, targets, reactions)
    gi = index(genes)
    pairs = {}
    for gene, target, label in table(
        root / "labels.csv", ["gene", "target", "retained"]
    ):
        if gene not in gi or target not in data["targets"] or label not in {"0", "1"}:
            raise ValueError(f"Invalid label for {gene}, {target}: {label}")
        key = gi[gene], data["targets"][target]
        if key in pairs:
            raise ValueError(f"Duplicate label for {gene}, {target}")
        pairs[key] = int(label)
    if len({c for _, c in pairs}) < 3:
        raise ValueError("Provide labels for at least three targets")
    return data, seqs, smiles, pairs


@torch.no_grad()
def pooled(texts, name, batch, device):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).to(device).eval()
    result = []
    for i in range(0, len(texts), batch):
        inputs = tokenizer(
            texts[i : i + batch],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(device)
        hidden = model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1)
        result.append(((hidden * mask).sum(1) / mask.sum(1).clamp_min(1)).cpu())
    return torch.cat(result)


def weights(g, y, n):
    counts = torch.bincount(g, minlength=n)
    p = torch.bincount(g, weights=y, minlength=n) / counts.clamp_min(1)
    q = torch.stack([p, 1 - p])
    entropy = -(q * q.clamp_min(1e-12).log2()).sum(0)
    return 0.05 + 0.95 * entropy, (counts > 0) & (p > 0.1) & (p < 0.9)


def parameter_digest(state):
    """Identify model tensors independently of checkpoint filename or serialization."""
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(json.dumps([key, str(tensor.dtype), list(tensor.shape)]).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def largest_tie_fraction(scores):
    """Fraction of validation pairs with the most frequent exact ranking score."""
    counts = torch.unique(scores, return_counts=True)[1]
    return counts.max().item() / scores.numel()


def fit(root, output, epochs, seed, device):
    from sklearn.metrics import roc_auc_score

    if not 1 <= epochs <= 50:
        raise ValueError("Choose 1 to 50 epochs")
    data, seqs, smiles, pairs = read_inputs(root)
    targets = sorted({c for _, c in pairs})
    random.Random(seed).shuffle(targets)
    held = set(targets[: max(1, round(len(targets) * 0.2))])
    g, c, y = torch.tensor([(g, c, v) for (g, c), v in pairs.items()]).T
    y = y.float()
    train = torch.tensor([i for i, t in enumerate(c.tolist()) if t not in held])
    w, variable = weights(g[train], y[train], len(seqs))
    val = torch.tensor(
        [i for i, t in enumerate(c.tolist()) if t in held and variable[g[i]]],
        dtype=torch.long,
    )
    if y[val].unique().numel() != 2:
        raise ValueError(
            "Validation needs both labels among target-dependent genes. Check labels or change --seed."
        )
    data["x"] = pooled(seqs, "facebook/esm2_t6_8M_UR50D", 32, device)
    data["y"] = pooled(smiles, "DeepChem/ChemBERTa-77M-MLM", 64, device)
    torch.manual_seed(seed)
    model = HGPRGDel().to(device)
    model.prepare(data)
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    history = []
    initial_digest = parameter_digest(model.state_dict())
    order = torch.Generator().manual_seed(seed)
    best = -1
    g, c, y, w = [v.to(device) for v in (g, c, y, w)]
    for epoch in range(1, epochs + 1):
        model.train()
        losses, gradient_norms = [], []
        for idx in train[torch.randperm(len(train), generator=order)].split(16):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(
                model(g[idx], c[idx]), y[idx], reduction="none"
            )
            weight = w[g[idx]]
            objective = (loss * weight).sum() / weight.sum()
            objective.backward()
            norms = [
                p.grad.detach().norm() for p in model.parameters() if p.grad is not None
            ]
            gradient = torch.stack(norms).norm()
            if not torch.isfinite(torch.stack((objective.detach(), gradient))).all():
                raise ValueError(
                    f"Non-finite loss or gradient at epoch {epoch}, batch {len(losses) + 1}"
                )
            losses.append(objective.detach())
            gradient_norms.append(gradient)
            opt.step()
        model.eval()
        with torch.no_grad():
            encoded = model.encode()
            logits = torch.cat([model(g[i], c[i], encoded) for i in val.split(256)])
            validation_bce = F.binary_cross_entropy_with_logits(logits, y[val])
            if not torch.isfinite(validation_bce):
                raise ValueError(f"Non-finite validation loss at epoch {epoch}")
            scores = logits.cpu()
            auc = float(roc_auc_score(y[val].cpu(), scores))
        history.append(
            {
                "epoch": epoch,
                "training_loss": torch.stack(losses).mean().item(),
                "peak_gradient_norm": torch.stack(gradient_norms).max().item(),
                "validation_bce": validation_bce.item(),
                "largest_tie_fraction": largest_tie_fraction(scores),
                "validation_auc": auc,
            }
        )
        print(f"Epoch {epoch}  validation AUC {auc:.4f}", flush=True)
        if auc > best:
            best = auc
            data.update(
                epoch=epoch, validation_auc=auc, weights=deepcopy(model.state_dict())
            )
        elif epoch - data["epoch"] >= 5:
            break
    data.update(
        architecture=ARCHITECTURE,
        seed=seed, validation_targets=[data["compounds"][i] for i in sorted(held)]
    )
    output.mkdir(exist_ok=True, parents=True)
    record = {
        "seed": seed,
        "training_targets": [data["compounds"][i] for i in sorted(set(targets) - held)],
        "validation_targets": data["validation_targets"],
        "validation_genes": [
            data["genes"][i] for i in sorted(set(g[val].cpu().tolist()))
        ],
        "validation_pairs": len(val),
        "selected_epoch": data["epoch"],
        "history": history,
        "input_sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in [
                "model.json",
                "genes.csv",
                "metabolites.csv",
                "targets.csv",
                "labels.csv",
            ]
        },
        "initial_parameters_sha256": initial_digest,
        "selected_parameters_sha256": parameter_digest(data["weights"]),
    }
    data["training_record"] = record
    torch.save(data, output / "model.pt")
    (output / "training.json").write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    return output / "model.pt"
