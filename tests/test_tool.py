import csv
import json
import shutil
from pathlib import Path

import pytest
import torch

from hgprgdel import datasets, predict, train, training
from hgprgdel.api import DATA
from hgprgdel.network import network

TOY = Path(__file__).resolve().parents[1] / "examples/toy"


@pytest.mark.parametrize("name", list(datasets()))
def test_bundled(name, tmp_path):
    info = datasets()[name]
    data = torch.load(DATA / f"{name}.pt", weights_only=True)
    assert data["genes"] == sorted(set(data["genes"]))
    assert data["x"].shape == (info["genes"], 320)
    assert data["y"].shape == (info["compounds"], 384)
    assert len(data["rules"]) == info["reactions"]
    assert list(data["targets"]) == info["targets"]
    assert all(data["compounds"][i] == target for target, i in data["targets"].items())
    rows = predict(name, "succ_e", output=tmp_path)
    assert len(rows) == len({r["gene"] for r in rows}) == info["genes"]
    scores = [r["retention_score"] for r in rows]
    assert scores == sorted(scores)
    assert all(
        0 <= r["deletion_priority"] == 1 - r["retention_score"] <= 1 for r in rows
    )
    with (tmp_path / "predictions.csv").open() as f:
        assert [r["gene"] for r in csv.DictReader(f)] == [r["gene"] for r in rows]


@pytest.mark.parametrize(
    "args",
    [
        {},
        {"dataset": "bad"},
        {"dataset": "e_coli_core", "target": "succ"},
        {"dataset": "iMM904", "checkpoint": "x"},
    ],
)
def test_invalid_prediction(args):
    with pytest.raises(ValueError):
        predict(**args)


def test_rank_before_probability_rounding(monkeypatch):
    from hgprgdel.model import HGPRGDel

    def saturated(self, genes, targets):
        scores = torch.full_like(genes, 80.0, dtype=torch.float64)
        scores[2] = 60.0
        return scores

    monkeypatch.setattr(HGPRGDel, "forward", saturated)
    rows = predict("e_coli_core", "succ_e")
    names = sorted(row["gene"] for row in rows)
    assert all(row["retention_score"] == 1.0 for row in rows)
    assert [row["gene"] for row in rows] == [names[2], *names[:2], *names[3:]]


def test_reject_infinite_logits(monkeypatch):
    from hgprgdel.model import HGPRGDel

    def invalid(self, genes, targets):
        return torch.full_like(genes, float("inf"), dtype=torch.float64)

    monkeypatch.setattr(HGPRGDel, "forward", invalid)
    with pytest.raises(ValueError, match="non-finite"):
        predict("e_coli_core", "succ_e")


def make_network(rule):
    return network(
        ["a", "b", "c"],
        ["pi_c", "pi_e", "m_c", "m_e"],
        ["pi_e", "m_c", "m_e"],
        [
            {
                "id": "r",
                "gene_reaction_rule": rule,
                "metabolites": {"pi_c": 1, "pi_e": -1, "m_e": 1},
            }
        ],
    )


def test_compartments():
    d = make_network("(a AND b) or c")
    assert d["rc"][0] == [1, 3]
    assert d["rg"][0] == [0, 1, 2]
    assert d["targets"] == {"pi_e": 1, "m_c": 2, "m_e": 3}


@pytest.mark.parametrize("rule", ["a or", "(a or b", "missing", "a b"])
def test_invalid_gpr(rule):
    with pytest.raises(ValueError):
        make_network(rule)


def test_entropy():
    w, mask = training.weights(
        torch.tensor([0, 0, 1, 1]), torch.tensor([1.0, 1.0, 0.0, 1.0]), 3
    )
    torch.testing.assert_close(w, torch.tensor([0.05, 1.0, 0.05]))
    assert mask.tolist() == [False, True, False]


@pytest.mark.parametrize("label", ["g1,m1_c,1", "x,m2_c,1", "g2,m3_c,-1", "g2,m3_c,"])
def test_labels(tmp_path, label):
    shutil.copytree(TOY, tmp_path / "toy")
    with (tmp_path / "toy/labels.csv").open("a") as f:
        f.write(label + "\n")
    with pytest.raises(ValueError):
        training.read_inputs(tmp_path / "toy")


def test_training(tmp_path, monkeypatch):
    def embed(texts, name, batch, device):
        return torch.ones(len(texts), 320 if name.startswith("facebook") else 384)

    monkeypatch.setattr(training, "pooled", embed)
    checkpoint = train(TOY, tmp_path, epochs=2)
    data = torch.load(checkpoint, weights_only=True)
    assert data["epoch"] in (1, 2)
    assert "m5_c" not in data["validation_targets"]
    record = json.loads((tmp_path / "training.json").read_text())
    assert record == data["training_record"]
    for row in record["history"]:
        assert 0 < row["largest_tie_fraction"] <= 1
        for key in ("training_loss", "peak_gradient_norm", "validation_bce"):
            assert 0 < row[key] < float("inf")
    assert record["selected_parameters_sha256"] == training.parameter_digest(
        data["weights"]
    )
    assert record["initial_parameters_sha256"] != record["selected_parameters_sha256"]
    assert (
        record["selected_epoch"]
        == max(record["history"], key=lambda row: row["validation_auc"])["epoch"]
    )
    assert set(record["training_targets"]).isdisjoint(record["validation_targets"])
    assert set(record["validation_genes"]) == {"g1", "g2"}
    assert len(record["input_sha256"]) == 5
    assert len(predict(checkpoint=checkpoint, target="m5_c")) == 3


def test_largest_tie_fraction():
    scores = torch.tensor([-2.0, 0.1, 0.1, 0.1, 0.10001])
    assert training.largest_tie_fraction(scores) == 3 / 5
    assert training.largest_tie_fraction(torch.zeros(10)) == 1.0


def test_nonfinite_training_does_not_overwrite_checkpoint(tmp_path, monkeypatch):
    def invalid_features(texts, name, batch, device):
        width = 320 if name.startswith("facebook") else 384
        return torch.full((len(texts), width), float("nan"))

    monkeypatch.setattr(training, "pooled", invalid_features)
    existing = tmp_path / "model.pt"
    existing.write_bytes(b"previous checkpoint")
    with pytest.raises(ValueError, match="Non-finite loss or gradient at epoch 1, batch 1"):
        train(TOY, tmp_path, epochs=1)
    assert existing.read_bytes() == b"previous checkpoint"
    assert not (tmp_path / "training.json").exists()


def test_batched_gpr_matches_recursive_gradients():
    from hgprgdel.gpr import GPRPlan, GPRRuleParser, SoftBooleanAggregator

    torch.manual_seed(8)
    genes = torch.randn(4, 16, dtype=torch.double, requires_grad=True)
    ids = {"A": 0, "B": 1, "C": 2, "D": 3}
    parser = GPRRuleParser()
    rules = [
        parser.parse_gpr_rule(s)
        for s in (
            "",
            "A",
            "missing",
            "A and B",
            "C or D",
            "(A and B) or (C and D)",
            "A and (B or C)",
            "A or B or C",
            "A and (B or (C and D))",
        )
    ]
    agg = SoftBooleanAggregator(gene_dim=16, hidden_dim=12).double()
    reference = torch.stack([agg(genes, r, ids) for r in rules])
    actual = GPRPlan(rules, ids, genes.device).evaluate(genes, agg)
    torch.testing.assert_close(actual, reference, atol=1e-10, rtol=1e-10)
    params = [genes, *agg.parameters()]
    grad = torch.randn_like(reference)
    for a, b in zip(
        torch.autograd.grad(actual, params, grad),
        torch.autograd.grad(reference, params, grad),
    ):
        torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)


def test_checkpoint_version(tmp_path):
    path = tmp_path / "legacy.pt"
    torch.save({"weights": {}}, path)
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        predict(checkpoint=path, target="m5_c")


def test_reaction_residual():
    from hgprgdel.hypergraph import HypergraphCompoundEncoder

    encoder = HypergraphCompoundEncoder(2, 2, 2)
    conv = encoder.hypergraph_conv
    nodes = torch.zeros(2, 2)
    edges = torch.tensor([[0, 1], [0, 1]])
    attr = torch.tensor([[1.0, -1.0], [-2.0, 3.0]], requires_grad=True)
    for _ in range(2):
        out = encoder._propagate(conv, nodes, edges, attr)
        torch.testing.assert_close(out, attr.relu())
    out.sum().backward()
    torch.testing.assert_close(attr.grad, torch.eye(2))
