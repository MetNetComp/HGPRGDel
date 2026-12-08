"""Ranking-score export for the re-trained baselines (DNN, DeepGDel, NMA, GraphGDel).

The baselines are trained with the same outer folds as HGPRGDel
(``baseline.leaveout``) and write one ``fold_<k>/checkpoint.sav`` per outer fold under
``runs/<GEM>/baseline_<Method>/``. Those runs carry no per-(gene, metabolite) score
export, which is what :mod:`evaluation.ranking` consumes. This module adds the
inference step. Each target metabolite is scored only by the checkpoint of the outer
fold that held it out, over its full labelled gene roster (pre-determined genes
included); no score comes from a model that saw the target's labels.

Usage (from the repository root)::

    python -m evaluation.baselines.scores --CBM e_coli_core

Outputs
-------
``runs/<GEM>/baseline_<Method>/analysis/ranking_scores.csv``
    Columns ``Gene,Metabolite,Score,True_Label``. ``Score`` is the **retention
    probability** (same polarity as the main model's ``Prediction`` column), so
    :mod:`evaluation.ranking` converts it with ``1 - Score``.
``runs/<GEM>/baseline_<Method>/analysis/ranking_scores_meta.json``
    Fold list, row counts and the protocol seed.
``runs/<GEM>/<run_name>/analysis/baseline_scores.json``
    A manifest with an explicit ``{"status": "missing", "reason": ...}`` record for
    every baseline that could not be exported. Nothing is fabricated: if a run's
    checkpoints are absent, the method is reported missing.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from evaluation.paths import DEFAULT_RUN_NAME, SUPPORTED_GEMS, analysis_dir, gem_data_dir
from evaluation.paths import run_dir as _run_dir

METHODS: tuple[str, ...] = ("DNN", "DeepGDel", "NMA", "GraphGDel")
DEFAULT_RUN_PREFIX = "baseline_"


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
def default_run_name(method: str) -> str:
    """The run name ``baseline.leaveout`` writes for ``method``."""
    return f"{DEFAULT_RUN_PREFIX}{method}"


def run_dir(cbm: str, run_name: str) -> Path:
    return _run_dir(cbm, run_name)


def ranking_scores_path(cbm: str, method: str) -> Path:
    """Where :func:`export_scores` writes the score CSV of ``method``."""
    return run_dir(cbm, default_run_name(method)) / "analysis" / "ranking_scores.csv"


def checkpoint_paths(cbm: str, run_name: str) -> list[Path]:
    """Sorted ``fold_*/checkpoint.sav`` for a baseline run."""
    root = run_dir(cbm, run_name)
    if not root.is_dir():
        return []
    return sorted(root.glob("fold_*/checkpoint.sav"))


def _manifest_path(cbm: str, analysis_run_name: str) -> Path:
    return analysis_dir(cbm, analysis_run_name) / "baseline_scores.json"


# --------------------------------------------------------------------------- #
# Full-roster inference
# --------------------------------------------------------------------------- #
class _FullRosterScoring:
    """Mixin adding ``scores_full_roster`` to a ``PairClassifierAdapter``.

    Mirrors ``PairClassifierAdapter.scores`` but iterates every labelled gene of
    a metabolite instead of only ``data.eval_genes`` (target-dependent genes).
    """

    def scores_full_roster(self, metabolites):
        import numpy as np
        import torch

        assert self.model is not None
        self.model.eval()
        gene_table = np.asarray(self.data.gene_sequences)
        smiles_table = np.asarray(self.data.smiles_features)
        out: dict = {}
        with torch.no_grad():
            for metabolite in metabolites:
                gene_list, _labels = self.data.relationships[metabolite]
                genes = [g for g in gene_list if g in self.data.gene_name_to_index]
                if not genes:
                    continue
                row = self.data.metabolite_name_to_index[metabolite]
                node_id = self._node_index(metabolite)
                probs: list[float] = []
                for start in range(0, len(genes), self.batch_size):
                    chunk = genes[start : start + self.batch_size]
                    gene_seq = torch.tensor(
                        gene_table[[self.data.gene_name_to_index[g] for g in chunk]],
                        dtype=torch.long,
                        device=self.device,
                    )
                    smiles_seq = torch.tensor(
                        smiles_table[[row] * len(chunk)],
                        dtype=torch.long,
                        device=self.device,
                    )
                    meta_idx = torch.full(
                        (len(chunk),), node_id, dtype=torch.long, device=self.device
                    )
                    values = self.forward_batch(gene_seq, smiles_seq, meta_idx)
                    probs.extend(float(v) for v in values.view(-1).float().cpu().numpy())
                out[metabolite] = (genes, np.asarray(probs, dtype=float))
        return out


def _adapter_map() -> dict[str, type]:
    from baseline.leaveout.deepgdel import DeepGDelAdapter
    from baseline.leaveout.dnn import DNNAdapter
    from baseline.leaveout.graphgdel import GraphGDelAdapter
    from baseline.leaveout.nma import NMAAdapter

    return {"DNN": DNNAdapter, "DeepGDel": DeepGDelAdapter, "NMA": NMAAdapter,
            "GraphGDel": GraphGDelAdapter}


def _resolve_device(name: str):
    import torch

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _missing(method: str, cbm: str, run_name: str, reason: str) -> dict:
    return {
        "status": "missing",
        "method": method,
        "cbm": cbm,
        "run_name": run_name,
        "run_dir": f"{cbm}/{run_name}",
        "reason": reason,
    }


def _fold_number(checkpoint: Path) -> int:
    return int(checkpoint.parent.name.split("_", 1)[1])


def export_scores(
    cbm: str,
    method: str,
    run_name: str | None = None,
    *,
    device: str = "auto",
    folds: list[int] | None = None,
) -> dict:
    """Export leave-out full-roster retention scores for one baseline run.

    Fold ``k``'s checkpoint scores only the target metabolites of outer test fold ``k``.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown baseline {method!r}; expected one of {METHODS}")
    run_name = run_name or default_run_name(method)
    checkpoints = checkpoint_paths(cbm, run_name)
    if folds is not None:
        wanted = {f"fold_{fold}" for fold in folds}
        checkpoints = [p for p in checkpoints if p.parent.name in wanted]
    if not checkpoints:
        return _missing(
            method,
            cbm,
            run_name,
            "no fold_*/checkpoint.sav under the run directory; train it with "
            f"`python -m baseline.leaveout.run --method {method} --CBM {cbm}`",
        )

    import numpy as np
    import torch

    from baseline.leaveout.driver import load_baseline_data
    from evaluation.splits import load_protocol, load_splits

    protocol = load_protocol()
    splits = load_splits(cbm)
    outer_test = {int(f["fold"]): list(f["outer_test"]) for f in splits["folds"]}
    data = load_baseline_data(cbm, gem_data_dir(cbm), protocol)
    adapter_cls = _adapter_map()[method]
    adapter_cls = type(f"FullRoster{method}Adapter", (_FullRosterScoring, adapter_cls), {})
    dev = _resolve_device(device)
    adapter = adapter_cls(data, dev, protocol, int(protocol["seed"]))

    scores_by_pair: dict[tuple[str, str], float] = {}
    labels: dict[tuple[str, str], int] = {}
    fold_of_target: dict[str, int] = {}
    for checkpoint in checkpoints:
        fold = _fold_number(checkpoint)
        if fold not in outer_test:
            raise ValueError(f"{checkpoint}: fold {fold} is not an outer fold of {cbm}")
        adapter.reset()
        state = torch.load(checkpoint, map_location=dev, weights_only=False)
        missing, unexpected = adapter.model.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"  {checkpoint.parent.name}: missing={len(missing)} unexpected={len(unexpected)}")
        # Only the targets this fold held out; unlabelled targets are absent from the data.
        fold_targets = sorted(m for m in outer_test[fold] if m in data.relationships)
        per_metabolite = adapter.scores_full_roster(fold_targets)
        for metabolite, (genes, scores) in per_metabolite.items():
            if metabolite in fold_of_target:
                raise RuntimeError(
                    f"{metabolite!r} scored by fold {fold_of_target[metabolite]} and fold {fold}"
                )
            fold_of_target[metabolite] = fold
            label_lookup = dict(zip(*data.relationships[metabolite]))
            for gene, score in zip(genes, scores):
                scores_by_pair[(metabolite, gene)] = float(score)
                labels[(metabolite, gene)] = int(label_lookup[gene])

    out_dir = run_dir(cbm, run_name) / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "ranking_scores.csv"
    rows = sorted(
        (gene, metabolite, score, labels[(metabolite, gene)])
        for (metabolite, gene), score in scores_by_pair.items()
    )
    rows.sort(key=lambda item: (item[1], item[0]))
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Gene", "Metabolite", "Score", "True_Label"])
        writer.writerows(rows)

    meta = {
        "method": method,
        "cbm": cbm,
        "run_name": run_name,
        "checkpoints": [f"{p.parent.name}/{p.name}" for p in checkpoints],
        "scoring_policy": "strict_label_oof_leaveout_checkpoint",
        "n_folds_used": len(checkpoints),
        "target_fold": {m: f for m, f in sorted(fold_of_target.items())},
        "n_metabolites": len(fold_of_target),
        "n_rows": len(rows),
        "score_column": "Score",
        "score_polarity": "retention (higher = more likely retained)",
        "protocol_seed": int(protocol["seed"]),
    }
    (out_dir / "ranking_scores_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return {
        "status": "exported",
        "method": method,
        "cbm": cbm,
        "run_name": run_name,
        "ranking_scores_csv": str(csv_path),
        "n_rows": len(rows),
        "n_folds_used": len(checkpoints),
    }


def run_all(
    cbm: str,
    *,
    analysis_run_name: str = DEFAULT_RUN_NAME,
    run_name_prefix: str = DEFAULT_RUN_PREFIX,
    device: str = "auto",
    folds: list[int] | None = None,
) -> dict:
    """Export every baseline for one GEM and write the availability manifest."""
    results: dict[str, dict] = {}
    for method in METHODS:
        print(f"=== baseline scores: {method} on {cbm} ===")
        run_name = f"{run_name_prefix}{method}"
        try:
            results[method] = export_scores(cbm, method, run_name, device=device, folds=folds)
        except Exception as exc:  # noqa: BLE001 - reported, never silently swallowed
            reason = f"{type(exc).__name__}: {exc}"
            print(f"  FAILED  {reason}")
            results[method] = _missing(method, cbm, run_name, reason)
        print(f"  -> {results[method]['status']}")

    exported = [m for m, r in results.items() if r["status"] == "exported"]
    missing = [m for m, r in results.items() if r["status"] != "exported"]
    report = {
        "cbm": cbm,
        "analysis_run_name": analysis_run_name,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "schema": "Gene,Metabolite,Score,True_Label (Score = retention probability)",
        "methods": results,
        "exported": exported,
        "missing": missing,
    }
    path = _manifest_path(cbm, analysis_run_name)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWrote {path}")
    print(f"exported: {exported or 'none'}")
    print(f"missing : {missing or 'none'}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Leave-out ranking scores of the re-trained baselines")
    parser.add_argument("--CBM", default="e_coli_core", choices=list(SUPPORTED_GEMS))
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME, help="Run whose analysis/ holds the availability manifest")
    parser.add_argument("--run-name-prefix", default=DEFAULT_RUN_PREFIX,
                        help="Baseline run-name prefix; the run is '<prefix><method>'")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    run_all(
        args.CBM,
        analysis_run_name=args.run_name,
        run_name_prefix=args.run_name_prefix,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
