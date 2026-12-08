"""Strict leave-out scoring of every target metabolite.

Each target metabolite is scored only by the checkpoint of the outer fold that held it
out (``runs/<GEM>/<run_name>/fold_<k>/checkpoint.sav``); no target is ever scored by a
model that saw its labels. The graph is the complete GEM graph. Binary calls use the
inner-validation threshold of the same fold.

Inputs (written by ``python -m trainer.leaveout_train``)::

    runs/<GEM>/<run_name>/summary.json
    runs/<GEM>/<run_name>/fold_<k>/checkpoint.sav

Outputs, under ``runs/<GEM>/<run_name>/scores/``::

    all_metabolites_predictions.csv      Gene, Metabolite, Prediction, Binary_Prediction, True_Label
    target_fold_checkpoint_map.json      target -> fold -> checkpoint
    scoring_meta.json                    per-fold thresholds, per-target audit, scoring checks

Usage (from the repository root)::

    python -m evaluation.score_leaveout --CBM e_coli_core
    python -m evaluation.score_leaveout --CBM iMM904 --run-name leaveout --device cpu
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from evaluation.paths import (
    DATA_ROOT,
    DEFAULT_RUN_NAME,
    SUPPORTED_GEMS,
    backbone_cache_dir,
    run_dir,
    scores_dir,
)
from evaluation.splits import load_protocol
from evaluation.threshold import apply_per_fold_binary
from trainer.common import (
    build_model,
    full_gem_fold,
    load_backbone_features,
    load_bundle,
    subset_gem_scores,
)


def _held_out_targets(fold_result: dict) -> list[str]:
    """Targets held out of one fold (labelled and unlabelled when both are recorded).

    Every GEM target must be scored exactly once, so the ``_all`` list is preferred.
    """
    all_held = fold_result.get("outer_test_metabolites_all")
    if all_held:
        return list(all_held)
    return list(fold_result["outer_test_metabolites"])


def _load_target_fold_map(exp_dir: Path, summary: dict) -> dict[str, dict]:
    """Resolve target -> fold -> checkpoint from ``summary.json`` (or a map written by training)."""
    mapping_path = exp_dir / "scores" / "target_fold_checkpoint_map.json"
    if mapping_path.is_file():
        payload = json.loads(mapping_path.read_text())
        targets = payload.get("targets")
        if isinstance(targets, dict) and targets:
            return {str(m): dict(info) for m, info in targets.items()}

    rebuilt: dict[str, dict] = {}
    for fold_result in summary["folds"]:
        fold_index = int(fold_result["fold"])
        ckpt_rel = f"fold_{fold_index}/checkpoint.sav"
        labelled = set(fold_result.get("outer_test_metabolites") or [])
        for metabolite in _held_out_targets(fold_result):
            if metabolite in rebuilt:
                raise RuntimeError(
                    f"Target {metabolite!r} appears in more than one fold's outer test set "
                    f"(fold {rebuilt[metabolite]['fold']} and {fold_index})"
                )
            rebuilt[str(metabolite)] = {
                "fold": fold_index,
                "checkpoint": ckpt_rel,
                "labelled": metabolite in labelled,
            }
    return rebuilt


def _assert_map_consistent(target_map: dict[str, dict], summary: dict) -> None:
    """Fail loudly if the target map disagrees with the folds' outer test lists."""
    fold_to_targets: dict[int, set[str]] = {}
    for metabolite, info in target_map.items():
        fold_to_targets.setdefault(int(info["fold"]), set()).add(metabolite)

    summary_targets: set[str] = set()
    for fold_result in summary["folds"]:
        fold_index = int(fold_result["fold"])
        expected = set(_held_out_targets(fold_result))
        summary_targets |= expected
        got = fold_to_targets.get(fold_index, set())
        if got != expected:
            raise RuntimeError(
                f"target map / summary mismatch on fold {fold_index}: "
                f"only_in_map={sorted(got - expected)[:5]} "
                f"only_in_summary={sorted(expected - got)[:5]}"
            )
    if set(target_map) != summary_targets:
        raise RuntimeError(
            "target map targets != union of the folds' outer test lists: "
            f"only_in_map={sorted(set(target_map) - summary_targets)[:5]} "
            f"only_in_summary={sorted(summary_targets - set(target_map))[:5]}"
        )


def score_leaveout(cbm: str, *, run_name: str = DEFAULT_RUN_NAME, device_name: str = "auto") -> dict:
    protocol = load_protocol()
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)

    exp_dir = run_dir(cbm, run_name)
    summary_path = exp_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Missing {summary_path}; train first with `python -m trainer.leaveout_train`")
    summary = json.loads(summary_path.read_text())

    bundle = load_bundle(cbm, DATA_ROOT)
    pairs = bundle.all_pairs
    target_map = _load_target_fold_map(exp_dir, summary)
    _assert_map_consistent(target_map, summary)

    # The frozen encoders are identical in every fold model, so the pooled backbone
    # features are extracted once and reused. The temporary model is released before the
    # fold checkpoints are loaded, to keep peak memory low.
    dev_model = build_model(protocol["model_kwargs"], device)
    gene_bb, meta_bb = load_backbone_features(dev_model, bundle, backbone_cache_dir(cbm))
    del dev_model

    fold_theta_by_index: dict[int, float] = {}
    scores_by_pair: dict[tuple[str, str], float] = {}
    scoring_fold_by_pair: dict[tuple[str, str], int] = {}
    per_fold_n_pairs: list[int] = []
    target_scoring_audit: dict[str, dict] = {}

    for fold_result in summary["folds"]:
        fold_index = int(fold_result["fold"])
        ckpt_rel = f"fold_{fold_index}/checkpoint.sav"
        ckpt = exp_dir / ckpt_rel
        if not ckpt.is_file():
            raise FileNotFoundError(f"Missing fold checkpoint {ckpt}")
        model = build_model(protocol["model_kwargs"], device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        fold_theta = float(fold_result["theta"])
        fold_theta_by_index[fold_index] = fold_theta

        # Complete GEM graph; only this fold's held-out targets are scored.
        fold = full_gem_fold(model, bundle, device)
        fold_targets = _held_out_targets(fold_result)
        fold_pairs = [(g, m) for g in bundle.gene_names for m in fold_targets]

        scores = subset_gem_scores(
            model, bundle, fold, device, fold_pairs, gene_bb=gene_bb, meta_bb=meta_bb
        )
        for pair, value in zip(fold_pairs, scores):
            if pair in scores_by_pair:
                raise RuntimeError(
                    f"Cross-fold scoring detected for pair {pair}: already scored by fold "
                    f"{scoring_fold_by_pair[pair]}, now fold {fold_index}"
                )
            scores_by_pair[pair] = float(value)
            scoring_fold_by_pair[pair] = fold_index
        per_fold_n_pairs.append(len(fold_pairs))

        for metabolite in fold_targets:
            mapped = target_map[metabolite]
            if int(mapped["fold"]) != fold_index:
                raise RuntimeError(
                    f"Map says {metabolite} -> fold {mapped['fold']}, but scored under {fold_index}"
                )
            target_scoring_audit[metabolite] = {
                "fold": fold_index,
                "checkpoint": ckpt_rel,
                "theta": fold_theta,
                "n_gene_pairs": len(bundle.gene_names),
                "cross_fold_scoring": False,
            }

        print(
            f"  fold {fold_index}: scored {len(scores)} pairs "
            f"(targets={len(fold_targets)}, theta={fold_theta:.2f})"
        )
        del model

    missing = [pair for pair in pairs if pair not in scores_by_pair]
    if missing:
        raise RuntimeError(
            f"{len(missing)} pairs were never scored (first: {missing[:3]}). The folds' "
            f"held-out metabolites must cover every target exactly once."
        )

    rows = [
        {
            "Gene": g,
            "Metabolite": m,
            "Prediction": scores_by_pair[(g, m)],
            "True_Label": int(bundle.task_labels.get((g, m), -1)),
        }
        for (g, m) in pairs
    ]
    # Each target is binarised with the inner-validation theta of the fold that held it out.
    apply_per_fold_binary(
        rows, {m: int(info["fold"]) for m, info in target_map.items()}, fold_theta_by_index
    )

    out_dir = scores_dir(cbm, run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)[["Gene", "Metabolite", "Prediction", "Binary_Prediction", "True_Label"]]
    csv_path = out_dir / "all_metabolites_predictions.csv"
    df.to_csv(csv_path, index=False)

    map_payload = {
        "cbm": cbm,
        "run_name": run_name,
        "n_targets": len(target_map),
        "targets": {
            m: {"fold": int(info["fold"]), "checkpoint": info["checkpoint"]}
            for m, info in sorted(target_map.items())
        },
    }
    (out_dir / "target_fold_checkpoint_map.json").write_text(json.dumps(map_payload, indent=2))

    all_once = len(scores_by_pair) == len(pairs) and not any(
        info["cross_fold_scoring"] for info in target_scoring_audit.values()
    )
    meta = {
        "cbm": cbm,
        "run_name": run_name,
        "scoring_policy": "strict_label_oof_leaveout_checkpoint",
        "theta_mode": "per_fold_leaveout_theta",
        "fold_thetas": {str(k): v for k, v in sorted(fold_theta_by_index.items())},
        "n_folds_used": len(per_fold_n_pairs),
        "n_pairs": len(pairs),
        "n_pairs_per_fold": per_fold_n_pairs,
        "n_genes": len(bundle.gene_names),
        "n_metabolites": len(bundle.metabolite_names),
        "n_targets_scored": len(target_scoring_audit),
        "n_unique_checkpoints": len({v["checkpoint"] for v in target_scoring_audit.values()}),
        "cross_fold_scoring": False,
        "all_pairs_scored_exactly_once": all_once,
        "target_scoring_audit": target_scoring_audit,
    }
    if not all_once:
        raise RuntimeError("scoring check failed: pairs were not scored exactly once")
    (out_dir / "scoring_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nWrote {csv_path} ({len(rows)} rows); thresholds are per-fold inner-validation thetas")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Score every target metabolite with the checkpoint of the fold that held it out"
    )
    parser.add_argument("--CBM", default="e_coli_core", choices=list(SUPPORTED_GEMS))
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    args = parser.parse_args()
    score_leaveout(args.CBM, run_name=args.run_name, device_name=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
