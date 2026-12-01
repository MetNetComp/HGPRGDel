"""Leave-out training of the HGPRGDel main model.

Run from the repository root::

    python -m trainer.leaveout_train --CBM e_coli_core
    python -m trainer.leaveout_train --CBM iMM904 --fold 1 --run-name leaveout
    python -m trainer.leaveout_train --help

The outer folds are metabolite-based partitions read through
``evaluation.splits.load_splits``; each outer fold also carries an inner training /
validation split of its training metabolites. Per outer fold:

1. Forward the complete, unmasked GEM graph (``full_gem_fold``) and supervise only
   the ``inner_train`` pairs among **labelled** targets. Known network structure
   stays visible; what is isolated is the *labels* of held-out targets.
2. Gene-pair entropy weights are computed from this fold's inner-training labels
   only (never from validation, outer-test or unlabelled targets).
3. Train up to ``max_epochs``. Early stopping watches the **inner-validation AUC**
   of the target-dependent gene--metabolite pairs. AUC is threshold-free, so the
   epoch choice is independent of the decision threshold. The outer test fold is
   never consulted for epoch or threshold selection.
4. Restore the best epoch, then fix the decision threshold ``theta`` on the same
   inner validation split by maximising macro-F1 over the threshold grid.
5. Evaluate once on the outer test fold (labelled targets only) with that ``theta``.
6. Write ``fold_<k>/checkpoint.sav`` plus ``metrics.json``, ``history.json`` and the
   score files, and a run-level ``scores/target_fold_checkpoint_map.json``
   (``target -> fold -> checkpoint``).

Unlabelled targets (e.g. 35 iML1515 metabolites with no Label file) are excluded
from training, inner-validation selection and outer-test metrics; they stay in the
split file for bookkeeping only.

Outputs go to ``runs/<GEM>/<run-name>/`` (see ``evaluation.paths``).

``--load-checkpoints DIR`` skips the fitting in steps 1--4 and loads each fold's
weights from ``DIR/Fold_<k>/model_<GEM>.sav`` instead. The graph convention, the
inner-validation threshold selection and the outer-test evaluation are unchanged.
In that mode no early-stopping history exists, so ``best_epoch`` and
``inner_val_auc`` are ``null`` and the metadata records
``weights_source = "loaded_checkpoint"`` (versus ``"trained_here"`` when the weights
were fitted by this script).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from evaluation.paths import (  # noqa: E402
    DATA_ROOT,
    DEFAULT_RUN_NAME,
    SUPPORTED_GEMS,
    backbone_cache_dir,
    run_dir,
    scores_dir,
)
from evaluation.splits import load_protocol, load_splits  # noqa: E402
from trainer.common import (  # noqa: E402
    build_model,
    classification_metrics,
    entropy_weights_for_metabolites,
    full_gem_fold,
    labelled_metabolites,
    load_backbone_features,
    load_bundle,
    make_dataset,
    macro_f1,
    roc_auc,
    run_epoch,
    select_threshold_macro_f1,
    subset_loader,
    target_dependent_genes,
    threshold_grid,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


#: Graph convention every fold of a run is produced under, recorded in the per-fold and
#: per-run metadata so the convention shared with the scoring step is machine-checkable.
GRAPH_CONVENTION = "full_unmasked"


def provided_fold_checkpoint(directory: Path, cbm: str, fold: int) -> Path:
    """The supplied checkpoint of one fold under ``directory``.

    Expects the disc layout ``<directory>/Fold_<k>/model_<cbm>.sav``. The fold directory
    match is case-insensitive, and a lone ``*.sav`` inside it is accepted when the file
    is not named after the GEM, so both hand-assembled and exported layouts resolve.
    """
    if not directory.is_dir():
        raise FileNotFoundError(f"--load-checkpoints is not a directory: {directory}")
    fold_dirs = [
        p for p in sorted(directory.iterdir())
        if p.is_dir() and p.name.lower() == f"fold_{fold}"
    ]
    if not fold_dirs:
        raise FileNotFoundError(f"{directory} has no Fold_{fold}/ directory")
    fold_dir = fold_dirs[0]

    named = fold_dir / f"model_{cbm}.sav"
    if named.is_file():
        return named
    savs = sorted(fold_dir.glob("*.sav"))
    if len(savs) == 1:
        return savs[0]
    raise FileNotFoundError(
        f"{fold_dir} has no model_{cbm}.sav and {len(savs)} other .sav files; cannot pick "
        f"one unambiguously (found: {[p.name for p in savs]})"
    )


def _filter_labelled(metabolites: list[str], labelled: set[str]) -> list[str]:
    """Keep only metabolites with explicit supervised labels, preserving order."""
    return [m for m in metabolites if m in labelled]


def train_fold(
    bundle,
    dataset,
    *,
    cbm: str,
    fold_spec: dict,
    protocol: dict,
    device: torch.device,
    exp_dir: Path,
    eval_genes: list[str],
    labelled: set[str],
    grid: tuple[float, ...],
    backbone_cache: Path,
    max_epochs_override: int | None = None,
    provided_state: dict | None = None,
) -> dict:
    split_cfg = protocol["splits"]
    train_cfg = protocol["training"]
    model_kwargs = protocol["model_kwargs"]
    seed = int(protocol["seed"])
    fold_index = fold_spec["fold"] - 1

    # Drop unlabelled targets from every supervised split.
    inner_train = _filter_labelled(list(fold_spec["inner_train"]), labelled)
    inner_val = _filter_labelled(list(fold_spec["inner_val"]), labelled)
    outer_test = _filter_labelled(list(fold_spec["outer_test"]), labelled)
    outer_test_all = list(fold_spec["outer_test"])  # bookkeeping, incl. unlabelled
    if not inner_train:
        raise ValueError(
            f"fold {fold_index + 1}: no labelled inner_train metabolites after filtering"
        )
    if not inner_val:
        raise ValueError(
            f"fold {fold_index + 1}: no labelled inner_val metabolites after filtering"
        )

    # Entropy / gene-pair weights from the supervised train split of this fold only
    # (never outer-test or unlabelled). For the default inner_folds=1 setting that is
    # ``inner_train``; inner-val labels are reserved for epoch / theta selection.
    pair_weights: dict = {}
    if str(train_cfg["gene_pair_weight"]).lower() == "entropy":
        pair_weights = entropy_weights_for_metabolites(
            bundle,
            inner_train,
            float(train_cfg["entropy_gamma"]),
            float(train_cfg["entropy_eps"]),
        )

    max_epochs = int(max_epochs_override or train_cfg["max_epochs"])
    patience = int(train_cfg["early_stopping_patience"])
    batch_size = int(train_cfg["batch_size"])
    eval_gene_set = set(eval_genes)

    print(
        f"\n[fold {fold_index + 1}] inner_train={len(inner_train)} "
        f"inner_val={len(inner_val)} outer_test={len(outer_test)} "
        f"(outer_test_all={len(outer_test_all)}; labelled_only supervised)"
    )

    set_seed(seed + fold_index)

    # Dataset pair order is [(g, m) for g in gene_names for m in metabolite_names],
    # so the row index of (gene i, metabolite j) is i * n_metabolites + j.
    meta_to_row = {m: i for i, m in enumerate(bundle.metabolite_names)}
    n_genes = len(bundle.gene_names)
    n_metabolites = len(bundle.metabolite_names)

    def indices_for(metabolites):
        out = []
        for m in metabolites:
            j = meta_to_row[m]
            out.extend(i * n_metabolites + j for i in range(n_genes))
        return out

    test_loader = subset_loader(dataset, indices_for(outer_test), batch_size, shuffle=False)
    criterion = torch.nn.BCEWithLogitsLoss(reduction="none")

    def fit_one(
        train_metabolites, val_metabolites, tag: str, provided_state: dict | None = None
    ) -> dict:
        """Train one model, early-stopping on inner-validation AUC.

        AUC is threshold-free, so the epoch and the decision threshold are chosen
        independently; theta is picked afterwards, on the restored best state.

        When ``provided_state`` is given, the supplied weights are loaded and the epoch
        loop is skipped and the supplied weights are used as the fitted state. The
        graph, the validation loader and everything below are identical either way.
        """
        model = build_model(model_kwargs, device)
        # ``load_backbone_features`` itself returns ``None`` for a trainable backbone;
        # the check here keeps the ablation intent explicit at the call site.
        gene_bb, meta_bb = load_backbone_features(model, bundle, backbone_cache)
        # One graph for the whole run: the complete unmasked GEM. Only the supervised rows
        # differ between the fold's train and validation loaders, not the structure.
        fold = full_gem_fold(model, bundle, device)
        val_loader = subset_loader(
            dataset, indices_for(val_metabolites), batch_size, shuffle=False
        )

        if provided_state is not None:
            # strict=True so a checkpoint from a different architecture fails loudly here
            # rather than silently scoring through a partially loaded model.
            model.load_state_dict(provided_state, strict=True)
            return {
                "model": model,
                "fold": fold,
                "gene_bb": gene_bb,
                "meta_bb": meta_bb,
                "val_loader": val_loader,
                "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "history": [],
                "best_auc": None,
                "best_epoch": None,
            }

        train_loader = subset_loader(
            dataset, indices_for(train_metabolites), batch_size, shuffle=True
        )
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(train_cfg["learning_rate"]),
            weight_decay=float(train_cfg["weight_decay"]),
        )

        history: list[dict] = []
        best_auc = -1.0
        best_state = None
        best_epoch = -1
        epochs_no_improve = 0

        for epoch in range(max_epochs):
            train_out = run_epoch(
                model,
                train_loader,
                bundle,
                fold,
                device,
                optimizer=optimizer,
                criterion=criterion,
                gene_bb=gene_bb,
                meta_bb=meta_bb,
                gene_pair_weights=pair_weights if pair_weights else None,
                evaluable_genes=None,
                grad_clip_norm=train_cfg.get("grad_clip_norm"),
            )
            val_out = run_epoch(
                model,
                val_loader,
                bundle,
                fold,
                device,
                criterion=criterion,
                gene_bb=gene_bb,
                meta_bb=meta_bb,
                evaluable_genes=eval_gene_set,
            )

            val_auc = roc_auc(val_out["labels"], val_out["scores"])
            if val_auc is None:
                # Single-class inner validation: AUC is undefined. Fall back to
                # macro-F1 at 0.5 so the criterion stays monotone instead of stalling.
                val_auc = macro_f1(val_out["labels"], val_out["scores"], 0.5)
            history.append(
                {"epoch": epoch + 1, "train_loss": train_out["loss"], "inner_val_auc": val_auc}
            )
            print(
                f"  {tag}epoch {epoch + 1:2d}: train_loss={train_out['loss']:.4f} "
                f"inner_val_auc={val_auc:.4f}"
            )

            if val_auc > best_auc:
                best_auc = val_auc
                best_epoch = epoch + 1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"  {tag}early stopping at epoch {epoch + 1} (patience {patience})")
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        else:
            # No epoch produced a finite criterion (e.g. a degenerate inner split):
            # keep the last state rather than writing an empty checkpoint.
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        return {
            "model": model,
            "fold": fold,
            "gene_bb": gene_bb,
            "meta_bb": meta_bb,
            "val_loader": val_loader,
            "state": best_state,
            "history": history,
            "best_auc": best_auc,
            "best_epoch": best_epoch,
        }

    def evaluate(fitted: dict, loader) -> dict:
        """Score the restored state of ``fitted`` on one loader."""
        return run_epoch(
            fitted["model"],
            loader,
            bundle,
            fitted["fold"],
            device,
            criterion=criterion,
            gene_bb=fitted["gene_bb"],
            meta_bb=fitted["meta_bb"],
            evaluable_genes=eval_gene_set,
        )

    inner_groups = list(fold_spec.get("inner_groups") or [])
    test_labels: list[float]

    if provided_state is not None and inner_groups:
        raise ValueError(
            "train_fold got both provided_state and inner_groups: a supplied checkpoint is "
            "one model per fold, while inner_folds > 1 builds an ensemble of k, so the two "
            "cannot be combined. Remove inner_groups from the fold specification."
        )

    if inner_groups:
        # Optional configuration (splits.inner_folds > 1 in evaluation/protocol.yaml): the
        # inner layer is a k-fold CV, so theta is chosen on out-of-fold inner scores, and
        # the outer-test score is the mean over the k models. That is an ensemble, so its
        # numbers should be kept separate from the single-model (k=1) ones.
        oof_labels: list[float] = []
        oof_scores: list[float] = []
        test_score_arrays: list[np.ndarray] = []
        history: list[dict] = []
        fitted_models: list[dict] = []
        for index, group in enumerate(inner_groups, start=1):
            group_train = _filter_labelled(list(group["inner_train"]), labelled)
            group_val = _filter_labelled(list(group["inner_val"]), labelled)
            if str(train_cfg["gene_pair_weight"]).lower() == "entropy":
                pair_weights = entropy_weights_for_metabolites(
                    bundle,
                    group_train,
                    float(train_cfg["entropy_gamma"]),
                    float(train_cfg["entropy_eps"]),
                )
            fitted = fit_one(
                group_train,
                group_val,
                tag=f"[inner {index}/{len(inner_groups)}] ",
            )
            val_out = evaluate(fitted, fitted["val_loader"])
            oof_labels.extend(val_out["labels"])
            oof_scores.extend(val_out["scores"])
            test_out_j = evaluate(fitted, test_loader)
            test_labels = test_out_j["labels"]
            test_score_arrays.append(np.asarray(test_out_j["scores"], dtype=np.float64))
            history.extend(fitted["history"])
            fitted_models.append(fitted)
        theta = select_threshold_macro_f1(oof_labels, oof_scores, grid)
        val_f1 = macro_f1(oof_labels, oof_scores, theta)
        inner_val_auc = None
        best_epoch = fitted_models[0]["best_epoch"]
        val_out = {"labels": oof_labels, "scores": oof_scores, "genes": [], "metabolites": []}
        test_scores = list(np.vstack(test_score_arrays).mean(axis=0))
        checkpoint_state = fitted_models[0]["state"]
        ensemble_states = {f"inner_{i + 1}": f["state"] for i, f in enumerate(fitted_models)}
    else:
        fitted = fit_one(inner_train, inner_val, tag="", provided_state=provided_state)
        val_out = evaluate(fitted, fitted["val_loader"])
        theta = select_threshold_macro_f1(val_out["labels"], val_out["scores"], grid)
        val_f1 = macro_f1(val_out["labels"], val_out["scores"], theta)
        inner_val_auc = fitted["best_auc"]
        best_epoch = fitted["best_epoch"]
        history = fitted["history"]
        test_out = evaluate(fitted, test_loader)
        test_labels = test_out["labels"]
        test_scores = test_out["scores"]
        checkpoint_state = fitted["state"]
        ensemble_states = {}

    test_metrics = classification_metrics(test_labels, test_scores, theta)

    fold_dir = exp_dir / f"fold_{fold_index + 1}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint_state, fold_dir / "checkpoint.sav")
    for tag, state in ensemble_states.items():
        inner_dir = fold_dir / tag
        inner_dir.mkdir(parents=True, exist_ok=True)
        torch.save(state, inner_dir / "checkpoint.sav")
    (fold_dir / "history.json").write_text(json.dumps(history, indent=2))
    (fold_dir / "test_pairs.json").write_text(
        json.dumps({"labels": test_labels, "scores": test_scores}, indent=2)
    )
    # Inner-validation scores behind theta, with the gene / metabolite of each row.
    (fold_dir / "inner_val_pairs.json").write_text(
        json.dumps(
            {
                "labels": val_out["labels"],
                "scores": val_out["scores"],
                "genes": val_out.get("genes", []),
                "metabolites": val_out.get("metabolites", []),
                "theta": theta,
                "inner_folds": len(inner_groups) if inner_groups else 1,
                "source": (
                    "out-of-fold inner CV scores" if inner_groups
                    else "restored best state, inner validation split"
                ),
            },
            indent=2,
        )
    )
    checkpoint_rel = f"fold_{fold_index + 1}/checkpoint.sav"
    fold_result = {
        "fold": fold_index + 1,
        "inner_train_metabolites": inner_train,
        "inner_val_metabolites": inner_val,
        "outer_test_metabolites": outer_test,
        "outer_test_metabolites_all": outer_test_all,
        "n_unlabelled_outer_test": len(outer_test_all) - len(outer_test),
        "inner_folds": len(inner_groups) if inner_groups else 1,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        # A loaded fold has no early-stopping history, so the criterion is not applicable.
        "early_stopping_criterion": (
            "not_applicable" if provided_state is not None else "inner_val_auc"
        ),
        "inner_val_auc": inner_val_auc,
        "inner_val_f1": val_f1,
        "theta": theta,
        "theta_source": (
            "out-of-fold inner CV, macro-F1 grid" if inner_groups
            else "inner validation, macro-F1 grid (post early stopping)"
        ),
        "entropy_weight_source": "inner_train_labels_only",
        "weights_source": "loaded_checkpoint" if provided_state is not None else "trained_here",
        "graph_convention": GRAPH_CONVENTION,
        "checkpoint": checkpoint_rel,
        "test": test_metrics,
    }
    (fold_dir / "metrics.json").write_text(json.dumps(fold_result, indent=2))
    if provided_state is not None:
        print(
            f"  -> loaded checkpoint (no epoch loop), inner_val_f1={val_f1:.4f}, "
            f"theta={theta:.2f} | outer test macro-F1={test_metrics['f1_macro']:.4f} "
            f"AUC={test_metrics['auc']}"
        )
    else:
        auc_str = "n/a" if inner_val_auc is None else f"{inner_val_auc:.4f}"
        print(
            f"  -> best epoch {best_epoch}, inner_val_auc={auc_str}, inner_val_f1={val_f1:.4f}, "
            f"theta={theta:.2f} | outer test macro-F1={test_metrics['f1_macro']:.4f} "
            f"AUC={test_metrics['auc']}"
        )
    return fold_result


def run(
    cbm: str,
    *,
    folds: list[int] | None = None,
    device_name: str = "auto",
    run_name: str = DEFAULT_RUN_NAME,
    max_epochs: int | None = None,
    model_kwargs_override: dict | None = None,
    load_checkpoints: Path | None = None,
) -> dict:
    protocol = load_protocol()
    if model_kwargs_override:
        protocol = {**protocol, "model_kwargs": {**protocol["model_kwargs"], **model_kwargs_override}}
    splits = load_splits(cbm)
    device = torch.device(
        "cuda" if (device_name == "auto" and torch.cuda.is_available()) else
        ("cpu" if device_name == "auto" else device_name)
    )
    print(f"Device: {device}")

    bundle = load_bundle(cbm, DATA_ROOT)
    dataset = make_dataset(bundle)
    eval_threshold = float(protocol["evaluation"]["label_consistency_threshold"])
    eval_genes = target_dependent_genes(bundle, eval_threshold)
    labelled = set(labelled_metabolites(bundle))
    print(f"Target-dependent genes: {len(eval_genes)} / {len(bundle.gene_names)}")
    print(
        f"Labelled targets: {len(labelled)} / {len(bundle.metabolite_names)} "
        f"(unlabelled excluded from train/selection/test metrics)"
    )

    grid = threshold_grid(protocol)

    exp_dir = run_dir(cbm, run_name)
    exp_dir.mkdir(parents=True, exist_ok=True)
    # Frozen encoders -> one feature cache per GEM, shared by every run.
    backbone_cache = backbone_cache_dir(cbm)

    selected = folds or [f["fold"] for f in splits["folds"]]
    results = []
    for fold_spec in splits["folds"]:
        if fold_spec["fold"] not in selected:
            continue
        provided_state = None
        if load_checkpoints is not None:
            path = provided_fold_checkpoint(load_checkpoints, cbm, fold_spec["fold"])
            print(f"[fold {fold_spec['fold']}] loading weights from {path}")
            provided_state = torch.load(path, map_location=device, weights_only=False)
        results.append(
            train_fold(
                bundle,
                dataset,
                cbm=cbm,
                fold_spec=fold_spec,
                protocol=protocol,
                device=device,
                exp_dir=exp_dir,
                eval_genes=eval_genes,
                labelled=labelled,
                grid=grid,
                backbone_cache=backbone_cache,
                max_epochs_override=max_epochs,
                provided_state=provided_state,
            )
        )

    # target -> fold -> checkpoint mapping (one fold per target; unlabelled targets
    # are listed too, flagged ``labelled: false``). Checkpoint paths are relative to
    # the run directory.
    target_map: dict[str, dict] = {}
    for fold_result in results:
        fold_id = int(fold_result["fold"])
        ckpt = fold_result["checkpoint"]
        for target in fold_result["outer_test_metabolites_all"]:
            if target in target_map:
                raise ValueError(
                    f"target {target!r} appears in more than one outer fold "
                    f"({target_map[target]['fold']} and {fold_id})"
                )
            target_map[target] = {
                "fold": fold_id,
                "checkpoint": ckpt,
                "labelled": target in labelled,
            }
    mapping_payload = {
        "cbm": cbm,
        "run_name": run_name,
        "graph_convention": GRAPH_CONVENTION,
        "note": (
            "Each target is scored with the checkpoint of the outer fold in which it was "
            "held out, on the full unmasked GEM graph."
        ),
        "n_targets": len(target_map),
        "n_labelled_targets": sum(1 for v in target_map.values() if v["labelled"]),
        "targets": target_map,
    }
    out_scores = scores_dir(cbm, run_name)
    out_scores.mkdir(parents=True, exist_ok=True)
    mapping_path = out_scores / "target_fold_checkpoint_map.json"
    mapping_path.write_text(json.dumps(mapping_payload, indent=2))
    print(f"Wrote {mapping_path} ({len(target_map)} targets)")

    summary = {
        "cbm": cbm,
        "run_name": run_name,
        "protocol_seed": protocol["seed"],
        "outer_seed": splits["outer_seed"],
        "inner_val_fraction": splits["inner_val_fraction"],
        "inner_folds": int(protocol["splits"].get("inner_folds", 1)),
        "early_stopping_criterion": "inner_val_auc" if load_checkpoints is None else "not_applicable",
        "weights_source": "trained_here" if load_checkpoints is None else "loaded_checkpoint",
        "entropy_weight_source": "inner_train_labels_only",
        "graph_convention": GRAPH_CONVENTION,
        "checkpoints_dir": None if load_checkpoints is None else str(load_checkpoints),
        "target_fold_checkpoint_map": str(mapping_path.relative_to(exp_dir)),
        "n_target_metabolites": splits["n_target_metabolites"],
        "n_labelled_metabolites": len(labelled),
        "n_target_dependent_genes": len(eval_genes),
        "folds": results,
    }
    (exp_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {exp_dir / 'summary.json'}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Leave-out training of the HGPRGDel main model (one checkpoint per outer fold)."
    )
    parser.add_argument("--CBM", default="e_coli_core", choices=list(SUPPORTED_GEMS))
    parser.add_argument("--fold", type=int, default=None, help="Train a single fold (1-based)")
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', 'cuda' or 'cuda:N'")
    parser.add_argument(
        "--run-name",
        default=DEFAULT_RUN_NAME,
        help="Output goes to runs/<GEM>/<run-name>/ (default: %(default)s)",
    )
    parser.add_argument("--max-epochs", type=int, default=None, help="Override max epochs (smoke test)")
    parser.add_argument(
        "--load-checkpoints",
        type=Path,
        default=None,
        help=(
            "Directory holding per-fold weights as Fold_<k>/model_<GEM>.sav. When given, "
            "each fold loads its weights instead of training; the graph, the "
            "inner-validation threshold selection and the outer-test evaluation are "
            "unchanged, and weights_source is recorded as 'loaded_checkpoint'."
        ),
    )
    args = parser.parse_args()

    folds = [args.fold] if args.fold else None
    run(
        args.CBM,
        folds=folds,
        device_name=args.device,
        run_name=args.run_name,
        max_epochs=args.max_epochs,
        load_checkpoints=args.load_checkpoints,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
