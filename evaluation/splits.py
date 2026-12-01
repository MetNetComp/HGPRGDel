"""Deterministic nested data splits over target metabolites.

Two layers, both defined over *target metabolites* so that every gene label of a
metabolite stays inside the same subset:

outer
    Five metabolite folds. A single deterministic shuffle of the sorted target
    metabolite list (``random.Random(seed)``), then contiguous chunks.
    Independent of ``PYTHONHASHSEED`` so it is reproducible byte-for-byte.
inner
    Within each outer training partition, 20% of the metabolites (ceil) form an
    inner validation set. Early stopping and threshold selection use only this
    set; the outer test fold is never consulted during training.

The shipped split definitions are::

    evaluation/splits/outer_cv.json
    evaluation/splits/inner_val.json

and the outer folds are identical to ``utils/cv_partitions.json``.

Usage (from the repository root)::

    python -m evaluation.splits --verify            # check the shipped definitions
    python -m evaluation.splits --summary-only      # print fold sizes
    python -m evaluation.splits --CBM iMM904        # regenerate (needs the unpacked dataset)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

from evaluation.paths import (
    PROTOCOL_YAML,
    REPO_ROOT,
    SPLITS_DIR,
    SUPPORTED_GEMS,
    gem_data_dir,
)


# --------------------------------------------------------------------------- #
# Protocol loading
# --------------------------------------------------------------------------- #
def load_protocol() -> dict:
    import yaml

    with open(PROTOCOL_YAML) as fh:
        return yaml.safe_load(fh)


# --------------------------------------------------------------------------- #
# Target metabolites
# --------------------------------------------------------------------------- #
def target_metabolites(cbm: str) -> list[str]:
    """Read the labelled target metabolite names for ``cbm``.

    These are exactly the metabolites that the dataset iterates over
    (``metabolite_names`` in ``utils.data_module.load_metabolic_data_for_gem``).
    """
    data_dir = gem_data_dir(cbm)
    csv_path = data_dir / "Target metabolites_smile.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Missing {csv_path}. Unzip Data/{cbm}.zip into the data root first."
        )
    with open(csv_path, newline="") as fh:
        reader = csv.DictReader(fh)
        column = "Metabolite" if "Metabolite" in (reader.fieldnames or []) else reader.fieldnames[0]
        names = [row[column] for row in reader if row.get(column)]
    if not names:
        raise ValueError(f"No target metabolites parsed from {csv_path}")
    return sorted(names)


# --------------------------------------------------------------------------- #
# Split construction (pure functions, fully deterministic)
# --------------------------------------------------------------------------- #
def build_outer_folds(
    metabolites: list[str],
    num_folds: int,
    seed: int,
) -> list[list[str]]:
    """Split metabolites into ``num_folds`` folds after one deterministic shuffle."""
    ordered = sorted(metabolites)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    total = len(ordered)
    fold_size = max(1, total // num_folds)
    folds: list[list[str]] = []
    for index in range(num_folds):
        start = index * fold_size
        end = start + fold_size if index < num_folds - 1 else total
        folds.append(sorted(ordered[start:end]))
    return folds


def build_inner_split(
    outer_train: list[str],
    fraction: float,
    seed: int,
) -> tuple[list[str], list[str]]:
    """Return ``(inner_train, inner_val)`` from an outer training partition."""
    ordered = sorted(outer_train)
    rng = random.Random(seed)
    rng.shuffle(ordered)
    n_val = max(1, math.ceil(len(ordered) * fraction))
    inner_val = sorted(ordered[:n_val])
    inner_train = sorted(ordered[n_val:])
    return inner_train, inner_val


def build_splits(cbm: str, protocol: dict | None = None) -> dict:
    """Build the full nested split description for one GEM."""
    protocol = protocol or load_protocol()
    split_cfg = protocol["splits"]
    num_folds = int(split_cfg["outer_folds"])
    outer_seed = int(split_cfg["outer_seed"])
    inner_fraction = float(split_cfg["inner_val_fraction"])

    metabolites = target_metabolites(cbm)
    outer_folds = build_outer_folds(metabolites, num_folds, outer_seed)

    folds: list[dict] = []
    for fold_index, outer_test in enumerate(outer_folds):
        outer_test_set = set(outer_test)
        outer_train = [m for m in metabolites if m not in outer_test_set]
        inner_seed = outer_seed * 1000 + fold_index
        inner_train, inner_val = build_inner_split(outer_train, inner_fraction, inner_seed)
        folds.append(
            {
                "fold": fold_index + 1,
                "outer_test": sorted(outer_test),
                "inner_train": inner_train,
                "inner_val": inner_val,
                "inner_seed": inner_seed,
            }
        )

    return {
        "cbm": cbm,
        "outer_seed": outer_seed,
        "num_outer_folds": num_folds,
        "inner_val_fraction": inner_fraction,
        "n_target_metabolites": len(metabolites),
        "target_metabolites": metabolites,
        "folds": folds,
    }


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def _outer_payload(spec: dict) -> dict:
    return {
        "cbm": spec["cbm"],
        "outer_seed": spec["outer_seed"],
        "num_outer_folds": spec["num_outer_folds"],
        "n_target_metabolites": spec["n_target_metabolites"],
        "target_metabolites": spec["target_metabolites"],
        "folds": [{"fold": f["fold"], "outer_test": f["outer_test"]} for f in spec["folds"]],
    }


def _inner_payload(spec: dict) -> dict:
    return {
        "cbm": spec["cbm"],
        "inner_val_fraction": spec["inner_val_fraction"],
        "folds": [
            {
                "fold": f["fold"],
                "inner_seed": f["inner_seed"],
                "inner_train": f["inner_train"],
                "inner_val": f["inner_val"],
            }
            for f in spec["folds"]
        ],
    }


def _dump(path: Path, payload: dict) -> str:
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return hashlib.md5(text.encode()).hexdigest()


def write_splits(gems: list[str] | None = None) -> dict:
    """Generate and write the split definitions. Returns the GEMs and the md5 of each file."""
    gems = gems or list(SUPPORTED_GEMS)
    protocol = load_protocol()

    outer_all: dict[str, dict] = {}
    inner_all: dict[str, dict] = {}
    for cbm in gems:
        spec = build_splits(cbm, protocol)
        outer_all[cbm] = _outer_payload(spec)
        inner_all[cbm] = _inner_payload(spec)

    outer_md5 = _dump(SPLITS_DIR / "outer_cv.json", outer_all)
    inner_md5 = _dump(SPLITS_DIR / "inner_val.json", inner_all)

    return {
        "gems": gems,
        "files": {"outer_cv.json": {"md5": outer_md5}, "inner_val.json": {"md5": inner_md5}},
    }


def load_splits(cbm: str) -> dict:
    """Load the nested split for one GEM."""
    outer = json.loads((SPLITS_DIR / "outer_cv.json").read_text())
    inner = json.loads((SPLITS_DIR / "inner_val.json").read_text())
    if cbm not in outer:
        raise KeyError(f"No outer splits for {cbm!r}; run `python -m evaluation.splits` first")
    inner_folds = {f["fold"]: f for f in inner[cbm]["folds"]}
    folds = []
    for f in outer[cbm]["folds"]:
        merged = dict(f)
        merged.update(inner_folds[f["fold"]])
        folds.append(merged)
    return {
        "cbm": cbm,
        "outer_seed": outer[cbm]["outer_seed"],
        "num_outer_folds": outer[cbm]["num_outer_folds"],
        "n_target_metabolites": outer[cbm]["n_target_metabolites"],
        "target_metabolites": outer[cbm]["target_metabolites"],
        "inner_val_fraction": inner[cbm]["inner_val_fraction"],
        "folds": folds,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def released_partitions_path() -> Path:
    """The ``utils/cv_partitions.json`` shipped with the repository (single source of truth)."""
    return REPO_ROOT / "utils" / "cv_partitions.json"


def released_folds(cbm: str) -> dict[int, set[str]] | None:
    """``{fold: {metabolite, ...}}`` of the released partitions, or ``None`` if absent."""
    path = released_partitions_path()
    if not path.is_file():
        return None
    payload = json.loads(path.read_text())
    if cbm not in payload:
        return None
    return {
        int(f["fold"]): set(f.get("val_metabolites") or f.get("outer_test") or [])
        for f in payload[cbm]["folds"]
    }


def parity_with_released(cbm: str) -> list[str]:
    """Per-fold differences between the outer folds and the ones in ``utils/cv_partitions.json``.

    An empty list means this GEM's five outer test folds are identical to
    ``utils/cv_partitions.json``.
    """
    released = released_folds(cbm)
    if released is None:
        return [f"no cv_partitions.json entry for {cbm}"]
    spec = load_splits(cbm)
    ours = {int(f["fold"]): set(f["outer_test"]) for f in spec["folds"]}
    problems: list[str] = []
    if set(ours) != set(released):
        problems.append(f"fold ids differ: ours={sorted(ours)} released={sorted(released)}")
    for fold in sorted(set(ours) & set(released)):
        if ours[fold] != released[fold]:
            missing = sorted(released[fold] - ours[fold])
            extra = sorted(ours[fold] - released[fold])
            problems.append(f"f{fold}: missing={missing} extra={extra}")
    return problems


def verify_splits(gems: list[str] | None = None) -> bool:
    """Check the split definitions for integrity and parity with ``utils/cv_partitions.json``.

    Checks per GEM: the outer folds partition the target metabolites exactly (no
    duplicates, full coverage), the inner split is disjoint, ``inner_train + inner_val``
    is exactly the outer training partition, and the outer test folds equal the
    ``utils/cv_partitions.json`` fold for fold.
    """
    gems = gems or list(SUPPORTED_GEMS)
    ok = True
    for cbm in gems:
        try:
            spec = load_splits(cbm)
        except KeyError:
            print(f"{cbm:12s} FAIL  no splits generated (run `python -m evaluation.splits`)")
            ok = False
            continue

        targets = set(spec["target_metabolites"])
        seen: list[str] = []
        failures: list[str] = []
        for f in spec["folds"]:
            outer_test = set(f["outer_test"])
            inner_train = set(f["inner_train"])
            inner_val = set(f["inner_val"])
            seen.extend(f["outer_test"])
            if not (outer_test | inner_train | inner_val) <= targets:
                failures.append(f"f{f['fold']}: subset outside target metabolites")
            if inner_train & inner_val:
                failures.append(f"f{f['fold']}: inner_train and inner_val overlap")
            if (inner_train | inner_val) != (targets - outer_test):
                failures.append(f"f{f['fold']}: inner split does not cover outer train")
        if len(seen) != len(set(seen)):
            failures.append("outer folds overlap each other")
        if set(seen) != targets:
            failures.append("outer folds do not cover all target metabolites")

        parity = parity_with_released(cbm)
        failures.extend(f"parity: {problem}" for problem in parity)

        if failures:
            ok = False
            print(f"{cbm:12s} FAIL  " + "; ".join(failures))
        else:
            print(
                f"{cbm:12s} PASS  n={len(targets):3d} targets, {len(spec['folds'])} folds, "
                "cv_partitions parity OK"
            )
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate or verify the deterministic nested splits")
    parser.add_argument("--CBM", default="all", help="GEM name, comma-separated list, or 'all'")
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Print a summary of the existing definitions without rewriting them",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check the split definitions for integrity and exit (non-zero on failure)",
    )
    args = parser.parse_args()

    gems = list(SUPPORTED_GEMS) if args.CBM == "all" else [g.strip() for g in args.CBM.split(",")]

    if args.verify:
        return 0 if verify_splits(gems) else 1

    if args.summary_only:
        for cbm in gems:
            try:
                spec = load_splits(cbm)
            except KeyError:
                print(f"{cbm:12s} (no splits generated yet)")
                continue
            sizes = ", ".join(
                f"f{f['fold']}={len(f['outer_test'])}/{len(f['inner_train'])}+{len(f['inner_val'])}"
                for f in spec["folds"]
            )
            print(f"{cbm:12s} n={spec['n_target_metabolites']:3d}  {sizes}")
        return 0

    manifest = write_splits(gems)
    print("Wrote splits for:", ", ".join(manifest["gems"]))
    for name, meta in manifest["files"].items():
        print(f"  {name}: md5 {meta['md5']}")
    print("\nSummary (outer_test / inner_train + inner_val):")
    for cbm in gems:
        spec = load_splits(cbm)
        sizes = ", ".join(
            f"f{f['fold']}={len(f['outer_test'])}/{len(f['inner_train'])}+{len(f['inner_val'])}"
            for f in spec["folds"]
        )
        print(f"  {cbm:12s} n={spec['n_target_metabolites']:3d}  {sizes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
