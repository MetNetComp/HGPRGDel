"""Where do the thresholded predicted deletion sets deviate from the reference sets?

For every held-out target metabolite this tool rebuilds two gene sets from the leave-out
score table:

* ``R``  the reference deletion set (genes with ``True_Label == 0``);
* ``D``  the predicted deletion set (genes with ``Binary_Prediction == 0``).

The two sets are classified as ``exact`` (D == R), ``strict_subset`` (D is a proper subset
of R), ``strict_superset`` (D properly contains R) or ``non_nested``. Every target whose
prediction is not ``exact`` is called *discordant*. The per-target quality of the predicted
set under the fixed-threshold assessment (weak and strong growth-coupling criteria, growth
and production values) is then joined in, which yields the number of *discordant-strong*
targets: the predicted set differs from the reference yet is strongly growth-coupled.

In addition, the first feasible prefix found by the strong-criterion forward-selection
search is compared with R in the same way. This part is reported separately because the
prefix comes from a ranking plus an FBA check, not from a fixed threshold.

Run from the repository root::

    python -m assessment.reference_discordant --CBM e_coli_core
    python -m assessment.reference_discordant --CBM all --run-name leaveout
    python -m assessment.reference_discordant --CBM iMM904 --out my_results/discordant

``--CBM`` may be repeated or set to ``all``. No FBA is run by this tool.

Inputs (``runs/<GEM>/<run_name>/``)
    ``scores/all_metabolites_predictions.csv``
        columns ``Gene, Metabolite, Prediction, Binary_Prediction, True_Label``.
    ``assessment/fixed_threshold/aggregate.json``  (required)
        ``cases``: one record per evaluated target with ``metabolite``, ``n_true_deletions``,
        ``n_pred_deletions``, ``n_intersection``, ``prediction_*`` and ``ground_truth_*``
        growth / production values and weak / strong flags.
    ``assessment/forward_selection_strong/results.json``  (optional)
        ``per_target[*].hgprgdel`` with ``strong_feasible``, ``deleted_set``, ``k_star``,
        ``growth``, ``production_min`` / ``production_max``; ``aggregate.hgprgdel.success``.

Outputs
    Default: ``runs/<GEM>/<run_name>/assessment/reference_discordant/`` for every GEM, each
    holding ``summary.json``, ``discordant_detail.csv``,
    ``forward_selection_strong_prefix_vs_reference.csv``, ``aggregate.json`` and
    ``summary.md`` (the last two cover that GEM only).
    With ``--out DIR``: one flat directory ``DIR`` with ``<GEM>_summary.json``,
    ``<GEM>_discordant_detail.csv``, ``<GEM>_forward_selection_strong_prefix_vs_reference.csv``
    and one ``aggregate.json`` / ``summary.md`` over all requested GEMs.

Targets that are labelled but have an empty reference set are not scored. Input files are
recorded by relative path, size and SHA-256 so that a result can be traced to its inputs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from evaluation.paths import (
    DEFAULT_RUN_NAME,
    SUPPORTED_GEMS,
    assessment_dir,
    predictions_csv,
    run_dir,
)

OUTPUT_SUBDIR = "reference_discordant"
RELATIONS = ("exact", "strict_subset", "strict_superset", "non_nested")


# ---------------------------------------------------------------------------
# Small shared helpers (also used by ``assessment.prefix_vs_reference``)
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    """SHA-256 of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_provenance(path: Path, base: Path) -> dict[str, Any]:
    """Size and hash of ``path``, with the path given relative to ``base``."""
    if not path.is_file():
        return {"path": _relative(path, base), "exists": False}
    return {
        "path": _relative(path, base),
        "exists": True,
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def _relative(path: Path, base: Path) -> str:
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.name


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    """Read a CSV file as a list of dictionaries."""
    with csv_path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def group_by_metabolite(rows: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    """Group score-table rows by target metabolite."""
    out: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        out.setdefault(row["Metabolite"], []).append(row)
    return out


def is_labelled(row: dict[str, str]) -> bool:
    """True when the row carries a reference label (``True_Label >= 0``)."""
    return int(float(row["True_Label"])) >= 0


def deletion_sets(rows: list[dict[str, str]]) -> tuple[set[str], set[str]]:
    """Reference set R (``True_Label == 0``) and predicted set D (``Binary_Prediction == 0``)."""
    reference = {r["Gene"] for r in rows if int(float(r["True_Label"])) == 0}
    predicted = {r["Gene"] for r in rows if int(float(r["Binary_Prediction"])) == 0}
    return reference, predicted


def classify_relation(reference: set[str], predicted: set[str]) -> str:
    """Set relation of the predicted set to the reference set."""
    if reference == predicted:
        return "exact"
    if predicted < reference:
        return "strict_subset"
    if reference < predicted:
        return "strict_superset"
    return "non_nested"


def mean_or_none(values: list[float]) -> float | None:
    """Arithmetic mean, or ``None`` for an empty list."""
    return float(statistics.mean(values)) if values else None


def write_csv(path: Path, rows: list[dict[str, Any]], fallback_fields: list[str]) -> None:
    """Write dictionaries as CSV (header from the first row, or ``fallback_fields``)."""
    fieldnames = list(rows[0].keys()) if rows else fallback_fields
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def resolve_gems(requested: list[str] | None) -> list[str]:
    """Expand repeated ``--CBM`` values (``all`` selects every supported GEM)."""
    if not requested:
        return ["e_coli_core"]
    gems: list[str] = []
    for item in requested:
        for gem in SUPPORTED_GEMS if item == "all" else (item,):
            if gem not in gems:
                gems.append(gem)
    return gems


def _opt(case: dict[str, Any] | None, key: str) -> Any:
    return None if case is None else case.get(key)


# ---------------------------------------------------------------------------
# Per-GEM analysis
# ---------------------------------------------------------------------------
def analyse_gem(cbm: str, run_name: str) -> dict[str, Any]:
    """Compute the detail rows and summary of one GEM (no files are written)."""
    base = run_dir(cbm, run_name)
    pred_csv = predictions_csv(cbm, run_name)
    ft_path = base / "assessment" / "fixed_threshold" / "aggregate.json"
    fs_path = base / "assessment" / "forward_selection_strong" / "results.json"
    for required in (pred_csv, ft_path):
        if not required.is_file():
            raise FileNotFoundError(f"Missing input for {cbm}: {required}")

    provenance = {
        "predictions_csv": file_provenance(pred_csv, base),
        "fixed_threshold_aggregate": file_provenance(ft_path, base),
        "forward_selection_strong_results": file_provenance(fs_path, base),
    }

    rows = load_rows(pred_csv)
    grouped = group_by_metabolite(rows)
    ft = json.loads(ft_path.read_text())
    ft_by = {c["metabolite"]: c for c in ft["cases"]}

    detail: list[dict[str, Any]] = []
    for met in sorted(grouped):
        trows = grouped[met]
        if not any(is_labelled(r) for r in trows):
            continue
        ref, pred = deletion_sets(trows)
        if not ref:
            # labelled but no reference deletion: not scored
            continue
        relation = classify_relation(ref, pred)
        d_minus_r = sorted(pred - ref)
        r_minus_d = sorted(ref - pred)
        inter = ref & pred
        case = ft_by.get(met)
        pred_strong = bool(case.get("prediction_strong_growth_coupled")) if case else False
        pred_weak = bool(case.get("prediction_weak_growth_coupled")) if case else False
        discordant = relation != "exact"

        issues: list[str] = []
        if case is None:
            issues.append("missing_ft_case")
        else:
            pmin = case.get("prediction_production_min")
            pmax = case.get("prediction_production_max")
            if pmin is not None and pmax is not None and float(pmin) > float(pmax) + 1e-12:
                issues.append("pred_min_gt_max")
            if pred_strong and not pred_weak:
                issues.append("pred_strong_not_weak")
            if int(case.get("n_true_deletions", -1)) != len(ref):
                issues.append("n_true_mismatch")
            if int(case.get("n_pred_deletions", -1)) != len(pred):
                issues.append("n_pred_mismatch")
            if int(case.get("n_intersection", -1)) != len(inter):
                issues.append("n_intersection_mismatch")

        detail.append(
            {
                "gem": cbm,
                "metabolite": met,
                "n_R": len(ref),
                "n_D": len(pred),
                "n_intersection": len(inter),
                "n_D_minus_R": len(d_minus_r),
                "n_R_minus_D": len(r_minus_d),
                "jaccard": len(inter) / len(ref | pred),
                "set_relation": relation,
                "discordant": discordant,
                "prediction_weak_growth_coupled": pred_weak,
                "prediction_strong_growth_coupled": pred_strong,
                "discordant_weak": discordant and pred_weak,
                "discordant_strong": discordant and pred_strong,
                "prediction_growth": _opt(case, "prediction_growth"),
                "prediction_production_min": _opt(case, "prediction_production_min"),
                "prediction_production_max": _opt(case, "prediction_production_max"),
                "ground_truth_growth": _opt(case, "ground_truth_growth"),
                "ground_truth_production_min": _opt(case, "ground_truth_production_min"),
                "ground_truth_production_max": _opt(case, "ground_truth_production_max"),
                "ground_truth_weak_growth_coupled": _opt(case, "ground_truth_weak_growth_coupled"),
                "ground_truth_strong_growth_coupled": _opt(case, "ground_truth_strong_growth_coupled"),
                "genes_D_minus_R": ";".join(d_minus_r),
                "genes_R_minus_D": ";".join(r_minus_d),
                "consistency_issues": ";".join(issues),
            }
        )

    n_scored = len(detail)
    rel_counts = Counter(r["set_relation"] for r in detail)
    strong = [r for r in detail if r["discordant_strong"]]
    strong_mets = sorted(r["metabolite"] for r in strong)

    def strong_with(relation: str) -> list[str]:
        return sorted(r["metabolite"] for r in strong if r["set_relation"] == relation)

    quality = {
        "n": len(strong),
        "mean_prediction_growth": mean_or_none(
            [float(r["prediction_growth"]) for r in strong if r["prediction_growth"] is not None]
        ),
        "mean_prediction_production_min": mean_or_none(
            [
                float(r["prediction_production_min"])
                for r in strong
                if r["prediction_production_min"] is not None
            ]
        ),
        "mean_n_D": mean_or_none([float(r["n_D"]) for r in strong]),
        "mean_n_R": mean_or_none([float(r["n_R"]) for r in strong]),
        "mean_n_D_minus_R": mean_or_none([float(r["n_D_minus_R"]) for r in strong]),
        "mean_n_R_minus_D": mean_or_none([float(r["n_R_minus_D"]) for r in strong]),
        "mean_jaccard": mean_or_none([float(r["jaccard"]) for r in strong]),
    }
    flagged = [r for r in detail if r["consistency_issues"]]

    # Forward-selection (strong) first feasible prefix versus R, reported separately.
    fs_summary = None
    fs_detail: list[dict[str, Any]] = []
    if fs_path.is_file():
        fs = json.loads(fs_path.read_text())
        scored_mets = {r["metabolite"] for r in detail}
        for target in fs["per_target"]:
            hg = target["hgprgdel"]
            if not hg.get("strong_feasible"):
                continue
            met = target["target"]
            prefix = set(hg.get("deleted_set") or [])
            ref: set[str] = set()
            relation = "no_reference"
            if met in grouped and any(is_labelled(r) for r in grouped[met]):
                ref, _ = deletion_sets(grouped[met])
                relation = classify_relation(ref, prefix) if ref else "no_reference"
            prefix_minus_r = sorted(prefix - ref) if ref else sorted(prefix)
            r_minus_prefix = sorted(ref - prefix) if ref else []
            fs_detail.append(
                {
                    "gem": cbm,
                    "metabolite": met,
                    "has_scored_reference": met in scored_mets,
                    "n_R": len(ref),
                    "n_prefix": len(prefix),
                    "n_intersection": len(prefix & ref),
                    "n_prefix_minus_R": len(prefix_minus_r),
                    "n_R_minus_prefix": len(r_minus_prefix),
                    "set_relation_vs_R": relation,
                    "k_star": hg.get("k_star"),
                    "growth": hg.get("growth"),
                    "production_min": hg.get("production_min"),
                    "production_max": hg.get("production_max"),
                    "weak_feasible": hg.get("weak_feasible"),
                    "strong_feasible": hg.get("strong_feasible"),
                    "genes_prefix_minus_R": ";".join(prefix_minus_r),
                    "genes_R_minus_prefix": ";".join(r_minus_prefix),
                }
            )
        fs_summary = {
            "n_strong_success_all_held_out": int(fs["aggregate"]["hgprgdel"]["success"]),
            "n_strong_success_rows": len(fs_detail),
            "n_with_scored_reference": sum(1 for r in fs_detail if r["has_scored_reference"]),
            "n_without_reference": sum(1 for r in fs_detail if not r["has_scored_reference"]),
            "relation_vs_R": dict(Counter(r["set_relation_vs_R"] for r in fs_detail)),
            "note": (
                "Forward-selection prefixes come from a ranking plus an FBA check; "
                "they are not merged into the fixed-threshold discordant rate."
            ),
        }

    summary = {
        "gem": cbm,
        "run_name": run_name,
        "n_held_out": len(grouped),
        "n_scored": n_scored,
        "n_exact": rel_counts.get("exact", 0),
        "n_discordant": sum(1 for r in detail if r["discordant"]),
        "relation_breakdown": dict(rel_counts),
        "n_discordant_weak": sum(1 for r in detail if r["discordant_weak"]),
        "n_discordant_strong": len(strong),
        "discordant_strong_rate": len(strong) / n_scored if n_scored else 0.0,
        "discordant_strong_metabolites": strong_mets,
        "discordant_strong_non_nested": strong_with("non_nested"),
        "discordant_strong_strict_subset": strong_with("strict_subset"),
        "discordant_strong_strict_superset": strong_with("strict_superset"),
        "quality_discordant_strong": quality,
        "n_rows_with_any_consistency_flag": len(flagged),
        "consistency_flag_metabolites": [r["metabolite"] for r in flagged],
        "fixed_threshold_strong_success_all_held_out": int(ft.get("n_pred_recover_gt_strong", 0)),
        "fixed_threshold_n_targets": int(ft.get("n_metabolites", 0)),
        "forward_selection_strong_prefix": fs_summary,
        "provenance": provenance,
    }
    return {"summary": summary, "detail": detail, "fs_detail": fs_detail}


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def render_markdown(summaries: list[dict[str, Any]]) -> str:
    """Compact user-facing summary of all analysed GEMs."""
    lines = [
        "# Predicted deletion sets versus the reference sets",
        "",
        "Predicted set D (thresholded) is compared with the reference set R. A target is",
        "*discordant* when D differs from R, and *discordant-strong* when, in addition, D is",
        "strongly growth-coupled in the fixed-threshold assessment. Rates use the number of",
        "scored targets (labelled targets with a non-empty reference) as denominator.",
        "",
        "| GEM | Scored targets | D = R | D subset of R | D superset of R | Non-nested | Discordant-strong | Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        rb = s["relation_breakdown"]
        lines.append(
            f"| {s['gem']} | {s['n_scored']} | {rb.get('exact', 0)} | {rb.get('strict_subset', 0)} | "
            f"{rb.get('strict_superset', 0)} | {rb.get('non_nested', 0)} | "
            f"{s['n_discordant_strong']} | {s['discordant_strong_rate']:.3f} |"
        )
    lines += ["", "## Discordant-strong targets", ""]
    for s in summaries:
        lines.append(
            f"- **{s['gem']}** ({s['n_discordant_strong']}): "
            + (", ".join(s["discordant_strong_metabolites"]) or "(none)")
        )
        lines.append(f"  - non-nested: {', '.join(s['discordant_strong_non_nested']) or 'none'}")
        lines.append(f"  - D subset of R: {', '.join(s['discordant_strong_strict_subset']) or 'none'}")
        lines.append(f"  - D superset of R: {', '.join(s['discordant_strong_strict_superset']) or 'none'}")
    lines += [
        "",
        "## First feasible prefix of the strong forward-selection search versus R",
        "",
        "Reported separately: the prefix comes from a ranking plus an FBA check and is not",
        "part of the fixed-threshold rates above.",
        "",
        "| GEM | Strong successes (all held-out) | With scored reference | Prefix = R | Prefix subset of R | Prefix superset of R | Non-nested | No reference |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        fs = s["forward_selection_strong_prefix"] or {}
        rel = fs.get("relation_vs_R") or {}
        lines.append(
            f"| {s['gem']} | {fs.get('n_strong_success_all_held_out', 0)} | "
            f"{fs.get('n_with_scored_reference', 0)} | {rel.get('exact', 0)} | "
            f"{rel.get('strict_subset', 0)} | {rel.get('strict_superset', 0)} | "
            f"{rel.get('non_nested', 0)} | {rel.get('no_reference', 0)} |"
        )
    return "\n".join(lines) + "\n"


def build_aggregate(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Cross-GEM aggregate record."""
    return {
        "analysis": "reference_discordant",
        "denominator": "n_scored (labelled targets with a non-empty reference set)",
        "discordant_strong_counts": {
            s["gem"]: {
                "n_scored": s["n_scored"],
                "n_discordant_strong": s["n_discordant_strong"],
                "metabolites": s["discordant_strong_metabolites"],
                "non_nested": s["discordant_strong_non_nested"],
                "strict_subset": s["discordant_strong_strict_subset"],
            }
            for s in summaries
        },
        "forward_selection_strong_prefix_separate": {
            s["gem"]: s["forward_selection_strong_prefix"] for s in summaries
        },
        "per_gem": summaries,
    }


def _write_gem(pack: dict[str, Any], out_dir: Path, prefix: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        out_dir / f"{prefix}discordant_detail.csv",
        pack["detail"],
        ["gem", "metabolite", "set_relation", "discordant_strong"],
    )
    if pack["fs_detail"]:
        write_csv(
            out_dir / f"{prefix}forward_selection_strong_prefix_vs_reference.csv",
            pack["fs_detail"],
            [],
        )
    (out_dir / f"{prefix}summary.json").write_text(json.dumps(pack["summary"], indent=2) + "\n")


def run(
    gems: list[str],
    run_name: str = DEFAULT_RUN_NAME,
    out: Path | None = None,
    expect: dict[str, list[str]] | None = None,
) -> list[dict[str, Any]]:
    """Analyse ``gems`` and write the outputs; return the per-GEM summaries."""
    summaries: list[dict[str, Any]] = []
    for gem in gems:
        pack = analyse_gem(gem, run_name)
        summary = pack["summary"]
        if expect is not None and gem in expect:
            wanted = sorted(expect[gem])
            summary["expectation_check"] = {
                "expected_discordant_strong": wanted,
                "matches": wanted == summary["discordant_strong_metabolites"],
            }
        target = out if out is not None else assessment_dir(gem, run_name) / OUTPUT_SUBDIR
        _write_gem(pack, target, f"{gem}_" if out is not None else "")
        summaries.append(summary)
        if out is None:
            (target / "aggregate.json").write_text(json.dumps(build_aggregate([summary]), indent=2) + "\n")
            (target / "summary.md").write_text(render_markdown([summary]))
    if out is not None:
        (out / "aggregate.json").write_text(json.dumps(build_aggregate(summaries), indent=2) + "\n")
        (out / "summary.md").write_text(render_markdown(summaries))
    return summaries


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Classify predicted deletion sets against the reference sets and count "
        "discordant-strong targets."
    )
    parser.add_argument(
        "--CBM",
        action="append",
        choices=[*SUPPORTED_GEMS, "all"],
        help="GEM to analyse; repeat the option or use 'all' (default: e_coli_core).",
    )
    parser.add_argument("--run-name", default=DEFAULT_RUN_NAME)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write all GEMs into this flat directory instead of each run's assessment folder.",
    )
    parser.add_argument(
        "--expect-json",
        type=Path,
        default=None,
        help="Optional JSON {GEM: [metabolite, ...]} of expected discordant-strong targets; "
        "a mismatch is recorded in the summary and makes the exit code non-zero.",
    )
    args = parser.parse_args()
    expect = json.loads(args.expect_json.read_text()) if args.expect_json else None
    summaries = run(resolve_gems(args.CBM), args.run_name, args.out, expect)
    for s in summaries:
        print(
            f"{s['gem']}: scored={s['n_scored']} exact={s['n_exact']} "
            f"discordant={s['n_discordant']} discordant_strong={s['n_discordant_strong']}"
        )
    if expect is not None:
        bad = [s["gem"] for s in summaries if not s.get("expectation_check", {}).get("matches", True)]
        if bad:
            print("Expectation mismatch for: " + ", ".join(bad), file=sys.stderr)
            return 1
    return 0


__all__ = ["analyse_gem", "classify_relation", "deletion_sets", "run"]


if __name__ == "__main__":
    raise SystemExit(main())
