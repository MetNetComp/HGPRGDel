"""Reference set R, reference prefix R* and predicted prefix D*: sizes and comparison.

The forward-selection search adds genes one by one in a given order and stops at the first
prefix that satisfies the growth-coupling criterion. Run with the reference-informed order
("oracle") the first feasible prefix is ``R*``, the part of the reference set R that is
actually needed; run with the model ranking it is ``D*``. For every held-out target this
tool juxtaposes

* the full reference set R, tested as a whole in the fixed-threshold assessment;
* ``R*``  (feasibility, size, termination, ``|R*| / |R|``);
* ``D*``  (feasibility, size, termination),

separately for the strong criterion (minimum production at optimal growth >= threshold,
primary) and the weak criterion (secondary). ``model_fail_ref_prefix_ok`` counts the targets
where ``D*`` failed while ``R*`` succeeded on the same set of targets. Targets without a
reference set are listed with reference columns left empty and are excluded from the
with-reference denominators.

Run from the repository root::

    python -m assessment.prefix_vs_reference --CBM e_coli_core
    python -m assessment.prefix_vs_reference --CBM all --run-name leaveout
    python -m assessment.prefix_vs_reference --CBM iMM904 --out my_results/prefix_vs_reference

``--CBM`` may be repeated or set to ``all``. No FBA is run by this tool.

Inputs (``runs/<GEM>/<run_name>/``)
    ``scores/all_metabolites_predictions.csv``
        reference set R is ``True_Label == 0``.
    ``assessment/fixed_threshold/aggregate.json``
        ``cases``: ``n_true_deletions`` and the ``ground_truth_*`` weak / strong flags,
        growth and production values (full-R test); defines the set of held-out targets.
    ``assessment/forward_selection/results.json`` and
    ``assessment/forward_selection_strong/results.json``
        ``per_target[*]`` with ``oracle`` (R*) and ``hgprgdel`` (D*) records holding
        ``deleted_set``, ``k_star``, ``termination``, ``weak_feasible`` / ``strong_feasible``;
        ``aggregate`` with ``oracle.mean_recall_at_D_star`` and ``hgprgdel.success_rate``.

Outputs
    Default: ``runs/<GEM>/<run_name>/assessment/prefix_vs_reference/`` for every GEM, each
    holding ``summary.json``, ``detail.csv``, ``aggregate.json`` and ``summary.md`` (the
    last two cover that GEM only).
    With ``--out DIR``: flat directory ``DIR`` with ``<GEM>_summary.json``,
    ``<GEM>_detail.csv``, ``all_gems_detail.csv`` and one ``aggregate.json`` /
    ``summary.md`` over all requested GEMs.

Input files are recorded by relative path, size and SHA-256.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from assessment.reference_discordant import (
    file_provenance,
    group_by_metabolite,
    load_rows,
    mean_or_none,
    resolve_gems,
    write_csv,
)
from evaluation.paths import (
    DEFAULT_RUN_NAME,
    SUPPORTED_GEMS,
    assessment_dir,
    predictions_csv,
    run_dir,
)

OUTPUT_SUBDIR = "prefix_vs_reference"


def reference_set(rows: list[dict[str, str]]) -> set[str]:
    """Reference deletion set R (``True_Label == 0``)."""
    return {r["Gene"] for r in rows if int(float(r["True_Label"])) == 0}


def prefix_success(record: dict[str, Any] | None, criterion: str) -> bool:
    """Whether a forward-selection record reached a feasible prefix under ``criterion``."""
    if not record:
        return False
    if criterion == "weak":
        return bool(record.get("weak_feasible")) or record.get("termination") == "weak_gc"
    return bool(record.get("strong_feasible"))


def analyse_gem(cbm: str, run_name: str) -> dict[str, Any]:
    """Build the detail rows and summary of one GEM (no files are written)."""
    base = run_dir(cbm, run_name)
    pred_csv = predictions_csv(cbm, run_name)
    ft_path = base / "assessment" / "fixed_threshold" / "aggregate.json"
    fsw_path = base / "assessment" / "forward_selection" / "results.json"
    fss_path = base / "assessment" / "forward_selection_strong" / "results.json"
    for required in (pred_csv, ft_path, fsw_path, fss_path):
        if not required.is_file():
            raise FileNotFoundError(f"Missing input for {cbm}: {required}")

    provenance = {
        "predictions_csv": file_provenance(pred_csv, base),
        "fixed_threshold_aggregate": file_provenance(ft_path, base),
        "forward_selection_weak_results": file_provenance(fsw_path, base),
        "forward_selection_strong_results": file_provenance(fss_path, base),
    }

    ft = json.loads(ft_path.read_text())
    fsw = json.loads(fsw_path.read_text())
    fss = json.loads(fss_path.read_text())
    grouped = group_by_metabolite(load_rows(pred_csv))

    ft_by = {c["metabolite"]: c for c in ft["cases"]}
    fsw_by = {p["target"]: p for p in fsw["per_target"]}
    fss_by = {p["target"]: p for p in fss["per_target"]}

    detail: list[dict[str, Any]] = []
    for met in sorted(ft_by):
        case = ft_by[met]
        n_true = int(case.get("n_true_deletions") or 0)
        has_ref = n_true > 0
        rows = grouped.get(met) or []
        ref = reference_set(rows) if (rows and has_ref) else set()

        pw = fsw_by.get(met) or {}
        ps = fss_by.get(met) or {}
        ow = pw.get("oracle") or {}
        os_ = ps.get("oracle") or {}
        hw = pw.get("hgprgdel") or {}
        hs = ps.get("hgprgdel") or {}

        rstar_w = set(ow.get("deleted_set") or [])
        rstar_s = set(os_.get("deleted_set") or [])
        dstar_w = set(hw.get("deleted_set") or [])
        dstar_s = set(hs.get("deleted_set") or [])

        r_ok_w = prefix_success(ow, "weak")
        r_ok_s = prefix_success(os_, "strong")
        d_ok_w = prefix_success(hw, "weak")
        d_ok_s = prefix_success(hs, "strong")

        full_w = bool(case.get("ground_truth_weak_growth_coupled")) if has_ref else None
        full_s = bool(case.get("ground_truth_strong_growth_coupled")) if has_ref else None

        def coverage(rstar: set[str], ok: bool) -> float | None:
            if not has_ref or not ref or not ok:
                return None
            return len(rstar) / len(ref)

        flags: list[str] = []
        if has_ref and r_ok_s and ref and rstar_s == ref and full_s is False:
            flags.append("strong_prefix_equals_reference_but_full_reference_fails_strong")
        if has_ref and r_ok_w and ref and rstar_w == ref and full_w is False:
            flags.append("weak_prefix_equals_reference_but_full_reference_fails_weak")
        if has_ref and full_s and not full_w:
            flags.append("full_reference_strong_true_weak_false")
        if has_ref and full_w and not full_s:
            flags.append("full_reference_weak_true_strong_false")
        gmin = case.get("ground_truth_production_min")
        gmax = case.get("ground_truth_production_max")
        if has_ref and gmin is not None and gmax is not None:
            try:
                if float(gmax) == 0.0 and float(gmin) > 0.0:
                    flags.append("full_reference_max_production_zero_min_positive")
            except (TypeError, ValueError):
                pass

        def when(value: Any) -> Any:
            return value if has_ref else None

        detail.append(
            {
                "gem": cbm,
                "metabolite": met,
                "has_reference": has_ref,
                "n_R": len(ref) if has_ref else None,
                "full_R_weak": full_w,
                "full_R_strong": full_s,
                "full_R_growth": when(case.get("ground_truth_growth")),
                "full_R_production_min": when(gmin),
                "full_R_production_max": when(gmax),
                "Rstar_weak_ok": when(r_ok_w),
                "Rstar_strong_ok": when(r_ok_s),
                "n_Rstar_weak": when(len(rstar_w)),
                "n_Rstar_strong": when(len(rstar_s)),
                "Rstar_weak_termination": when(ow.get("termination")),
                "Rstar_strong_termination": when(os_.get("termination")),
                "Rstar_weak_k_star": when(ow.get("k_star")),
                "Rstar_strong_k_star": when(os_.get("k_star")),
                "coverage_Rstar_over_R_weak": coverage(rstar_w, r_ok_w),
                "coverage_Rstar_over_R_strong": coverage(rstar_s, r_ok_s),
                "Rstar_subset_R_weak": when(rstar_w <= ref if ref else None),
                "Rstar_subset_R_strong": when(rstar_s <= ref if ref else None),
                "Dstar_weak_ok": d_ok_w,
                "Dstar_strong_ok": d_ok_s,
                "n_Dstar_weak": len(dstar_w),
                "n_Dstar_strong": len(dstar_s),
                "Dstar_weak_termination": hw.get("termination"),
                "Dstar_strong_termination": hs.get("termination"),
                "Dstar_weak_k_star": hw.get("k_star"),
                "Dstar_strong_k_star": hs.get("k_star"),
                "model_fail_ref_prefix_ok_strong": (not d_ok_s) and r_ok_s if has_ref else None,
                "model_fail_ref_prefix_ok_weak": (not d_ok_w) and r_ok_w if has_ref else None,
                "flags": ";".join(flags),
                "genes_Rstar_weak": ";".join(sorted(rstar_w)) if has_ref and r_ok_w and len(rstar_w) <= 80 else "",
                "genes_Rstar_strong": ";".join(sorted(rstar_s)) if has_ref and r_ok_s and len(rstar_s) <= 80 else "",
                "genes_Dstar_strong": ";".join(sorted(dstar_s)) if d_ok_s and len(dstar_s) <= 80 else "",
            }
        )

    with_ref = [r for r in detail if r["has_reference"]]

    def count_true(rows: list[dict[str, Any]], key: str) -> int:
        return sum(1 for r in rows if r.get(key) is True)

    def mean_cov(key: str) -> float | None:
        return mean_or_none([float(r[key]) for r in with_ref if r[key] is not None])

    summary = {
        "gem": cbm,
        "run_name": run_name,
        "n_heldout": len(detail),
        "n_with_ref": len(with_ref),
        "n_no_ref": len(detail) - len(with_ref),
        "full_R_weak_ok": count_true(with_ref, "full_R_weak"),
        "full_R_strong_ok": count_true(with_ref, "full_R_strong"),
        "Rstar_weak_ok": count_true(with_ref, "Rstar_weak_ok"),
        "Rstar_strong_ok": count_true(with_ref, "Rstar_strong_ok"),
        "Dstar_weak_ok_heldout": count_true(detail, "Dstar_weak_ok"),
        "Dstar_strong_ok_heldout": count_true(detail, "Dstar_strong_ok"),
        "Dstar_weak_ok_with_ref": count_true(with_ref, "Dstar_weak_ok"),
        "Dstar_strong_ok_with_ref": count_true(with_ref, "Dstar_strong_ok"),
        "model_fail_ref_prefix_ok_strong": count_true(with_ref, "model_fail_ref_prefix_ok_strong"),
        "model_fail_ref_prefix_ok_weak": count_true(with_ref, "model_fail_ref_prefix_ok_weak"),
        "mean_coverage_Rstar_over_R_weak": mean_cov("coverage_Rstar_over_R_weak"),
        "mean_coverage_Rstar_over_R_strong": mean_cov("coverage_Rstar_over_R_strong"),
        "n_strong_prefix_equals_reference_but_full_reference_fails": sum(
            1
            for r in detail
            if "strong_prefix_equals_reference_but_full_reference_fails_strong" in r["flags"]
        ),
        "fs_aggregate_oracle_mean_recall_weak": (fsw.get("aggregate") or {})
        .get("oracle", {})
        .get("mean_recall_at_D_star"),
        "fs_aggregate_oracle_mean_recall_strong": (fss.get("aggregate") or {})
        .get("oracle", {})
        .get("mean_recall_at_D_star"),
        "fs_aggregate_hgprgdel_success_rate_weak": (fsw.get("aggregate") or {})
        .get("hgprgdel", {})
        .get("success_rate"),
        "fs_aggregate_hgprgdel_success_rate_strong": (fss.get("aggregate") or {})
        .get("hgprgdel", {})
        .get("success_rate"),
        "provenance": provenance,
    }
    return {"summary": summary, "detail": detail}


def render_markdown(summaries: list[dict[str, Any]]) -> str:
    """User-facing comparison tables (strong criterion first, then weak)."""
    lines = [
        "# Full reference R, reference prefix R* and predicted prefix D*",
        "",
        "R is the full reference deletion set. R* is the first feasible prefix of the",
        "reference-informed forward-selection search, D* the first feasible prefix of the",
        "search that follows the model ranking. A feasible R* does not imply that the full R",
        "is feasible. `model fail / R* ok` counts with-reference targets where D* failed and",
        "R* succeeded. Targets without a reference set are excluded from the with-reference",
        "denominators.",
    ]

    def table(title: str, criterion: str) -> list[str]:
        out = [
            "",
            f"## {title}",
            "",
            f"| GEM | Targets with reference | Full R {criterion} | R* {criterion} | D* {criterion} (all held-out) | model fail / R* ok | mean abs(R*) / abs(R) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for s in summaries:
            nref, held = s["n_with_ref"], s["n_heldout"]
            cov = s[f"mean_coverage_Rstar_over_R_{criterion}"]
            out.append(
                f"| {s['gem']} | {nref} | {s[f'full_R_{criterion}_ok']}/{nref} | "
                f"{s[f'Rstar_{criterion}_ok']}/{nref} | {s[f'Dstar_{criterion}_ok_heldout']}/{held} | "
                f"{s[f'model_fail_ref_prefix_ok_{criterion}']} | "
                f"{'-' if cov is None else format(cov, '.3f')} |"
            )
        return out

    lines += table("Strong criterion (primary)", "strong")
    lines += table("Weak criterion (secondary)", "weak")
    return "\n".join(lines) + "\n"


def build_aggregate(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Cross-GEM aggregate record."""
    return {
        "analysis": "prefix_vs_reference",
        "note": (
            "Full-R feasibility comes from the fixed-threshold assessment; R* and D* come from "
            "the weak and strong forward-selection results."
        ),
        "per_gem": {s["gem"]: s for s in summaries},
    }


def run(gems: list[str], run_name: str = DEFAULT_RUN_NAME, out: Path | None = None) -> list[dict[str, Any]]:
    """Analyse ``gems`` and write the outputs; return the per-GEM summaries."""
    summaries: list[dict[str, Any]] = []
    all_detail: list[dict[str, Any]] = []
    for gem in gems:
        pack = analyse_gem(gem, run_name)
        summary = pack["summary"]
        target = out if out is not None else assessment_dir(gem, run_name) / OUTPUT_SUBDIR
        target.mkdir(parents=True, exist_ok=True)
        prefix = f"{gem}_" if out is not None else ""
        write_csv(target / f"{prefix}detail.csv", pack["detail"], ["gem", "metabolite"])
        (target / f"{prefix}summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        summaries.append(summary)
        all_detail.extend(pack["detail"])
        if out is None:
            (target / "aggregate.json").write_text(json.dumps(build_aggregate([summary]), indent=2) + "\n")
            (target / "summary.md").write_text(render_markdown([summary]))
    if out is not None:
        write_csv(out / "all_gems_detail.csv", all_detail, ["gem", "metabolite"])
        (out / "aggregate.json").write_text(json.dumps(build_aggregate(summaries), indent=2) + "\n")
        (out / "summary.md").write_text(render_markdown(summaries))
    return summaries


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare the full reference set R with the reference prefix R* and the "
        "predicted prefix D* of the forward-selection search."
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
    args = parser.parse_args()
    for s in run(resolve_gems(args.CBM), args.run_name, args.out):
        print(
            f"{s['gem']}: held-out={s['n_heldout']} with_ref={s['n_with_ref']} "
            f"R*_strong={s['Rstar_strong_ok']} D*_strong={s['Dstar_strong_ok_heldout']}"
        )
    return 0


__all__ = ["analyse_gem", "run"]


if __name__ == "__main__":
    raise SystemExit(main())
