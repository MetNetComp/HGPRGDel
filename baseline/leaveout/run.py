"""CLI: re-train one of the four baselines under the leave-out protocol.

Run from the repository root::

    python -m baseline.leaveout.run --method NMA --CBM e_coli_core
    python -m baseline.leaveout.run --method GraphGDel --CBM e_coli_core --fold 1 --max-epochs 2
    python -m baseline.leaveout.run --help

Outputs go to ``runs/<GEM>/baseline_<method>/`` (see ``evaluation.paths``).
"""

from __future__ import annotations

import argparse
import sys

from evaluation.paths import SUPPORTED_GEMS, ensure_repo_on_path, gem_data_dir

ensure_repo_on_path()

from baseline.leaveout.deepgdel import DeepGDelAdapter  # noqa: E402
from baseline.leaveout.dnn import DNNAdapter  # noqa: E402
from baseline.leaveout.driver import run_nested_baseline  # noqa: E402
from baseline.leaveout.graphgdel import GraphGDelAdapter  # noqa: E402
from baseline.leaveout.nma import NMAAdapter  # noqa: E402

METHODS = {
    "DNN": DNNAdapter,
    "DeepGDel": DeepGDelAdapter,
    "NMA": NMAAdapter,
    "GraphGDel": GraphGDelAdapter,
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Leave-out training of a baseline (one checkpoint per outer fold).")
    parser.add_argument("--method", required=True, choices=sorted(METHODS))
    parser.add_argument("--CBM", default="e_coli_core", choices=list(SUPPORTED_GEMS))
    parser.add_argument("--fold", type=int, default=None, help="Train a single fold (1-based)")
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', 'cuda' or 'cuda:N'")
    parser.add_argument("--run-name", default=None, help="Default: baseline_<method>")
    parser.add_argument("--max-epochs", type=int, default=None, help="Override max epochs (smoke test)")
    args = parser.parse_args()

    adapter_cls = METHODS[args.method]
    run_name = args.run_name or f"baseline_{args.method}"
    data_dir = gem_data_dir(args.CBM)
    if not data_dir.is_dir():
        print(
            f"Missing dataset at {data_dir}; unpack Data/{args.CBM}.zip "
            f"(or set HGPRGDEL_DATA_ROOT) first",
            file=sys.stderr,
        )
        return 2

    run_nested_baseline(
        adapter_cls,
        args.CBM,
        data_dir=data_dir,
        run_name=run_name,
        folds=[args.fold] if args.fold else None,
        device_name=args.device,
        max_epochs=args.max_epochs,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
