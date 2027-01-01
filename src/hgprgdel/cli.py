import argparse

from .api import datasets, predict, train


def main():
    parser = argparse.ArgumentParser(
        prog="hgprgdel",
        description="Rank genes by deletion priority for a target metabolite.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    listing = sub.add_parser("datasets", help="List networks or target identifiers")
    listing.add_argument("--targets", choices=list(datasets()))
    scoring = sub.add_parser("predict", help="Write a ranked predictions.csv")
    choice = scoring.add_mutually_exclusive_group(required=True)
    choice.add_argument("--dataset", choices=list(datasets()))
    choice.add_argument("--checkpoint")
    scoring.add_argument("--target", required=True)
    training = sub.add_parser(
        "train", help="Train on your network and reference labels"
    )
    validation = sub.add_parser("validate", help="Check custom inputs before encoding")
    for p in [training, validation]:
        p.add_argument("--data", required=True)
    training.add_argument("--epochs", type=int, default=50)
    training.add_argument("--seed", type=int, default=42)
    for p in [training, scoring]:
        p.add_argument("--output", required=True)
        p.add_argument("--device", default="cpu")
    args = vars(parser.parse_args())
    command = args.pop("command")
    try:
        if command == "datasets":
            for name, info in datasets().items():
                if args["targets"] == name:
                    print(*info["targets"], sep="\n")
                elif not args["targets"]:
                    print(
                        f"{name}: {info['genes']} genes, {info['compounds']} metabolites, {info['reactions']} reactions, {len(info['targets'])} targets"
                    )
        elif command == "predict":
            rows = predict(**args)
            print(f"{len(rows)} genes ranked in {args['output']}/predictions.csv")
        elif command == "validate":
            from pathlib import Path

            from .training import read_inputs

            network, _, _, pairs = read_inputs(Path(args["data"]))
            print(
                f"{len(network['genes'])} genes, {len(network['targets'])} targets, {len(pairs)} labels"
            )
        else:
            print(train(**args))
    except (ValueError, OSError, ImportError, KeyError) as e:
        parser.error(str(e))
