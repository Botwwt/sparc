"""Prepare local sequences, train a SPARC classifier or evaluate its final weights."""

import argparse
import json
from pathlib import Path

from .data import TASKS, prepare


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    prep = actions.add_parser("prepare", help="convert local benchmark files to NPZ")
    prep.add_argument("--task", required=True, choices=TASKS)
    prep.add_argument(
        "--source", required=True, type=Path, help="raw folder or X/Y/T/Q NPZ"
    )
    fit = actions.add_parser("train", help="train and save final weights")
    score = actions.add_parser("eval", help="score the final weights on TEST")
    for command in (prep, fit, score):
        command.add_argument(
            "--data", required=True, type=Path, help="prepared NPZ path"
        )
    for command in (fit, score):
        command.add_argument("--output", required=True, type=Path, help="run directory")
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--width", type=int, default=64)
    fit.add_argument("--layers", type=int, default=4)
    fit.add_argument("--batch-size", type=int, default=32)
    fit.add_argument("--steps", type=int, default=20000)
    fit.add_argument("--checkpoint-every", type=int, default=250)
    fit.add_argument(
        "--initial-weights", type=Path, help="paired reference initialization NPZ"
    )
    fit.add_argument(
        "--stop-after",
        type=int,
        help="pause at this step without changing the schedule",
    )
    fit.add_argument(
        "--resume", action="store_true", help="continue with the same settings"
    )
    args = vars(parser.parse_args(argv))
    action = args.pop("command")
    if action == "prepare":
        run = prepare
    else:
        from .runner import evaluate, train

        run = train if action == "train" else evaluate
    try:
        print(json.dumps(run(**args), allow_nan=False))
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
