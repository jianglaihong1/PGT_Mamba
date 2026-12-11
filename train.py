"""Train each requested fold with the archived three-stage protocol."""
import argparse
import gc
import torch
from pgtmamba.engine import STAGES, parse_folds, read_config, run_stage


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="configs/edf20.json, edf78.json or isruc3.json")
    parser.add_argument("--data", required=True, help="Directory containing prepared NPZ recordings")
    parser.add_argument("--output", required=True, help="New directory for this experiment")
    parser.add_argument("--folds", default="all", help="all, 1-5, or comma-separated fold numbers")
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    return parser


def train_folds(config, splits, data, output, folds, stages):
    """Finish each fold's selected stages before moving to the next fold."""
    for fold in folds:
        for stage in stages:
            run_stage(config, splits, data, output, fold, stage)
            gc.collect()
            torch.cuda.empty_cache()


def main(argv=None):
    args = argument_parser().parse_args(argv)
    config, splits = read_config(args.config)
    folds = parse_folds(args.folds, len(splits["folds"]))
    stages = STAGES if args.stage == "all" else (args.stage,)
    train_folds(config, splits, args.data, args.output, folds, stages)


if __name__ == "__main__":
    main()
